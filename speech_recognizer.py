"""Offline Wav2Vec2 + constrained CTC ranking for ClefTalk.

One forward pass produces everything the V3 pipeline needs:
  * CTC log-probabilities  -> constrained scoring of any vocabulary (base + user-added)
  * greedy transcription   -> character / phonetic similarity
  * pooled hidden states   -> acoustic embedding for the personalised speech memory

`Recognizer.recognize(path)` keeps the exact V2.3 output so older evaluations stay comparable.
"""
import os, csv, re, math, threading, hashlib, json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

ROOT = Path(__file__).resolve().parent
SR = 16000
FRAME_SAMPLES = 320          # wav2vec2 base: one output frame per 20 ms
# Chosen by evaluate_personalization.py: middle layers are the most robust to unseen recording conditions.
EMBEDDING_LAYER = int(os.getenv('CLEF_EMBEDDING_LAYER', '5'))
# Mean embedding of OTHER speakers (UltraSuite), stored next to the model. Subtracting it removes the large
# component shared by all utterances, so cosine similarities become discriminative and calibratable.
REFERENCE_FILE = 'clef_embedding_reference.npz'


def normalize(text):
    return ' '.join(re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace('’', "'")))


def similarity(a, b):
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):
            cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return 1-prev[-1]/max(len(a),len(b),1)


def category_for(text):
    return 'words' if len(normalize(text).split()) == 1 else 'phrases'


def vocabulary():
    # A small exported vocabulary is preferred on the Pi; no audio dataset needed.
    exported=ROOT/'vocabulary.csv'
    manifest=ROOT/'training/work/original.csv'
    labels=set()
    if exported.is_file():
        with exported.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f): labels.add((r['category'],normalize(r['text'])))
    elif manifest.is_file():
        with manifest.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['approved'].strip()!='1': continue
                path=r['path'].replace('\\','/').split('/')
                category=next((x for x in path if x in ('words','phrases')),None)
                if category: labels.add((category,normalize(r['label'])))
    else:
        for category in ('words','phrases'):
            for p in (ROOT/'VoiceRecordings/labelled'/category).glob('*'):
                if p.is_dir(): labels.add((category,normalize(p.name)))
    labels=sorted((c,t) for c,t in labels if t and c in ('words','phrases'))
    if not labels: raise RuntimeError('No vocabulary found; export vocabulary.csv on Windows first')
    return labels


def load_audio(path):
    """Mono float32 16 kHz audio, validated for the recognizer."""
    x,sr=sf.read(str(path),dtype='float32',always_2d=True); x=x.mean(axis=1)
    if not len(x) or not np.isfinite(x).all() or np.sqrt(np.mean(x*x))<0.0002:
        raise ValueError('No clear audio recorded; please try again')
    if sr!=SR:
        g=math.gcd(sr,SR); x=resample_poly(x,SR//g,sr//g).astype(np.float32)
    if len(x)<2720: raise ValueError('Recording too short')
    return x


def speech_frame_mask(x, frames):
    """Energy VAD mapped onto wav2vec2 frames, so silence does not dilute the embedding."""
    rms=np.array([np.sqrt(np.mean(x[i*FRAME_SAMPLES:(i+1)*FRAME_SAMPLES+80]**2)+1e-12) for i in range(frames)])
    if not rms.size: return np.ones(0,dtype=bool)
    mask=rms>=max(1e-4,float(rms.max())*0.06)
    if mask.sum()<3: return np.ones(frames,dtype=bool)
    idx=np.flatnonzero(mask); lo,hi=max(0,idx[0]-3),min(frames,idx[-1]+4)
    out=np.zeros(frames,dtype=bool); out[lo:hi]=True   # contiguous span keeps short pauses inside phrases
    return out


@dataclass
class Analysis:
    logits: torch.Tensor          # (frames, vocab) on CPU
    transcription: str            # greedy CTC decode, normalised
    embedding: np.ndarray         # pooled hidden-state vector, L2-normalised
    speech_frames: int


def unit(v):
    return (v/max(float(np.linalg.norm(v)),1e-12)).astype(np.float32)


def pool(hidden, mask, reference=None):
    """Mean+std over speech frames, L2-normalised; then centred on the reference mean if given."""
    h=hidden[mask] if mask.any() else hidden
    v=unit(np.concatenate([h.mean(0), h.std(0)]))
    return v if reference is None else unit(v-reference)


def model_fingerprint(model_path):
    """Embeddings are only comparable when produced by the same weights, layer and reference."""
    p=Path(model_path); h=hashlib.sha1()
    for name in ('config.json','model.safetensors','pytorch_model.bin',REFERENCE_FILE):
        f=p/name
        if f.is_file():
            st=f.stat(); h.update(f'{name}:{st.st_size}:{int(st.st_mtime)}'.encode())
    h.update(f'layer={EMBEDDING_LAYER};pool=meanstd;vad=1;centre=1'.encode())
    return h.hexdigest()[:16]


def load_reference(model_path, layer=EMBEDDING_LAYER):
    f=Path(model_path)/REFERENCE_FILE
    if not f.is_file(): return None
    with np.load(f) as d: return d['mean'][layer].astype(np.float32)


class Recognizer:
    def __init__(self, model_path, labels=None):
        self.model_path=Path(model_path)
        self.device=torch.device(os.getenv('CLEF_ASR_DEVICE','cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type=='cpu': torch.set_num_threads(int(os.getenv('CLEF_ASR_THREADS','4')))
        self.processor=Wav2Vec2Processor.from_pretrained(model_path,local_files_only=True)
        self.model=Wav2Vec2ForCTC.from_pretrained(model_path,local_files_only=True).to(self.device).eval()
        self.lock=threading.Lock()
        self.blank=self.model.config.pad_token_id
        self.fingerprint=model_fingerprint(model_path)
        self.reference=load_reference(model_path)
        if self.reference is None:
            import logging
            logging.getLogger('uvicorn.error').warning(
                'No %s in %s: personal-memory similarities will be poorly calibrated. '
                'Create it with: python speech_recognizer.py --build-reference', REFERENCE_FILE, model_path)
        self._ids={}
        self.labels=list(labels) if labels is not None else vocabulary()
        for _,t in self.labels: self.token_ids(t)

    # ---------- vocabulary ----------
    def token_ids(self, text):
        text=normalize(text)
        if text not in self._ids:
            ids=self.processor.tokenizer(text.upper(),add_special_tokens=False).input_ids
            if not ids or self.processor.tokenizer.unk_token_id in ids:
                raise ValueError(f'Unsupported characters in "{text}"; use letters, spaces and apostrophes only')
            self._ids[text]=ids
        return self._ids[text]

    def supports(self, text):
        try: self.token_ids(text); return True
        except ValueError: return False

    # ---------- acoustic analysis ----------
    def analyze(self, x):
        with self.lock, torch.inference_mode():
            inputs=self.processor(x,sampling_rate=SR,return_tensors='pt').input_values.to(self.device)
            out=self.model(inputs,output_hidden_states=True)
            logits=out.logits[0].float().cpu()
            hidden=out.hidden_states[EMBEDDING_LAYER][0].float().cpu().numpy()
        raw=normalize(self.processor.decode(logits.argmax(-1).tolist()))
        mask=speech_frame_mask(x,hidden.shape[0])
        return Analysis(logits,raw,pool(hidden,mask,self.reference),int(mask.sum()))

    def embed(self, x):
        return self.analyze(x).embedding

    def ctc_scores(self, logits, texts, temperature=0.10):
        """Relative CTC likelihood of each text, max-normalised to [0,1]; invalid -> nan."""
        texts=[normalize(t) for t in texts]; n=len(texts)
        if not n: return np.zeros(0,dtype=np.float32)
        ids=[self.token_ids(t) for t in texts]
        lengths=torch.tensor([len(x) for x in ids],dtype=torch.long)
        targets=torch.tensor([v for x in ids for v in x],dtype=torch.long)
        needed=torch.tensor([len(x)+sum(a==b for a,b in zip(x,x[1:])) for x in ids])
        frames=logits.shape[0]
        logp=logits.log_softmax(-1)
        losses=torch.nn.functional.ctc_loss(logp[:,None,:].expand(-1,n,-1).contiguous(),targets,
                                            torch.full((n,),frames,dtype=torch.long),lengths,
                                            blank=self.blank,reduction='none',zero_infinity=False)
        valid=(needed<=frames)&torch.isfinite(losses)
        out=torch.full((n,),float('nan'))
        if valid.any():
            a=torch.softmax(-losses[valid]/frames/temperature,dim=0)
            out[valid]=a/a.max().clamp_min(1e-12)
        return out.numpy()

    # ---------- V2.3 compatible recognition ----------
    def recognize(self,path):
        x=load_audio(path)
        a=self.analyze(x)
        raw=a.transcription; n=len(self.labels)
        acoustic=torch.from_numpy(self.ctc_scores(a.logits,[t for _,t in self.labels]))
        valid=torch.isfinite(acoustic)
        if not valid.any(): raise ValueError('Recording too short for supported vocabulary')
        acoustic=torch.nan_to_num(acoustic,nan=0.0)
        text=torch.tensor([.85*similarity(raw,t)+.15*similarity(raw.split(),t.split()) for _,t in self.labels])
        weight=.40 if len(raw)>=3 else .10
        score=(1-weight)*acoustic+weight*text
        score[~valid]=-1
        order=score.argsort(descending=True).tolist(); order=[i for i in order if valid[i]][:5]
        matches=[dict(category=self.labels[i][0],text=self.labels[i][1],score_percent=round(float(score[i])*100,1)) for i in order]
        i=order[0]; gap=float(score[i]-score[order[1]]) if len(order)>1 else 1
        # Conservative, uncalibrated abstention: do not present a guess as confirmed speech.
        unknown=not raw or float(text[i])<0.30
        status='unknown' if unknown else ('ambiguous' if gap<0.08 or float(text[i])<0.55 else 'match')
        return dict(category='unknown' if unknown else self.labels[i][0],text='Please select a suggestion or record again' if unknown else self.labels[i][1],candidates=matches,transcription=raw,status=status,score_type='heuristic_relative_similarity')


def build_reference(model_path, manifest=ROOT/'training/ctc_work/train.jsonl', limit=400, seed=0):
    """Mean pooled embedding (every layer) of OTHER speakers' recordings, saved next to the model.
    Run once per model on the laptop; copy the file to the Pi together with the model folder."""
    import random
    rows=[json.loads(l) for l in Path(manifest).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    rows=[r for r in rows if (ROOT/r['path']).is_file()]
    random.Random(seed).shuffle(rows); rows=rows[:limit]
    if len(rows)<50: raise SystemExit(f'Need at least 50 reference recordings, found {len(rows)} in {manifest}')
    rec=Recognizer(model_path,labels=[])
    total=None; n=0
    for r in rows:
        try: x=load_audio(ROOT/r['path'])
        except ValueError: continue
        with torch.inference_mode():
            out=rec.model(rec.processor(x,sampling_rate=SR,return_tensors='pt').input_values.to(rec.device),output_hidden_states=True)
        hs=[h[0].float().cpu().numpy() for h in out.hidden_states]
        mask=speech_frame_mask(x,hs[0].shape[0])
        v=np.stack([pool(h,mask) for h in hs])
        total=v if total is None else total+v; n+=1
    out=Path(model_path)/REFERENCE_FILE
    np.savez(out,mean=(total/n).astype(np.float32),count=np.array(n),speakers=np.array(sorted({r['speaker'] for r in rows})))
    print(f'Saved {out} from {n} recordings of {len({r["speaker"] for r in rows})} reference speakers')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('audio',nargs='?'); p.add_argument('--export-vocabulary',action='store_true')
    p.add_argument('--build-reference',action='store_true'); p.add_argument('--model'); a=p.parse_args()
    if a.build_reference:
        build_reference(Path(a.model or os.getenv('CLEF_ASR_MODEL_PATH',str(ROOT/'output/ctc_cleftalk_augmented'))))
    elif a.export_vocabulary:
        labels=vocabulary()
        with (ROOT/'vocabulary.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f); w.writerow(['category','text']); w.writerows(labels)
        print('Exported',len(labels),'labels')
    elif a.audio:
        model=Path(os.getenv('CLEF_ASR_MODEL_PATH',str(ROOT/'output/ctc_cleftalk_augmented')))
        print(json.dumps(Recognizer(model).recognize(a.audio),indent=2))
    else: p.error('Specify audio or --export-vocabulary')
