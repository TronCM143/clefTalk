"""ClefTalk V3 adaptive recognition: general Wav2Vec2 CTC + personalised speech memory.

    audio -> Wav2Vec2 (one pass) -> constrained CTC score for every active expression
                                 -> cleft-aware text similarity of the transcription
                                 -> nearest-neighbour similarity to confirmed recordings
          -> open-set weighted fusion -> five candidates -> user confirms / corrects
          -> recording + embedding stored -> augmented in the background when idle

Learning safeguard: nothing is learned from a prediction. Only `confirm()` (an explicit
user/caregiver action) adds a labelled example, and every learned recording can be
relabelled or deleted later.

CLI (run on the device or the laptop, same data directory as main.py):
    python adaptive_learning.py stats
    python adaptive_learning.py import --folder VoiceRecordings/labelled --per-label 5
    python adaptive_learning.py export --out exports/device_2026_12
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

import audio_augmentation
from speech_memory import SpeechMemory, from_blob
from speech_recognizer import Recognizer, load_audio, normalize, vocabulary
from vocabulary_matcher import text_similarity

log = logging.getLogger("uvicorn.error")
ROOT = Path(__file__).resolve().parent

# Calibrated by evaluate_personalization.py (the plan's provisional 40/40/20 scored lower; see README-v3.md).
WEIGHTS = dict(acoustic=0.30, memory=0.50, text=0.20)
# Status thresholds, calibrated on the held-out recordings (all conditions, 0-8 taught recordings):
#   "match"   score >= 0.88 and lead >= 0.15 over the runner-up  -> ~90% precise, ~15% of utterances
#   "unknown" top two within 0.02 of each other                  -> top-1 right only ~16% of the time
# A low fused score on its own did NOT indicate errors, so it is not used. All five candidates are
# always shown; the status only decides whether the top one is presented as the answer.
MATCH_SCORE, MATCH_GAP, UNKNOWN_GAP = 0.88, 0.15, 0.02
AUGMENTATIONS_PER_RECORDING = int(os.getenv("CLEF_AUGMENTATIONS", "8"))
AUGMENTATION_MIN_QUALITY = 0.50      # cosine(original, variant) after centring; drops the ~1% most distorted variants
IDLE_SECONDS = float(os.getenv("CLEF_IDLE_SECONDS", "4"))


def fuse(acoustic, text, memory, weights=WEIGHTS):
    """Weighted combination of per-expression scores in [0,1].

    Memory support is open-set (see speech_memory.memory_result): expressions the user has not
    taught yet get background credit, so they are not drowned out by memory of other expressions.
    With an empty memory the weights renormalise to acoustic + text only.
    """
    acoustic = np.nan_to_num(np.asarray(acoustic, dtype=np.float32), nan=0.0)
    text = np.asarray(text, dtype=np.float32)
    w_a, w_m, w_t = weights["acoustic"], weights["memory"] if memory.active else 0.0, weights["text"]
    return (w_a * acoustic + w_m * memory.relative + w_t * text) / (w_a + w_m + w_t)


def decide(scores):
    order = np.argsort(-scores)
    top = float(scores[order[0]]) if len(order) else 0.0
    gap = top - float(scores[order[1]]) if len(order) > 1 else top
    if gap < UNKNOWN_GAP:
        return order, "unknown"
    return order, "match" if top >= MATCH_SCORE and gap >= MATCH_GAP else "ambiguous"


class AdaptiveEngine:
    def __init__(self, model_dir, data_dir, busy=lambda: False):
        self.model_dir = Path(model_dir)
        self.data_dir = Path(data_dir)
        self.memory = SpeechMemory(self.data_dir / "speech_memory.sqlite3", self.data_dir / "learned_recordings")
        self.memory.seed_base(vocabulary())
        self.busy = busy
        self._recognizer = None
        self._load_lock = threading.Lock()
        self._recent = OrderedDict()          # history_id -> embedding, so confirming needs no second pass
        self._recent_lock = threading.Lock()
        self._vocab = None
        self._stop = threading.Event()
        self._thread = None
        self._job = None
        self.augment_enabled = True           # Vocabulary > Settings > "Create practice variants while idle"
        self.last_activity = time.monotonic()

    # ---------------- model ----------------
    @property
    def recognizer(self):
        if self._recognizer is None:
            with self._load_lock:
                if self._recognizer is None:
                    if not self.model_dir.is_dir():
                        raise RuntimeError(f"ASR model not found: {self.model_dir}")
                    self._recognizer = Recognizer(self.model_dir, labels=[])
        return self._recognizer

    def touch(self):
        self.last_activity = time.monotonic()

    def vocabulary(self):
        vocab = self._vocab
        if vocab is None:
            rows = [r for r in self.memory.expressions() if self.recognizer.supports(r["text"])]
            vocab = self._vocab = rows
        return vocab

    def _vocab_changed(self):
        self._vocab = None

    # ---------------- recognition ----------------
    def recognize(self, path):
        self.touch()
        rec = self.recognizer
        x = load_audio(path)
        analysis = rec.analyze(x)
        vocab = self.vocabulary()
        if not vocab:
            raise RuntimeError("No active expressions; add some in the vocabulary screen")
        texts = [v["text"] for v in vocab]
        ids = np.array([v["id"] for v in vocab])
        acoustic = rec.ctc_scores(analysis.logits, texts)
        text = np.array([text_similarity(analysis.transcription, t) for t in texts], dtype=np.float32)
        memory = self.memory.index(rec.fingerprint).score(analysis.embedding, ids)
        scores = fuse(acoustic, text, memory)
        order, status = decide(scores)
        candidates = []
        for i in order[:5]:
            v = vocab[i]
            candidates.append(dict(
                expression_id=v["id"], text=v["display"], category=v["category"],
                score_percent=round(float(scores[i]) * 100, 1),
                acoustic_percent=None if not np.isfinite(acoustic[i]) else round(float(acoustic[i]) * 100, 1),
                memory_percent=None if not np.isfinite(memory.best_similarity[i]) else round(float(memory.best_similarity[i]) * 100, 1),
                text_percent=round(float(text[i]) * 100, 1),
                learned_recordings=int(v["recordings"]),
            ))
        best = candidates[0]
        unknown = status == "unknown"
        self.touch()
        return dict(
            category="unknown" if unknown else best["category"],
            text="Please select a suggestion or record again" if unknown else best["text"],
            candidates=candidates, transcription=analysis.transcription, status=status,
            memory_confidence=round(memory.confidence, 3),
            score_type="v3_fused_ctc_memory_text",
            _embedding=analysis.embedding,
        )

    def remember(self, history_id, embedding):
        with self._recent_lock:
            self._recent[history_id] = embedding
            self._recent.move_to_end(history_id)
            while len(self._recent) > 32:
                self._recent.popitem(last=False)

    # ---------------- learning ----------------
    def confirm(self, history_id, audio_path, text, how, candidates, status=None):
        """Store an explicitly confirmed (or typed) expression for this recording.

        Also logs where the confirmed expression was ranked BEFORE learning from it, which gives an
        honest, real-world (prequential) accuracy that should rise as the device adapts."""
        self.touch()
        if how not in ("confirmed", "corrected", "typed"):
            raise ValueError("Invalid confirmation type")
        target = normalize(text)
        if not target:
            raise ValueError("Enter the intended word or phrase")
        if not self.recognizer.supports(target):
            raise ValueError("Use letters, spaces and apostrophes only (spell numbers as words)")
        before = self.memory.expression(text=target)
        in_vocabulary = bool(before and before["active"])
        expression, created = self.memory.add_expression(text)   # existing expressions are returned unchanged
        with self._recent_lock:
            embedding = self._recent.get(history_id)
        if embedding is None:
            embedding = self.recognizer.embed(load_audio(audio_path))
        previous = self.memory.count_examples(expression["id"])
        example_id, added = self.memory.add_confirmed(expression["id"], audio_path, embedding,
                                                      self.recognizer.fingerprint, history_id, how)
        texts = [normalize(c.get("text", "")) for c in candidates or []]
        rank = texts.index(target) + 1 if target in texts else 0
        self.memory.log_outcome(history_id, expression["id"], rank, status, in_vocabulary, previous)
        self._vocab_changed()
        return dict(expression_id=expression["id"], text=expression["display"], example_id=example_id,
                    new_expression=created, relabelled=not added,
                    learned_recordings=self.memory.count_examples(expression["id"]))

    def add_expression(self, text):
        if not self.recognizer.supports(normalize(text)):
            raise ValueError("Use letters, spaces and apostrophes only (spell numbers as words)")
        row, created = self.memory.add_expression(text)
        self._vocab_changed()
        return row, created

    def delete_expression(self, expression_id):
        result = self.memory.delete_expression(expression_id)
        self._vocab_changed()
        return result

    def set_active(self, expression_id, active):
        self.memory.set_active(expression_id, active)
        self._vocab_changed()

    def relabel_example(self, example_id, text):
        row, _ = self.add_expression(text)
        self.memory.relabel(example_id, row["id"])
        self._vocab_changed()
        return row

    def delete_example(self, example_id):
        self.memory.delete_example(example_id)
        self._vocab_changed()

    # ---------------- resets (Vocabulary > Settings) ----------------
    def reset_learning(self):
        """Forget learned recordings, variants and accuracy log; keeps vocabulary and history audio."""
        self.touch()
        self._job = None
        result = self.memory.clear_learning()
        self._vocab_changed()
        return result

    def reset_vocabulary(self):
        self.touch()
        self._job = None
        result = self.memory.reset_vocabulary()
        self._vocab_changed()
        return result

    def rebuild_variants(self):
        self.touch()
        self._job = None
        return self.memory.clear_augmented()

    def stats(self):
        s = self.memory.stats(self.recognizer.fingerprint)
        outcomes = s.pop("outcomes")
        known = [o for o in outcomes if o["in_vocabulary"]]

        def rate(rows, k):
            return round(sum(1 for o in rows if 0 < o["rank"] <= k) / len(rows), 3) if rows else None
        window = 20
        s["confirmed_predictions"] = len(known)
        s["top1_all"] = rate(known, 1)
        s["top5_all"] = rate(known, 5)
        s["top1_first"] = rate(known[:window], 1)
        s["top1_recent"] = rate(known[-window:], 1)
        s["top5_recent"] = rate(known[-window:], 5)
        s["window"] = window
        s["new_expressions_taught"] = len(outcomes) - len(known)
        return s

    # ---------------- background worker ----------------
    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="clef-learning", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _idle(self):
        return not self.busy() and time.monotonic() - self.last_activity >= IDLE_SECONDS

    def _run(self):
        last_sweep = 0.0
        while not self._stop.is_set():
            worked = False
            try:
                if self._recognizer is not None and self._idle():
                    worked = self._reembed_one() or (self.augment_enabled and self._augment_step())
                    if not worked and time.monotonic() - last_sweep > 600:
                        self.memory.sweep_orphans()
                        last_sweep = time.monotonic()
            except Exception:
                log.exception("Background learning step failed")
                self._job = None
                self._stop.wait(5)
            self._stop.wait(0.05 if worked else 1.0)

    def _reembed_one(self):
        rec = self.recognizer
        for row in self.memory.stale(rec.fingerprint, limit=1):
            try:
                if row["parent_id"] is None:
                    x = load_audio(self.memory.audio_dir / row["audio_file"])
                else:
                    x = audio_augmentation.apply(load_audio(self.memory.audio_dir / row["parent_audio"]),
                                                 json.loads(row["recipe_json"]))
                self.memory.update_embedding(row["id"], rec.embed(x), rec.fingerprint)
            except (OSError, ValueError, TypeError, RuntimeError):  # soundfile errors are RuntimeError
                log.warning("Could not re-embed example %s; removing it from memory", row["id"])
                self.memory.update_embedding(row["id"], np.zeros(1), "unusable")
            return True
        return False

    def _augment_step(self):
        """Generate ONE variant per call so the device stays responsive."""
        if self._job is None:
            parent = self.memory.next_to_augment()
            if parent is None:
                return False
            try:
                x = load_audio(self.memory.audio_dir / parent["audio_file"])
            except (OSError, ValueError, RuntimeError):
                self.memory.mark_augmented(parent["id"])
                return True
            self._job = dict(id=parent["id"], x=x, ref=from_blob(parent["embedding"]),
                             recipes=iter(audio_augmentation.recipes(parent["id"], AUGMENTATIONS_PER_RECORDING)))
        job = self._job
        recipe = next(job["recipes"], None)
        if recipe is None:
            self.memory.mark_augmented(job["id"])
            self._job = None
            return True
        try:
            y = audio_augmentation.apply(job["x"], recipe)
        except ValueError:
            return True
        rec = self.recognizer
        embedding = rec.embed(y)
        quality = float(np.dot(embedding, job["ref"]))
        if quality >= AUGMENTATION_MIN_QUALITY:
            if self.memory.add_augmented(job["id"], recipe, embedding, rec.fingerprint, quality) is None:
                self._job = None
        return True

    def drain(self, timeout=600):
        """Run all pending background work now (CLI / tests)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end and (self._reembed_one() or self._augment_step()):
            pass


# --------------------------------------------------------------------------- CLI
def _cli():
    import argparse
    import csv
    import random
    import shutil

    data_dir = Path(os.environ.get("CLEF_DATA_DIR", str(ROOT / "data"))).resolve()
    model_dir = Path(os.environ.get("CLEF_ASR_MODEL_PATH", str(ROOT / "output" / "ctc_cleftalk_augmented"))).resolve()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    imp = sub.add_parser("import", help="Enrol already-labelled recordings (folder/<words|phrases>/<label>/*.wav)")
    imp.add_argument("--folder", required=True)
    imp.add_argument("--per-label", type=int, default=5)
    imp.add_argument("--seed", type=int, default=0)
    imp.add_argument("--no-augment", action="store_true")
    exp = sub.add_parser("export", help="Copy confirmed recordings + manifest for fine-tuning on the laptop")
    exp.add_argument("--out", required=True)
    a = p.parse_args()

    if a.cmd == "export":
        memory = SpeechMemory(data_dir / "speech_memory.sqlite3", data_dir / "learned_recordings")
        out = Path(a.out)
        if out.exists():
            raise SystemExit(f"{out} already exists")
        (out / "audio").mkdir(parents=True)
        with memory.connect() as c:
            rows = c.execute("""SELECT x.id, x.audio_file, x.how, x.created_at, e.text, e.category FROM examples x
                                JOIN expressions e ON e.id=x.expression_id WHERE x.parent_id IS NULL ORDER BY x.id""").fetchall()
        with (out / "manifest.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                src = memory.audio_dir / r["audio_file"]
                if not src.is_file():
                    continue
                shutil.copyfile(src, out / "audio" / r["audio_file"])
                f.write(json.dumps(dict(path=f"audio/{r['audio_file']}", text=r["text"], category=r["category"],
                                        speaker="device_user", source="device_confirmed", how=r["how"],
                                        created_at=r["created_at"])) + "\n")
        print(f"Exported {len(rows)} confirmed recordings to {out.resolve()}")
        print("Only user-confirmed labels are exported; augmented variants are regenerated during training.")
        return

    engine = AdaptiveEngine(model_dir, data_dir)
    if a.cmd == "stats":
        print(json.dumps(engine.stats(), indent=2))
    elif a.cmd == "import":
        base = Path(a.folder)
        rng = random.Random(a.seed)
        added = 0
        for category in ("words", "phrases"):
            for label_dir in sorted((base / category).glob("*")):
                files = sorted(f for f in label_dir.glob("*.wav"))
                if not label_dir.is_dir() or not files:
                    continue
                rng.shuffle(files)
                row, _ = engine.add_expression(label_dir.name)
                for f in files[:a.per_label]:
                    x = load_audio(f)
                    engine.memory.add_confirmed(row["id"], f, engine.recognizer.embed(x),
                                                engine.recognizer.fingerprint, None, "imported")
                    added += 1
        print(f"Imported {added} recordings")
        if not a.no_augment:
            print("Generating augmentations...")
            engine.drain()
        print(json.dumps(engine.stats(), indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _cli()
