import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / 'training/work/original.csv'


def normalize(text):
    return ' '.join(re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace('’', "'")))


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1]


def similarity(a, b):
    return 1 - distance(a, b) / max(len(a), len(b), 1)


# ---------------------------------------------------------------------------
# Cleft-aware phonetic similarity (V3).
# Substitutions that are typical of cleft lip/palate speech are cheap, so an ASR
# transcription such as "i hink ho tea" stays close to "i drink hot tea":
#   nasalisation (b->m, d->n), glottal replacement / weak plosives (deletion),
#   backing (t->k, d->g), weak or glottal fricatives (s->h), voicing errors.
# ---------------------------------------------------------------------------
_VOWELS = set('aeiouy')
_PRESSURE = set('pbtdkgcqszfvjx')
_PAIRS = {
    0.3: ['ck', 'cs', 'kq', 'sz', 'fv', 'pb', 'td', 'kg', 'cg', 'iy'],
    0.5: ['bm', 'pm', 'dn', 'tn', 'gn', 'tk', 'dg', 'tg', 'dk', 'sh', 'fh', 'zh', 'ch', 'th',
          'kh', 'ph', 'lr', 'rw', 'wu', 'ln', 'sx', 'jg', 'jd', 'jz', 'fp', 'vb'],
}
_SUB = {}
for cost, pairs in _PAIRS.items():
    for a, b in pairs:
        _SUB[a, b] = _SUB[b, a] = cost


def _sub_cost(a, b):
    if a == b:
        return 0.0
    if a in _VOWELS and b in _VOWELS:
        return 0.4
    return _SUB.get((a, b), 1.0)


def _indel_cost(c):
    # Pressure consonants are often weak or replaced by glottal stops in cleft speech.
    return 0.6 if c in _PRESSURE else (0.7 if c in _VOWELS or c == 'h' else 1.0)


def phonetic_similarity(a, b):
    """Weighted edit similarity in [0, 1]; spaces are ignored (ASR word breaks are unreliable)."""
    a = normalize(a).replace(' ', '').replace("'", '')
    b = normalize(b).replace(' ', '').replace("'", '')
    if not a or not b:
        return 0.0
    prev = [0.0]
    for y in b:
        prev.append(prev[-1] + _indel_cost(y))
    for x in a:
        cur = [prev[0] + _indel_cost(x)]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + _indel_cost(y), prev[j] + _indel_cost(x), prev[j-1] + _sub_cost(x, y)))
        prev = cur
    worst = max(sum(_indel_cost(c) for c in a), sum(_indel_cost(c) for c in b))
    return max(0.0, 1 - prev[-1] / worst)


def text_similarity(transcription, target):
    """Character + word + cleft-aware phonetic similarity of an ASR transcription to an expression."""
    text, target = normalize(transcription), normalize(target)
    if not text or not target:
        return 0.0
    plain = 0.85 * similarity(text, target) + 0.15 * similarity(text.split(), target.split())
    return 0.5 * plain + 0.5 * phonetic_similarity(text, target)


def load_vocabulary(path=DEFAULT_MANIFEST):
    with open(path, encoding='utf-8-sig', newline='') as f:
        labels = {normalize(row['label']) for row in csv.DictReader(f) if row['approved'].strip() == '1'}
    labels.discard('')
    if not labels:
        raise ValueError('No approved vocabulary found')
    return sorted(labels)


def rank_matches(transcription, vocabulary, top_k=5, threshold=0.55, margin=0.08):
    text = normalize(transcription)
    if not text:
        return {'transcription': text, 'status': 'unknown', 'predictions': []}
    ranked = []
    for label in vocabulary:
        target = normalize(label)
        if not target:
            continue
        char_score = similarity(text, target)
        word_score = similarity(text.split(), target.split())
        score = 0.85 * char_score + 0.15 * word_score
        ranked.append({'label': label, 'score': score})
    ranked.sort(key=lambda r: (-r['score'], r['label']))
    if not ranked:
        return {'transcription': text, 'status': 'unknown', 'predictions': []}
    best = ranked[0]['score']
    gap = best - ranked[1]['score'] if len(ranked) > 1 else best
    status = 'unknown' if best < threshold else ('ambiguous' if gap < margin else 'match')
    return {'transcription': text, 'status': status, 'predictions': ranked[:top_k]}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('text')
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    args = p.parse_args()
    vocab = load_vocabulary(args.manifest)
    result = rank_matches(args.text, vocab)
    print('Vocabulary size:', len(vocab))
    print('Status:', result['status'])
    for i, row in enumerate(result['predictions'], 1):
        print(f"{i}. {row['label']} — similarity {row['score']:.1%}")
