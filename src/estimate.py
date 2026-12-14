"""Task 2: counting pi, A and B, add-alpha smoothing and unknown-word classes."""
from collections import Counter
import numpy as np

UNK = '<UNK>'
OUT = 'results'
PREFIXES = ('እንደ', 'እየ', 'ስለ', 'የሚ', 'የተ', 'በ', 'የ', 'ከ', 'ለ', 'ሲ', 'ተ', 'ማ', 'መ', 'አ', 'ይ')
SUFFIXES = ('ዎችን', 'ዎች', 'ዋል', 'ችን', 'ና', 'ን', 'ም', 'ው', 'ች', 'ት', 'ል', 'ዊ', 'ቱ', 'ያ')

def unk_token(w, scheme):
    """Which unknown-word class a word belongs to."""
    if scheme == 'single':
        return UNK
    if any(c.isdigit() for c in w):
        return '<UNK:digit:' + ('prefixed' if not w[0].isdigit() else 'plain') + '>'
    pre = next((p for p in PREFIXES if w.startswith(p) and len(w) > len(p) + 1), '')
    suf = next((x for x in SUFFIXES if w.endswith(x) and len(w) > len(x) + 1), '')
    if scheme == 'suffix':
        return f'<UNK:-{suf}>'
    return f'<UNK:{pre}-{suf}>'

def word_id(w, m):
    i = m['wid'].get(w)
    if i is None:
        i = m['wid'].get(unk_token(w, m['scheme']), m['wid'][UNK])
    return i

def load(path):
    sents = {}
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            i, _, w, t = line.rstrip('\n').split('\t')
            sents.setdefault(i, []).append((w, t))
    return list(sents.values())

# ---------- Task 2: parameter estimation ----------
def train(sents, alpha, k, scheme='single'):
    freq = Counter(w for s in sents for w, _ in s)
    vocab = sorted(w for w, n in freq.items() if n > k)
    rare = {unk_token(w, scheme) for w, n in freq.items() if n <= k}
    words = vocab + sorted(rare | {UNK})       # |V| + number of unknown classes
    wid = {w: i for i, w in enumerate(words)}
    tags = sorted({t for s in sents for _, t in s})
    tid = {t: i for i, t in enumerate(tags)}
    T = len(tags)
    pi, A, B = np.zeros(T), np.zeros((T, T)), np.zeros((T, len(words)))
    for s in sents:
        pi[tid[s[0][1]]] += 1
        for w, t in s:
            B[tid[t], wid[w if freq[w] > k else unk_token(w, scheme)]] += 1
        for (_, a), (_, b) in zip(s, s[1:]):   # never crosses sentences
            A[tid[a], tid[b]] += 1
    smooth = lambda C: (C + alpha) / (C.sum(-1, keepdims=True) + alpha * C.shape[-1])
    return dict(tags=tags, words=words, wid=wid, pi=smooth(pi), A=smooth(A),
                B=smooth(B), alpha=alpha, k=k, scheme=scheme, nvocab=len(vocab),
                compounds={w for w in freq if ' ' in w})

# ---------- Task 3: Viterbi in log space ----------
