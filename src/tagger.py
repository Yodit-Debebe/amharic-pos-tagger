"""Task 4.  python tagger.py "sentence"   or   python tagger.py  (interactive)"""
import os, pickle, re, sys
from viterbi import viterbi

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
MODEL = pickle.load(open(os.path.join(HERE, 'results', 'model.pkl'), 'rb'))
END = ('።', '!', '?', '፧')
# only compounds frequent enough to be in V, and never ones containing punctuation
COMPOUNDS = {c for c in MODEL['compounds']
             if c in MODEL['wid'] and not re.search(r'[።፣፤፥፦፧!?:"()]', c)}

def tokenize(text):
    text = text.replace('፡፡', '።').replace('::', '።').replace('፡', ' ')
    text = re.sub(r'([።፣፤፥፦፧!?:"()«»“”])', r' \1 ', text)
    words = text.split()
    tokens, i = [], 0
    while i < len(words):                      # keep known compounds together
        for n in (3, 2, 1):
            joined = ' '.join(words[i:i + n])
            if n == 1 or joined in COMPOUNDS:
                tokens.append(joined); i += n
                break
    return tokens

def sentences(tokens):
    cur = []
    for t in tokens:
        cur.append(t)
        if t in END:
            yield cur; cur = []
    if cur:
        yield cur
