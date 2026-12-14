"""Task 4.  python tagger.py "sentence"   or   python tagger.py  (interactive)"""
import os, pickle, re, sys
from viterbi import viterbi

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
MODEL = pickle.load(open(os.path.join(HERE, 'results', 'model.pkl'), 'rb'))
END = ('።', '!', '?', '፧')
# only compounds frequent enough to be in V, and never ones containing punctuation
COMPOUNDS = {c for c in MODEL['compounds']
             if c in MODEL['wid'] and not re.search(r'[።፣፤፥፦፧!?:"()]', c)}
