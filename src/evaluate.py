"""Task 5. Run after train_model.py:  python src/evaluate.py"""
import csv, pickle
from collections import Counter, defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from estimate import load
from viterbi import viterbi

m = pickle.load(open('results/model.pkl', 'rb'))
train, test = load('processed/train.tsv'), load('processed/test.tsv')

# baseline: most frequent training tag per word, else most frequent tag overall
counts = defaultdict(Counter)
for s in train:
    for w, t in s:
        counts[w][t] += 1
default = Counter(t for s in train for _, t in s).most_common(1)[0][0]

words = [w for s in test for w, _ in s]
gold = [t for s in test for _, t in s]
hmm = [p for s in test for p in viterbi([w for w, _ in s], m)]
base = [counts[w].most_common(1)[0][0] if w in counts else default for w in words]
known = [w in m['wid'] for w in words]          # in the model vocabulary V
labels = sorted(set(gold))
