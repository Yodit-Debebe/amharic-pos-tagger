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

lines = ['system\taccuracy\tknown\tunknown\tmacro_F1\tweighted_F1']
for name, pred in (('baseline', base), ('HMM', hmm)):
    part = [np.mean([p == g for p, g, k in zip(pred, gold, known) if k == flag])
            for flag in (True, False)]
    f1 = [f1_score(gold, pred, labels=labels, average=a, zero_division=0)
          for a in ('macro', 'weighted')]
    lines.append('\t'.join([name] + [f'{x:.4f}' for x in
                 (accuracy_score(gold, pred), *part, *f1)]))
lines.append(f'test tokens {len(gold)}, unknown {known.count(False)}, tags {len(labels)}')
report = classification_report(gold, hmm, labels=labels, digits=3, zero_division=0)
open('results/test_summary.tsv', 'w').write('\n'.join(lines))
open('results/test_per_tag.txt', 'w').write(report)

cm = confusion_matrix(gold, hmm, labels=labels)
norm = cm / cm.sum(1, keepdims=True)
with open('results/confusion_matrix.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['gold/pred'] + labels)
    w.writerows([t, *np.round(r, 4)] for t, r in zip(labels, norm))
plt.figure(figsize=(12, 10)); plt.imshow(norm, cmap='Blues', vmin=0, vmax=1); plt.colorbar()
plt.xticks(range(len(labels)), labels, rotation=90); plt.yticks(range(len(labels)), labels)
plt.xlabel('predicted'); plt.ylabel('gold'); plt.tight_layout()
plt.savefig('results/confusion_matrix.png', dpi=150)

top = Counter((g, p) for g, p in zip(gold, hmm) if g != p).most_common(5)
conf = '\n'.join(f'gold {g} -> predicted {p}: {n}' for (g, p), n in top)
open('results/top_confusions.txt', 'w').write(conf)
print('\n'.join(lines)); print(report); print(conf)
