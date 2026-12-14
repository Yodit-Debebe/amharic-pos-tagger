"""Tasks 2-3: tune alpha, k and the unknown-word scheme on validation data, then save the model."""
import csv, os, pickle
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from estimate import load, train, OUT
from viterbi import accuracy, run_demos

def main():
    os.makedirs(OUT, exist_ok=True)
    tr, dev = load('processed/train.tsv'), load('processed/dev.tsv')
    runs = []
    for scheme in ('single', 'suffix', 'affix'):
        for k in (1, 2):
            for alpha in (1, 0.1, 0.01, 0.001):
                runs.append((accuracy(dev, train(tr, alpha, k, scheme)), alpha, k, scheme))
                print(f'{scheme}\talpha={alpha}\tk={k}\tdev accuracy={runs[-1][0]:.4f}')
    open(f'{OUT}/tuning.tsv', 'w').write('unk_scheme\talpha\tk\tdev_accuracy\n' +
        ''.join(f'{c}\t{a}\t{k}\t{acc:.4f}\n' for acc, a, k, c in runs))
    _, alpha, k, scheme = max(runs)
    m = train(tr, alpha, k, scheme)
    print('best:', scheme, alpha, k, '| vocab', m['nvocab'])
    pickle.dump(m, open(f'{OUT}/model.pkl', 'wb'))

    tags = m['tags']
    def table(name, header, rows):
        with open(f'{OUT}/{name}', 'w', encoding='utf-8', newline='') as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)
    table('pi.csv', ['tag', 'probability'], zip(tags, m['pi']))
    table('A.csv', ['previous'] + tags, ([t, *row] for t, row in zip(tags, m['A'])))
    table('B_full.csv', ['tag'] + m['words'], ([t, *row] for t, row in zip(tags, m['B'])))
    table('B_top_words.csv', ['tag', 'rank', 'word', 'probability'],
          ((t, r + 1, m['words'][j], m['B'][i, j]) for i, t in enumerate(tags)
           for r, j in enumerate(np.argsort(-m['B'][i])[:10])))
    plt.figure(figsize=(12, 10)); plt.imshow(m['A'], cmap='viridis'); plt.colorbar()
    plt.xticks(range(len(tags)), tags, rotation=90); plt.yticks(range(len(tags)), tags)
    plt.xlabel('next tag'); plt.ylabel('previous tag'); plt.tight_layout()
    plt.savefig(f'{OUT}/A_heatmap.png', dpi=150)

    run_demos(m, dev, tr)

if __name__ == '__main__':
    main()
