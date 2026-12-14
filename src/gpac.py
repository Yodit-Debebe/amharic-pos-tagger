"""Task 6.  python gpac.py tag gpac_sample.txt    then, after hand tagging:  python gpac.py score"""
import csv, os, random, sys
from collections import Counter

SEED, OUT = 42, 'gpac'

def write(name, header, rows):
    with open(f'{OUT}/{name}', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

def read(name):
    with open(f'{OUT}/{name}', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def run_tag(path):
    from tagger import tokenize, sentences, tag
    if os.path.exists(f'{OUT}/manual_annotator1.csv'):
        sys.exit('gpac/ already exists; not overwriting hand-tagged files.')
    os.makedirs(OUT, exist_ok=True)
    text = open(path, encoding='utf-8', errors='ignore').read()
    sents = list(sentences(tokenize(text)))[1:-1]     # first/last may be cut off
    pool = list(dict.fromkeys(' '.join(s) for s in sents if 4 <= len(s) <= 60))
    rng = random.Random(SEED)
    chosen = rng.sample(pool, 500)
    tagged = [tag(s) for s in chosen]
    write('gpac_auto_tagged.csv', ['Sentence ID', 'Word', 'Predicted tag'],
          ((i, w, t) for i, s in enumerate(tagged, 1) for w, t, _ in s))
    toks = [x for s in tagged for x in s]
    unk = [w for w, _, u in toks if u]
    stats = (f'sentences in sample: {len(sents)}, eligible (4-60 tokens, unique): {len(pool)}\n'
             f'tagged: {len(tagged)} sentences, {len(toks)} tokens\n'
             f'unknown: {len(unk)} ({100 * len(unk) / len(toks):.2f}%)\n'
             'frequent unknown words: ' + ', '.join(f'{w} ({n})' for w, n in Counter(unk).most_common(15)))
    open(f'{OUT}/stats.txt', 'w', encoding='utf-8').write(stats)
    print(stats)
    short = [i for i, s in enumerate(tagged, 1) if 5 <= len(s) <= 25]
    manual = sorted(rng.sample(short, 20))
    for name, ids in (('manual_annotator1.csv', manual), ('manual_annotator2.csv', manual[:5])):
        write(name, ['Sentence ID', 'Word', 'Gold tag'],
              ((i, w, '') for i in ids for w, _, _ in tagged[i - 1]))
        print(name, sum(len(tagged[i - 1]) for i in ids), 'words to tag')

def run_score():
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
    gold = read('manual_annotator1.csv')
    auto, by_id = read('gpac_auto_tagged.csv'), {}
    for r in auto:
        by_id.setdefault(r['Sentence ID'], []).append(r)
    ids = list(dict.fromkeys(r['Sentence ID'] for r in gold))
    pred = [r for i in ids for r in by_id[i]]
    assert [r['Word'] for r in gold] == [r['Word'] for r in pred], 'words or rows were changed'
    g = [r['Gold tag'].strip().upper() for r in gold]
    p = [r['Predicted tag'] for r in pred]
    valid = {l.split('\t')[0] for l in open('processed/tag_inventory.tsv', encoding='utf-8')}
    bad = sorted({t for t in g if t not in valid})
    if bad:
        sys.exit(f'empty or misspelled gold tags: {bad}')
    print(f'GPAC accuracy: {accuracy_score(g, p):.4f}')
    print(f'GPAC macro F1: {f1_score(g, p, labels=sorted(set(g)), average="macro", zero_division=0):.4f}')
    second = read('manual_annotator2.csv')
    if all(r['Gold tag'].strip() for r in second):
        b = [r['Gold tag'].strip().upper() for r in second]
        a = g[:len(b)]
        print(f'agreement: {accuracy_score(a, b):.4f}, kappa: {cohen_kappa_score(a, b):.4f}')
    write('errors.csv', ['Sentence ID', 'Word', 'Gold tag', 'Predicted tag'],
          ((r['Sentence ID'], r['Word'], x, y) for r, x, y in zip(gold, g, p) if x != y))

if __name__ == '__main__':
    run_tag(sys.argv[2]) if sys.argv[1] == 'tag' else run_score()