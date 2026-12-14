"""Task 1: python preprocess.py wic_vert.gz [out_dir]"""
import gzip, os, random, re, sys
from collections import Counter

SEED = 42
END = {'።', '!', '?', '፧'}

def parse(path):
    docs, log = [], Counter()
    sents, cur = [], []
    def close():
        if cur:
            sents.append(cur[:]); cur.clear()
    with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.rstrip('\r\n')
            if line.startswith('<doc'):
                close(); sents = []
                docs.append((re.search(r'id="([^"]*)"', line).group(1), sents))
                continue
            if line.startswith(('<title', '</title', '<dateline', '</doc')):
                close(); continue
            if not line.strip():
                continue
            p = line.split('\t')
            if len(p) == 2 and p[0] == '።':
                p = ['።', 'PUNC', p[1]]; log['missing PUNC tag restored'] += 1
            if len(p) != 3:
                log['dropped: stray number lines without a tag'] += 1; continue
            word, tag = p[0].strip(), p[1].strip()
            if not word:
                log[f'dropped: empty word ({"PUNC" if tag == "PUNC" else "other"})'] += 1
                # these often sit where a question mark was lost
                if tag == 'PUNC' and cur and cur[-1][1] in ('V', 'AUX'):
                    log['sentence ended at empty PUNC after V/AUX'] += 1; close()
                continue
            if word in ('\x93', '\x94'):
                word = '"'; log['cp1252 quote mapped to "'] += 1
            elif '\x91' in word:
                word = word.replace('\x91', ''); log['stray control character removed'] += 1
            elif '\x97' in word:
                log['kept: word with an undecodable letter'] += 1
            if len(word) > 1 and word.endswith('።') and tag != 'PUNC':
                cur.append((word.rstrip('። '), tag))
                word, tag = '።', 'PUNC'; log['attached ። split off'] += 1
            if ' ' in word:
                log['kept: multiword token'] += 1
            if tag == 'PUNC' and any('\u1200' <= c <= '\u135a' for c in word):
                log['kept: Ethiopic word tagged PUNC (likely gold error)'] += 1
            cur.append((word, tag))
            if tag == 'PUNC' and word.endswith(tuple(END)):
                close()
    close()
    return docs, log

def main(path, out='processed'):
    os.makedirs(out, exist_ok=True)
    docs, log = parse(path)
    order = list(range(len(docs)))
    random.Random(SEED).shuffle(order)
    a, b = int(.8 * len(docs)), int(.9 * len(docs))
    splits = {'train': order[:a], 'dev': order[a:b], 'test': order[b:]}
    splits['all'] = order
    print('subset\tarticles\tsentences\ttokens\ttypes\ttags')
    for name, ids in splits.items():
        sents = [(docs[i][0], s) for i in sorted(ids) for s in docs[i][1]]
        toks = [t for _, s in sents for t in s]
        print(name, len(ids), len(sents), len(toks), len({w for w, _ in toks}),
              len({t for _, t in toks}), sep='\t')
        if name != 'all':
            with open(f'{out}/{name}.tsv', 'w', encoding='utf-8') as f:
                f.write('sentence_id\tarticle_id\tword\ttag\n')
                for n, (doc, s) in enumerate(sents, 1):
                    f.writelines(f'{n}\t{doc}\t{w}\t{t}\n' for w, t in s)
    lengths = sorted(len(s) for _, d in docs for s in d)
    print('sentence length median/max:', lengths[len(lengths) // 2], lengths[-1])
    texts = Counter(tuple(t for s in d for t in s) for _, d in docs)
    print('duplicate articles:', sum(n - 1 for n in texts.values()))
    tags = Counter(t for _, d in docs for s in d for _, t in s)
    total = sum(tags.values())
    with open(f'{out}/tag_inventory.tsv', 'w', encoding='utf-8') as f:
        f.write('tag\tcount\tpercent\n')
        f.writelines(f'{t}\t{n}\t{100*n/total:.2f}\n' for t, n in tags.most_common())
    with open(f'{out}/preprocessing_log.tsv', 'w', encoding='utf-8') as f:
        f.writelines(f'{k}\t{v}\n' for k, v in log.items())
    for k, v in log.items():
        print(f'{v:5d}  {k}')

if __name__ == '__main__':
    main(*sys.argv[1:])
