"""Task 3: Viterbi decoding in log space, the worked example and the underflow demo."""
import numpy as np
from estimate import word_id, OUT

def viterbi(words, m, trace=False):
    obs = [word_id(w, m) for w in words]
    logpi, logA, logB = np.log(m['pi']), np.log(m['A']), np.log(m['B'])
    n, T = len(obs), len(m['tags'])
    V, bp = np.zeros((n, T)), np.zeros((n, T), dtype=int)
    # 1. initialisation
    V[0] = logpi + logB[:, obs[0]]
    # 2. recursion
    for i in range(1, n):
        scores = V[i - 1][:, None] + logA      # [previous, current]
        bp[i] = scores.argmax(0)
        V[i] = scores.max(0) + logB[:, obs[i]]
    # 3. termination
    path = [int(V[-1].argmax())]
    # 4. backtracking
    for i in range(n - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    path.reverse()
    result = [m['tags'][t] for t in path]
    return (result, V, bp, path, obs) if trace else result

def accuracy(sents, m):
    ok = total = 0
    for s in sents:
        pred = viterbi([w for w, _ in s], m)
        ok += sum(p == t for p, (_, t) in zip(pred, s)); total += len(s)
    return ok / total

def worked_example(s, m):
    words = [w for w, _ in s]
    result, V, bp, path, obs = viterbi(words, m, trace=True)
    tags = m['tags']
    out = [f"# Worked example: {' '.join(words)}", f"alpha={m['alpha']}, k={m['k']}, natural log",
           '', '## Step 1: initialisation', '| tag | pi | B | V1 |', '|---|---|---|---|']
    for t, name in enumerate(tags):
        out.append(f"| {name} | {m['pi'][t]:.3e} | {m['B'][t, obs[0]]:.3e} | {V[0, t]:.4f} |")
    for i in range(1, len(words)):
        out += ['', f'## Step 2: recursion, word {i+1} ({words[i]})',
                '| tag | backpointer | V previous | log A | log B | V |', '|---|---|---|---|---|---|']
        for t, name in enumerate(tags):
            p = bp[i, t]
            out.append(f"| {name} | {tags[p]} | {V[i-1, p]:.4f} | {np.log(m['A'][p, t]):.4f} | "
                       f"{np.log(m['B'][t, obs[i]]):.4f} | {V[i, t]:.4f} |")
    out += ['', '## Steps 3 and 4: termination and backtracking',
            f'Best final tag: {result[-1]} ({V[-1, path[-1]]:.4f})']
    for i in range(len(words) - 1, 0, -1):
        out.append(f'bp[{i+1}][{result[i]}] = {result[i-1]}')
    out.append('Output: ' + ' '.join(f'{w}/{t}' for w, t in zip(words, result)))
    open(f'{OUT}/worked_example.md', 'w', encoding='utf-8').write('\n'.join(out))
    return result, V[-1, path[-1]]


def run_demos(m, dev, tr):
    """Worked example (checked by brute force), underflow demo and sample sentences."""
    ex = next(s for s in dev + tr if len(s) in (3, 4) and all(w in m['wid'] for w, _ in s))  # known words only
    result, score = worked_example(ex, m)
    # independent check: score every possible tag sequence for the example
    obs = [m['wid'][w] for w, _ in ex]
    lA, lB = np.log(m['A']), np.log(m['B'])
    S = np.log(m['pi']) + lB[:, obs[0]]
    for o in obs[1:]:
        S = S[..., None] + lA + lB[:, o]
    assert np.isclose(S.max(), score)
    print('example:', ' '.join(f'{w}/{t}' for (w, _), t in zip(ex, result)), '| brute force matches')

    long = max(dev + tr, key=len)
    pred, V, _, path, obs = viterbi([w for w, _ in long], m, trace=True)
    raw = 1.0
    for i, (t, o) in enumerate(zip(path, obs)):
        raw *= (m['pi'][t] if i == 0 else m['A'][path[i-1], t]) * m['B'][t, o]
    msg = f'{len(long)} words | raw product = {raw} | log score = {V[-1, path[-1]]:.2f}'
    print(msg); open(f'{OUT}/underflow.txt', 'w').write(msg)

    demo = ['ዞኑ ፕሮጀክቶች አስገነባ ።', 'ተማሪዎች ወደ ትምህርት ቤት ሄዱ ።', 'መንግስት ስማርትፎን ገዛ ።']
    lines = [' '.join(f"{w}/{t}{'' if w in m['wid'] else '(UNK)'}"
             for w, t in zip(s.split(), viterbi(s.split(), m))) for s in demo]
    open(f'{OUT}/demo.txt', 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))

