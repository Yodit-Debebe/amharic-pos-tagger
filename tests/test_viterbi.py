import itertools, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from viterbi import viterbi

def toy_model():
    rng = np.random.default_rng(0)
    norm = lambda x: x / x.sum(-1, keepdims=True)
    words = ['w1', 'w2', 'w3', '<UNK>']
    return dict(tags=['A', 'B', 'C'], words=words, wid={w: i for i, w in enumerate(words)},
                pi=norm(rng.random(3)), A=norm(rng.random((3, 3))), B=norm(rng.random((3, 4))),
                scheme='single')

class ViterbiTest(unittest.TestCase):
    def test_matches_brute_force(self):
        m = toy_model()
        for sent in (['w1', 'w2', 'w3'], ['w3', 'zzz', 'w1', 'w2']):   # 'zzz' is unknown
            obs = [m['wid'].get(w, m['wid']['<UNK>']) for w in sent]
            def score(path):
                s = np.log(m['pi'][path[0]]) + np.log(m['B'][path[0], obs[0]])
                for i in range(1, len(obs)):
                    s += np.log(m['A'][path[i - 1], path[i]]) + np.log(m['B'][path[i], obs[i]])
                return s
            best = max(itertools.product(range(3), repeat=len(obs)), key=score)
            self.assertEqual(viterbi(sent, m), [m['tags'][t] for t in best])

    def test_long_sentence_does_not_underflow(self):
        m = toy_model()
        _, V, _, _, _ = viterbi(['w1', 'w2'] * 300, m, trace=True)
        self.assertTrue(np.isfinite(V[-1].max()))

if __name__ == '__main__':
    unittest.main()
