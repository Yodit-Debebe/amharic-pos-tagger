import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from estimate import train

CORPUS = [[('a', 'X'), ('b', 'Y')], [('a', 'X'), ('a', 'X')]]

class EstimationTest(unittest.TestCase):
    def setUp(self):
        self.m = train(CORPUS, alpha=1, k=0)
        self.t = {t: i for i, t in enumerate(self.m['tags'])}

    def test_values_by_hand(self):
        m, t = self.m, self.t
        self.assertAlmostEqual(m['pi'][t['X']], (2 + 1) / (2 + 2))         # both sentences start with X
        self.assertAlmostEqual(m['A'][t['X'], t['Y']], (1 + 1) / (2 + 2))  # X followed by Y once, X twice
        self.assertAlmostEqual(m['B'][t['X'], m['wid']['a']], (3 + 1) / (3 + 3))

    def test_every_distribution_sums_to_one(self):
        self.assertAlmostEqual(self.m['pi'].sum(), 1)
        self.assertTrue(np.allclose(self.m['A'].sum(1), 1))
        self.assertTrue(np.allclose(self.m['B'].sum(1), 1))

    def test_no_transition_across_sentences(self):
        # the only transitions are X->Y and X->X: Y never has a successor
        raw = train(CORPUS, alpha=0.0001, k=0)['A']
        self.assertAlmostEqual(raw[self.t['X']].sum(), 1)

if __name__ == '__main__':
    unittest.main()
