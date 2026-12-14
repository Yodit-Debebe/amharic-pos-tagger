import gzip, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from preprocess import parse

RAW = '''<doc id="d1">
<title>
ርዕስ\tN\tx
</title>
አዲስ\tADJ\ta
ቤት\tN\tb
።\tPUNC\t::
ሄደ\tV\tc
።\tPUNC\t::
75\t75
</doc>
'''

class PreprocessTest(unittest.TestCase):
    def test_sentences_boundaries_and_dropped_lines(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'tiny.gz')
            with gzip.open(path, 'wt', encoding='utf-8') as f:
                f.write(RAW)
            docs, log = parse(path)
        doc_id, sents = docs[0]
        self.assertEqual(doc_id, 'd1')
        self.assertEqual(sents, [[('ርዕስ', 'N')],
                                 [('አዲስ', 'ADJ'), ('ቤት', 'N'), ('።', 'PUNC')],
                                 [('ሄደ', 'V'), ('።', 'PUNC')]])
        self.assertEqual(log['dropped: stray number lines without a tag'], 1)

if __name__ == '__main__':
    unittest.main()
