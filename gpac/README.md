Put the group's hand-tagged files here, named exactly `manual_annotator1.csv` and
`manual_annotator2.csv` (columns: Sentence ID, Word, Gold tag), then run `python3 src/gpac.py score`.
`gpac_auto_tagged.csv` is the automatic output (application); the manual files are the evaluation sample.
Do not run `gpac.py tag` again once the manual files exist: it would refuse to overwrite them.
