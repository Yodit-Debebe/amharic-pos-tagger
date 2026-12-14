# Amharic POS Tagger with HMM and Viterbi

NLP Assignment-2 (group). A supervised first-order HMM part-of-speech tagger for Amharic, trained on the
WIC corpus, decoded with a Viterbi algorithm written from scratch (log space, backpointers), and applied to GPAC.

## Team Members

| No. | Full Name | Student ID |
|:---:|-----------|------------|
| 1 | Anansi Sime | UGR/9691/15 |
| 2 | Biniam Markos  | UGR/6500/15 |
| 3 | Tsion Shimelis| UGR/0654/15 |
| 4 | Venusia Biruk | UGR/3522/15 |
| 5 | Yodit Debebe | UGR/8065/15 |

## Results (WIC test set, seed 42)

| System | Accuracy | Macro F1 |
|---|---|---|
| Most-frequent-tag baseline | 82.18% | 59.08% |
| HMM + Viterbi (alpha 0.01, k 1, prefix/suffix unknown classes) | 86.41% | 63.37% |

GPAC hand-tagged sample (253 tokens): accuracy 74.31%, macro F1 62.91%.

## Setup (Python 3.10+)

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Run everything (one command, from the repository root)

    bash run_all.sh

This reads `data/raw/wic_vert.gz` and `data/raw/gpac_sample.txt`, and reproduces every number above.

## Use the tagger

    python src/tagger.py "ዛሬ በአዲስ አበባ ከባድ ዝናብ ዘነበ ።"     # command line
    python src/app.py                                              # web interface

## Tests

    python -m unittest discover -s tests -v

## Layout

| Path | Content | Task |
|---|---|---|
| `src/preprocess.py` | parse WIC, sentences, article-level split | 1 |
| `src/estimate.py` | count pi, A, B; smoothing; unknown-word classes | 2 |
| `src/train_model.py` | tune alpha, k and scheme on validation; save model and tables | 2-3 |
| `src/viterbi.py` | Viterbi, worked example, underflow demo | 3 |
| `src/tagger.py`, `src/app.py` | command-line tool and web interface | 4 |
| `src/evaluate.py` | WIC test evaluation, baseline, confusion matrix | 5 |
| `src/gpac.py` | tag 500 GPAC sentences, score the hand-tagged sample | 6 |
| `tests/` | automated checks | all |
| `processed/`, `results/`, `gpac/` | generated data and outputs | all |
| `docs/` | team split, notes, report | all |

Rules followed: no HMM or tagging library; no transition across sentences; the test set is used only
by `evaluate.py`; all settings are chosen on validation data.
