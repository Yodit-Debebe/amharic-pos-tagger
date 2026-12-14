#!/bin/bash
# One command reproduces every reported number (run from the repository root).
#   bash run_all.sh [path/to/wic_vert.gz] [path/to/gpac_sample.txt]
set -e
WIC=${1:-data/raw/wic_vert.gz}
GPAC=${2:-data/raw/gpac_sample.txt}
python3 src/preprocess.py "$WIC"           # Task 1: clean, split by article  -> processed/
python3 src/train_model.py                 # Tasks 2-3: tune, train, save     -> results/
python3 src/evaluate.py                    # Task 5: WIC test set + baseline  -> results/
if [ ! -f gpac/manual_annotator1.csv ]; then
  python3 src/gpac.py tag "$GPAC"          # Task 6: tag 500 GPAC sentences   -> gpac/
fi
python3 src/gpac.py score || echo "GPAC scoring needs the hand-tagged files in gpac/"
