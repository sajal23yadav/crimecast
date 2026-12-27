#!/usr/bin/env bash
# Run the whole pipeline on real data from data.police.uk (Open Government Licence v3.0).
#
#   1. On https://data.police.uk/data/ pick 36 months and one force, tick "Include crime
#      data", then generate and download the file (about 50 MB for West Midlands).
#   2. scripts/get_data.sh ~/Downloads/the-file.zip west-midlands [work_dir]
set -euo pipefail
if [ $# -lt 2 ]; then sed -n '2,7p' "$0"; exit 2; fi
ZIP="$1"; FORCE="$2"; HOME_DIR="${3:-work}"
run() { python -m crimecast --home "$HOME_DIR" "$@"; }
run load "$ZIP" --forces "$FORCE"
run prepare
run backtest --min-train 24 --test-months 12
run allocate --coverage 0.05
run audit
