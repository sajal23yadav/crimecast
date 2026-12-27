#!/usr/bin/env bash
# Download real crime data from data.police.uk and run the whole pipeline.
#   usage: scripts/get_data.sh [work_dir] [start_YYYY-MM] [n_months] [force]
# Example: scripts/get_data.sh work 2022-01 36 west-midlands
set -euo pipefail
HOME_DIR="${1:-work}"; START="${2:-2022-01}"; N="${3:-36}"; FORCE="${4:-}"

echo "Downloading $N monthly archives from data.police.uk starting $START"
echo "Licence: Open Government Licence v3.0. Archives are large - a full month"
echo "across all forces is roughly 200-400 MB."
python -m crimecast --home "$HOME_DIR" fetch --start "$START" --months "$N" --forces "$FORCE"
python -m crimecast --home "$HOME_DIR" prepare
python -m crimecast --home "$HOME_DIR" backtest --min-train 24 --test-months 12
python -m crimecast --home "$HOME_DIR" allocate --coverage 0.05
python -m crimecast --home "$HOME_DIR" audit
