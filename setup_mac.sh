#!/usr/bin/env bash
# One-command setup for macOS (Apple Silicon tested on an M1 Pro).
# Creates .venv next to this script, installs everything, runs the tests,
# produces the benchmark results and starts the web app.
set -euo pipefail

cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"

echo "==> Python"
"$PYTHON" --version
MAJOR_MINOR=$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
case "$MAJOR_MINOR" in
  3.1[0-9]) ;;
  *) echo "Python 3.10 or newer is required (found $MAJOR_MINOR)."; exit 1 ;;
esac

echo "==> Virtual environment in .venv"
[ -d .venv ] || "$PYTHON" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip --quiet

echo "==> Installing graphdecide"
pip install -e ".[dev]" --quiet

echo "==> Tests"
pytest -q

MODE="${1:-quick}"
if [ "$MODE" = "full" ]; then
  CONFIG=configs/main.yaml; NAME=main
  echo "==> Full sweep (about 10 minutes on an M1 Pro)"
else
  CONFIG=configs/quick.yaml; NAME=quick
  echo "==> Quick sweep (about two minutes). Re-run as './setup_mac.sh full' for the whole grid."
fi

graphdecide run --config "$CONFIG"
graphdecide fit --name "$NAME"
graphdecide report --name "$NAME"

cat <<MSG

Done.

  Results   results/RESULTS.md
  Figures   results/figures/
  Offline   Demo.html  (one file, opens with a double-click, no Python needed)

Starting the web app. Open http://127.0.0.1:8000
Stop it with Ctrl-C.

To start it again later, just double-click Start.command in Finder, or run:

  cd "$(pwd)"
  source .venv/bin/activate
  graphdecide serve --name $NAME

Optional extras:
  pip install -r requirements-neural.txt     # neural embeddings on the MPS backend
  graphdecide run --config configs/neural.yaml

MSG

graphdecide serve --name "$NAME"
