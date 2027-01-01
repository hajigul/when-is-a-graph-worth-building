#!/usr/bin/env bash
# ============================================================================
#  Double-click this file to start the project.
#
#  The first run takes a few minutes: it builds a private Python environment
#  inside this folder and checks everything works. Later runs start in seconds.
#
#  macOS may refuse to open it the first time because it came from a download.
#  If that happens: right-click this file, choose Open, then Open again.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")"

GREEN=$'\033[32m'; RED=$'\033[31m'; BOLD=$'\033[1m'; DIM=$'\033[2m'; OFF=$'\033[0m'
say()  { printf "%s\n" "$*"; }
step() { printf "\n${BOLD}%s${OFF}\n" "$*"; }
ok()   { printf "  ${GREEN}OK${OFF}  %s\n" "$*"; }
die()  { printf "\n${RED}%s${OFF}\n\n%s\n\nPress Return to close this window." "Stopped." "$*"; read -r _; exit 1; }

clear
cat <<'BANNER'
  ┌──────────────────────────────────────────────────────────┐
  │  Should I GraphRAG?                                      │
  │  When is a knowledge graph worth building for retrieval? │
  └──────────────────────────────────────────────────────────┘
BANNER

# ---------------------------------------------------------------- python
step "1/4  Looking for Python"
PYTHON=""
for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    version=$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo "0.0")
    major=${version%%.*}; minor=${version##*.}
    if [ "$major" = "3" ] && [ "$minor" -ge 10 ] 2>/dev/null; then
      PYTHON="$candidate"; ok "$candidate (Python $version)"; break
    fi
  fi
done
[ -n "$PYTHON" ] || die "Python 3.10 or newer is required, and none was found.

Install it with Homebrew:

    brew install python@3.12

then double-click this file again."

# ------------------------------------------------------------ environment
step "2/4  Preparing the environment"
if [ ! -x ".venv/bin/python" ]; then
  say "  Creating it in .venv (first run only, this takes a minute)…"
  "$PYTHON" -m venv .venv || die "Could not create the virtual environment in $(pwd)/.venv"
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip --quiet 2>/dev/null || true

if ! python -c "import graphdecide" >/dev/null 2>&1; then
  say "  Installing the project and its libraries…"
  pip install -e . --quiet || die "Installation failed. Run this in Terminal to see why:

    cd \"$(pwd)\"
    source .venv/bin/activate
    pip install -e ."
fi
ok "environment ready"

# --------------------------------------------------------------- results
step "3/4  Checking the benchmark results"
RUN_NAME="main"
if [ ! -f "results/main_rule.json" ]; then
  if [ -f "results/quick_rule.json" ]; then
    RUN_NAME="quick"
  else
    say "  No results found, so running a short benchmark now (about two minutes)…"
    graphdecide run --config configs/quick.yaml >/dev/null 2>&1 || die "The benchmark run failed."
    graphdecide fit --name quick >/dev/null 2>&1 || die "Fitting the decision rule failed."
    graphdecide report --name quick >/dev/null 2>&1 || true
    RUN_NAME="quick"
  fi
fi
ok "using the '$RUN_NAME' results"

# ----------------------------------------------------------------- serve
PORT=8000
while lsof -i ":$PORT" >/dev/null 2>&1 && [ "$PORT" -lt 8020 ]; do PORT=$((PORT + 1)); done

step "4/4  Starting the app"
say "  Opening ${BOLD}http://127.0.0.1:$PORT${OFF} in your browser."
say "  ${DIM}Leave this window open while you use it. Press Ctrl-C here to stop.${OFF}"
say ""

( sleep 2; open "http://127.0.0.1:$PORT" >/dev/null 2>&1 ) &
graphdecide serve --name "$RUN_NAME" --port "$PORT" --no-open

say ""
say "Stopped. Press Return to close this window."
read -r _
