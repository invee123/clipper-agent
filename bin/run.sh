#!/bin/bash
# Wrapper used by launchd / Hermes: keeps the Mac awake for the whole run and logs everything.
#   bin/run.sh            -> run_daily.py all
#   bin/run.sh qa --force -> any run_daily.py arguments
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="/opt/homebrew/opt/ffmpeg-full/bin:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/bin:/usr/bin:/bin:/usr/sbin:/sbin"
mkdir -p logs
[ $# -eq 0 ] && set -- all
/usr/bin/caffeinate -i -s ./venv/bin/python bin/run_daily.py "$@" 2>&1 | tee -a "logs/run-$(date +%F).log"
exit "${PIPESTATUS[0]}"
