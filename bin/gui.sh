#!/bin/bash
# Launch the local Clipper Agent web GUI.
#   bin/gui.sh              -> opens http://127.0.0.1:8765
#   bin/gui.sh --port 8770  -> custom port
cd "$(dirname "$0")/.." || exit 1
exec ./venv/bin/python bin/gui.py "$@"
