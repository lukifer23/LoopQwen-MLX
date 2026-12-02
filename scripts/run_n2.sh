#!/bin/sh
# Historical A9 interface with the project pressure window and bounded retries.
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/python -m scripts.native_healthy scripts.loopqwen_n2 "$@"
