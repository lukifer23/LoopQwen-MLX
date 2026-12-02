#!/bin/sh
# n2 end to end, each step resumable: mixed arm, twin arm (same stage schedule), n1 carry-only reference.
cd "$(dirname "$0")/.." || exit 1
# The A9 training implementation is retained to replay its historical attempt.
# New paired fits require the registered replay and budget decisions.
.venv/bin/python -c 'from loopqwen.io import read
decision = read("docs/measurements/native-pair-probe/decision.json")
if not decision["native_exact"]:
    raise SystemExit("A10 native exact-replay gate failed. See docs/NATIVE_HANDOFF.md.")
' || exit 1
./scripts/run_n2.sh --arm mixed || exit 1
./scripts/run_n2.sh --arm twin || exit 1
./scripts/run_n2.sh --arm n1ref || exit 1
