#!/bin/sh
# n2 end to end, each step resumable: mixed arm, twin arm (same stage schedule), n1 carry-only reference.
cd "$(dirname "$0")/.." || exit 1
./scripts/run_n2.sh --arm mixed || exit 1
./scripts/run_n2.sh --arm twin || exit 1
./scripts/run_n2.sh --arm n1ref || exit 1
