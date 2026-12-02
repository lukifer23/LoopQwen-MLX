#!/bin/sh
# Resumable launcher: wait for memory pressure level 1, run the given n2 arm, retry on a development-limit stop.
cd "$(dirname "$0")/.." || exit 1
for try in $(seq 1 600); do
  while [ "$(sysctl -n kern.memorystatus_vm_pressure_level)" != 1 ]; do sleep 20; done
  .venv/bin/python -m scripts.loopqwen_n2 "$@" && exit 0
  echo "retry $try"; sleep 30
done
exit 1
