# v2.1 checkout provenance

Measured 2026-11-29T20:59:58.346101+00:00. Logical **37.95 GiB**, unique-inode allocation **38.06 GiB**, APFS private **25.92 GiB**, free **148.29 GiB**.

| Path | Class | Protected | Logical GiB | Private GiB | Restore or regenerate |
|---|---|---:|---:|---:|---|
| `.venv` | python_environment | no | 0.63 | 0.09 | uv sync --locked --group data --group dev |
| `checkpoints` | historical_checkpoint | yes | 11.11 | 10.50 | Lineage transport under research/results; review before any removal |
| `data` | generated_or_external_data | yes | 3.61 | 3.25 | Rebuild from the recorded source manifest; review before any removal |
| `docs` | documentation | yes | 0.18 | 0.19 | Tracked in Git |
| `exports` | historical_release_transport | yes | 17.87 | 9.30 | loopqwen.weight_transport unpack or unzip; see docs/STORAGE.md |
| `outputs` | working_output | no | 2.92 | 1.81 | Regenerate with the producer that names this file |
| `research` | research_evidence | yes | 1.48 | 0.70 | Tracked in Git; transports restore model generations |

Unclassified paths requiring review: none
