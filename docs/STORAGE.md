# Storage and checkpoint rotation

The v2 checkpoint writer first publishes a complete generation and its restart pointer. It verifies the current and previous model tensors, optimizer tensors and registration hashes before discarding older generations from the same run. It leaves unrelated files and lineages in place. Completed fits also have a transport in `research/results/loopqwen-v2` containing both verified generations and the pinned Base teacher state. The initial cleanup removed 50 superseded generations totaling 452,588,338 bytes. The surviving steps are 960 and 986 for the first screen and 672 and 676 for the correction. [Rotation receipt](measurements/loopqwen-v2/checkpoint-rotation.json) · [Restore either fitted model](LOOPQWEN_V2.md)

```sh
.venv/bin/python -m scripts.loopqwen_v2_rotation
.venv/bin/python -m scripts.loopqwen_v2_restore_check screen
.venv/bin/python -m scripts.loopqwen_v2_restore_check correction
.venv/bin/python -m scripts.loopqwen_v2_rotation --apply
```

The four largest indexed historical feature caches together contain about 19.09 GiB of raw tensor bytes. They hold intermediate activations. Their published per-file indexes, study decisions, weights and original sources are separate. The maintenance tool can losslessly cold-pack these caches under the ignored `outputs/cold-features` directory, keeping one compressed copy of each inactive cache. It checks every archived member against the published SHA-256 and checks the source bytes before releasing its unpacked copy. Restore the specific study before replaying a historical consumer of its activations. Packing and restoring require the local `zstd` command.

```sh
.venv/bin/python -m scripts.loopqwen_feature_storage inspect
.venv/bin/python -m scripts.loopqwen_feature_storage pack
.venv/bin/python -m scripts.loopqwen_feature_storage restore conditional-features-01
```

On this Mac, many exported backbone files share APFS copy-on-write extents. For example, 24 large exported files share one clone ID. Summing directory sizes double-counts shared physical storage. The cold cache archives are local working data. Keep a copy of the archives on another volume if you need a backup of the exact historical activation bytes. Pinned Base, published weights and historical evidence reside outside this rotation.


## Measured checkout size

After rotation and cold packing, the full checkout, including ignored data, exports, hidden directories and the environment, contained **129.91 GiB of file contents (139.49 GB)**. APFS reported **75.70 GiB of private regular-file allocation**. Shared extents also occupy storage and can be referenced from outside the checkout. The following directory sums include clone allocations. [Filesystem measurement](measurements/loopqwen-v2/storage/checkout.json)

| Directory | Allocated sum, GiB | APFS private regular files, GiB |
|---|---:|---:|
| Exports | 64.51 | 13.84 |
| Outputs, including local cold archives | 34.75 | 32.31 |
| Checkpoints | 18.84 | 18.55 |
| Data | 8.23 | 7.80 |
| Research | 1.49 | 1.49 |
| Git database | 1.28 | 1.28 |
| Python environment | 0.66 | 0.09 |

The four historical caches had 25,627 files and 19.09 GiB of indexed tensor payloads. Their lossless archives total 16.07 GiB. The table-feature cache was also fully restored, checked against its index and repacked. Across cold packing and checkpoint rotation the retained payload reduction was **3.44 GiB**. A mounted archive directory can hold the 16.07 GiB cold set. Copy the four archives there and verify them against the tracked indexes before releasing the local archive copies. Use that directory for later restores.

```sh
.venv/bin/python -m scripts.loopqwen_storage_usage
.venv/bin/python -m scripts.loopqwen_feature_storage verify
.venv/bin/python -m scripts.loopqwen_feature_storage verify --archive-dir /Volumes/Research/loopqwen-cold
.venv/bin/python -m scripts.loopqwen_feature_storage restore conditional-features-01 --archive-dir /Volumes/Research/loopqwen-cold
```
