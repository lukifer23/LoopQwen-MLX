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
