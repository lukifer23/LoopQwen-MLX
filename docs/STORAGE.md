# Project storage

The local checkout contains **84.02 GiB of file contents**. APFS reports **40.43 GiB of private regular-file allocation**. The volume had **35.80 GiB more free space** after this cleanup, increasing from 96.08 to 131.87 GiB. Volume free space also reflects other activity on the Mac. The preceding measurement was 129.91 GiB apparent and 75.70 GiB private. [Before](measurements/loopqwen-v2/storage/checkout.json) · [After](measurements/loopqwen-v2/storage/checkout-after-eviction.json) · [Volume readings and archive identities](measurements/loopqwen-v2/storage/approved-cache-cleanup.json)

| Working directory | Allocated sum including clones, GiB | APFS private regular files, GiB |
|---|---:|---:|
| Exports | 52.94 | 14.95 |
| Checkpoints | 13.07 | 12.49 |
| Data | 8.23 | 7.80 |
| Outputs | 6.11 | 2.82 |
| Git database | 1.28 | 1.28 |

Many exports refer to shared APFS extents. Their apparent sizes add up each copy. Removing a clone can also make blocks private to the last remaining copy. The volume reading measures the practical space gain.

## What was removed and how to recover it

- **Four historical activation archives.** The approved deletion removed 16.07 GiB of compressed working data for 25,627 tensors. Their hashes and published per-file indexes survive. Obtaining those exact activations again requires recomputing them from the registered inputs and comparing against the indexes, unless an independent backup exists. Use a fresh reproduction checkout for historical jobs. A partial index in an old working directory describes the old cache contents. [Archive and index identities](measurements/loopqwen-v2/storage/approved-cache-cleanup.json)
- **Eleven complete document prefixes and the prelude cache.** Each document tensor matched its certified digest before eviction. The archived command for each prefix identifies its model, source and settings. A replay that needs the prefix rebuilds it through the saved-document path and checks the resulting state hashes. Training rebuilds missing prelude tensors on demand. [Per-prefix recipes and affected paths](measurements/loopqwen-v2/storage/scratch-eviction.json)
- **Two closed fits’ intermediate activations.** The cleanup regenerated the first, middle and last indexed rows of each fit on native MLX and matched all six published row records. It then verified 2,934 stored tensors against the original indexes and removed 5.76 GiB. The fitted weights, optimizer generations and restart pointers are separate files. [Learner-prefix receipt](measurements/loopqwen-v2/storage/learner-prefix-fit-01-eviction.json) · [Content-read receipt](measurements/loopqwen-v2/storage/content-read-fit-01-eviction.json)
- **Six unpacked exports and one duplicate transport.** Both v2 qualification depths, both first-screen depths, and the packed-03 and packed-04 exports were rebuilt and matched against their complete inventories before eviction. The field kit contains a byte-identical copy of the standalone packed-05 transport. The published v1 pair and both depths of the terminal v2 correction remain ready to run. [Export paths, inventories and restoration inputs](measurements/loopqwen-v2/storage/scratch-eviction.json) · [V2 restoration guide](LOOPQWEN_V2.md)
- **Duplicate tensors in working directories.** 296 byte-identical files were replaced with independently writable APFS clones. Both paths still exist. The recorded SHA-256 values identify the donor and target of each operation. [Clone manifest](measurements/loopqwen-v2/storage/verified-clones.json)

## Commands

Preview future cleanup with the first command. The apply option evicts verified working data. Both commands rebuild candidate exports in temporary directories to verify recoverability, so they require scratch space. Restoration of an old fit cache uses native MLX and verifies every row against the published index. Restore a historical asset only when its consumer needs it.

```sh
.venv/bin/python -m scripts.loopqwen_cleanup_scratch
.venv/bin/python -m scripts.loopqwen_cleanup_scratch --apply
.venv/bin/python -m scripts.loopqwen_fit_cache restore learner-prefix-fit-01
.venv/bin/python -m scripts.loopqwen_fit_cache restore content-read-fit-01
.venv/bin/python -m loopqwen.weight_transport unpack exports/tool-language-packed-03.lqzip exports/tool-language-packed-03
.venv/bin/python -m loopqwen.weight_transport unpack exports/tool-language-packed-04.lqzip exports/tool-language-packed-04
unzip -p exports/loopqwen-field-kit-01.zip model/tool-language-packed-05.lqzip > exports/tool-language-packed-05.lqzip
.venv/bin/python -m scripts.loopqwen_storage_usage --output outputs/current-storage.json
```

## V2 checkpoint rotation

The v2 checkpoint writer first publishes a complete generation and its restart pointer. It verifies the current and previous model tensors, optimizer tensors and registration hashes before discarding older generations from the same run. It leaves unrelated files and lineages in place. Completed fits also have a transport in `research/results/loopqwen-v2` containing both verified generations and the pinned Base teacher state. The initial cleanup removed 50 superseded generations totaling 452,588,338 bytes. The surviving steps are 960 and 986 for the first screen and 672 and 676 for the correction. [Rotation receipt](measurements/loopqwen-v2/checkpoint-rotation.json) · [Restore either fitted model](LOOPQWEN_V2.md)

```sh
.venv/bin/python -m scripts.loopqwen_v2_rotation
.venv/bin/python -m scripts.loopqwen_v2_restore_check screen
.venv/bin/python -m scripts.loopqwen_v2_restore_check correction
.venv/bin/python -m scripts.loopqwen_v2_rotation --apply
```
