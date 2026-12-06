# Project storage

The v2.1 dedicated store, its fault qualification and its cleanup policy are in
[the v2.1 store guide](STORE.md). The historical restore paths below remain valid.

The v2-focused checkout contains **39.21 GiB of file contents**. APFS reports **28.72 GiB of private regular-file allocation**. The latest cleanup reduced apparent contents by 44.81 GiB. Free space on the Mac rose from **131.85 to 148.54 GiB**, a **16.69 GiB** gain. The volume also serves other processes. Across both cleanup rounds the checkout went from 129.91 to 39.21 GiB apparent. [Current measurement](measurements/loopqwen-v2/storage/checkout-v2-focused.json) · [Previous measurement](measurements/loopqwen-v2/storage/checkout-after-eviction.json) · [Volume readings](measurements/loopqwen-v2/storage/v2-focus-volume.json)

| Working directory | Allocated sum including clones, GiB | APFS private regular files, GiB |
|---|---:|---:|
| Exports | 17.88 | 10.74 |
| Checkpoints | 11.09 | 10.50 |
| Data | 3.69 | 3.26 |
| Outputs | 2.96 | 1.85 |
| Git database | 1.28 | 1.28 |

The four ready-to-run directories for pinned Base, the v1 parent and v2 correction K1 and K2 contain **1.43 GiB of distinct file contents** when counted by SHA-256. The Python environment, source data, fitted transports, optimizer generations and evidence are additional. The whole checkout includes **9.56 GiB in 18 historical release archives** and **7.05 GiB of pre-v2 optimizer files**. Moving the archives to another physical drive could reclaim local space once the destination hashes match. Exact restarts at old optimizer steps require those states or verified copies. APFS can share blocks between files and can assign private blocks to the final surviving clone. [Archive hashes, optimizer inventory and verified model directories](measurements/loopqwen-v2/storage/v2-focus-verification.json)

## Keeping the working set focused on v2

- **28 inactive working exports** contained 37.27 GiB. All 788 files were reconstructed and checked against their originals before retiring the working directories. Recovery uses retained release archives, pinned weights, tracked files and **1.66 GiB** of local recovery files under `outputs/legacy-export-storage/`. Include that directory in backups. Git carries its inventory and hashes. The active v2 pair and its v1 parent were verified again after cleanup. [Retired export inventory](measurements/loopqwen-v2/storage/legacy-exports.json)
- **Four historical downloads** occupied 4.54 GiB. The pinned 4B teacher and LongBench-v2 source matched upstream LFS identities. Both CoSQL downloads matched the hashes of full remote streams. The recovery command checks the length and SHA-256 before installing the file. [URLs, local paths and digests](measurements/loopqwen-v2/storage/legacy-downloads.json)
- **One interrupted historical document prefill** occupied 2.68 GiB. The ordinary-control job had stopped after 518 seconds with five recorded groups and zero optimizer updates. A historical replay starts prefill from the original document. The retained receipt identifies the published states and the unfinished group's local file. [Prefill manifest](measurements/loopqwen-v2/storage/legacy-prefill.json) · [Run closure](measurements/middle-depth/ordinary-full-fit-closure.json)
- **Four historical feature caches** accounted for 1.98 GiB. The three document caches matched their published per-file hashes. A separate native source-copy probe regenerated rows 0, 450 and 899, then all 900 source-copy files were checked against the published index before removal. The document checks used the saved files and indexes. Their full native extraction was last measured in the original studies. [Document receipts and producer commands](measurements/loopqwen-v2/storage/legacy-document-features.json) · [Source-copy verification](measurements/loopqwen-v2/storage/source-copy-fit-01-eviction.json)

Run the following commands from the project root for the historical assets a replay requires. The two export restores shown here supply the source-copy producer. Historical tool CLI release tests also use `exports/tool-language-01`, which accepts the same restore command. Retiring an already restored export reconstructs it independently again and checks every file before removal. For a complete historical document study, provision its original sources in a separate reproduction checkout and move the existing timing receipt aside before running the producer's `measure` action. Its registered inputs and SHA-256 index identify the expected feature contents.

```sh
.venv/bin/python -m scripts.loopqwen_legacy_exports restore exports/tool-language-packed-05 exports/conditional-reentry-backbone
.venv/bin/python -m scripts.loopqwen_fit_cache restore source-copy-fit-01
.venv/bin/python -m scripts.loopqwen_legacy_exports retire exports/tool-language-packed-05 exports/conditional-reentry-backbone
.venv/bin/python -m scripts.loopqwen_restore_download data/research_external/cosql/cosql.zip
```

## Earlier cleanup and recovery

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

## Procedure campaign cleanup

The V3 qualification capture was retired with owner approval after a fresh extraction verified every regular file and internal link. The retained local archive is `outputs/procedure-storage/metal-capture.gputrace.zip`. Its 1,453,160,970 bytes preserve 3,128,322,480 bytes of original file content and the bundle layout. Restore the original path with `.venv/bin/python -m scripts.procedure_storage restore`. The restore validates the archive SHA-256 and the extracted inventory. Back up the ZIP together with local optimizer stores. [Capture manifest](measurements/procedure/capture-storage.json) · [Checkout before](measurements/procedure/storage-start.json) · [Checkout after retirement](measurements/procedure/storage-after-capture.json)

A fresh process restored the retained ZIP into an empty directory tree and verified all 372 regular files and 266 internal links in 10.07 seconds. The temporary extraction was removed. The working capture stays retired. The qualification result and archive manifest remain available in Git. [Empty-directory recovery receipt](measurements/procedure/capture-fresh-restore.json) · [Metal qualification log](measurements/loopqwen-v3/qualify/result.json)

The P1 duplicate-content pass shared 152,648,563 logical bytes through independently writable APFS clones. Available space on the volume increased by 150,937,600 bytes during that measurement. The manifest records the two paths and SHA-256 for each pair. [Verified clone operations](measurements/procedure/verified-clones.json)

Across the entire procedure campaign the checkout went from 51.93 GiB apparent and 37.91 GiB privately allocated to 44.58 GiB apparent and 40.45 GiB privately allocated. Immediately after retiring the capture it was 50.46 and 36.44 GiB, respectively. The final snapshot includes the new datasets, model deltas, optimizer generations, local install and archived capture. Private allocation in checkpoints fell by 2.54 GiB while outputs rose by 1.71 GiB and exports rose by 2.84 GiB. Shared APFS extents can become private as other copies disappear. These measurements cannot attribute the whole change in free volume to this campaign. [Final checkout accounting by directory](measurements/procedure/storage-final.json)

The 4-bit 4B comparison temporarily restored one 3,034,300,695-byte weight file. After the two comparison panels completed, its size and upstream digest were rechecked and the scratch tensor was returned to its earlier evicted state. All comparison outputs, model configuration and the pinned restore URL remain available. All 21 procedure adapter releases passed digest verification. The local stores retain the separately resumable optimizer generations for the new fits, both A12 lineages at their different optimizer horizons, and the R1 controls. Both A12 release deltas remain at the matched step 1,750. [4B restore URL, hashes and removal receipt](measurements/procedure/strong-storage.json) · [Generation and adapter inventory](measurements/procedure/recovery.json)

The generalist wheel build left 400 duplicate files under `build/`. All 2,653,079 bytes matched their corresponding members in the retained wheel before removal. The local build, dependency export and installation logs remain alongside the wheel in `outputs/generalist-wheel/`. [Wheel and log hashes](measurements/generalist/wheel-staging-retirement.json)

Eleven abandoned v2.1 diagnostic restores held 358,567,854 bytes of repeated adapter, optimizer, and state files. Both historical generations were independently rematerialized from the store. Each of the 33 files matched the appropriate manifest. The two directories named in the published reports remain available, and the 16 diagnostic, training, and evaluation records passed their post-cleanup hash checks. APFS reported zero private file bytes across the eleven retired copies. [Retired paths, retained copies, manifest IDs and log hashes](measurements/generalist/repair-scratch-retirement.json)

Separately, 36 historical result files shared their contents with verified local copies. Replacing the result files with independently writable APFS clones reduced their private allocation by 376,000,512 bytes. Each path retained its original SHA-256. Volume free space rose by 374,591,488 bytes during the operation with concurrent training on the same volume. [Per-file hashes and allocation measurements](measurements/generalist/historical-result-clones.json)

The generalist publisher now uses the same APFS clone-or-copy operation as the blob store. Three existing portable releases matched their latest verified optimizer generations and were replaced atomically by independently writable clones. Their paths and SHA-256 values were preserved, and their combined private file allocation fell by 56,082,432 bytes. Editing a disposable clone of the real preference adapter preserved its source digest. The new comparison install occupied 380.0 MiB in file contents and 1.2 MiB privately when measured, with dependencies shared through APFS. [Release identities and allocation measurements](measurements/generalist/storage/verified-release-clones.json) · [Selected campaign directories](measurements/generalist/storage/preference-session.json)

The separate installed environment for the physical-visit comparison occupied 398,526,565 logical bytes and 1,310,720 private APFS bytes. Its wheel directory added 1,110,016 private bytes. The supervised two-parent average occupies 18,692,916 logical bytes. It is a derived serving artifact. Its two parents retain their own optimizer lineages. [File and extent counts](measurements/generalist/storage/visit-deployment.json)

The separate direct-reader demo installed 408,523,642 logical bytes and used 12,439,552 private APFS bytes after its 21 native requests. Its wheel, locked requirements and install and build logs used another 1,118,208 private bytes. The wheel build used a temporary source archive. [Installed direct-reader footprint and log hashes](measurements/generalist/storage/direct-installation.json)

At the matched 512-update horizon the full-trajectory lineage's released delta, metadata and two verified local generations occupied 130,943,843 logical bytes. Its answer-only twin occupied 130,944,224. Each file inventory had 93,581,312 private APFS bytes and 130,969,600 bytes in reported file blocks. The release is an independently writable clone. These figures exclude the shared Base, SQLite index and Git objects. Recheck a live horizon with `.venv/bin/python -m scripts.generalist_lineage_storage trajectory-full-12031-512` while its latest two generations are still 384 and 512. [Full](measurements/generalist/storage/trajectory-full-12031-512.json) · [Answer-only](measurements/generalist/storage/trajectory-answer-12031-512.json)

Packing 6,246 loose Git objects reduced private allocation in the local object database by 49,090,560 bytes. Git subsequently verified connectivity and all generalist release digests matched. Separately, 21 existing P1 portable tensors now share APFS extents with their verified store blobs. Their measured private allocation fell by 111,861,760 bytes. Each release retains its path, modification time and Git content. A fresh process reopened every tensor header and verified every source and release checksum. These measurements cover the Git object directory and the P1 target files. [Git inventory and command](measurements/generalist/storage/git-loose-repack.json) · [Per-release storage and restore identities](measurements/procedure/portable-release-clones.json)

### Recovering the historical weight transports

The two earlier transport ZIPs shared more than 1.54 billion compressed bytes apiece with `exports/tool-language-packed-04.lqzip`. Two committed deltas preserve the differing ZIP headers, metadata and payloads in 129,980 bytes total. Fresh processes reconstructed both original ZIP digests in 1.77 and 1.71 seconds. The normal unpacker restored the 56 and 63 original files, including the full model tensors, in 10.95 and 10.74 seconds. Retiring the verified working ZIPs increased available volume space by 3,087,290,368 bytes at measurement. The retained packed-04 archive also has a protected name in the v2.1 store on this Mac. Back up that archive together with the two small deltas. [Fresh restoration and exported file inventories](measurements/generalist/storage/transport-recovery.json) · [Retirement and volume observations](measurements/generalist/storage/transport-retirement.json)

The usual `unpack` commands still take the original archive paths. To materialize either original ZIP for another program, run the corresponding restore command. A separate output path is available through `--output`.

```sh
.venv/bin/python -m loopqwen.transport_delta restore exports/tool-language-01.lqzip
.venv/bin/python -m loopqwen.transport_delta restore exports/tool-language-packed-03.lqzip
```

The optional historical reentry Base ZIP can also be rebuilt offline from the certified standalone Base tensor and its export inventory. An isolated reconstruction produced the original 1,196,502,704 bytes, archive SHA-256 and all members. Retiring the redundant ZIP increased available APFS space by 1,196,576,768 bytes during the measurement. A second fresh process rebuilt and verified it after retirement in 93.23 seconds. The installed distribution check restores into its temporary directory when needed. To materialize the original ZIP for an external program, run the command below. [Reconstruction and original checksum](measurements/generalist/storage/reentry-reference-recovery.json) · [Retirement and second restore](measurements/generalist/storage/reentry-reference-retirement.json)

```sh
.venv/bin/python scripts/reentry_distribution.py restore-reference
```

The technical-rehearsal tranche added three 18,692,941-byte portable deltas and six resumable optimizer generations. Their verified inventories occupy 280,571,904 bytes of private APFS file allocation. Each released tensor shares extents with its store blob while remaining independently writable. Repacking the local Git object database reduced its measured private allocation by 18,296,832 bytes and its file count from 4,123 to 19. Git checked history connectivity, all 43 generalist portable release digests matched, and the post-pack check materialized both generations and verified their optimizer cursors for each new release. The private Git delta and the earlier measured available-volume changes are different measurements. [Git and release verification](measurements/generalist/storage/technical-git-repack.json) · [New release and optimizer accounting](measurements/generalist/technical-rehearsal/execution.json)

The rank-modulation tranche added four 74,488-byte portable deltas, each with two retained optimizer generations at steps 6,080 and 6,144. Every release, sidecar and pair of generations occupied **442,368 private APFS bytes**, so the four arms account for 1,769,472 private bytes. For each of the three audited fits, checkpoint rotation removed 94 superseded generations and 376 blob entries, about 22.66 MB of logical blobs per fit. A fresh process materialized both retained generations and verified the portable tensor identity. Two derived 18,692,947-byte packed adapters were compiled offline from the static releases; they add no optimizer state and exist only under `adapters/generalist/`. [Per-release file inventories](measurements/generalist/storage/modulation-static-130003-6144.json) · [Rotation audit](measurements/generalist/rank-modulation/checkpoint-rotation.json)

Four files in the older procedure demonstration environment shared identical contents with another installed environment. Independently writable APFS clones reduced their measured private allocation by **254,636,032 bytes**. A fresh isolated process imported the runtimes, checked Metal availability and round-tripped a safetensors tensor. macOS assigned its provenance attribute to the small safetensors binding during replacement. The three larger replacements preserved the original extended attributes, permissions and modification times. The export compactor now checks staged metadata before replacement. [File hashes, allocation and installed check](measurements/generalist/storage/decision-demo-clones.json)

The published V3 feature generation `gen-1168f394f8ef` originally held 4,204,023,808 bytes of evidence and 316,698,624 bytes of targets as float32. Every low 16-bit word was zero. Its normal reader now expands verified upper halfwords on demand. The audit checked 13,800 slices across 6,900 indexed examples, the padded batch including its NumPy lengths, and the original hashes after reconstructing both streams in a separate process. The original published full-width streams have been retired. This recovered **2,260,357,120 private APFS bytes (2.11 GiB)**. Median/p95 randomized slice times moved from 15.81/44.50 to 24.04/60.29 µs. The generation index, pointer and manifest retain their original hashes. The earlier 270-row flat cache has disjoint keys and remains separately identifiable.

The first comparison stopped at a NumPy array truth-value check before retirement. It left the two original files and two encoded files in place. The successful retry took 9.48 seconds for its verification and comparison stage using the existing encodings, then 9.20 seconds for the independent restoration and verification. The retry time excludes the first encoding. A fresh audit verifies the surviving encodings against the recorded receipt. The restore command below writes the original generation to a separate directory. It needs 4.53 GB of available space. [File identities, allocations, restored hashes and per-row timing](measurements/generalist/storage/v3-highword-features.json)

```sh
.venv/bin/python -m scripts.v3_compact_published_features
.venv/bin/python -m loopqwen.v3.feature_storage restore checkpoints/loopqwen-v3/features --destination outputs/restored-v3-features
```

Five historical Phase 3 snapshot tensors and three Phase 4 JSON logs had byte-identical local sources. Replacing the output copies with independently writable APFS clones released **35,889,152 private bytes**. A fresh isolated Python process verified both SHA-256 values in each pair and opened every tensor header or JSON record. The output paths and modification times are preserved. [Files and allocation measurements](measurements/generalist/storage/legacy-snapshot-clones.json)
