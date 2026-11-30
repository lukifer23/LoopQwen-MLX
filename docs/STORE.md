# LoopQwen v2.1 store and recovery

The v2.1 store lives outside the checkout at
`~/Library/Application Support/LoopQwen/store-v21` (override with
`LOOPQWEN_STORE` or `--root`). It stores immutable SHA-256-addressed contents,
versioned manifests, atomic lineage references and a rebuildable SQLite index. It
does not replace the historical restore paths in [Project storage](STORAGE.md).

## Measured state

The checkout measured **37.95 GiB** of file contents, **38.06 GiB** of unique-inode
allocation and **25.92 GiB** of APFS private allocation while the volume had
**148.29 GiB** free. These three numbers are different measurements. APFS clones
share blocks, so neither logical bytes nor the directory allocation sum is a
deletion forecast. [Checkout inventory](measurements/loopqwen-v21/storage/checkout-pre-import.json)
· [Classified artifacts](measurements/loopqwen-v21/storage/provenance.json)

| Imported artifact | Files | Logical GiB | Restore route |
|---|---:|---:|---|
| `exports/loopqwen-v2` | 30 | 2.90 | `scripts.loopqwen_v2_restore_check correction` |
| `exports/standalone-middle-576` | 27 | 2.90 | `scripts.middle_depth_portable restore` |
| `research/results/loopqwen-v2` | 4 | 0.04 | `scripts.loopqwen_v2_retain restore correction` |
| `tool-language-packed-04.lqzip` | 1 | 1.40 | `loopqwen.weight_transport unpack` |

The four imports resolved to **25 distinct blobs**. The store's logical contents
rose by 3.12 GiB, its APFS private allocation by **552,960 bytes**, and free space
fell by **1,495,040 bytes**: the imported files are APFS clones of the checkout
contents, not independent copies. [Import before and after](measurements/loopqwen-v21/storage/import-core.json)

Every imported manifest was materialized from the store and every file hash matched
its manifest, under a reader lease and a space preflight. The published v2 correction
archive was independently restored through its existing `loopqwen_v2_retain`
interface: all 10 members matched, and the store's imported archive hash matched the
published receipt. [Restore check](measurements/loopqwen-v21/storage/restore-check.json)
· [Archive restore](measurements/loopqwen-v21/storage/archive-restore.json)

## Layout

```text
blobs/ab/<sha256>             immutable contents
manifests/<name>/<sha>.json   versioned complete file maps
refs/<name>.json              atomic pointer to one manifest
index.sqlite                  rebuildable lookup index
locks/writer.lock             stable single-writer lock
locks/maintenance.lock        exclusive cleanup lock
leases/<token>.json           explicit reader leases
staging/                      incomplete publications only
quarantine/                   same-volume renamed deletions
journal/events.jsonl          durable action journal
working/                      disposable materialized working artifacts
exports/                      disposable materialized bundles
```

Publication writes and syncs every complete blob first, verifies the manifest's file
map, writes the manifest, and only then replaces the reference. Refs are written to a
sibling temporary file, synced, and atomically renamed. A crash before the reference
update leaves the previous lineage intact.

## Generations and resume

A generation contains the model tensors, optimizer moments, schedule step, RNG seed,
data cursor, code/data/registration identities, log cursor and any next-update
gradient used for exact replay. The writer keeps the newest two verified generations
per live lineage and explicitly pinned milestones. Resume validates the newest
generation; if it fails, it quarantines any byte that no longer matches its hash,
falls back to the previous verified generation, repoints the lineage reference and
records the rollback. The trainer then replays the next update from the recovered
cursor.

The fit writes a local staging copy under `checkpoints/loopqwen-v21/` and publishes
the generation to the store every 16 updates. The store is authoritative; the local
copy is disposable.

```sh
.venv/bin/python -m scripts.loopqwen_store info
.venv/bin/python -m scripts.loopqwen_store generations --lineage mechanism/seed2141
.venv/bin/python -m scripts.loopqwen_store verify --all
.venv/bin/python -m scripts.loopqwen_store materialize <manifest> <destination>
.venv/bin/python -m scripts.loopqwen_store recover --force
```

## Leases, cleanup and quotas

Readers take an explicit lease over a manifest or a set of hashes. Cleanup rechecks
the reference graph and active leases under the writer and maintenance locks, refuses
protected and unreconstructable contents, journals a quarantine by same-volume rename,
and only then unlinks. Startup recovery restores a referenced quarantine and drops an
unreferenced one. Mutations are restricted to the store root.

The defaults are a **16 GiB soft** and **24 GiB hard** working-artifact cap, a
**32 GiB** free-space maintenance trigger, the existing **24 GiB** worker floor and
**14 days** for unreferenced verbose logs. Protected evidence sits outside the
disposable quota but is counted in volume checks.

```sh
.venv/bin/python -m scripts.loopqwen_store cleanup plan --output outputs/cleanup-plan.json
.venv/bin/python -m scripts.loopqwen_store cleanup apply --plan outputs/cleanup-plan.json
```

## Fault qualification

The qualification suite uses real subprocesses and real files, not mocks.
[Fault receipt](measurements/loopqwen-v21/storage/faults.json)

| Fault | Observed recovery |
|---|---|
| Killed after staging a blob, before publication | Blob absent from the index; ref unchanged; staging cleared; retry published the same hash |
| Corrupted newest generation | Newest blob quarantined; previous generation validated; rollback recorded; replayed step matched the intended content |
| Killed between quarantine rename and unlink | Blob absent from the live path during the crash; startup recovery dropped the unreferenced quarantine and removed its index row |
| Eviction attempted while a real reader process held a lease | Leased blob refused and retained; after release the same plan evicted it |

A native optimizer replay was also run through the store: weights and optimizer
moments restored from a published generation, the stored next-update gradient
replayed, and every model and optimizer tensor matched the uninterrupted control
exactly. [Decoder qualification](measurements/loopqwen-v21/decoder/qualification.json)

## Generation retention

A published generation leaves its tensors behind when the writer rotates it out of the
retained window. The original writer deleted the retired manifest and its index rows and
left every tensor marked protected, so cleanup could never see the bytes again. The
writer now releases a retired generation's tensors through one checked path. A blob is
released only when all of the following hold:

- no live reference reaches it, including `pins/*` and every `previous_manifest` edge;
- no surviving manifest still lists it, so shared content is never removed;
- no active reader lease names it;
- it is not marked protected evidence, and its kind is `generation`;
- its lineage still retains at least `generations_per_lineage` verified generations.

Publication is bounded: every eight updates plus each milestone and stop boundary,
instead of every update after the half-million milestone.

```sh
.venv/bin/python -m scripts.loopqwen_store retention plan --output outputs/retention.json
.venv/bin/python -m scripts.loopqwen_store retention apply --plan outputs/retention.json
```

The plan is read-only. It separates three groups: eligible candidates, blocked blobs
with a reason each, and `legacy_protected` orphans — generation tensors that are
otherwise reclaimable but still carry the old permanent protection. The apply step
rechecks every condition under the writer and maintenance locks, quarantines by rename
and only then unlinks.

The v2.1 store measured **751 generation blobs**. Of these, **708 are legacy protected
orphans totalling 8.26 GB** left by the original writer across steps 16–693 of
`mechanism/seed2141`, 41 are reachable from live references and 2 are protected without
being otherwise eligible. This sprint publishes the dry run and leaves the historical
bytes in place; reclaiming the legacy group requires an explicit protection
reclassification that no run has made.

## Backups

`restic` is supported through an explicitly configured repository with 7 daily, 4
weekly and 3 monthly recovery points and pinned snapshots. Verification restores into
an empty destination and matches every manifest hash.

No physically separate volume is configured on this machine. The adapter was exercised
against a local target and correctly recorded as **non-qualifying**; the snapshot
restored 16 files byte for byte. Because the destination is on the same physical
volume, the bytes are not counted as an independent copy, and unique evidence is never
evicted on that basis. [Backup receipt](measurements/loopqwen-v21/storage/backup-local.json)

## Policy for unclassified legacy data

The inventory classifies every large subtree and records its origin and restore route.
Anything unclassified is marked `review_required`, protected, and excluded from
automatic cleanup. Historical weights, papers, registrations and restore paths stay
untouched; the store imports copies or clones and verifies them before any eviction is
proposed.
