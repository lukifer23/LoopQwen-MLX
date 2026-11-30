# LoopQwen v3

**Status: implementation started, storage pass stopped by owner direction before any
deletion or native work.** This note records exactly what exists, what was measured and
what is deliberately unresolved. It is the handoff for the reviewer, not a results page.

- Starting checkout `0ae36897` (`main`, the corrected v2.1 paper and the documented
  standalone v3 direction). Work in this note was authored against `69b105d8` and
  rebased onto `0ae36897` before publication.
- Base remains `Qwen/Qwen3.5-0.8B-Base`, revision
  `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`, certified BF16, frozen.
- v1/v2/v2.1 records, tags `paper-v1.0` and `phase3-dev-250k`, and the corrected
  v2.1 paper are untouched. v3 has its own lineage namespace and its own store path.
- Machine state file: [state.json](../research/diagnostics/loopqwen-v3/state.json)

## Provenance note

The brief named `0ae3689735203d7866fd14313f3b09bb1c9aa10a`. The local clone was one
commit behind `origin/main` when the sprint started, so that object was not resolvable
and the corrected content appeared to be an amended version of `69b105d8`. Fetching
resolved it: `0ae36897` is the published correction commit and is now the base of this
work. No history was rewritten and no paper content was duplicated.

`0ae36897` separates checkpoint and depth effects, reports complete ledger pairs,
discloses original cohort reuse and qualifies the activation-swap interpretation. Its
proposed v3 direction — pinned backbone, a separate recurrent state module over read-only
prompt features, transitions supervised from verifier labels, dependence tested with
matched-step resets and targeted swaps before scaling natural-language training — is the
direction the storage and scaffolding work below is organised around.

## What landed

### Store: proof-gated protection reclassification

`loopqwen/store.py`

- `legacy_orphans(...)` is now the single definition of a reclaimable-but-protected
  generation tensor: kind `generation`, protected, unreachable from every ref and
  `previous_manifest` edge, unleased, listed by no surviving manifest, and owned by a
  lineage that still retains the keep floor. `retention_plan` and the new operation
  share it, so a dry run and an apply cannot disagree about what "proven" means.
- `retention_reclassify(expected, reason)` recomputes that set under the writer and
  maintenance locks, refuses the whole operation if the count or byte total drifted
  from the dry-run plan it was given, verifies the retained generations of every
  affected lineage **by content**, and only then clears the protection flag. It journals
  one proof vector per blob (sha, bytes, lineage, step, reachability, lease, manifest
  listing, retained manifests) as `retention_reclassify`.

`scripts/loopqwen_store.py`

- `retention reclassify --plan` wired in; apply still requires a fresh plan.
- The dry-run plan is no longer truncated to 6,000 characters. It was invalid JSON on
  stdout unless `--output` was supplied, so it could not serve as an apply-time identity.
- `verify` no longer prints a 4,000-character truncation. It now reports failed ref
  names and the count, and writes the full receipt with `--output`.

`tests/test_store_retention.py`

- `test_reclassify_clears_only_proven_legacy_orphans`: proof fields, journal, plan
  re-entry, apply, live generations intact.
- `test_reclassify_refuses_a_drifted_plan`: a manifest listing that appears after the
  dry run refuses the operation and clears nothing.
- `test_reclassify_refuses_a_damaged_retained_generation`: a corrupted retained blob
  refuses the operation.
- Full store suites: **24 passed**.

### v3 scaffolding

- `scripts/loopqwen_v3_common.py`: v3 paths, separate store root, per-stage charged
  native allowances (mechanism/rsi/product 7,200 s each, plus profile/verify/restore),
  certified-Base identity helper.
- `scripts/loopqwen_v3_inventory.py`: records logical bytes, unique-inode allocation,
  APFS private allocation and free space separately, plus per-subtree class and restore
  route, store inventory by kind, pins, refs, leases, journal tail and live processes.

## Measured state at handoff

Full receipts:
[inventory](measurements/loopqwen-v3/storage/inventory.json) ·
[store verify](measurements/loopqwen-v3/storage/verify-pre-cleanup.json)

| Measure | Value |
|---|---|
| Checkout logical | 39.97 GiB |
| Checkout APFS private | 25.99 GiB |
| Volume free | 120.39 GB (112.1 GiB) at inventory time |
| Store logical / private | 12.17 GiB / 8.39 GiB |
| Generation blobs | 758, 8.73 GB total |
| Legacy protected orphans | **708 blobs, 8,255,413,889 bytes (8.26 GB)** |
| Eligible unprotected candidates | 0 |
| Pins / leases / live workers | 4 / 0 / none |
| Refs verified | 18 of 19 |

Store by kind: generation 8.73 GB, transport 1.59 GB, export 1.53 GB, cache 0.20 MB.

**Nothing was deleted, quarantined or reclassified.** The apply path was never invoked.

### The one failing ref

`lineages/qualification/faults-1795985797245/latest` fails content verification: its
`state.json` blob is 7 bytes. It is a fault-qualification remnant from the v2.1 store
fault suite, where a generation is deliberately corrupted to exercise fallback. It is
**kept as-is and marked `review_required`**; it must not be repaired or reclaimed by a
cleanup pass, because the damage is the evidence.

The stale GPU lock names `pid=33860`, which no longer exists; `flock` releases on
process exit, so acquisition is automatic and no manual clear is needed.

## Explicitly not done

- No reclassification, deletion, quarantine or export retirement. The 8.26 GB is intact.
- No v2 archive restore, no v2.1 manifest materialize, no v1 bundle smoke.
- No v3 module, no training, no evaluation, no RSI, no product comparison.
- No `store-v3` root created yet; `research/diagnostics/loopqwen-v3/store.json` does not
  exist yet.
- CPU storage work was stopped by owner direction: the intention is to spend the effort
  on the loop rather than on re-verifying historical bytes.

## Reviewer's decision points

1. Whether the cleanup claim is needed at all for v3, or whether the 8.26 GB can wait
   until a native result exists. The capability to reclaim it is implemented and tested
   but has never touched the real store.
2. Whether v3 runs against the existing historical store root or gets `store-v3`.
3. Whether the first native spend should be the module qualification (bypass parity,
   gradients, K1–K6 cost) or the worlds build. The plan had qualification first because
   it is cheap and every later number depends on the bypass being exact.
