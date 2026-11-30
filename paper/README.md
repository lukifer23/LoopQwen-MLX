# Does recurrent depth improve grounded answers?

## LoopQwen v2

The v2 draft reports two completed native fits, source-paired development outcomes, same-weight recurrence and serving cost. The published v1 paper remains at its original tag. [V2 draft PDF](loopqwen-v2/loopqwen-v2.pdf) · [Typst source](loopqwen-v2/loopqwen-v2.typ) · [Reproduction guide](../docs/LOOPQWEN_V2.md)

## LoopQwen v3 (research draft)

The v3 draft reports the failed integrated fit, the corrected development record, fact-accessibility probes, a clean typed execution arm with a repaired shared transition, and counterfactual state handoff, the m1 hidden-history memory lineage, and the n1 native recurrent-state study. [Draft PDF](loopqwen-v3/loopqwen-v3.pdf) · [Typst source](loopqwen-v3/loopqwen-v3.typ). Rebuild with `.venv/bin/python -I -c "import typst; typst.compile('paper/loopqwen-v3/loopqwen-v3.typ', output='paper/loopqwen-v3/loopqwen-v3.pdf')"` (the pinned `typst` package, no system Typst needed). · [Diagnostic notes](../docs/LOOPQWEN_V3_DIAGNOSTIC.md) · [Memory lineage m1](../docs/LOOPQWEN_V3_MEMORY.md) · [Native state n1](../docs/LOOPQWEN_N1_NATIVE_STATE.md)

## Published v1 paper

**lukifer23 and GPT 6.2 Astra** · Technical report, version 1.0 · 29 November 2026

The two-pass checkpoint recovered a changed age in a complete novel but omitted the requested subtraction. Across four task families, its advantage over untouched Base depended on the output allowance. The registered 512-token comparison left overall parity unresolved. [Read the paper (14-page PDF)](grounded-answers/grounded-answers.pdf) · [Citable release](https://github.com/lukifer23/LoopQwen-MLX/releases/tag/paper-v1.0) · [Citation metadata](../CITATION.cff)

## Reproduce version 1.0

From the root of a checkout at tag `paper-v1.0` on the study Mac, run the following commands. Verification reconstructs the evidence snapshot from 904 archived inputs, then renders the PDF, the two figures and the source-level table in a temporary directory and compares their bytes with the publication. Font substitutions on other systems can change the rendered bytes.

```sh
uv sync --locked --group figures --group paper
.venv/bin/python -m scripts.paper_grounded_answers --check
```

To rebuild after a manuscript edit, run `.venv/bin/python -m scripts.paper_grounded_answers`. The `--refresh` option first reconstructs the snapshot from the archived measurements.

| Publication material | Files |
|---|---|
| Typesetting and inputs | [Typst source](grounded-answers/grounded-answers.typ) · [Evidence snapshot and input digests](grounded-answers/grounded-answers-data.json) |
| Figures and outcomes | [Accuracy by family](grounded-answers/grounded-answers-quality.svg) · [Correct by deadline](grounded-answers/grounded-answers-deadlines.svg) · [All 22 source-by-allowance rows](grounded-answers/grounded-answers-sources.csv) |
| Experimental record | [Registered decision](../docs/measurements/middle-depth/direct/development-close.json) · [Worker costs](../docs/measurements/middle-depth/accounting/direct-development-close.json) · [Offline model restoration](../docs/STANDALONE_MIDDLE.md) |

## Historical publications and assets

<a name="reproduce-the-current-draft"></a>

The [reviewed working draft](paper-draft.pdf) has its own [reproduction and native replay receipt](../docs/measurements/middle-depth/publication-review/review.json). Its original build command, `.venv/bin/python -m scripts.paper_draft --check`, still verifies that edition.

- [Historical manuscripts, figures and source tables](HISTORY.md)
- <a name="rebuild-and-verify"></a>[Rebuild and verify the earlier papers](HISTORY.md#rebuild-and-verify)
- <a name="reproduce-native-tool-comparisons"></a>[Reproduce the earlier native tool comparisons](HISTORY.md#reproduce-native-tool-comparisons)
- <a name="additional-registered-comparisons"></a>[Additional registered comparisons](HISTORY.md#additional-registered-comparisons)
