"""Score finding passages, emitting actual operands and delivering a live calculator result."""

import argparse
import re
import tempfile
from pathlib import Path
from loopqwen.calculator_tool import calculate
from loopqwen.io import save
from loopqwen.procedure_cli import ingest
from loopqwen.procedure_retrieval import build, lookup
from scripts.procedure_attempts import OUT, BUDGET
from scripts.procedure_panel import Reader
from scripts.middle_depth_budget import worker
from scripts.middle_depth_manuals import material, evidence


def run(reader, guard):
    rows = []
    for name in ("make", "tar"):
        spec, source, _ = material(name)
        for edition in ("original", "edited", "irrelevant"):
            doc = source
            for before, after in spec.get(edition, []):
                if doc.count(before) != 1:
                    raise ValueError("ambiguous amendment")
                doc = doc.replace(before, after)
            truth = evidence(name, doc)
            if name == "make":
                x, y = truth["objects"], truth["jobs"]
                target = truth["total_slots"]
                patterns = (
                    r"(?m)^     objects = .+?\\\n +[^\n]+",
                    r"jobserver unavailable: using -j\d+\.",
                )
                expression = f"{x}/{y}+1"
            else:
                x, y = truth["blues_bytes"], truth["outfile_bytes"]
                target = truth["difference_bytes"]
                patterns = (
                    r"(?m)^ +-rw-r--r-- gray/staff +\d+ [^\n]* blues$",
                    r"genfile --length \d+ > outfile",
                )
                expression = f"{max(x, y)}-{min(x, y)}"
            passages = [re.search(p, doc).group() for p in patterns]
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = root / "manual"
                src.write_text(doc)
                revision = ingest(root, src)["revision"]
                index, build_seconds = build(root, revision)
                index_bytes = index.stat().st_size
                hits = lookup(index, revision, spec["question"])
                retrieved = "\n".join(r["text"] for r in hits)
                located = [
                    bool(" ".join(p.split()) in " ".join(retrieved.split()))
                    for p in passages
                ]
            for mode in (
                "retrieval",
                "gold-passage",
                "gold-operands",
                "verified-call",
                "wrong-return",
            ):
                context = retrieved if mode == "retrieval" else "\n".join(passages)
                if mode in ("gold-operands", "verified-call", "wrong-return"):
                    context += f"\nVerified operands, in question order: {x} and {y}."
                question = spec["question"]
                prefix = "Write only a calculator expression on the next line. Example: 12 / 3 + 1\n"
                if mode in ("verified-call", "wrong-return"):
                    call = None
                    expr = expression
                else:
                    call = reader.decode(
                        prefix + context + "\n" + question + "\nCalculator expression:",
                        "completion",
                        32,
                        guard,
                    )
                    expr = call["delivered"].strip().strip("`")
                try:
                    returned = calculate([expr])["value"]
                    err = None
                except (ValueError, ArithmeticError, SyntaxError) as failure:
                    returned = None
                    err = type(failure).__name__
                supplied = str(target + 1) if mode == "wrong-return" else returned
                # The return can be missing after a malformed or rejected action.
                follow = f"{context}\n{question}\nCalculator expression: {expr}\nCalculator returned: {supplied if supplied is not None else 'error'}.\nGive only the requested final number.\nAnswer:"
                pred = reader.decode(follow, "completion", 16, guard)
                outcome = pred["delivered"].strip().strip(".").replace(",", "")
                numbers = [int(v) for v in re.findall(r"\d+", expr)]
                rows.append(
                    dict(
                        source=name,
                        edition=edition,
                        mode=mode,
                        retrieved=hits,
                        located=located,
                        retrieval_index_bytes=index_bytes,
                        build_seconds=build_seconds,
                        call=call,
                        expression=expr,
                        operands_present=x in numbers and y in numbers,
                        operation_present=("/" in expr and "+" in expr)
                        if name == "make"
                        else "-" in expr,
                        execution_error=err,
                        actual_return=returned,
                        supplied_return=supplied,
                        execution_correct=returned == str(target),
                        target=target,
                        correct=outcome == str(target),
                        followed_supplied=outcome == supplied,
                        prediction=pred,
                    )
                )
    save(
        OUT / "tool-boundaries" / (reader.arm + ".json"),
        dict(identity=reader.identity, rows=rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    a = p.parse_args()
    with worker(
        "procedure", "tool-boundaries-" + a.arm, root=OUT, budgets=BUDGET
    ) as guard:
        run(Reader(a.arm), guard)
