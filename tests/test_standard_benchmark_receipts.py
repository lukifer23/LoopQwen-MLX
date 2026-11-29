"""Exercise archived benchmark reuse with real scores and native process receipts."""

from pathlib import Path
import shutil

import pytest

from loopqwen.io import digest
from scripts import middle_depth_bench as bench


def test_completed_benchmark_preserves_native_receipt_and_detects_changed_scores(
    tmp_path, monkeypatch
):
    # The isolated tree has the measured data but no model, worker ledger or harness.
    shutil.copytree(bench.OUT, tmp_path / bench.OUT)
    protocol = Path(tmp_path / bench.PLAN)
    protocol.parent.mkdir(parents=True)
    shutil.copyfile(bench.PLAN, protocol)
    monkeypatch.chdir(tmp_path)

    process = bench.OUT / "base-process.json"
    original = digest(process)
    bench.run_arm("base")
    assert digest(process) == original
    assert not (bench.OUT.parent / "charges").exists()

    likelihoods = bench.OUT / "base" / "arc_challenge.json"
    with likelihoods.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="Changed base likelihoods for arc_challenge"):
        bench.summarize()
    assert digest(process) == original
