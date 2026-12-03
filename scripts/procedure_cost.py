"""Observed build, save, restore and marginal service costs for two revisions at Q=1,4,16,64."""

import json
import re
import struct
import tempfile
import time
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_map, tree_flatten
from mlx_lm.models.cache import (
    ArraysCache,
    KVCache,
    save_prompt_cache,
    load_prompt_cache,
)
from loopqwen import episodic as mem
from loopqwen.data.procedure import execute
from loopqwen.io import save, read, digest
from loopqwen.procedure_retrieval import build, lookup
from loopqwen.procedure_cli import ingest
from loopqwen.v3 import features
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_fit import RELEASE, write, sync_cache
from scripts.middle_depth_budget import worker


def duplicate(c):
    return [
        type(x).from_state(
            tree_map(lambda a: mx.array(a) if isinstance(a, mx.array) else a, x.state)
        )
        for x in c
    ]


def complete(text, tok, ids, cache, cap=6):
    for i in range(0, len(ids), 128):
        lg = text(mx.array([ids[i : i + 128]]), cache=cache)[:, -1]
        mx.eval(lg)
    output = []
    for step in range(cap):
        t = int(mx.argmax(lg))
        output.append(t)
        if t == tok.eos_token_id or "\n" in tok.decode(output):
            break
        if step + 1 < cap:
            lg = text(mx.array([[t]]), cache=cache)[:, -1]
    return tok.decode(output[:-1] if output[-1] == tok.eos_token_id else output)


def measure(f, w, e, mode, folder, guard):
    folder.mkdir()
    text, tok = f.text, f.tokenizer
    doc = w["documents"][e]
    path = folder / (
        "artifact.safetensors"
        if mode in ("full", "quantized-kv", "gdn", "bank")
        else "artifact"
    )
    start = time.perf_counter()
    retrieved = 0
    if mode == "keyed":
        path.write_text(json.dumps(execute(doc), separators=(",", ":")))
    elif mode == "tokens":
        ids = tok.encode(doc)
        path.write_bytes(struct.pack(f"<{len(ids)}I", *ids))
    elif mode == "notes":
        # Lossless typed text notes for this parser-supported family.
        notes = (
            "Current final settings. "
            + " ".join(f"{key} = {v}." for key, v in execute(doc).items())
            + "\n"
        )
        path.write_text(notes)
    elif mode == "bm25":
        local = folder / "input"
        local.write_text(doc)
        revision = ingest(folder, local)["revision"]
        path, _ = build(folder, revision)
    elif mode == "bank":
        bank = writer(mem.middle_rows(text, tok.encode(doc)))
        mx.eval(bank)
        mem.publish_bank(path, bank, writer_sha)
    else:
        cache = write(text, tok.encode(doc), 1)
        sync_cache(cache)
        if mode == "quantized-kv":
            cache = [
                c.to_quantized(group_size=64, bits=4) if isinstance(c, KVCache) else c
                for c in cache
            ]
        if mode == "gdn":
            cache = [c if isinstance(c, ArraysCache) else KVCache() for c in cache]
        save_prompt_cache(str(path), cache)
        del cache
    built = time.perf_counter() - start
    start = time.perf_counter()
    resident = 0
    if mode == "keyed":
        data = json.loads(path.read_text())
    elif mode == "tokens":
        blob = path.read_bytes()
        data = list(struct.unpack(f"<{len(blob) // 4}I", blob))
    elif mode == "notes":
        data = path.read_text()
    elif mode == "bank":
        data = mem.restore_bank(path, writer_sha)
        mx.eval(data)
        resident = data.nbytes
    elif mode != "bm25":
        data = load_prompt_cache(str(path))
        mx.eval(
            [
                z
                for c in data
                for _, z in tree_flatten(c.state)
                if isinstance(z, mx.array)
            ]
        )
        resident = sum(c.nbytes for c in data)
    restored = time.perf_counter() - start
    rows = []
    for j in range(64):
        q = j % 2
        query = w["questions"][q]
        tic = time.perf_counter()
        if mode == "keyed":
            match = re.fullmatch(
                r"(?:Where does (\w+) finish\?|What is the final setting of (\w+)\?)\nAnswer:",
                query,
            )
            answer = data.get(match[1] or match[2], "unknown")
        elif mode == "bank":
            answer = mem.generate(text, tok, writer, data, tok.encode(query))["text"]
        elif mode in ("notes", "bm25", "tokens"):
            if mode == "bm25":
                passages = lookup(path, revision, query)
                ids = tok.encode("\n".join(x["text"] for x in passages) + "\n")
                retrieved = len(ids)
            else:
                ids = tok.encode(data) if mode == "notes" else data
            answer = complete(text, tok, ids + tok.encode(query), text.make_cache())
        else:
            answer = complete(text, tok, tok.encode(query), duplicate(data))
        rows.append(
            dict(
                query=q,
                generated=answer,
                gold=w["answers"][e][q],
                correct=answer.strip() == w["answers"][e][q],
                seconds=time.perf_counter() - tic,
                retrieved_tokens=retrieved,
            )
        )
        guard()
    size = path.stat().st_size
    if mode == "bm25":
        size += (folder / (revision + ".json")).stat().st_size
    return dict(
        id=w["id"],
        edition=e,
        mode=mode,
        build_seconds=built,
        restore_seconds=restored,
        serialized_bytes=size,
        history_tensor_bytes=resident,
        rows=rows,
    )


if __name__ == "__main__":
    with worker("procedure", "system-cost", root=OUT, budgets=BUDGET) as guard:
        f = features.Frozen()
        writer = mem.EpisodicWriter(f.hidden_size)
        delta = RELEASE / "bank-paired.safetensors"
        writer_sha = digest(delta)
        assert writer_sha == read(delta.with_suffix(".json"))["sha256"]
        writer.load_weights(str(delta))
        writer.eval()
        w = read(ROOT / "development.json")[0]
        for mode in (
            "keyed",
            "tokens",
            "full",
            "quantized-kv",
            "gdn",
            "notes",
            "bm25",
            "bank",
        ):
            for e in (0, 1):
                out = OUT / "serving" / f"{mode}-{e}.json"
                if out.exists():
                    continue
                with tempfile.TemporaryDirectory() as tmp:
                    save(out, measure(f, w, e, mode, Path(tmp) / "state", guard))
