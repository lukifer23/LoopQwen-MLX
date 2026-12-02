"""A12 fresh channel conflicts: strict free decoding followed by a declared candidate search."""

import random
from collections import defaultdict
import mlx.core as mx
from loopqwen.io import save, read
from loopqwen.v3 import features, native
from scripts.native_handoff import load_weights, write_prefix, prediction, logprob
from scripts import loopqwen_n1_train as train
from scripts.paired_successor import panel
from scripts.paired_successor_data import OUT
from scripts.middle_depth_budget import worker


def digits(net, snap, suffix, code):
    t = net.ids(" " + code)
    assert t == net.ids(" ") + [net.ids(x)[0] for x in code]
    h = net.text.model(mx.array([suffix + t[:-1]]), cache=net.restore(snap))[
        :, len(suffix) - 1 :
    ]
    lg = train.logits_of(net.text, h)[0]
    top = mx.argmax(lg, axis=-1).tolist()
    legal = mx.argmax(
        lg[1:, mx.array([net.ids(str(i))[0] for i in range(10)])], axis=-1
    ).tolist()
    return dict(
        unrestricted=[net.tok.decode([i]) for i in top],
        first_wrong=next(
            (i for i, (u, v) in enumerate(zip(top[1:], t[1:]), 1) if u != v), None
        ),
        legal_digits=legal,
    )


def main():
    with worker("conflict", "fresh-rank", root=OUT, budgets={"conflict": 360}) as guard:
        net = native.Native(features.Frozen())
        weights = load_weights(net.text)
        net.text.load_weights(list(weights["tuned"].items()), strict=False)
        net.text.eval()
        for row in panel("conflict"):
            snaps = [write_prefix(net, p, defaultdict(float)) for p in row["prefix"]]
            for member in (0, 1):
                f = OUT / "conflict" / (row["id"] + f"-{member}.json")
                if f.exists():
                    continue
                kv, donor = row["gold"][member], row["gold"][1 - member]
                s = net.mix(snaps[1 - member], snaps[member])
                pred = prediction(net, s, row["suffix"], defaultdict(float))
                forced = set([kv, donor] + row["other"])
                unrelated = random.Random(row["id"]).sample(
                    sorted({str(i) for i in range(1000, 10000)} - forced), 128
                )
                candidates = sorted(forced.union(unrelated))
                scores = {}
                for code in candidates:
                    scores[code] = logprob(net, s, row["suffix"], code)
                    guard()
                rank = 1 + sum(v > scores[donor] for v in scores.values())
                free = pred["answer"]
                fwrong = lambda target: next(
                    (
                        i
                        for i, c in enumerate(target, 1)
                        if not free or free[i - 1] != c
                    ),
                    None,
                )
                save(
                    f,
                    dict(
                        world=row["id"],
                        member=member,
                        kv=kv,
                        donor=donor,
                        other=row["other"],
                        free=pred,
                        legal_total=9000,
                        searched=len(candidates),
                        rank_in_subset=rank,
                        unrelated=unrelated,
                        scores=scores,
                        donor_teacher=digits(net, s, row["suffix"], donor),
                        kv_teacher=digits(net, s, row["suffix"], kv),
                        free_first_difference_donor=fwrong(donor),
                        free_first_difference_kv=fwrong(kv),
                    ),
                )


if __name__ == "__main__":
    main()
