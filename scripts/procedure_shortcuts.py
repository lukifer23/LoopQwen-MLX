"""Measure source-only heuristics on the frozen paired panels and detect response collapse."""

from collections import defaultdict
import re
from loopqwen.io import read, save
from scripts.procedure_attempts import ROOT, OUT
from loopqwen.data.procedure import execute


def summarize(rows):
    methods = rows[0]["picks"]
    result = {}
    for method in methods:
        g = defaultdict(list)
        for row in rows:
            g[row["group"]].append(str(row["picks"][method]) == str(row["gold"]))
        result[method] = dict(
            requests=len(rows),
            correct=sum(sum(v) for v in g.values()),
            worlds=len(g),
            complete=sum(all(v) for v in g.values()),
        )
    return result


def main():
    report = {}
    dials = []
    for w in read(ROOT / "development.json"):
        for e, doc in enumerate(w["documents"]):
            for q, name in enumerate(w["names"]):
                explicit = re.findall(r"(?:select|set to) ([A-H])\.", doc)
                addressed = re.findall(
                    r"^" + name + r": (?:select|set to) ([A-H])\.", doc, re.M
                )
                dials.append(
                    dict(
                        group=w["id"],
                        gold=w["answers"][e][q],
                        picks={
                            "constant": "A",
                            "last-setting": explicit[-1] if explicit else "unknown",
                            "lookup-initial": addressed[-1] if addressed else "unknown",
                            "instruction-count": "ABCDEFGH"[(doc.count("\n") - 1) % 8],
                            "direct": execute(doc).get(name, "unknown"),
                        },
                    )
                )
    report["dials"] = summarize(dials)
    for family in ("policy", "sqlite", "new-facts"):
        rs = []
        for r in read(ROOT / "transfer-panel.json"):
            if r["family"] != family:
                continue
            if family == "policy":
                picks = dict(
                    always_accept="accept",
                    last_clause_mentions_transport="decline"
                    if "transport"
                    in r["prompt"].split("dollars. Decision?")[0].splitlines()[-2]
                    else "accept",
                )
            elif family == "sqlite":
                init = re.findall(
                    r"INSERT INTO stock VALUES \('([^']+)',(\d+)\)", r["prompt"]
                )
                store = re.findall(
                    r"SELECT units FROM stock WHERE store='([^']+)'", r["prompt"]
                )[-1]
                picks = dict(
                    last_insert=init[-1][1],
                    initial_value=dict(init)[store],
                    modal_constant=1,
                )
            else:
                nums = re.findall(r"dossier (\d+)\.", r["prompt"])
                picks = dict(last_mention=nums[-1], first_mention=nums[0])
            rs.append(dict(group=r["world"], gold=r["gold"], picks=picks))
        report[family] = summarize(rs)
    save(OUT / "shortcuts.json", report)


if __name__ == "__main__":
    main()
