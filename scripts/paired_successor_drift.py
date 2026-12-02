"""Compare continuation behavior and exact state restoration under A12."""
from itertools import combinations
import numpy as np
from loopqwen.io import read,save
from scripts.paired_successor_data import OUT

def main():
    result={};data={};updates={}
    for arm in ("a","b","restart","reference"):
        run="drift-"+arm
        logs=[read(f) for f in sorted((OUT/"train"/run).glob("*.json"))]
        rs=[r for log in logs for r in log["updates"]]
        updates[arm]=rs;d=read(OUT/"development"/f"{run}-{rs[-1]['step']}.json");data[arm]=d
        result[arm]=dict(loss=[float(np.mean(x["losses"])) for x in rs],scores={c:dict(correct=sum(x["correct"] for x in d if x["regime"]==c),n=sum(x["regime"]==c for x in d),mean_gold_logp=float(np.mean([x["gold_logp"] for x in d if x["regime"]==c]))) for c in ["full","gdn"]})
    for a,b in combinations(("a","b","restart"),2):
        assert [r["episodes"] for r in updates[a]]==[r["episodes"] for r in updates[b]]
        x,y=data[a],data[b]
        assert [(r["world"],r["member"],r["regime"]) for r in x]==[(r["world"],r["member"],r["regime"]) for r in y]
        result[a+"-"+b]=dict(max_training_loss_difference=float(np.max(np.abs(np.array(result[a]["loss"])-result[b]["loss"]))),max_gold_logp_difference=max(abs(i["gold_logp"]-j["gold_logp"]) for i,j in zip(x,y)),greedy_changes=sum(i["prediction"]["token_ids"]!=j["prediction"]["token_ids"] for i,j in zip(x,y)),correctness_changes=sum(i["correct"]!=j["correct"] for i,j in zip(x,y)))
    receipts=[read(OUT/"restore"/f"drift-{arm}-4.json") for arm in data]
    assert all(r==receipts[0] for r in receipts)
    result["parent"]=receipts[0]
    result["restart"]=dict(result["restart"],mid_restore=read(OUT/"restore/drift-restart-8.json"))
    result["decision"]="Proceed with one exploratory paired seed under A12 restored-state criteria."
    save(OUT/"drift.json",result)
if __name__=="__main__":main()
