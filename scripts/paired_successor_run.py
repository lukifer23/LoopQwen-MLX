"""Interleave the two A12 fits at comparable recoverable horizons."""
import os
import subprocess
import sys
import time
from statistics import median
from loopqwen.io import read,save
from scripts.native_healthy import healthy
from scripts.paired_successor_data import OUT

def horizon(arm):
    files=sorted((OUT/"train"/arm).glob("*.json"))
    return read(files[-1])["lifetime_updates"] if files else 0
def forecast():
    old=read("docs/measurements/native-pair-probe/decision.json")["native_stage_estimates"]
    spent=sum(read(p)["seconds"] for p in (OUT/"charges").glob("*.json"))
    remaining=0;history={}
    from scripts.paired_successor_data import stage
    for arm in ("mixed","twin"):
        logs=[read(p) for p in sorted((OUT/"train"/arm).glob("*.json"))]
        d={}
        for log in logs:
            for u in log["updates"]:d.setdefault(u["stage"],[]).append(u["seconds"])
        measured={k:median(v) for k,v in d.items()}
        ratio=median([v/old[arm]["measured_update_seconds"][str(k)] for k,v in measured.items()]) if measured else 1
        t={k:measured.get(k,old[arm]["measured_update_seconds"][str(k)]*ratio) for k in range(7)}
        remaining+=sum(t[stage(i)] for i in range(horizon(arm)+1,5001))
        history[arm]=dict(step=horizon(arm),stage_seconds=t)
    result=dict(spent=spent,training_remaining=remaining,arms=history,forecast_with_eval_and_overhead=spent+remaining+3000)
    save(OUT/"forecast.json",result)
    return result
def main():
    if not read(OUT/"drift.json")["decision"].startswith("Proceed"):raise ValueError("unqualified")
    while min(horizon(a) for a in ("mixed","twin"))<5000:
        arm=min(("mixed","twin"),key=horizon)
        if forecast()["spent"]>21000:break
        until=min(5000,(horizon(arm)//250+1)*250)
        cmd=[sys.executable,"-m","scripts.paired_successor",arm,"--until",str(until)]
        for attempt in range(3):
            t=time.monotonic();since=None
            while not healthy() or (attempt and (since is None or time.monotonic()-since<60)):
                if time.monotonic()-t>600:raise RuntimeError("persistently pressured")
                since=(since or time.monotonic()) if healthy() else None
                time.sleep(5)
            p=subprocess.run(cmd,env=dict(os.environ,PYTHONHASHSEED="0"))
            if p.returncode==0:break
            last=max((OUT/"charges").glob("*.json"),key=lambda p:p.stat().st_mtime)
            r=read(last)
            if attempt==2 or "DevelopmentLimit" not in r.get("reason",""):raise RuntimeError(r)
    forecast()
if __name__=="__main__":main()
