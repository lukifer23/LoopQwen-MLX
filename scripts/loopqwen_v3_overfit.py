"""Diagnostic: can the module overfit one fixed batch? (plumbing check, not a result)."""
import mlx.core as mx
from loopqwen.io import read
from loopqwen.v3 import features, fit
from scripts.loopqwen_v3_common import RUN
import sys
variant=sys.argv[1]
frozen=features.Frozen(); cache=features.Cache(RUN/"features")
items={r["id"]:r for r in read(RUN/"corpus"/"train.json")}
eng=fit.Engine(frozen,cache,variant=variant,learning_rate=1e-3,clip=1.0); eng.prepare_preservation()
cur=fit.Curriculum(cache,items,batch_size=8,initial_fields=(variant=="slot"))
# routing K1 and ledger K1 batches
for fam in ("routing","ledger"):
    idx=next(i for i,b in enumerate(cur.order) if b==(fam,1,0))
    batch=cur.at(idx)
    for step in range(301):
        l,p=eng.train_step(batch)
        if step%100==0: print(variant,fam,step,round(l,3),[round(x,3) for x in p])
    slots,trail=eng._episode(eng.module,batch)
    r=eng.module.readout(trail[0 if variant=="slot" else 1]); 
    import numpy as np
    if fam=="routing":
        tgt=batch.fields["node"][0 if variant=="slot" else 0]
        print("acc",float(np.mean(np.array(mx.argmax(r["node"],axis=-1))==np.array(tgt))))
