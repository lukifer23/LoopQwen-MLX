"""Untouched-Base reference on the three-transition development prompts."""
import sys; sys.path.insert(0,".")
import mlx.core as mx
from loopqwen.v3 import features, grade, evaluate as ev
from scripts.loopqwen_v3_common import REPORT, RUN, charged
from scripts.loopqwen_v3_eval import Sink, run_plain, panels
import argparse
args=argparse.Namespace(holdout=0)
with charged("mechanism","v3/eval-base-dev") as guard:
    frozen=features.Frozen(); sink=Sink(REPORT/"eval"/"base-dev"/"records.jsonl")
    run_plain(frozen,None,sink,panels("dev",args)["depth3"],["base"],guard)
