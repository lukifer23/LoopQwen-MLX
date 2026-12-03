"""Use the installed harness strict scorer in its isolated benchmark environment."""

import json
import sys
from langdetect import DetectorFactory
from lm_eval.tasks.ifeval.utils import InputExample, test_instruction_following_strict

if __name__ == "__main__":
    DetectorFactory.seed = 5503
    records = json.load(sys.stdin)
    flags = [
        test_instruction_following_strict(
            InputExample(**r["gold"]), r["answer"]
        ).follow_all_instructions
        for r in records
    ]
    print(json.dumps(flags))
