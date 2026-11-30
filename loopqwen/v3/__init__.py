"""LoopQwen v3: a separately parameterised recurrent state module over a frozen Base.

The v1, v2 and v2.1 lineages are untouched. Nothing in this package mutates the
pinned Qwen backbone: every tensor under ``model.text`` stays frozen and the only
trainable parameters live in :class:`loopqwen.v3.module.RecurrentState`.
"""

VERSION = 3
SCHEMA = 1
