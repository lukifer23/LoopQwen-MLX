# Historical code archive

These four files are byte copies of the code that the published step-491 manifest
names in its `identity.code` map. The repair sprint edits the live files, so the
copies are kept here to keep the parent's recorded identity verifiable.

| File | SHA-256 of this copy | Reported by the step-491 manifest |
|---|---|---|
| `v21.py` | `e7044c584f0d7b2b1883e822aeda09fb3b399ce0fee514245c1bf8df2dbc1a5a` | `2b6a3458f0af4a450e935ad58eda9ca78c02dd90545b4271077c7311159ef2a2` |
| `recurrence.py` | `3dd8f79e039ffbf2b7ee0765bbb7b6e16c1023f4e7d029d8fe5189a699f9cb57` | same |
| `gdn_backend.py` | `2c1a99ba910a16b6e764f8990800512fffaa0de6d1101dc3a7b4bdc998837a01` | same |
| `loopqwen_v21_fit.py` | `2a9c9f11dd557272b0ffc2a2caf26794cee12f4a3ab2710db92771647f94e6fb` | same |

Three of the four copies match the manifest exactly. `v21.py` does not: the fitter ran
from a working tree whose `V21Model` default `alpha` was still 0.5, and commit
`92b0cfcb` later changed that default to 0.2 and added the `patch` hook to
`pass_states`. Every fitting and evaluation path passes `alpha=0.2` through `install()`
and then loads the fitted `alpha_logit`, so the default never reached the stored
weights. The replacement is demonstrated rather than asserted: the diagnosis reruns
twenty-four archived holdout cases at K1 and K3 from the pinned manifest and requires
token-for-token agreement with the published grades.

The repair's own generations record the new code digests, which include the text-level
grading module and the repair scripts.
