"""train_v3.py plus one option: --target tube trains (and checkpoints) on the THIN centre-line tube
(reference skeleton dilated by a radius-2 diamond, kept inside the mask) instead of the full-width mask.
Use it to test whether width conventions, not features, limit transfer to CRKWH100 / CrackLS315.
Every other argument is passed to train_v3.py unchanged. Run from inside crack_v3.
    python train_v4.py --target tube --data D --manifest M --out runs_v3/r34_thin_s42 --seed 42 --srec 1.0
"""
import sys
import numpy as np
import train_v3, data

target = "mask"
if "--target" in sys.argv:
    i = sys.argv.index("--target"); target = sys.argv[i + 1]; del sys.argv[i:i + 2]
if target == "tube":
    _load = data.load_deepcrack
    def load_thin(*a, **k):
        out = _load(*a, **k)
        for s in out:
            s.mask = s.tube.copy()          # thin target, also used for the validation checkpoint rule
        return out
    train_v3.load_deepcrack = load_thin
    print("v4: training on the thin centre-line tube target", flush=True)
train_v3.main()
