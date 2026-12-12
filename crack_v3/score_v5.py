"""Score the v5 runs. Run from inside crack_v3 (needs score_v4.py, metrics_x.py from crack_v4.zip).

    set PYTHONUTF8=1   (the notebook cell does this)
    python score_v5.py --data D --manifest M

Same protocol as score_v4.py (written down before scoring): every v3-family arm is 4-view, pooled over its
seeds, threshold matched on DeepCrack VALIDATION to the v2 Baseline FP rate and frozen in
results_v5/frozen_v5.json before any test or fresh map is read. Multi-scale arms (<arm>_ms) are scored the
same way, with the threshold matched on their own multi-scale validation maps. All v5 arms are post-hoc
follow-ups (the test and fresh sets were seen before).
"""
import os, sys
os.environ.setdefault("PYTHONUTF8", "1")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import score_v4 as s4

s4.ARMS = [("ResNet-34 U-Net", "r34"),
           ("+ Skeleton Recall", "r34_srec"),
           ("R34 + multi-scale TTA", "r34_ms"),
           ("R34 + DG augmentation", "r34_dg"),
           ("R34 + DG aug + EMA", "r34_dg_ema"),
           ("R34 + DG aug + EMA + multi-scale", "r34_dg_ema_ms"),
           ("R50 + DG aug + EMA", "r50_dg_ema"),
           ("R50 + DG aug + EMA + multi-scale", "r50_dg_ema_ms"),
           ("R34 + DG aug + multi-scale", "r34_dg_ms")]
s4.PAIRS = [("R34 + multi-scale TTA", "ResNet-34 U-Net"),
            ("R34 + DG augmentation", "ResNet-34 U-Net"),
            ("R34 + DG aug + EMA", "R34 + DG augmentation"),
            ("R34 + DG aug + EMA", "ResNet-34 U-Net"),
            ("R34 + DG aug + EMA + multi-scale", "R34 + DG aug + EMA"),
            ("R50 + DG aug + EMA", "R34 + DG aug + EMA"),
            ("R50 + DG aug + EMA + multi-scale", "ResNet-34 U-Net")]
s4.__doc__ = __doc__ + "\nOutputs" + s4.__doc__.split("Outputs", 1)[1]

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", "results_v5"]
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    s4.main()
    for f in list(out.glob("fig_v4_*")) + list(out.glob("frozen_v4.json")):   # name files v5
        f.replace(f.with_name(f.name.replace("v4", "v5")))
    print(f"v5 tables and figures in {out}")
