"""Score the v6 runs on the DEVELOPMENT sets. Run from inside crack_v3 (needs score_v4.py, metrics_x.py).

    python score_v6.py --data D --manifest M

Same protocol as score_v4/score_v5: 4-view maps, pooled over seeds, threshold matched on DeepCrack
VALIDATION to the v2 Baseline FP rate and frozen in results_v6/frozen_v6.json before any test or
transfer-dev map is read. Ensembles (ens_*, blend_*) are one "seed" each and get their own matched
threshold from their own ensembled validation maps.

From v6 on, DeepCrack test, CRKWH100 and CrackLS315 are DEVELOPMENT sets (they have steered the
project since v4). The untouched test is the sealed set in ext_sealed/, scored once by score_sealed.py.
"""
import os, sys
os.environ.setdefault("PYTHONUTF8", "1")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import score_v4 as s4

ARMS = [("ResNet-34 U-Net", "r34"),
        ("R34 + DG augmentation", "r34_dg"),
        ("R34 + Skeleton Recall 1.0", "r34_srec"),
        ("Ensemble R34 (3 seeds)", "ens_r34"),
        ("Ensemble R34 + DG (3 seeds)", "ens_r34_dg"),
        ("Blend alpha 0.75 (R34 weight)", "blend_a075"),
        ("Blend alpha 0.50", "blend_a050"),
        ("Blend alpha 0.25", "blend_a025"),
        ("R34 + hard sampling", "r34_hard"),
        ("R34 + Skeleton Recall 0.25", "r34_srec025"),
        ("Ensemble R34 + hard (3 seeds)", "ens_r34_hard"),
        ("Ensemble R34 + SRec 0.25 (3 seeds)", "ens_r34_srec025")]
s4.ARMS = ARMS
s4.PAIRS = [("Ensemble R34 (3 seeds)", "ResNet-34 U-Net"),
            ("Ensemble R34 + DG (3 seeds)", "R34 + DG augmentation"),
            ("Blend alpha 0.50", "Ensemble R34 (3 seeds)"),
            ("R34 + hard sampling", "ResNet-34 U-Net"),
            ("R34 + Skeleton Recall 0.25", "ResNet-34 U-Net"),
            ("R34 + Skeleton Recall 0.25", "R34 + Skeleton Recall 1.0"),
            ("Ensemble R34 + hard (3 seeds)", "Ensemble R34 (3 seeds)"),
            ("Ensemble R34 + SRec 0.25 (3 seeds)", "Ensemble R34 (3 seeds)")]
s4.__doc__ = __doc__ + "\nOutputs" + s4.__doc__.split("Outputs", 1)[1]

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", "results_v6"]
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    s4.main()
    for f in list(out.glob("fig_v4_*")) + list(out.glob("frozen_v4.json")):
        f.replace(f.with_name(f.name.replace("v4", "v6")))
    for f in ("table_fresh.md",):                           # say what these sets are now
        p = out / f
        if p.exists():
            p.write_text(p.read_text(encoding="utf-8").replace(
                "Fresh datasets, never used for training or any choice.",
                "Transfer-DEVELOPMENT sets (CRKWH100, CrackLS315): never trained on, but they have guided choices "
                "since v4, so they are no longer untouched tests."), encoding="utf-8")
    print(f"v6 tables and figures in {out}. Next: select_final.py")
