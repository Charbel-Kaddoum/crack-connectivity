"""Score the v7 runs on the DEVELOPMENT sets (CPU, ~1-1.5 h; add --no-ods to skip the slow oracle columns).
Run from inside crack_v3 (needs score_v4.py, metrics_x.py from v4).

    python score_v7.py --data D --manifest M

Same protocol as v4-v6: 4-view maps; each method's threshold is matched on DeepCrack VALIDATION to the
v2 Baseline FP rate and frozen in results_v7/frozen_v7.json before any test or transfer-dev map is read.
Ensembles, AdaBN and hysteresis variants get their own matched threshold from their own validation maps
(AdaBN validation maps use statistics from the validation photos themselves).
DeepCrack test, CRKWH100 and CrackLS315 are DEVELOPMENT sets. The untouched test is ext_sealed_v7/.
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
        ("Ensemble R34 (3 seeds)", "ens_r34"),
        ("R34 + DINOv2 (frozen)", "r34dino"),
        ("ConvNeXt-T U-Net", "cnxt"),
        ("Ensemble R34 + DINOv2", "ens_r34dino"),
        ("Ensemble ConvNeXt-T", "ens_cnxt"),
        ("Ensemble R34 (5 seeds)", "ens_r34x5"),
        ("Ensemble mix (R34, R34+DINOv2, ConvNeXt)", "ens_mix"),
        ("R34 + AdaBN", "r34_adabn"),
        ("R34 + DINOv2 + AdaBN", "r34dino_adabn"),
        ("ConvNeXt-T + AdaBN", "cnxt_adabn"),
        ("Ensemble R34 + AdaBN", "ens_r34_adabn"),
        ("Ensemble mix + AdaBN", "ens_mix_adabn"),
        ("Ensemble R34 + hysteresis", "hyst_ens_r34"),
        ("Ensemble mix + hysteresis", "hyst_ens_mix"),
        ("Blend ens R34 / ens SRec 0.25", "mix_r34_srec025")]
s4.ARMS = ARMS
s4.PAIRS = [("Ensemble R34 (3 seeds)", "ResNet-34 U-Net"),
            ("R34 + DINOv2 (frozen)", "ResNet-34 U-Net"),
            ("ConvNeXt-T U-Net", "ResNet-34 U-Net"),
            ("R34 + AdaBN", "ResNet-34 U-Net"),
            ("Ensemble R34 + DINOv2", "Ensemble R34 (3 seeds)"),
            ("Ensemble ConvNeXt-T", "Ensemble R34 (3 seeds)"),
            ("Ensemble R34 (5 seeds)", "Ensemble R34 (3 seeds)"),
            ("Ensemble mix (R34, R34+DINOv2, ConvNeXt)", "Ensemble R34 (3 seeds)"),
            ("Ensemble R34 + AdaBN", "Ensemble R34 (3 seeds)"),
            ("Ensemble mix + AdaBN", "Ensemble mix (R34, R34+DINOv2, ConvNeXt)"),
            ("Ensemble R34 + hysteresis", "Ensemble R34 (3 seeds)"),
            ("Ensemble mix + hysteresis", "Ensemble mix (R34, R34+DINOv2, ConvNeXt)"),
            ("Blend ens R34 / ens SRec 0.25", "Ensemble R34 (3 seeds)")]
s4.__doc__ = __doc__ + "\nOutputs" + s4.__doc__.split("Outputs", 1)[1]

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", "results_v7"]
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    s4.main()
    for f in list(out.glob("fig_v4_*")) + list(out.glob("frozen_v4.json")):
        f.replace(f.with_name(f.name.replace("v4", "v7")))
    p = out / "table_fresh.md"
    if p.exists():
        p.write_text(p.read_text(encoding="utf-8").replace(
            "Fresh datasets, never used for training or any choice.",
            "Transfer-DEVELOPMENT sets (CRKWH100, CrackLS315): never trained on, but used for choices since v4."),
            encoding="utf-8")
    print(f"v7 tables and figures in {out}. Next: select_v7.py")
