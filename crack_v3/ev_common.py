"""Shared helpers for the evidence scripts (ev_*.py). They only READ saved files:
results_v3/frozen_v3*.json, the probability maps in runs_v3/ and <v2>/runs/, the DeepCrack
manifest and ext/index.json. Nothing is re-chosen and no test number is used to pick anything.

Which v3 model is "primary": the one in results_v3/frozen_v3_before_pretrain.json (frozen on
validation before any v3 test prediction). The external-pretraining arm (ext_r34) was added
after the DeepCrack test had been opened, so it is always labelled "post hoc".
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import closing, image_id, load_manifest, read_pair  # noqa: E402

DEFAULT_METHODS = ["v2 Baseline", "v2 soft-clDice (matched FP)", "v3 r34 4-view", "v3 ext_r34 4-view"]
ALL_DATASETS = ("deepcrack", "crkwh100", "crackls315")
DATASET_LABEL = {"deepcrack": "DeepCrack test", "validation": "DeepCrack val.",
                 "crkwh100": "CRKWH100 (fresh)", "crackls315": "CrackLS315 (fresh)"}
# Display names used in every figure legend/title (match the report's wording).
# 4-view test-time averaging is the default reported setting, so only the 1-view runs say so.
SHORT = {"v2 Baseline": "Baseline U-Net", "v2 Closing 7x7 (matched FP)": "Baseline U-Net + closing 7x7",
         "v2 soft-clDice (matched FP)": "Baseline U-Net + soft-clDice", "v3 r34": "ResNet-34 U-Net (1 view)",
         "v3 r34 4-view": "ResNet-34 U-Net", "v3 ext_r34": "ResNet-34 U-Net + external pretraining (1 view)",
         "v3 ext_r34 4-view": "ResNet-34 U-Net + external pretraining",
         "v3 r34_srec": "ResNet-34 U-Net + Skeleton Recall (1 view)",
         "v3 r34_srec 4-view": "ResNet-34 U-Net + Skeleton Recall",
         "v3 r34_srec_aff": "ResNet-34 U-Net + Skeleton Recall + affinity (1 view)",
         "v3 r34_srec_aff 4-view": "ResNet-34 U-Net + Skeleton Recall + affinity"}
BASELINE_NAME = SHORT["v2 Baseline"]
PROPOSED_NAME = SHORT["v3 r34 4-view"]
COLORS = {"v2 Baseline": "#7f7f7f", "v2 Closing 7x7 (matched FP)": "#bcbd22",
          "v2 soft-clDice (matched FP)": "#9467bd", "v3 r34": "#6baed6", "v3 r34 4-view": "#1f77b4",
          "v3 ext_r34": "#fdae6b", "v3 ext_r34 4-view": "#ff7f0e", "v3 r34_srec": "#74c476",
          "v3 r34_srec 4-view": "#2ca02c", "v3 r34_srec_aff": "#fb6a4a", "v3 r34_srec_aff 4-view": "#d62728"}


def base_parser(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="DeepCrack folder")
    p.add_argument("--manifest", type=Path, required=True, help="audited DeepCrack split JSON")
    p.add_argument("--v2", type=Path, help="crack_v2 folder (default: v2_folder stored in frozen_v3.json)")
    p.add_argument("--runs", type=Path, default=Path("runs_v3"))
    p.add_argument("--frozen", type=Path, default=Path("results_v3/frozen_v3.json"),
                   help="frozen file that lists every method and threshold (the newest one is a superset)")
    p.add_argument("--official", type=Path, default=Path("results_v3/frozen_v3_before_pretrain.json"),
                   help="frozen file whose primary is the official v3 choice")
    p.add_argument("--external", type=Path, default=Path("ext/index.json"))
    p.add_argument("--out", type=Path, default=Path("results_v3/evidence"))
    p.add_argument("--methods", nargs="*", default=DEFAULT_METHODS,
                   help="method names from frozen_v3.json, or 'all'")
    p.add_argument("--datasets", nargs="*", default=list(ALL_DATASETS))
    return p


class Ctx:
    def __init__(self, a):
        self.a = a
        self.frozen = json.loads(a.frozen.read_text())
        self.official = json.loads(a.official.read_text()) if a.official.exists() else self.frozen
        if not a.official.exists():
            print(f"WARNING: {a.official} not found; using {a.frozen} for the primary label")
        self.primary = self.official["primary"]
        self.v2 = Path(a.v2) if a.v2 else Path(self.frozen["v2_folder"])
        self.runs = Path(a.runs)
        by_name = {m["name"]: m for m in self.frozen["methods"]}
        for m in self.official["methods"]:  # same method must have the same threshold in both files
            if m["name"] in by_name and abs(by_name[m["name"]]["threshold"] - m["threshold"]) > 1e-9:
                print(f"WARNING: threshold of {m['name']} differs between frozen files; using {a.frozen}")
        names = list(by_name) if a.methods == ["all"] else a.methods
        missing = [n for n in names if n not in by_name]
        if missing:
            raise SystemExit(f"Not in {a.frozen}: {missing}. Available: {list(by_name)}")
        self.methods = [by_name[n] for n in names]
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self._refs, self._items = {}, {}

    # ------------------------------------------------------------------ labels
    def label(self, m):
        name = m["name"] if isinstance(m, dict) else m
        s = SHORT.get(name, name)
        return s  # no "(primary)" / "*" markers: the caption says which run is post hoc

    @staticmethod
    def color(m):
        return COLORS.get(m["name"] if isinstance(m, dict) else m, "#444444")

    # ------------------------------------------------------------------ files
    def run_dir(self, m, run):
        return self.v2 / "runs" / run if m["family"] == "v2" else self.runs / run

    @staticmethod
    def tag(dataset):
        return {"deepcrack": "test", "validation": "validation"}.get(dataset, f"fresh_{dataset}")

    def probs_path(self, m, run, dataset):
        return self.run_dir(m, run) / f"probs_{self.tag(dataset)}{m.get('view', '')}.npz"

    def runs_with_maps(self, m, dataset):
        return [r for r in m["runs"] if self.probs_path(m, r, dataset).exists()]

    def load_probs(self, m, run, dataset):
        with np.load(self.probs_path(m, run, dataset)) as z:
            return {k: z[k] for k in z.files}

    @staticmethod
    def mask(m, q):
        return closing(q.astype(np.float32) / 255.0 >= m["threshold"] - 1e-9, m.get("kernel", 0))

    @staticmethod
    def seed(run):
        return int(run.rsplit("_s", 1)[1])

    # ------------------------------------------------------------------ images
    def items(self, dataset):
        """[(key, root, record)] for a dataset; [] if it is not available."""
        if dataset in self._items:
            return self._items[dataset]
        if dataset in ("deepcrack", "validation"):
            rows = load_manifest(self.a.manifest)["test" if dataset == "deepcrack" else "validation"]
            out = [(image_id(r), self.a.data, r) for r in rows]
        else:
            if not self.a.external.exists():
                out = []
            else:
                idx = json.loads(self.a.external.read_text())
                out = [(f"{dataset}__{Path(r['image']).name}", idx["root"], r) for r in idx["records"]
                       if r["dataset"] == dataset and r["split"] == "test" and not r.get("excluded")]
        self._items[dataset] = out
        return out

    def refs(self, dataset):
        """{key: (group, ref_mask)} (cached)."""
        if dataset not in self._refs:
            out = {}
            for key, root, r in self.items(dataset):
                _, ref = read_pair(root, r)
                out[key] = (str(r["group"]), ref)
            self._refs[dataset] = out
        return self._refs[dataset]

    def rgb(self, dataset, key):
        for k, root, r in self.items(dataset):
            if k == key:
                return read_pair(root, r)[0]
        raise KeyError(key)

    def usable(self, dataset):
        """Methods that have maps for this dataset (prints what is skipped)."""
        if not self.items(dataset):
            print(f"[{dataset}] no images found, skipping")
            return []
        ok = []
        for m in self.methods:
            if self.runs_with_maps(m, dataset):
                ok.append(m)
            else:
                print(f"[{dataset}] no maps for {m['name']} (expected e.g. {self.probs_path(m, m['runs'][0], dataset)})")
        return ok


def fmt(v, scale=100, digits=1):
    v = np.asarray(v, float) * scale
    if len(v) > 1:
        return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"
    return f"{v.mean():.{digits}f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def group_bootstrap(diff, groups, draws=10000, seed=2026):
    """Mean difference and 95% interval, resampling filename groups (same as evaluate_v3_test)."""
    diff, groups = np.asarray(diff, float), np.asarray(groups)
    uniq = np.unique(groups)
    sums = np.array([diff[groups == g].sum() for g in uniq])
    counts = np.array([(groups == g).sum() for g in uniq])
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(draws, len(uniq)))
    stats = sums[idx].sum(1) / counts[idx].sum(1)
    return float(diff.mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150, "savefig.dpi": 300,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def save(fig, base):
    base = Path(base)
    for ext in ("png", "pdf"):
        fig.savefig(base.with_suffix("." + ext), bbox_inches="tight")
    print(f"wrote {base}.png/.pdf")
