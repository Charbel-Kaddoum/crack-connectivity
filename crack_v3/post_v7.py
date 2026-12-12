"""Inference-time tools for v7: AdaBN, hysteresis maps, ensembles, and 'recipes' that rebuild any v7 map
from checkpoints (used by score_sealed_v7.py so the sealed set is predicted exactly like the dev sets).

AdaBN (Li et al. 2016, "Revisiting batch normalization for practical domain adaptation"):
  re-estimate every BatchNorm layer's running mean/variance on the UNLABELLED photos of the set being
  predicted, then predict that set with the re-estimated statistics. No labels, no gradient, no weight
  changes. Each evaluation set (DeepCrack validation, DeepCrack test, CRKWH100, CrackLS315, the sealed
  set) gets its own statistics. Motivation: CrackLS315 (laser-lit, grey) and CRKWH100 have very different
  intensity statistics from DeepCrack, and v3-v6 show the main transfer error is missed faint cracks
  (recall 32-58% at 72-86% precision), the typical symptom of feature-statistics shift.

Hysteresis map: H = greyscale morphological reconstruction (8-connected) of q under min(2q, 255).
  Thresholding H at t gives EXACTLY hysteresis thresholding with high = t and low = t/2 (a pixel is kept
  if it is >= t/2 and 8-connected through pixels >= t/2 to a pixel >= t). Storing H as an ordinary map
  lets the unchanged equal-FP threshold rule pick t on validation. In the v4 sandbox, hysteresis was the
  best gap-filling post-process (+11 continuous paths, +0.6 Dice).
"""
import json
from pathlib import Path

import numpy as np

RUNS = Path("runs_v3")


def npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- AdaBN
def adapt_bn(model, rgbs, device, max_images=400):
    """Reset and re-estimate all BatchNorm running stats on these photos (cumulative average)."""
    import torch
    from data import to_tensor
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    model.eval()
    for m in bns:
        m.train()
    amp = device.type == "cuda"
    with torch.no_grad():
        for rgb in rgbs[:max_images]:
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                model(to_tensor(rgb).to(device))
    model.eval()
    return len(bns)


def predict_tag(model, pics, device, adabn):
    from predict_v3 import predict_maps
    if adabn:
        adapt_bn(model, [p[1] for p in pics], device)
    return predict_maps(model, pics, device, True)


# --------------------------------------------------------------------------- hysteresis
def hyst_map(q):
    from skimage.morphology import reconstruction
    q = q.astype(np.float32)
    h = reconstruction(q, np.minimum(2 * q, 255), method="dilation", footprint=np.ones((3, 3)))
    return np.round(h).clip(0, 255).astype(np.uint8)


def hysteresis_run(name, src, log=print):
    out = RUNS / name; out.mkdir(exist_ok=True)
    se, po = RUNS / src / "ENSEMBLE.json", out / "POST.json"
    if po.exists() and se.exists() and se.stat().st_mtime > po.stat().st_mtime:   # source was rebuilt
        for f in out.glob("probs_*.npz"):
            f.unlink()
    tags = [f.name[len("probs_"):-len("_tta.npz")] for f in (RUNS / src).glob("probs_*_tta.npz")]
    for tag in sorted(tags):
        f = out / f"probs_{tag}_tta.npz"
        if f.exists():
            continue
        np.savez_compressed(f, **{k: hyst_map(v) for k, v in npz(RUNS / src / f"probs_{tag}_tta.npz").items()})
    (out / "POST.json").write_text(json.dumps(dict(op="hysteresis", of=src, low_ratio=0.5, connectivity=8,
                                                   tags=sorted(tags)), indent=1))
    log(f"hysteresis {name} <- {src}: sets {sorted(tags)}")


# --------------------------------------------------------------------------- ensembles
def tags_of(run):
    return {f.name[len("probs_"):-len("_tta.npz")] for f in (RUNS / run).glob("probs_*_tta.npz")}


def mean_maps(maps, weights):
    return {k: np.round(sum(w * m[k].astype(np.float32) for w, m in zip(weights, maps))).clip(0, 255).astype(np.uint8)
            for k in maps[0]}


def ensemble(name, groups, log=print):
    """groups: list of lists of runs. Each group (architecture) gets equal total weight, split equally
    among its finished members. Maps are averaged BEFORE any threshold."""
    groups = [[m for m in g if (RUNS / m / "probs_validation_tta.npz").exists()] for g in groups]
    groups = [g for g in groups if g]
    members, weights = [], []
    for g in groups:
        for m in g:
            members.append(m); weights.append(1.0 / len(groups) / len(g))
    if len(members) < 2:
        log(f"ensemble {name}: fewer than 2 finished members, skipped"); return False
    out = RUNS / name; out.mkdir(exist_ok=True)
    tags = set.intersection(*(tags_of(m) for m in members))
    old = out / "ENSEMBLE.json"
    if old.exists() and json.loads(old.read_text())["members"] != members:   # membership changed: rebuild
        for f in out.glob("probs_*.npz"):
            f.unlink()
    for tag in sorted(tags):
        f = out / f"probs_{tag}_tta.npz"
        if not f.exists():
            np.savez_compressed(f, **mean_maps([npz(RUNS / m / f"probs_{tag}_tta.npz") for m in members], weights))
    old.write_text(json.dumps(dict(members=members, weights=weights, tags=sorted(tags),
                                   rule="pixel-wise weighted mean of 4-view probability maps"), indent=1))
    log(f"ensemble {name}: {len(members)} members, sets {sorted(tags)}")
    return True


# --------------------------------------------------------------------------- recipes
def recipe(run, runs=RUNS):
    """How to rebuild this run's maps from checkpoints."""
    d = Path(runs) / run
    if (d / "ENSEMBLE.json").exists():
        e = json.loads((d / "ENSEMBLE.json").read_text())
        return dict(op="mean", members=[recipe(m, runs) for m in e["members"]], weights=e["weights"])
    if (d / "POST.json").exists():
        e = json.loads((d / "POST.json").read_text())
        return dict(op="hysteresis", of=recipe(e["of"], runs))
    if (d / "ADABN.json").exists():
        e = json.loads((d / "ADABN.json").read_text())
        return dict(op="model", run=e["source"], adabn=True)
    if (d / "best_model.pt").exists():
        return dict(op="model", run=run, adabn=False)
    raise FileNotFoundError(f"cannot rebuild {run}: no checkpoint, ENSEMBLE.json, POST.json or ADABN.json")


def recipe_models(r):
    if r["op"] == "model":
        return {(r["run"], r["adabn"])}
    if r["op"] == "hysteresis":
        return recipe_models(r["of"])
    return set().union(*(recipe_models(m) for m in r["members"]))


def evaluate_recipe(r, model_maps):
    """model_maps: {(run, adabn): {key: uint8 map}} for one dataset."""
    if r["op"] == "model":
        return model_maps[(r["run"], r["adabn"])]
    if r["op"] == "hysteresis":
        return {k: hyst_map(v) for k, v in evaluate_recipe(r["of"], model_maps).items()}
    return mean_maps([evaluate_recipe(m, model_maps) for m in r["members"]], r["weights"])
