"""Interpretability: effective receptive field (ERF) and input-gradient saliency, v2 vs v3.

    python ev_erf.py --data D --manifest M [--v2 V2] [--points 24]

Question it answers: does the v3 network really use more image context than the 117k-parameter v2
U-Net (the reason given for the architecture change), and what does each look at when it decides
that a pixel is a crack?
  * ERF: gradient of the output logit at one pixel with respect to the input photo (|grad| summed
    over colour channels), averaged over --points crack pixels from DeepCrack VALIDATION photos and
    aligned at the pixel. Reported as the radius holding 50 % / 90 % of the gradient mass.
  * Saliency examples: for 3 validation photos, the gradient of the summed crack logit inside a
    41 x 41 window centred on an annotated crack pixel (SmoothGrad, 8 noisy copies).
Uses best_model.pt of v2 baseline_s42 and v3 r34_s42 (CPU is fine: about 1-3 min).
Writes results_v3/evidence/erf/: fig_erf.png/.pdf, fig_saliency.png/.pdf, erf.md, erf.json
Validation photos only; no test image is used.
"""
import json

import numpy as np
import torch

from common import build_model as build_v2, load_manifest, read_pair
from data import to_tensor
from ev_common import Ctx, base_parser, md_table, plt_setup, save
from models import load_run


def logits_fn(model, v3):
    def f(x):
        y = model(x)
        return y["logits"] if v3 else y
    return f


def erf_map(f, x, y0, x0):
    x = x.clone().requires_grad_(True)
    out = f(x)
    out[0, 0, y0, x0].backward()
    return x.grad[0].abs().sum(0).numpy()


def radial(g, cy, cx, rmax):
    yy, xx = np.indices(g.shape)
    r = np.hypot(yy - cy, xx - cx)
    tot = g.sum()
    res = {}
    for q in (0.5, 0.9):
        for rad in range(1, rmax):
            if g[r <= rad].sum() >= q * tot:
                res[q] = rad
                break
        else:
            res[q] = rmax
    return res


def main():
    p = base_parser(__doc__)
    p.add_argument("--points", type=int, default=24)
    p.add_argument("--half", type=int, default=96, help="half size of the aligned ERF window (px)")
    a = p.parse_args()
    ctx = Ctx(a)
    out = ctx.out / "erf"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    v2 = build_v2()
    v2_run = ctx.v2 / "runs" / "baseline_s42"
    v2.load_state_dict(torch.load(v2_run / "best_model.pt", map_location="cpu", weights_only=True))
    v2.eval()
    v3, _ = load_run(ctx.runs / "r34_s42", "cpu")
    models = {"Baseline U-Net (0.12 M params)": (logits_fn(v2, False), "#7f7f7f"),
              "ResNet-34 U-Net (24.5 M params)": (logits_fn(v3, True), "#1f77b4")}

    rows = load_manifest(a.manifest)["validation"]
    H = a.half
    pts = []
    for i in rng.permutation(len(rows)):
        rgb, ref = read_pair(a.data, rows[i])
        ys, xs = np.nonzero(ref[H:-H, H:-H])
        if len(ys) == 0:
            continue
        j = rng.integers(len(ys))
        pts.append((rows[i], rgb, ref, ys[j] + H, xs[j] + H))
        if len(pts) >= a.points:
            break
    print(f"{len(pts)} crack pixels from {len(pts)} validation photos", flush=True)

    erf, stats = {}, {}
    for name, (f, _) in models.items():
        acc = np.zeros((2 * H + 1, 2 * H + 1))
        radii = []
        for k, (_, rgb, _, cy, cx) in enumerate(pts):
            g = erf_map(f, to_tensor(rgb), cy, cx)
            win = g[cy - H:cy + H + 1, cx - H:cx + H + 1]
            win = win / max(win.sum(), 1e-12)
            acc += win
            radii.append(radial(win, H, H, H))
        erf[name] = acc / len(pts)
        r50 = np.array([r[0.5] for r in radii])
        r90 = np.array([r[0.9] for r in radii])
        stats[name] = dict(r50_mean=float(r50.mean()), r50_sd=float(r50.std()), r90_mean=float(r90.mean()),
                           r90_sd=float(r90.std()), points=len(pts))
        print(f"{name}: 50% of gradient within {r50.mean():.1f} px, 90% within {r90.mean():.1f} px", flush=True)
    json.dump(stats, open(out / "erf.json", "w"), indent=2)
    md = md_table(["Model", "Radius with 50 % of gradient (px)", "Radius with 90 % (px)", "Crack pixels"],
                  [[n, f"{s['r50_mean']:.1f} ± {s['r50_sd']:.1f}", f"{s['r90_mean']:.1f} ± {s['r90_sd']:.1f}"
                    + (" (window limit)" if s['r90_mean'] >= H - 1 else ""), s["points"]] for n, s in stats.items()])

    md += (f"\n\nEffective receptive field: |d logit(pixel) / d input| on DeepCrack validation crack pixels, window "
           f"{2 * H + 1} px. Larger radius = the decision uses more surrounding context.\n")
    (out / "erf.md").write_text(md, encoding="utf-8")
    print(md)

    plt = plt_setup()
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3))
    for ax, (name, (_, col)) in zip(axs[:2], models.items()):
        e = erf[name]
        ax.imshow(np.log10(e / e.max() + 1e-6), cmap="inferno", vmin=-4, vmax=0,
                  extent=(-H, H, H, -H))
        ax.set(title=f"{name}\nr50={stats[name]['r50_mean']:.0f} px, r90={stats[name]['r90_mean']:.0f} px",
               xlabel="px", ylabel="px")
    yy, xx = np.indices(erf[next(iter(erf))].shape)
    rr = np.hypot(yy - H, xx - H).astype(int)
    for name, (_, col) in models.items():
        e = erf[name]
        prof = np.bincount(rr.ravel(), e.ravel()) / np.bincount(rr.ravel())
        cum = np.cumsum(np.bincount(rr.ravel(), e.ravel()))
        axs[2].plot(np.arange(len(cum)), cum / cum[-1], color=col, label=name)
    axs[2].set(xlabel="distance from the pixel (px)", ylabel="cumulative share of gradient", xlim=(0, H),
               title="How far each model looks")
    axs[2].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, out / "fig_erf")

    # ---------------------------------------------------------------- saliency examples
    ex = pts[:3]
    fig, axs = plt.subplots(len(ex), 3, figsize=(7.16, 7.16 / 3 * 384 / 544 * len(ex) + 0.3), squeeze=False)
    for i, (rec, rgb, ref, cy, cx) in enumerate(ex):
        axs[i, 0].imshow(rgb)
        axs[i, 0].add_patch(__import__("matplotlib").patches.Rectangle((cx - 20, cy - 20), 41, 41, fill=False,
                                                                       ec="#00ff66", lw=1))
        for j, (name, (f, _)) in enumerate(models.items()):
            acc = 0
            for s in range(8):
                x = to_tensor(rgb)
                x = (x + 0.03 * torch.randn_like(x)).clamp(0, 1).requires_grad_(True)
                o = f(x)[0, 0, cy - 20:cy + 21, cx - 20:cx + 21].sum()
                o.backward()
                acc = acc + x.grad[0].abs().sum(0).numpy()
            sal = acc / acc.max()
            axs[i, j + 1].imshow(rgb.mean(2), cmap="gray", alpha=1.0)
            axs[i, j + 1].imshow(sal ** 0.5, cmap="inferno", alpha=0.65)
            axs[i, j + 1].add_patch(__import__("matplotlib").patches.Rectangle((cx - 20, cy - 20), 41, 41, fill=False,
                                                                               ec="#00ff66", lw=0.8))
            if i == 0:
                axs[i, j + 1].set_title(f"saliency: {name}", fontsize=7)
        if i == 0:
            axs[i, 0].set_title("validation photo (green = explained window)", fontsize=7)
        for ax in axs[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    save(fig, out / "fig_saliency")


if __name__ == "__main__":
    main()
