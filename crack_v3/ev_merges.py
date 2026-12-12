"""What are the "false merges"? Are they real bridges between separate cracks, or the model joining an
annotation that was drawn in pieces along one physical crack?

    python ev_merges.py --data D --manifest M [--v2 V2] [--datasets deepcrack]

For every gap-tolerant merge (a predicted piece touching 2+ reference cracks that are more than 4 px
apart, the count reported in the tables), with frozen thresholds:
    gap         shortest distance between the reference cracks the piece joins (px)
    bridge      predicted pixels of that piece that are more than 2 px from any reference crack
    darkness    how much darker the bridge pixels are than the surrounding pavement (grey levels),
                compared with how much darker the ANNOTATED cracks of the same photo are
    crack-like  bridge darkness >= 50 % of annotated-crack darkness (looks like a crack the annotator
                left out, rather than a jump across clean pavement)
Writes results_v3/evidence/merges/: merges.csv (one row per merge), merges.md, fig_merges.png/.pdf
This is a heuristic description, not ground truth: the 16 human-checked separation sites remain the
strict false-bridge test.
"""
import numpy as np
from scipy import ndimage

from common import EIGHT
from ev_common import DATASET_LABEL, Ctx, base_parser, md_table, plt_setup, save
from evaluation import write_csv


def analyse(pred, ref, grey, tol=2):
    rl, nr = ndimage.label(ref, EIGHT)
    pl, npd = ndimage.label(pred, EIGHT)
    if nr < 2 or npd == 0:
        return []
    grouped, ng = ndimage.label(ndimage.binary_dilation(ref, EIGHT, iterations=tol), EIGHT)
    gref = np.where(ref, grouped, 0)
    near_ref = ndimage.distance_transform_edt(~ref) <= tol
    ring = ndimage.binary_dilation(ref, EIGHT, iterations=6) & ~ndimage.binary_dilation(ref, EIGHT, iterations=2) & ~pred
    crack_dark = float(grey[ring].mean() - grey[ref].mean()) if ring.any() else np.nan
    out = []
    for lab, sl in enumerate(ndimage.find_objects(pl), start=1):
        comp = pl == lab
        gs = np.unique(gref[comp & ref])
        gs = gs[gs > 0]
        if len(gs) < 2:
            continue
        gaps = []
        for i, g in enumerate(gs[:-1]):
            d = ndimage.distance_transform_edt(gref != g)
            gaps.append(min(d[gref == h].min() for h in gs[i + 1:]))
        bridge = comp & ~near_ref
        local = ndimage.binary_dilation(comp, EIGHT, iterations=6) & ~ndimage.binary_dilation(comp, EIGHT, iterations=2) \
            & ~ref & ~pred
        dark = float(grey[local].mean() - grey[bridge].mean()) if bridge.any() and local.any() else np.nan
        out.append(dict(groups=len(gs), gap=float(min(gaps)), bridge_px=int(bridge.sum()), bridge_dark=dark,
                        crack_dark=crack_dark,
                        crack_like=bool(bridge.any() and not np.isnan(dark) and not np.isnan(crack_dark)
                                        and dark >= 0.5 * crack_dark)))
    return out


def main():
    p = base_parser(__doc__)
    p.set_defaults(datasets=["deepcrack"])
    a = p.parse_args()
    ctx = Ctx(a)
    out = ctx.out / "merges"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in a.datasets:
        refs = ctx.refs(ds)
        grey = {k: ctx.rgb(ds, k).astype(np.float32).mean(2) for k in refs}
        for m in ctx.usable(ds):
            for run in ctx.runs_with_maps(m, ds):
                probs = ctx.load_probs(m, run, ds)
                for k, (group, ref) in refs.items():
                    for r in analyse(ctx.mask(m, probs[k]), ref, grey[k]):
                        rows.append(dict(dataset=ds, method=m["name"], seed=ctx.seed(run), image=k, **r))
            print(f"[{ds}] {m['name']} done", flush=True)
    write_csv(out / "merges.csv", rows)

    tab = []
    for ds in a.datasets:
        for m in ctx.methods:
            rr = [r for r in rows if r["dataset"] == ds and r["method"] == m["name"]]
            seeds = len(ctx.runs_with_maps(m, ds)) or 1
            if not rr:
                tab.append([DATASET_LABEL.get(ds, ds), ctx.label(m), "0", "", "", "", ""])
                continue
            g = np.array([r["gap"] for r in rr])
            tab.append([DATASET_LABEL.get(ds, ds), ctx.label(m), f"{len(rr) / seeds:.1f}", f"{np.median(g):.1f}",
                        f"{100 * np.mean(g <= 10):.0f} %", f"{100 * np.mean(g > 25):.0f} %",
                        f"{100 * np.mean([r['crack_like'] for r in rr]):.0f} %"])
    md = md_table(["Test set", "Method", "Merges per seed", "Median gap px", "Gap <= 10 px", "Gap > 25 px",
                   "Bridge looks crack-like"], tab)
    md += ("\n\nGap = shortest distance between the two annotated pieces a predicted piece joins. 'Crack-like' = bridge "
           "pixels at least half as dark (relative to nearby pavement) as the annotated cracks in that photo. Short, "
           "dark bridges suggest the annotation is fragmented along one physical crack; long bridges over bright "
           "pavement are true false bridges. Heuristic only.\n")
    (out / "merges.md").write_text(md, encoding="utf-8")
    print(md)

    plt = plt_setup()
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.2))
    bins = np.arange(0, 62, 4)
    for m in ctx.methods:
        rr = [r for r in rows if r["method"] == m["name"] and r["dataset"] == a.datasets[0]]
        if not rr:
            continue
        seeds = len(ctx.runs_with_maps(m, a.datasets[0])) or 1
        g = np.clip([r["gap"] for r in rr], 0, 60)
        h, _ = np.histogram(g, bins)
        axs[0].step(bins[:-1], h / seeds, where="post", color=ctx.color(m), label=ctx.label(m))
        rel = [r["bridge_dark"] / r["crack_dark"] for r in rr if r["bridge_px"] and r["crack_dark"] and
               not np.isnan(r["bridge_dark"]) and not np.isnan(r["crack_dark"]) and r["crack_dark"] > 0]
        if rel:
            axs[1].hist(np.clip(rel, -1, 2), bins=np.linspace(-1, 2, 25), histtype="step", color=ctx.color(m),
                        weights=np.full(len(rel), 1 / seeds))
    axs[0].set(xlabel="gap between joined annotated pieces (px, clipped at 60)", ylabel="merges per seed",
               title=f"(a) {DATASET_LABEL.get(a.datasets[0], a.datasets[0])}: merge gap")
    axs[1].axvline(0.5, color="k", ls="--", lw=0.7)
    axs[1].set(xlabel="bridge darkness / annotated-crack darkness", ylabel="merges per seed",
               title="(b) does the bridge look like a crack?")
    axs[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, out / "fig_merges")


if __name__ == "__main__":
    main()
