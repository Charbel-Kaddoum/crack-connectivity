"""Score the two frozen U-Nets and the 3x3 closing comparator on DeepCrack."""
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
from scipy import ndimage

PROJECT = Path(r"C:\Users\Admin\Desktop\Applied ML\Project")
MODEL_DIR = PROJECT / "Model Development"
DATA = PROJECT / "Data Collection and Preprocessing" / "DeepCrack-master" / "dataset" / "DeepCrack"
SITES = MODEL_DIR / "qualitative_test_review" / "reference_scoring_sites.csv"
RUNS = {"Baseline": "baseline_20261116_113522_394469",
        "Soft-clDice": "soft_cldice_20261116_114647_566803"}
METHODS = ("Baseline", "Closing 3x3", "Soft-clDice")
THRESHOLD = 0.70
EIGHT = np.ones((3, 3), dtype=bool)


def load_network(checkpoint_path, device):
    import torch
    from torch import nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
                             nn.Conv2d(b, b, 3, padding=1), nn.ReLU())

    class CompactUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = block(3, 16)
            self.enc2 = block(16, 32)
            self.pool = nn.MaxPool2d(2)
            self.center = block(32, 64)
            self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec2 = block(64, 32)
            self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.dec1 = block(32, 16)
            self.out = nn.Conv2d(16, 1, 1)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            center = self.center(self.pool(e2))
            d2 = self.dec2(torch.cat((self.up2(center), e2), dim=1))
            return self.out(self.dec1(torch.cat((self.up1(d2), e1), dim=1)))

    saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
    assert saved["epoch"] == 29 and saved["split_manifest"] == "split_manifest_seed42_audited.json"
    model = CompactUNet().to(device)
    model.load_state_dict(saved["model_state_dict"])
    return model.eval()


def ratio(num, den):
    return float(num / den) if den else 0.0


def image_metrics(pred, ref, pred_skel, ref_skel, ref_labels, nref):
    # Same per-image overlap and centerline conventions as validation.
    tp = np.count_nonzero(pred & ref)
    npred, ntrue = np.count_nonzero(pred), np.count_nonzero(ref)
    cp = ratio(np.count_nonzero(pred_skel & ref), np.count_nonzero(pred_skel))
    cr = ratio(np.count_nonzero(ref_skel & pred), np.count_nonzero(ref_skel))
    # Count distinct predicted 8-connected components overlapping each reference component.
    pred_labels, nparts = ndimage.label(pred, EIGHT)
    both = (ref_labels > 0) & (pred_labels > 0)
    codes = ref_labels[both].astype(np.int64) * (nparts + 1) + pred_labels[both]
    touched = np.unique(codes) // (nparts + 1)
    hits = np.bincount(touched, minlength=nref + 1)[1:]
    return dict(dice=ratio(2*tp, npred+ntrue), iou=ratio(tp, npred+ntrue-tp),
                precision=ratio(tp,npred), recall=ratio(tp,ntrue),
                cl_precision=cp, cl_recall=cr, cldice=ratio(2*cp*cr,cp+cr),
                reference_components=nref, missed_components=int(sum(hits == 0)),
                fragmented_components=int(sum(hits >= 2)))


def score_site(crop, site):
    x0, y0, radius = site["x0"], site["y0"], site["anchor_radius"]
    yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    labels, _ = ndimage.label(crop, EIGHT)
    def at(x, y):
        disk = (xx - (x-x0))**2 + (yy - (y-y0))**2 <= radius**2
        return set(labels[disk]) - {0}
    a, b = at(site["ax"], site["ay"]), at(site["bx"], site["by"])
    connected = bool(a & b)
    if site["kind"] == "continuity":
        if not a or not b:
            outcome = "endpoint_miss"
        else:
            outcome = "continuous" if connected else "broken"
    elif connected:
        outcome = "false_bridge"
    else:
        outcome = "both_detected_separate" if a and b else "endpoint_miss"
    return dict(anchor_a_detected=bool(a), anchor_b_detected=bool(b), outcome=outcome)


def load_sites():
    with SITES.open(encoding="utf-8-sig", newline="") as f:
        sites = [r for r in csv.DictReader(f) if r["eligible"].lower() == "true"]
    assert Counter(r["kind"] for r in sites) == {"continuity":12, "false_bridge":2}
    by_image = defaultdict(list)
    for r in sites:
        for key in ("ax","ay","bx","by","x0","x1","y0","y1","anchor_radius"):
            r[key] = int(r[key])
        by_image[r["image"]].append(r)
    return by_image


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preview(path, rgb, ref, predictions, site, outcomes):
    import matplotlib.pyplot as plt
    sl = np.s_[site["y0"]:site["y1"], site["x0"]:site["x1"]]
    fig, axes = plt.subplots(1,5,figsize=(13,3.5))
    panels = [("Photo",rgb[sl]), ("Reference",ref[sl])]
    panels += [(name + "\n" + outcomes[name].replace("_", " "), predictions[name][sl]) for name in METHODS]
    for ax,(title,arr) in zip(axes,panels):
        if arr.ndim == 3:
            ax.imshow(arr)
        else:
            ax.imshow(arr,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        for prefix,color in (("a","cyan"),("b","orange")):
            x,y=site[prefix+"x"]-site["x0"],site[prefix+"y"]-site["y0"]
            ax.add_patch(plt.Circle((x,y),site["anchor_radius"],fill=False,color=color,linewidth=1))
        ax.set_title(title,fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{site['image']}  |  {site['kind']}  |  A in cyan, B in orange")
    fig.tight_layout()
    fig.savefig(path,dpi=125,bbox_inches="tight")
    plt.close(fig)


def main():
    import torch
    import cv2
    from skimage.morphology import skeletonize

    audited = json.loads((MODEL_DIR / "split_manifest_seed42_audited.json").read_text(encoding="utf-8"))
    records = audited["test"]
    assert len(records) == len({r["image"] for r in records}) == 237
    sites = load_sites()
    assert set(sites) <= {r["image"] for r in records}
    device = torch.device("cuda")
    nets = {k:load_network(MODEL_DIR/"runs"/v/"best_model.pt",device) for k,v in RUNS.items()}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    out = MODEL_DIR/"test_results"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    rows, events = [], []
    print("GPU:",torch.cuda.get_device_name(device),flush=True)
    with torch.inference_mode():
        for i,r in enumerate(records,1):
            with Image.open(DATA/r["image"]) as im:
                rgb = np.array(im.convert("RGB"))
            with Image.open(DATA/r["mask"]) as im:
                ref = np.array(im.convert("L")) == 255
            assert rgb.shape[:2] == ref.shape
            x = torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0).to(device,dtype=torch.float32)/255
            pred = {k:(net(x).sigmoid()[0,0] >= THRESHOLD).cpu().numpy() for k,net in nets.items()}
            pred["Closing 3x3"] = cv2.morphologyEx(pred["Baseline"].astype("uint8"),cv2.MORPH_CLOSE,kernel).astype(bool)
            ref_labels,nref = ndimage.label(ref,EIGHT)
            ref_skel = skeletonize(ref)
            for name in METHODS:
                metrics = image_metrics(pred[name],ref,skeletonize(pred[name]),ref_skel,ref_labels,nref)
                rows.append(dict(image=r["image"],group=r["group"],method=name,**metrics))
            for site in sites.get(r["image"],[]):
                sl = np.s_[site["y0"]:site["y1"],site["x0"]:site["x1"]]
                ax,ay,bx,by = (site[k] for k in ("ax","ay","bx","by"))
                assert ref[ay,ax] and ref[by,bx]
                if site["kind"] == "continuity":
                    lab,_ = ndimage.label(ref[sl],EIGHT)
                    assert lab[ay-site["y0"],ax-site["x0"]] == lab[by-site["y0"],bx-site["x0"]]
                else:
                    assert ref_labels[ay,ax] != ref_labels[by,bx]
                outcomes = {}
                for name in METHODS:
                    outcome = score_site(pred[name][sl],site)
                    outcomes[name] = outcome["outcome"]
                    events.append(dict(image=r["image"],group=r["group"],kind=site["kind"],method=name,**outcome))
                preview(out/(Path(r["image"]).stem+"_"+site["kind"]+".png"),rgb,ref,pred,site,outcomes)
            if i % 50 == 0:
                print(f"Scored {i}/237 images",flush=True)

    assert len(rows) == 711 and len(events) == 42
    write_csv(out/"per_image.csv",rows)
    write_csv(out/"scored_sites.csv",events)
    summaries = []
    for name in METHODS:
        group = [r for r in rows if r["method"] == name]
        totals = {k:sum(r[k] for r in group) for k in ("reference_components","missed_components","fragmented_components")}
        means = {k:float(np.mean([r[k] for r in group])) for k in ("dice","iou","precision","recall","cl_precision","cl_recall","cldice")}
        summaries.append(dict(method=name,images=len(group),**means,**totals))
        print(f"{name:12s} | Dice {means['dice']:.4f} | clDice {means['cldice']:.4f}")
        for kind in ("continuity","false_bridge"):
            print(" ",kind,dict(Counter(r["outcome"] for r in events if r["method"]==name and r["kind"]==kind)))
    write_csv(out/"summary.csv",summaries)
    (out/"settings.json").write_text(json.dumps(dict(runs=RUNS,threshold=THRESHOLD,epoch=29,
        closing="OpenCV 3x3 ellipse",connectivity=8,average="equal weight per image; undefined ratios = 0",
        fragmentation="reference component overlaps two or more separate prediction components",
        empty_reference_images=sum(r["reference_components"]==0 for r in rows if r["method"]=="Baseline")),indent=2))
    bundle = out/"deepcrack_test_results.zip"
    with ZipFile(bundle,"w",compression=ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p != bundle:
                z.write(p,p.name)
        z.write(SITES,SITES.name)
    print("Results to upload:",bundle)

if __name__ == "__main__":
    main()
