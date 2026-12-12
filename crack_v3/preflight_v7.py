"""Check the laptop before the overnight chain (GPU, ~3 min). Run from inside crack_v3.

    python preflight_v7.py

  * CUDA build of PyTorch present
  * DINOv2 ViT-B/14 code + weights downloaded into the torch hub cache (needed once, ~350 MB)
  * each network: 20 training steps (batch 8, 352 px crops, mixed precision) -> seconds per step and peak
    GPU memory, then a full-size 544 x 384 and a 1024 x 768 prediction (sealed images are 1024 px)
  * writes runs_v3/preflight_v7.json with estimated minutes per run, which run_v7.py uses for its budget
"""
import json, sys, time
from pathlib import Path

import torch
import models_v7
from losses import objective

if not torch.cuda.is_available() and "--allow-cpu" not in sys.argv:
    raise SystemExit("No CUDA in this Python. Run this from the notebook cell (it uses sys.executable).")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp = dev.type == "cuda"
smoke = "--smoke" in sys.argv
B, C, N = (2, 128, 3) if smoke else (8, 352, 20)
out = {"gpu": torch.cuda.get_device_name(0) if amp else "cpu", "torch": torch.__version__, "sec_per_step": {},
       "peak_gb": {}, "est_minutes": {}}
torch.backends.cudnn.benchmark = True
for arch in ("r34", "r34dino", "cnxt"):
    cfg = dict(arch=arch, srec_weight=0, aff_weight=0, cl_weight=0)
    t = time.time()
    try:
        model = models_v7.build_v7(cfg, pretrained=not smoke).to(dev).train()
    except Exception as e:
        print(f"{arch}: could not build ({e!r}).", flush=True)
        if arch == "r34dino":
            print("  DINOv2 download failed. Check the internet connection, or download the dinov2 repo and set "
                  "DINO_REPO to it. run_v7 will log a failure for r34dino runs and continue with the others.")
        continue
    print(f"{arch}: built in {time.time() - t:.0f}s "
          f"({sum(p.numel() for p in model.parameters()) / 1e6:.1f} M params, "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f} M trainable)", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if amp:
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    batch = dict(image=torch.rand(B, 3, C, C, device=dev), mask=(torch.rand(B, 1, C, C, device=dev) > 0.97).float(),
                 tube=torch.zeros(B, 1, C, C, device=dev))
    times = []
    for i in range(N):
        t = time.time()
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            o = model(batch["image"])
        loss, _ = objective(o, batch, cfg)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if amp:
            torch.cuda.synchronize()
        times.append(time.time() - t)
    sps = sum(times[N // 4:]) / len(times[N // 4:])
    model.eval()
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
        for (h, w) in ((384, 544), (768, 1024)) if not smoke else ((64, 96),):
            t = time.time(); model(torch.rand(1, 3, h, w, device=dev))
            if amp:
                torch.cuda.synchronize()
            print(f"  predict {w}x{h}: {1000 * (time.time() - t):.0f} ms", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1e9 if amp else 0.0
    out["sec_per_step"][arch], out["peak_gb"][arch] = round(sps, 4), round(peak, 2)
    print(f"  train step: {sps:.3f} s, peak GPU memory {peak:.2f} GB", flush=True)
    del model, opt
    if amp:
        torch.cuda.empty_cache()

# A full plain-R34 run measured 37 min on this laptop (28 min training + maps, v3/v6 logs). Data loading and
# augmentation are the same for every network, so only the difference in step time is added.
base = out["sec_per_step"].get("r34")
for arch, sps in out["sec_per_step"].items():
    if base is not None:
        extra = 4000 * max(0.0, sps - base) / 60
        maps = 9 * (1.6 if arch == "r34dino" else 1.0)
        out["est_minutes"][arch] = round(28 + extra + 2 * maps, 1)     # training + maps + AdaBN maps
if not smoke:
    Path("runs_v3").mkdir(exist_ok=True)
    Path("runs_v3/preflight_v7.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
total = sum(out["est_minutes"].get(a, 0) * n for a, n in (("r34dino", 3), ("cnxt", 3), ("r34", 2)))
print(f"Estimated chain: {total / 60:.1f} h for all 8 runs (+ ~15 min of maps/ensembles). "
      "run_v7 skips the extra R34 seeds first if the budget runs out.")
if out["peak_gb"].get("r34dino", 0) > 7.6:
    print("WARNING: R34+DINO is close to 8 GB. If a run fails with 'out of memory', set "
          "os.environ['DINO_NAME'] = 'dinov2_vits14_reg' in the setup cell and re-run.")
