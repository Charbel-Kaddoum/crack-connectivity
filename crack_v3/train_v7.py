"""train_v3.py with a choice of network. Run from inside crack_v3. Every other argument is train_v3's
(same loss, crops, augmentation, optimiser, schedule, checkpoint rule), so the only change is the network.

    python train_v7.py --arch r34dino --data D --manifest M --out runs_v3/r34dino_s42 --seed 42
    python train_v7.py --arch cnxt    --data D --manifest M --out runs_v3/cnxt_s42 --seed 42
    python train_v7.py --arch r34     --data D --manifest M --out runs_v3/r34_s45 --seed 45   (= plain v3 R34)
"""
import json
import sys
from pathlib import Path

import models_v7                      # noqa: F401  (patches models.build before train_v3 imports it)
import models

ARCH = "r34"
if "--arch" in sys.argv:
    i = sys.argv.index("--arch"); ARCH = sys.argv[i + 1]; del sys.argv[i:i + 2]
if ARCH not in ("r34", "r34dino", "cnxt"):
    raise SystemExit(f"unknown --arch {ARCH}")
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None


def build_with_arch(cfg, pretrained=True):
    cfg["arch"] = ARCH
    if OUT is not None and (OUT / "config.json").exists():      # train_v3 wrote it just before calling build
        d = json.loads((OUT / "config.json").read_text()); d["arch"] = ARCH
        (OUT / "config.json").write_text(json.dumps(d, indent=2))
    m = models_v7.build_v7(cfg, pretrained)
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in m.parameters())
    print(f"v7 arch {ARCH}: {n_all / 1e6:.1f} M parameters, {n_train / 1e6:.1f} M trainable", flush=True)
    return m


models.build = build_with_arch
import train_v3                       # noqa: E402  (binds build_with_arch)

if __name__ == "__main__":
    train_v3.main()
    if OUT is not None:
        for f in ("config.json", "run.json"):
            p = OUT / f
            if p.exists():
                d = json.loads(p.read_text()); d["arch"] = ARCH
                p.write_text(json.dumps(d, indent=2))
