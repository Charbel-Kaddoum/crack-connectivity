"""v3 network: U-Net with an ImageNet-pretrained ResNet encoder and a full-resolution stem.

Why this design
  * The v2 CompactUNet (117k parameters, trained from scratch, 2 pooling levels) sees about
    a 40 px neighbourhood. Faint or interrupted crack pieces need wider context, which is
    exactly where the earlier frozen-ResNet "spatial correction" gained +3.2 Dice points.
    Here the pretrained encoder is trained end-to-end instead of frozen.
  * ResNet's first layer already halves the resolution. Cracks in DeepCrack can be 1-3 px
    wide, so a small full-resolution convolution branch (the "stem") is concatenated in the
    last decoder stage to keep 1-px detail.
  * Optional auxiliary head: 8 channels of directional "affinity" (see losses.py). It is used
    only as an extra training signal; inference uses the crack probability alone, so the
    output is a normal probability map scored exactly like v2.

Input: float tensor (B, 3, H, W) in [0, 1]. Any H, W (padded to a multiple of 32 inside).
Output: dict(logits=(B,1,H,W), aff=(B,8,H,W) or None).
"""
import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
N_AFF = 8  # 4 directions x 2 distances, see losses.AFF_OFFSETS


def conv_bn(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.body = nn.Sequential(conv_bn(cin + cskip, cout), conv_bn(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.body(torch.cat((x, skip), 1))


def _resnet(name, pretrained):
    import torchvision
    builders = {"resnet18": (torchvision.models.resnet18, "ResNet18_Weights"),
                "resnet34": (torchvision.models.resnet34, "ResNet34_Weights"),
                "resnet50": (torchvision.models.resnet50, "ResNet50_Weights")}
    fn, wname = builders[name]
    weights = getattr(torchvision.models, wname).IMAGENET1K_V1 if pretrained else None
    return fn(weights=weights)


class CrackUNetV3(nn.Module):
    def __init__(self, encoder="resnet34", pretrained=True, aux_affinity=False, stem_ch=32):
        super().__init__()
        r = _resnet(encoder, pretrained)
        self.conv1 = nn.Sequential(r.conv1, r.bn1, r.relu)        # stride 2
        self.pool = r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        ch = [64, 64, 128, 256, 512] if encoder in ("resnet18", "resnet34") else [64, 256, 512, 1024, 2048]
        self.stem = nn.Sequential(conv_bn(3, stem_ch), conv_bn(stem_ch, stem_ch))  # full resolution, from scratch
        self.up4 = Up(ch[4], ch[3], 256)   # -> stride 16
        self.up3 = Up(256, ch[2], 128)     # -> stride 8
        self.up2 = Up(128, ch[1], 64)      # -> stride 4
        self.up1 = Up(64, ch[0], 48)       # -> stride 2
        self.up0 = Up(48, stem_ch, 32)     # -> stride 1
        self.head = nn.Conv2d(32, 1, 1)
        self.aff = nn.Conv2d(32, N_AFF, 1) if aux_affinity else None
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.encoder_name = encoder

    def encoder_parameters(self):
        for m in (self.conv1, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from m.parameters()

    def decoder_parameters(self):
        enc = {id(p) for p in self.encoder_parameters()}
        return [p for p in self.parameters() if id(p) not in enc]

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        s0 = self.stem(x)
        z = (x - self.mean) / self.std
        e1 = self.conv1(z)
        e2 = self.layer1(self.pool(e1))
        e3 = self.layer2(e2)
        e4 = self.layer3(e3)
        e5 = self.layer4(e4)
        d = self.up4(e5, e4)
        d = self.up3(d, e3)
        d = self.up2(d, e2)
        d = self.up1(d, e1)
        d = self.up0(d, s0)
        logits = self.head(d)[..., :h, :w]
        aff = self.aff(d)[..., :h, :w] if self.aff is not None else None
        return dict(logits=logits, aff=aff)


def build(cfg, pretrained=True):
    return CrackUNetV3(encoder=cfg.get("encoder", "resnet34"), pretrained=pretrained,
                       aux_affinity=cfg.get("aff_weight", 0) > 0)


def load_run(run_dir, device="cpu"):
    """Rebuild a trained model from runs/<name>/ (config.json + best_model.pt)."""
    import json
    from pathlib import Path
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    model = build(cfg, pretrained=False)
    state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), cfg
