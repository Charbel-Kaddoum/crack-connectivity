"""v7 networks. Importing this module teaches models.build / models.load_run the two new architectures,
so every v3-v6 script (predict_v3.predict_maps, load_run, ...) works with them unchanged.

  arch = "r34"      the v3 ResNet-34 U-Net (unchanged, models.CrackUNetV3)
  arch = "r34dino"  the same ResNet-34 U-Net, plus FROZEN DINOv2 ViT-B/14 (with registers) features fused
                    into the decoder at stride 16 and stride 8. The CNN keeps the 1-px detail (full-resolution
                    stem); the frozen self-supervised ViT adds features that were never fitted to DeepCrack.
                    Why: frozen foundation-model ViTs transfer to unseen crack datasets better than ResNets
                    (CrackGeoFM, arXiv 2606.05641: zero-shot Dice ~0.42-0.44 for ViT backbones vs 0.33 for
                    ResNet-101), and freezing keeps them from over-fitting 230 photos.
  arch = "cnxt"     ConvNeXt-Tiny encoder (torchvision ImageNet-1k weights) in the same U-Net decoder, with a
                    small stride-2 branch (ConvNeXt starts at stride 4) and the same full-resolution stem.
                    A modern CNN with LayerNorm and large kernels: a second, different network for the
                    cross-architecture ensemble.

DINOv2 comes from torch.hub ("facebookresearch/dinov2", Apache-2.0). The first call downloads the code
(GitHub) and the weights (~350 MB, dl.fbaipublicfiles.com) into the torch hub cache. Set DINO_REPO to a
local clone of the dinov2 repository to load the code from disk instead.
"""
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import models
from models import CrackUNetV3, Up, conv_bn, IMAGENET_MEAN, IMAGENET_STD, N_AFF

DINO_NAME = os.environ.get("DINO_NAME", "dinov2_vitb14_reg")
DINO_LAYERS = (5, 11)          # 0-based blocks whose (normed) tokens are used: a middle and the last one


def load_dino(pretrained=True):
    repo = os.environ.get("DINO_REPO")
    if repo:
        m = torch.hub.load(repo, DINO_NAME, source="local", pretrained=pretrained)
    else:
        m = torch.hub.load("facebookresearch/dinov2", DINO_NAME, pretrained=pretrained,
                           trust_repo=True, skip_validation=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


class R34Dino(CrackUNetV3):
    def __init__(self, pretrained=True, aux_affinity=False, dino_pretrained=True):
        super().__init__("resnet34", pretrained, aux_affinity)
        self.dino = load_dino(dino_pretrained)
        d = self.dino.embed_dim * len(DINO_LAYERS)
        self.dproj = nn.Sequential(nn.Conv2d(d, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.to16 = conv_bn(256, 128)
        self.to8 = conv_bn(256, 64)
        self.up4 = Up(512, 256 + 128, 256)      # skip = e4 (256) + DINO (128)
        self.up3 = Up(256, 128 + 64, 128)       # skip = e3 (128) + DINO (64)
        self.encoder_name = "resnet34+" + DINO_NAME

    def train(self, mode=True):                  # the ViT stays in eval mode (frozen)
        super().train(mode)
        self.dino.eval()
        return self

    def decoder_parameters(self):
        enc = {id(p) for p in self.encoder_parameters()} | {id(p) for p in self.dino.parameters()}
        return [p for p in self.parameters() if id(p) not in enc]

    @torch.no_grad()
    def dino_features(self, z):
        """Frozen ViT tokens from two blocks, as a (B, 2*768, h/14, w/14) map covering exactly z.
        z is resized (not padded) to the nearest multiple of 14 (<= 3.5% change), so the token grid
        and the CNN grid cover the same image area."""
        h, w = z.shape[-2:]
        H, W = max(14, round(h / 14) * 14), max(14, round(w / 14) * 14)
        zz = F.interpolate(z, size=(H, W), mode="bilinear", align_corners=False) if (H, W) != (h, w) else z
        return torch.cat(self.dino.get_intermediate_layers(zz, n=list(DINO_LAYERS), reshape=True), 1)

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
        f = self.dproj(self.dino_features(z))
        f16 = F.interpolate(self.to16(f), size=e4.shape[-2:], mode="bilinear", align_corners=False)
        f8 = F.interpolate(self.to8(f), size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d = self.up4(e5, torch.cat((e4, f16), 1))
        d = self.up3(d, torch.cat((e3, f8), 1))
        d = self.up2(d, e2)
        d = self.up1(d, e1)
        d = self.up0(d, s0)
        logits = self.head(d)[..., :h, :w]
        aff = self.aff(d)[..., :h, :w] if self.aff is not None else None
        return dict(logits=logits, aff=aff)


class ConvNeXtUNet(nn.Module):
    def __init__(self, pretrained=True, aux_affinity=False, stem_ch=32):
        super().__init__()
        import torchvision
        w = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        f = torchvision.models.convnext_tiny(weights=w).features
        self.s4 = nn.Sequential(f[0], f[1])          # stride 4, 96 ch
        self.s8 = nn.Sequential(f[2], f[3])          # stride 8, 192
        self.s16 = nn.Sequential(f[4], f[5])         # stride 16, 384
        self.s32 = nn.Sequential(f[6], f[7])         # stride 32, 768
        self.s2 = nn.Sequential(nn.Conv2d(3, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48),
                                  nn.ReLU(inplace=True), conv_bn(48, 48))      # stride 2, from scratch
        self.stem = nn.Sequential(conv_bn(3, stem_ch), conv_bn(stem_ch, stem_ch))
        self.up4 = Up(768, 384, 256)
        self.up3 = Up(256, 192, 128)
        self.up2 = Up(128, 96, 64)
        self.up1 = Up(64, 48, 48)
        self.up0 = Up(48, stem_ch, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.aff = nn.Conv2d(32, N_AFF, 1) if aux_affinity else None
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.encoder_name = "convnext_tiny"

    def encoder_parameters(self):
        for m in (self.s4, self.s8, self.s16, self.s32):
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
        e1 = self.s2(z)
        e2 = self.s4(z)
        e3 = self.s8(e2)
        e4 = self.s16(e3)
        e5 = self.s32(e4)
        d = self.up4(e5, e4)
        d = self.up3(d, e3)
        d = self.up2(d, e2)
        d = self.up1(d, e1)
        d = self.up0(d, s0)
        logits = self.head(d)[..., :h, :w]
        aff = self.aff(d)[..., :h, :w] if self.aff is not None else None
        return dict(logits=logits, aff=aff)


_orig_build = models.build


def build_v7(cfg, pretrained=True):
    arch = cfg.get("arch", "r34")
    aff = cfg.get("aff_weight", 0) > 0
    if arch == "r34dino":
        # when rebuilding a trained run, the ViT weights come from best_model.pt, so no download is needed
        return R34Dino(pretrained=pretrained, aux_affinity=aff, dino_pretrained=pretrained)
    if arch == "cnxt":
        return ConvNeXtUNet(pretrained=pretrained, aux_affinity=aff)
    return _orig_build(cfg, pretrained)


models.build = build_v7          # models.load_run looks build up at call time, so it now knows the new archs
