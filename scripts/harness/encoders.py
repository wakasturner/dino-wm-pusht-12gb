"""Frozen-encoder registry.

Every encoder is reached through exactly the same two-stage image path that
upstream DINO-WM uses, so cached features == features the upstream training
loop / planner would compute on the fly:

  1. dataset side (CPU in upstream): frames/255 -> datasets.img_transforms.default_transform(224)
     (Resize(224) + CenterCrop(224) are no-ops on PushT's 224x224 frames; Normalize(0.5, 0.5))
  2. model side (GPU in upstream): VWorldModel.encoder_transform, then encoder.forward
     - "dino" in encoder.name -> Resize((img_size // 16) * patch_size) = Resize(196) for 224
     - otherwise identity
"""
from dataclasses import dataclass, field
from typing import Callable, Dict

import torch.nn as nn
from torchvision import transforms

from harness import paths  # noqa: F401  (puts upstream on sys.path)


@dataclass
class EncoderSpec:
    id: str
    build: Callable[[], nn.Module]  # -> module with forward(x)->(N,P,D), emb_dim, patch_size, name, latent_ndim
    hydra_cfg: Dict                 # `encoder:` block for the exported hydra.yaml (plan.py re-instantiates it)
    provenance: Dict = field(default_factory=dict)


def _dinov2_vits14():
    from models.dino import DinoV2Encoder
    return DinoV2Encoder(name="dinov2_vits14", feature_key="x_norm_patchtokens")


SIGLIP_B16_DIR = str(paths.SIGLIP_DIR)


class SiglipPatchEncoder(nn.Module):
    """SigLIP vision tower -> post-LayerNorm patch tokens (B, 196, 768). SigLIP has no CLS token;
    this is the analogue of DINOv2's x_norm_patchtokens. Input is DINO-WM's normalized 224x224
    frame, which is exactly SigLIP's own preprocessing (rescale 1/255, mean = std = 0.5, 224x224;
    PushT frames are natively 224, so no resize). The name has no "dino", so VWorldModel's
    model-side transform is identity. Needs transformers >= 4.37 (the second venv in the README)."""

    def __init__(self, weights_dir: str = SIGLIP_B16_DIR, attn_implementation: str = "eager"):
        super().__init__()
        from transformers import SiglipVisionModel
        self.model = SiglipVisionModel.from_pretrained(weights_dir, attn_implementation=attn_implementation)
        cfg = self.model.config
        self.name = "siglip_b16_224"
        self.emb_dim = cfg.hidden_size
        self.patch_size = cfg.patch_size
        self.latent_ndim = 2

    def forward(self, x):
        return self.model(pixel_values=x).last_hidden_state


class ProjectedEncoder(nn.Module):
    """base encoder followed by a fixed harness.projection.Projection to the common dimension.
    Used at plan time (plan.py instantiates it from the exported hydra.yaml). The name keeps the
    base name so VWorldModel picks the base encoder's model-side transform."""

    def __init__(self, base: nn.Module, projection_path: str):
        super().__init__()
        from harness.projection import Projection
        self.base = base
        self.proj = Projection.load(projection_path)
        self.name = f"{base.name}+proj{self.proj.d_out}"
        self.emb_dim = self.proj.d_out
        self.patch_size = base.patch_size
        self.latent_ndim = 2

    def forward(self, x):
        return self.proj(self.base(x))


ENCODERS: Dict[str, EncoderSpec] = {
    "dinov2_vits14": EncoderSpec(
        id="dinov2_vits14",
        build=_dinov2_vits14,
        hydra_cfg={"_target_": "models.dino.DinoV2Encoder",
                   "name": "dinov2_vits14", "feature_key": "x_norm_patchtokens"},
        provenance={"hub": "facebookresearch/dinov2:81b2b64 (patch 0002)",
                    "weights": "dinov2_vits14_pretrain.pth (torch hub cache)",
                    "weights_sha256": "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
                    "feature_key": "x_norm_patchtokens"},
    ),
    "siglip_b16_224": EncoderSpec(
        id="siglip_b16_224",
        build=lambda: SiglipPatchEncoder(),
        hydra_cfg={"_target_": "harness.encoders.SiglipPatchEncoder", "weights_dir": SIGLIP_B16_DIR,
                   "attn_implementation": "eager"},
        provenance={"hf_repo": "google/siglip-base-patch16-224",
                    "revision": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
                    "weights": SIGLIP_B16_DIR + "/model.safetensors",
                    "weights_sha256": "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8",
                    "feature": "vision_model.post_layernorm(last_hidden_state), all 196 patch tokens",
                    "transformers": "4.44.2"},
    ),
}


def get(encoder_id: str) -> EncoderSpec:
    if encoder_id not in ENCODERS:
        raise KeyError(f"unknown encoder {encoder_id!r}; known: {sorted(ENCODERS)}")
    return ENCODERS[encoder_id]


def dataset_transform(img_size: int = 224):
    from datasets.img_transforms import default_transform
    return default_transform(img_size=img_size)


def model_side_transform(encoder: nn.Module, img_size: int = 224):
    """Mirror of VWorldModel.__init__'s encoder_transform (models/visual_world_model.py)."""
    if "dino" in encoder.name:
        decoder_scale = 16
        num_side_patches = img_size // decoder_scale
        return transforms.Compose([transforms.Resize(num_side_patches * encoder.patch_size)])
    return nn.Identity()  # stable repr (meta.json consistency check on resume)
