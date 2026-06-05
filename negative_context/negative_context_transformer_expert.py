from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from MoE.negative_context.negative_context_expert import PlanBasedNegativeContextUNet3D


class ConvNormAct3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


def _normalise_token_grid(token_grid: Sequence[int]) -> tuple[int, int, int]:
    values = tuple(int(v) for v in token_grid)
    if len(values) != 3:
        raise ValueError("token_grid must contain three integers: D,H,W")
    if min(values) < 1:
        raise ValueError("token_grid entries must be positive")
    return values


class LowResTransformerContextRefiner3D(nn.Module):
    """
    Lightweight transformer refiner on low-resolution 3D tokens.

    Full-resolution 3D self-attention would be too expensive. This module first
    builds local convolutional evidence, pools it to a bounded token grid, runs a
    TransformerEncoder, then upsamples global context back to voxel space.
    """

    def __init__(
        self,
        in_channels: int = 5,
        hidden_channels: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.10,
        token_grid: Sequence[int] = (8, 16, 16),
        residual_scale: float = 1.0,
    ):
        super().__init__()
        if hidden_channels % num_heads != 0:
            raise ValueError("hidden_channels must be divisible by num_heads")
        self.token_grid = _normalise_token_grid(token_grid)
        self.residual_scale = float(residual_scale)

        self.local_encoder = nn.Sequential(
            ConvNormAct3D(in_channels, hidden_channels),
            ConvNormAct3D(hidden_channels, hidden_channels),
        )
        self.position_proj = nn.Linear(3, hidden_channels)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_channels,
            nhead=num_heads,
            dim_feedforward=int(round(hidden_channels * float(mlp_ratio))),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fuse = nn.Sequential(
            ConvNormAct3D(hidden_channels * 2, hidden_channels),
            nn.Conv3d(hidden_channels, 2, kernel_size=1),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def _pooled_shape(self, spatial_shape: tuple[int, int, int]) -> tuple[int, int, int]:
        return tuple(min(int(limit), int(size)) for limit, size in zip(self.token_grid, spatial_shape, strict=True))

    def _position_tokens(self, spatial_shape: tuple[int, int, int], device: torch.device, dtype: torch.dtype) -> Tensor:
        z = torch.linspace(-1.0, 1.0, spatial_shape[0], device=device, dtype=dtype)
        y = torch.linspace(-1.0, 1.0, spatial_shape[1], device=device, dtype=dtype)
        x = torch.linspace(-1.0, 1.0, spatial_shape[2], device=device, dtype=dtype)
        zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
        coords = torch.stack((zz, yy, xx), dim=-1).reshape(1, -1, 3)
        return self.position_proj(coords)

    def forward(self, feature_input: Tensor) -> Tensor:
        local = self.local_encoder(feature_input.float())
        pooled_shape = self._pooled_shape(tuple(int(v) for v in local.shape[2:]))
        pooled = F.adaptive_avg_pool3d(local, output_size=pooled_shape)
        b, c, d, h, w = pooled.shape
        tokens = pooled.flatten(2).transpose(1, 2)
        tokens = tokens + self._position_tokens((d, h, w), tokens.device, tokens.dtype)
        tokens = self.transformer(tokens)
        context = tokens.transpose(1, 2).reshape(b, c, d, h, w)
        context = F.interpolate(context, size=local.shape[2:], mode="trilinear", align_corners=False)
        delta = self.fuse(torch.cat([local, context], dim=1))
        return self.residual_scale * torch.tanh(delta)


class TransformerNegativeContextExpert3D(PlanBasedNegativeContextUNet3D):
    """
    Negative-context expert with nnU-Net backbone plus low-res Transformer context.

    It keeps the stable nnU-Net voxel decoder, then adds transformer-refined
    residual logits for lesion and suppress channels. This gives the branch
    global context for hard negative suppression without making the whole model
    transformer-heavy.
    """

    def __init__(
        self,
        plans_json: str | Path,
        configuration: str = "3d_fullres",
        in_channels: int = 1,
        deep_supervision: bool = True,
        presence_hidden: int = 32,
        presence_dropout: float = 0.10,
        transformer_hidden: int = 32,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        transformer_mlp_ratio: float = 4.0,
        transformer_dropout: float = 0.10,
        transformer_token_grid: Sequence[int] = (8, 16, 16),
        transformer_residual_scale: float = 1.0,
    ):
        super().__init__(
            plans_json=plans_json,
            configuration=configuration,
            in_channels=in_channels,
            deep_supervision=deep_supervision,
            presence_hidden=presence_hidden,
            presence_dropout=presence_dropout,
        )
        self.context_refiner = LowResTransformerContextRefiner3D(
            in_channels=in_channels + 4,
            hidden_channels=transformer_hidden,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            mlp_ratio=transformer_mlp_ratio,
            dropout=transformer_dropout,
            token_grid=transformer_token_grid,
            residual_scale=transformer_residual_scale,
        )

    def forward(self, image: Tensor) -> dict[str, Tensor | list[Tensor]]:
        outputs = super().forward(image)
        lesion_logits = outputs["lesion_logits"]
        suppress_logits = outputs["suppress_logits"]
        if not isinstance(lesion_logits, Tensor) or not isinstance(suppress_logits, Tensor):
            raise RuntimeError("TransformerNegativeContextExpert3D expected tensor logits from base expert")

        refiner_input = torch.cat(
            [
                image.float(),
                lesion_logits.float().clamp(-8.0, 8.0) / 8.0,
                suppress_logits.float().clamp(-8.0, 8.0) / 8.0,
                torch.sigmoid(lesion_logits.float()),
                torch.sigmoid(suppress_logits.float()),
            ],
            dim=1,
        )
        delta = self.context_refiner(refiner_input)
        lesion_refined = lesion_logits + delta[:, 0:1]
        suppress_refined = suppress_logits + delta[:, 1:2]
        presence_logit = self._presence_from_logits(image, lesion_refined, suppress_refined)

        lesion_deep = outputs["lesion_deep_logits"]
        suppress_deep = outputs["suppress_deep_logits"]
        if not isinstance(lesion_deep, list) or not isinstance(suppress_deep, list):
            raise RuntimeError("Expected deep-supervision logits as lists")

        outputs.update(
            {
                "lesion_logits": lesion_refined,
                "lesion_prob": torch.sigmoid(lesion_refined),
                "suppress_logits": suppress_refined,
                "suppress_prob": torch.sigmoid(suppress_refined),
                "fp_suppress_logits": suppress_refined,
                "fp_suppress_prob": torch.sigmoid(suppress_refined),
                "presence_logit": presence_logit,
                "presence_prob": torch.sigmoid(presence_logit),
                "seg_logits": lesion_refined,
                "seg_prob": torch.sigmoid(lesion_refined),
                "lesion_deep_logits": [lesion_refined] + lesion_deep[1:],
                "suppress_deep_logits": [suppress_refined] + suppress_deep[1:],
                "transformer_delta_logits": delta,
            }
        )
        return outputs


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans_json = Path(r"data/nnUNetPlans.json")
    if not plans_json.is_file():
        print("skip smoke test; missing", plans_json)
        return
    model = TransformerNegativeContextExpert3D(plans_json).to(device)
    image = torch.randn((1, 1, 32, 32, 32), device=device)
    with torch.no_grad():
        outputs = model(image)
    print("lesion_logits:", tuple(outputs["lesion_logits"].shape))
    print("suppress_logits:", tuple(outputs["suppress_logits"].shape))
    print("presence_logit:", tuple(outputs["presence_logit"].shape))


if __name__ == "__main__":
    _smoke_test()

