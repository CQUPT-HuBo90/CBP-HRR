from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet50


def _to_3d(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(2).transpose(1, 2)


def _to_4d(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], height, width)


class BiasFreeLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(variance + 1e-5) * self.weight


class WithBiasLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(variance + 1e-5) * self.weight + self.bias


class LayerNorm2d(nn.Module):
    def __init__(self, dim: int, layer_norm_type: str) -> None:
        super().__init__()
        if layer_norm_type == "BiasFree":
            self.body = BiasFreeLayerNorm(dim)
        elif layer_norm_type == "WithBias":
            self.body = WithBiasLayerNorm(dim)
        else:
            raise ValueError("layer_norm_type must be one of: BiasFree, WithBias")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        return _to_4d(self.body(_to_3d(x)), height, width)


class GatedDconvFeedForward(nn.Module):
    def __init__(self, dim: int, ffn_expansion_factor: float, bias: bool) -> None:
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class MultiDconvHeadTransposedSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, bias: bool) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        head_dim = channels // self.num_heads

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(batch, self.num_heads, head_dim, height * width)
        k = k.reshape(batch, self.num_heads, head_dim, height * width)
        v = v.reshape(batch, self.num_heads, head_dim, height * width)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attention = (q @ k.transpose(-2, -1)) * self.temperature
        attention = attention.softmax(dim=-1)
        output = attention @ v
        output = output.reshape(batch, channels, height, width)
        return self.project_out(output)


class RestormerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_expansion_factor: float,
        bias: bool,
        layer_norm_type: str,
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(dim, layer_norm_type)
        self.attention = MultiDconvHeadTransposedSelfAttention(dim, num_heads, bias)
        self.norm2 = LayerNorm2d(dim, layer_norm_type)
        self.feed_forward = GatedDconvFeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels: int = 3, embed_dim: int = 48, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class BitRecoveryRestormer(nn.Module):
    """U-shaped Restormer bitplane predictor for q-bit to (q+1)-bit recovery.

    The model returns raw logits for the next bitplane. Training should use
    BCEWithLogitsLoss, and inference should apply sigmoid outside the model.
    """

    def __init__(
        self,
        inp_channels: int = 3,
        out_channels: int = 3,
        dim: int = 48,
        num_blocks: list[int] | tuple[int, int, int, int] = (4, 6, 6, 8),
        num_refinement_blocks: int = 4,
        heads: list[int] | tuple[int, int, int, int] = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
    ) -> None:
        super().__init__()
        if len(num_blocks) != 4:
            raise ValueError("num_blocks must contain four integers")
        if len(heads) != 4:
            raise ValueError("heads must contain four integers")

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim, bias=bias)

        self.encoder_level1 = self._make_blocks(dim, num_blocks[0], heads[0], ffn_expansion_factor, bias, layer_norm_type)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = self._make_blocks(dim * 2, num_blocks[1], heads[1], ffn_expansion_factor, bias, layer_norm_type)

        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = self._make_blocks(dim * 4, num_blocks[2], heads[2], ffn_expansion_factor, bias, layer_norm_type)

        self.down3_4 = Downsample(dim * 4)
        self.latent = self._make_blocks(dim * 8, num_blocks[3], heads[3], ffn_expansion_factor, bias, layer_norm_type)

        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = self._make_blocks(dim * 4, num_blocks[2], heads[2], ffn_expansion_factor, bias, layer_norm_type)

        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = self._make_blocks(dim * 2, num_blocks[1], heads[1], ffn_expansion_factor, bias, layer_norm_type)

        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = self._make_blocks(dim * 2, num_blocks[0], heads[0], ffn_expansion_factor, bias, layer_norm_type)
        self.refinement = self._make_blocks(dim * 2, num_refinement_blocks, heads[0], ffn_expansion_factor, bias, layer_norm_type)
        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    @staticmethod
    def _make_blocks(
        dim: int,
        count: int,
        heads: int,
        ffn_expansion_factor: float,
        bias: bool,
        layer_norm_type: str,
    ) -> nn.Sequential:
        return nn.Sequential(
            *[
                RestormerBlock(
                    dim=dim,
                    num_heads=heads,
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias,
                    layer_norm_type=layer_norm_type,
                )
                for _ in range(count)
            ]
        )

    @staticmethod
    def _pad_to_multiple_of_8(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        height, width = x.shape[-2:]
        pad_h = (8 - height % 8) % 8
        pad_w = (8 - width % 8) % 8
        if pad_h == 0 and pad_w == 0:
            return x, height, width
        pad = (0, pad_w, 0, pad_h)
        try:
            return F.pad(x, pad, mode="reflect"), height, width
        except RuntimeError:
            return F.pad(x, pad, mode="replicate"), height, width

    def forward(self, x: torch.Tensor, return_features: bool = False):
        x, original_height, original_width = self._pad_to_multiple_of_8(x)

        inp_enc_level1 = self.patch_embed(x)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)

        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], dim=1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], dim=1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], dim=1)
        features = self.decoder_level1(inp_dec_level1)
        features = self.refinement(features)

        logits = self.output(features)
        logits = logits[..., :original_height, :original_width]
        features = features[..., :original_height, :original_width]
        if return_features:
            return logits, features
        return logits


class FeatureNormalizer(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("std", torch.ones(feature_dim))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if mean.numel() != self.mean.numel() or std.numel() != self.std.numel():
            raise ValueError("feature normalization stats have the wrong size")
        self.mean.copy_(mean.detach().float().view_as(self.mean))
        self.std.copy_(std.detach().float().clamp_min(1e-6).view_as(self.std))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.mean.to(features.device)) / self.std.to(features.device)


class HandcraftedFeatureMLP(nn.Module):
    def __init__(self, feature_dim: int = 49, embed_dim: int = 128, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.normalizer = FeatureNormalizer(feature_dim)
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.ReLU(inplace=True),
        )

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.normalizer.set_stats(mean, std)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(self.normalizer(features))


def _build_resnet50_encoder(input_channels: int) -> tuple[nn.Module, int]:
    """ResNet-50 trained from scratch, with the first convolution widened to the residual-map channels."""
    backbone = resnet50(weights=None)
    old_conv = backbone.conv1
    if input_channels != old_conv.in_channels:
        new_conv = nn.Conv2d(
            input_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
        backbone.conv1 = new_conv
    feature_dim = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return backbone, feature_dim


class ResidualAIDetector(nn.Module):
    """CBP-HRR detector: local structural branch (ResNet-50 on the stacked residual maps of planes 6, 7, 8)
    and global statistical branch (MLP on the normalized 49 residual statistics), fused by a linear classifier."""

    def __init__(
        self,
        input_channels: int = 9,
        handcrafted_dim: int = 49,
        handcrafted_embed_dim: int = 128,
        handcrafted_hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.image_encoder, image_dim = _build_resnet50_encoder(input_channels)
        self.handcrafted_encoder = HandcraftedFeatureMLP(
            feature_dim=handcrafted_dim,
            embed_dim=handcrafted_embed_dim,
            hidden_dim=handcrafted_hidden_dim,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(image_dim + handcrafted_embed_dim, 1),
        )

    def set_handcrafted_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.handcrafted_encoder.set_normalization(mean, std)

    def forward(self, residual_images: torch.Tensor, handcrafted_features: torch.Tensor) -> torch.Tensor:
        image_embedding = self.image_encoder(residual_images)
        handcrafted_embedding = self.handcrafted_encoder(handcrafted_features)
        embedding = torch.cat([image_embedding, handcrafted_embedding], dim=1)
        return self.classifier(embedding).squeeze(1)
