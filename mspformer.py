#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MSPformer Modules
--------------------
MSPE          Multi-Scale Patch Embedding
StackedSDAB   Stacked Spatio-Temporal Dual Attention Block
TGR           Trend-Guided Router
PDM           Precipitation Decoder Module
MSPformer     Full model
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# 3.1 MSPE
# -----------------------------------------------------------------------------
class MSPE(nn.Module):
    """Multi-Scale Patch Embedding.

    Input
        x: [B, T, C, H, W]
    Output
        dict[p] -> [B, T, N_p, d], where N_p=(H/p)(W/p)
    """

    def __init__(
        self,
        in_ch: int = 3,
        embed_dim: int = 128,
        scales: Sequence[int] = (4, 8, 16),
        norm: bool = True,
    ):
        super().__init__()
        self.in_ch = int(in_ch)
        self.d = int(embed_dim)
        self.scales = list(scales)

        self.convs = nn.ModuleDict(
            {
                str(p): nn.Conv2d(
                    in_channels=self.in_ch,
                    out_channels=self.d,
                    kernel_size=p,
                    stride=p,
                    padding=0,
                    bias=True,
                )
                for p in self.scales
            }
        )
        self.norm = nn.LayerNorm(self.d) if norm else None

    def forward(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        if x.ndim != 5:
            raise ValueError(f"MSPE expects [B,T,C,H,W], got {tuple(x.shape)}")
        B, T, C, H, W = x.shape
        out: Dict[int, torch.Tensor] = {}

        x_bt = x.reshape(B * T, C, H, W)
        for p in self.scales:
            feat = self.convs[str(p)](x_bt)               # [BT,d,H/p,W/p]
            _, d, Hs, Ws = feat.shape
            feat = feat.flatten(2).transpose(1, 2)        # [BT,N_p,d]
            if self.norm is not None:
                feat = self.norm(feat)
            out[p] = feat.reshape(B, T, Hs * Ws, d)      # [B,T,N_p,d]
        return out


# -----------------------------------------------------------------------------
# 3.2 Stacked-SDAB
# -----------------------------------------------------------------------------
class TimeEncoding(nn.Module):
    """Learnable temporal encoding used by each SDAB block."""

    def __init__(self, max_len: int = 24, d: int = 128):
        super().__init__()
        self.max_len = int(max_len)
        self.d = int(d)
        self.time_emb = nn.Parameter(torch.randn(self.max_len, self.d) * 0.02)

    def forward(self, T: int) -> torch.Tensor:
        if T > self.max_len:
            raise ValueError(f"T={T} exceeds max_len={self.max_len}")
        return self.time_emb[:T]


class RelativePositionBias2D(nn.Module):
    """Learnable 2-D relative position bias for spatial MHSA."""

    def __init__(self, Hs: int, Ws: int, num_heads: int = 8):
        super().__init__()
        self.Hs, self.Ws = int(Hs), int(Ws)
        self.Ns = self.Hs * self.Ws
        self.num_heads = int(num_heads)

        self.relative_bias_table = nn.Parameter(
            torch.zeros((2 * self.Hs - 1) * (2 * self.Ws - 1), self.num_heads)
        )

        coords_h = torch.arange(self.Hs)
        coords_w = torch.arange(self.Ws)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flat = coords.reshape(2, -1)
        relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.Hs - 1
        relative_coords[:, :, 1] += self.Ws - 1
        relative_coords[:, :, 0] *= 2 * self.Ws - 1
        relative_index = relative_coords[:, :, 0] + relative_coords[:, :, 1]
        self.register_buffer("relative_index", relative_index.long())

        nn.init.trunc_normal_(self.relative_bias_table, std=0.02)

    def forward(self) -> torch.Tensor:
        bias = self.relative_bias_table[self.relative_index.reshape(-1)]
        bias = bias.reshape(self.Ns, self.Ns, self.num_heads)
        return bias.permute(2, 0, 1).contiguous()          # [h,Ns,Ns]


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with optional additive attention bias."""

    def __init__(self, d: int = 128, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        if d % num_heads != 0:
            raise ValueError("d must be divisible by num_heads")
        self.d = int(d)
        self.num_heads = int(num_heads)
        self.head_dim = self.d // self.num_heads

        self.qkv = nn.Linear(self.d, 3 * self.d, bias=True)
        self.proj = nn.Linear(self.d, self.d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        B, S, d = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q / math.sqrt(self.head_dim)
        attn = q @ k.transpose(-2, -1)
        if attn_bias is not None:
            if attn_bias.ndim == 3:
                attn = attn + attn_bias.unsqueeze(0)
            elif attn_bias.ndim == 4:
                attn = attn + attn_bias
            else:
                raise ValueError("attn_bias must be [h,S,S] or [B,h,S,S]")

        attn = self.dropout(F.softmax(attn, dim=-1))
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, S, d)
        return self.proj(out)


class SDAB(nn.Module):
    """Spatio-Temporal Dual Attention Block."""

    def __init__(
        self,
        Hs: int,
        Ws: int,
        d: int = 128,
        num_heads: int = 8,
        dropout: float = 0.0,
        max_T: int = 24,
    ):
        super().__init__()
        self.Hs, self.Ws = int(Hs), int(Ws)
        self.Ns = self.Hs * self.Ws
        self.d = int(d)
        self.num_heads = int(num_heads)

        self.time_enc = TimeEncoding(max_len=max_T, d=d)
        self.relpos = RelativePositionBias2D(self.Hs, self.Ws, num_heads)
        self.spatial_mha = MultiHeadSelfAttention(d=d, num_heads=num_heads, dropout=dropout)
        self.temporal_mha = MultiHeadSelfAttention(d=d, num_heads=num_heads, dropout=dropout)

        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d)

    def forward(self, x_p: torch.Tensor) -> torch.Tensor:
        B, T, Ns, d = x_p.shape
        if Ns != self.Ns:
            raise ValueError(f"Ns mismatch: got {Ns}, expected {self.Ns}")

        time_emb = self.time_enc(T).to(x_p.device)
        x = x_p + time_emb.unsqueeze(0).unsqueeze(2).expand(B, T, Ns, d)

        x_sp = x.reshape(B * T, Ns, d)
        out_sp = self.spatial_mha(x_sp, attn_bias=self.relpos())
        out_sp = out_sp.reshape(B, T, Ns, d)
        x = self.norm1(x + out_sp)

        x_tmp = x.permute(0, 2, 1, 3).reshape(B * Ns, T, d)
        out_tmp = self.temporal_mha(x_tmp)
        out_tmp = out_tmp.reshape(B, Ns, T, d).permute(0, 2, 1, 3).contiguous()
        x = self.norm2(x + out_tmp)

        x_ff = self.ffn(x.reshape(B * T * Ns, d)).reshape(B, T, Ns, d)
        return self.norm3(x + x_ff)


class StackedSDAB(nn.Module):
    """Per-scale stack of SDAB blocks."""

    def __init__(
        self,
        d: int = 128,
        num_heads: int = 8,
        scales: Sequence[int] = (4, 8, 16),
        H: int = 96,
        W: int = 96,
        depth: int = 4,
    ):
        super().__init__()
        self.scales = list(scales)
        self.blocks = nn.ModuleDict()
        for p in self.scales:
            Hs, Ws = H // p, W // p
            self.blocks[str(p)] = nn.ModuleList(
                [SDAB(Hs=Hs, Ws=Ws, d=d, num_heads=num_heads) for _ in range(depth)]
            )

    def forward(self, feats: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        out: Dict[int, torch.Tensor] = {}
        for p, layers in self.blocks.items():
            x = feats[int(p)]
            for layer in layers:
                x = layer(x)
            out[int(p)] = x
        return out


# -----------------------------------------------------------------------------
# 3.3 TGR
# -----------------------------------------------------------------------------
class TGR(nn.Module):
    """Trend-Guided Router with sample-level scale weights."""

    def __init__(self, scales: Sequence[int], H: int = 96, W: int = 96, d: int = 128, mid_ch: int = 32):
        super().__init__()
        self.scales = list(scales)
        self.H, self.W, self.d = int(H), int(W), int(d)
        self.M = len(self.scales)

        self.trend_conv = nn.Conv2d(1, mid_ch, kernel_size=3, padding=1)
        self.fc = nn.Linear(mid_ch, self.M)

    def forward(
        self,
        features_per_scale: Dict[int, torch.Tensor],
        x_precip: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x_precip.ndim != 5:
            raise ValueError(f"TGR expects precipitation [B,T,1,H,W], got {tuple(x_precip.shape)}")
        B, T, _, H, W = x_precip.shape

        trend_map = (x_precip[:, 1:] - x_precip[:, :-1]).mean(dim=1)  # [B,1,H,W]
        trend_feat = F.relu(self.trend_conv(trend_map))
        alpha = F.softmax(self.fc(trend_feat.mean(dim=(2, 3))), dim=1) # [B,M]

        p_min = min(self.scales)
        Hmin, Wmin = H // p_min, W // p_min
        aligned = []
        for p in self.scales:
            P = features_per_scale[p]
            Hp, Wp = H // p, W // p
            P_map = P.permute(0, 1, 3, 2).reshape(B, T, self.d, Hp, Wp)
            P_map = F.interpolate(
                P_map.reshape(B * T, self.d, Hp, Wp),
                size=(Hmin, Wmin),
                mode="bilinear",
                align_corners=False,
            ).reshape(B, T, self.d, Hmin, Wmin)
            aligned.append(P_map)

        stacked = torch.stack(aligned, dim=-1)            # [B,T,d,Hmin,Wmin,M]
        F_agg = (stacked * alpha.view(B, 1, 1, 1, 1, self.M)).sum(dim=-1)
        return F_agg, alpha


# -----------------------------------------------------------------------------
# 3.4 PDM
# -----------------------------------------------------------------------------
class TemporalProjection(nn.Module):
    """Lightweight Transformer-based temporal projection used inside PDM."""

    def __init__(
        self,
        d: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        T_in: int | None = None,
        T_out: int | None = None,
        dim_feedforward: int = 256,
    ):
        super().__init__()
        self.d, self.T_in, self.T_out = int(d), T_in, T_out
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.tgt_embed = None if T_out is None else nn.Parameter(torch.randn(T_out, d) * 0.02)

    def forward(self, F_agg: torch.Tensor, T_out: int | None = None) -> torch.Tensor:
        B, T, d, Hs, Ws = F_agg.shape
        T_out = T_out if T_out is not None else (self.T_out if self.T_out is not None else T)

        memory = F_agg.permute(0, 3, 4, 1, 2).reshape(B * Hs * Ws, T, d)
        if self.tgt_embed is None:
            tgt = torch.zeros(B * Hs * Ws, T_out, d, device=memory.device, dtype=memory.dtype)
        else:
            tgt = self.tgt_embed.unsqueeze(0).expand(B * Hs * Ws, -1, -1).to(memory.device)
        out = self.transformer_decoder(tgt=tgt, memory=memory)
        return out.reshape(B, Hs, Ws, T_out, d).permute(0, 3, 4, 1, 2).contiguous()


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _sequence_standardize(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    mu = x.mean(dim=(1, 3, 4), keepdim=True)
    var = ((x - mu) ** 2).mean(dim=(1, 3, 4), keepdim=True)
    return (x - mu) / torch.sqrt(var + eps * eps)


def _frame_rms_normalize(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    rms = torch.sqrt((x * x).mean(dim=(-2, -1), keepdim=True) + eps * eps)
    return x / rms


def _mean_temporal_difference(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] < 2:
        raise ValueError("T_in must be >= 2")
    return (x[:, 1:] - x[:, :-1]).mean(dim=1)


def _gradient_magnitude_mean(x: torch.Tensor) -> torch.Tensor:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    dx = F.pad(dx.abs(), (0, 1, 0, 0))
    dy = F.pad(dy.abs(), (0, 0, 0, 1))
    return (dx + dy).mean(dim=1)


class MultivariableContextEncoder(nn.Module):
    def __init__(self, in_ch: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(8, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PDM(nn.Module):
    """Precipitation Decoder Module.

    The context branch always uses the first three near-surface channels in the
    order [X_precip, WS100, T2m]. Additional upper-air channels, when present,
    enter the backbone through MSPE but do not redefine the PDM context branch.
    """

    MAX_CONTEXT_GAIN = 0.25
    VALID_MODES = {"full", "wo_context", "wo_attention"}

    def __init__(
        self,
        p_min: int = 4,
        H: int = 96,
        W: int = 96,
        d: int = 128,
        mid_ch: int = 64,
        T_out: int = 1,
        temporal_mode: str | None = "transformer",
        mode: str = "full",
    ):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported PDM mode: {mode}")

        self.mode = mode
        self.p_min = int(p_min)
        self.H, self.W, self.d = int(H), int(W), int(d)
        self.Hs, self.Ws = self.H // self.p_min, self.W // self.p_min
        self.mid_ch = int(mid_ch)
        self.T_out = int(T_out)
        self.temporal_mode = temporal_mode

        self.conv_reduce = nn.Conv2d(d, mid_ch, kernel_size=1)
        self.deconv = nn.ConvTranspose2d(mid_ch, mid_ch, kernel_size=self.p_min, stride=self.p_min)
        self.refine = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid_ch, 1, kernel_size=1),
        )
        self.att_conv = nn.Conv2d(d, 1, kernel_size=3, padding=1)

        if temporal_mode == "transformer":
            self.temporal_proj = TemporalProjection(d=d, T_out=T_out)
        elif temporal_mode is None:
            self.temporal_proj = None
        else:
            raise ValueError("temporal_mode must be 'transformer' or None")

        self.context_encoder = MultivariableContextEncoder(4)
        init_fraction = 0.10 / self.MAX_CONTEXT_GAIN
        self.context_gate_logit = nn.Parameter(torch.tensor(_logit(init_fraction), dtype=torch.float32))

    def lambda_c_tensor(self) -> torch.Tensor:
        return self.MAX_CONTEXT_GAIN * torch.sigmoid(self.context_gate_logit)

    def context_components(
        self,
        raw_input: torch.Tensor,
        Hs: int,
        Ws: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return D, G, C for visualization/reproducibility.

        D: [B,3,H,W] standardized mean temporal differences
        G: [B,1,H,W] mean spatial gradient magnitude from RMS-normalized X_precip
        C: [B,1,Hs,Ws] encoded multivariable evolution context
        """
        if raw_input.shape[2] < 3:
            raise ValueError("PDM requires first three channels [X_precip, WS100, T2m]")
        surface = raw_input[:, :, :3]
        x_precip = surface[:, :, 0:1]

        z = _sequence_standardize(surface)
        D = _mean_temporal_difference(z)

        x_precip_n = _frame_rms_normalize(x_precip)
        G = _gradient_magnitude_mean(x_precip_n)

        context = torch.cat([D, G], dim=1)
        context = F.interpolate(context, size=(Hs, Ws), mode="bilinear", align_corners=False)
        C = torch.tanh(self.context_encoder(context))
        return D, G, C

    def forward(
        self,
        F_agg: torch.Tensor,
        raw_input: torch.Tensor,
        return_intermediates: bool = False,
    ):
        if F_agg.ndim != 5:
            raise ValueError(f"PDM expects F_agg [B,T,d,Hs,Ws], got {tuple(F_agg.shape)}")

        F_dec = self.temporal_proj(F_agg) if self.temporal_proj is not None else F_agg
        B, T, d, Hs, Ws = F_dec.shape

        A = torch.sigmoid(self.att_conv(F_dec.mean(dim=1)))
        F_reduced = self.conv_reduce(F_dec.reshape(B * T, d, Hs, Ws))
        A_bt = A.repeat(1, T, 1, 1).reshape(B * T, 1, Hs, Ws)

        D = G = C = None
        if self.mode == "wo_context":
            F_A = F_reduced * (1.0 + A_bt)
            F_mod = F_A
        else:
            D, G, C = self.context_components(raw_input, Hs, Ws)
            C_bt = C.repeat(1, T, 1, 1).reshape(B * T, 1, Hs, Ws)
            if self.mode == "wo_attention":
                F_A = F_reduced
                F_mod = F_reduced + self.lambda_c_tensor() * F_reduced * C_bt
            else:
                F_A = F_reduced * (1.0 + A_bt)
                AC = A * C
                AC_bt = AC.repeat(1, T, 1, 1).reshape(B * T, 1, Hs, Ws)
                F_mod = F_A + self.lambda_c_tensor() * F_A * AC_bt

        Y = self.refine(self.deconv(F_mod)).reshape(B, T, 1, self.H, self.W)

        if not return_intermediates:
            return Y

        if D is None or G is None or C is None:
            try:
                D, G, C = self.context_components(raw_input, Hs, Ws)
            except Exception:
                pass
        return Y, {
            "F_dec": F_dec,
            "A": A,
            "D": D,
            "G": G,
            "C": C,
            "A_times_C": (A * C) if C is not None else None,
            "F_reduced": F_reduced,
            "F_A": F_A,
            "F_mod": F_mod,
            "lambda_C": self.lambda_c_tensor().detach(),
        }


# -----------------------------------------------------------------------------
# Full MSPformer
# -----------------------------------------------------------------------------
class MSPformer(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        d: int = 128,
        scales: Sequence[int] = (4, 8, 16),
        H: int = 96,
        W: int = 96,
        T_in: int = 6,
        T_out: int = 1,
        num_heads: int = 8,
        depth: int = 4,
        pdm_mode: str = "full",
    ):
        super().__init__()
        self.in_ch, self.d = int(in_ch), int(d)
        self.scales = list(scales)
        self.H, self.W = int(H), int(W)
        self.T_in, self.T_out = int(T_in), int(T_out)
        self.p_min = min(self.scales)
        self.Hs, self.Ws = self.H // self.p_min, self.W // self.p_min

        self.mspe = MSPE(in_ch=in_ch, embed_dim=d, scales=self.scales)
        self.stacked_sdab = StackedSDAB(
            d=d,
            num_heads=num_heads,
            scales=self.scales,
            H=H,
            W=W,
            depth=depth,
        )
        self.tgr = TGR(scales=self.scales, H=H, W=W, d=d)
        self.pdm = PDM(
            p_min=self.p_min,
            H=H,
            W=W,
            d=d,
            mid_ch=64,
            T_out=T_out,
            temporal_mode="transformer",
            mode=pdm_mode,
        )

    def forward(self, x: torch.Tensor, return_intermediates: bool = False):
        if x.ndim != 5:
            raise ValueError(f"MSPformer expects [B,T,C,H,W], got {tuple(x.shape)}")

        x_precip = x[:, :, 0:1]
        F_mspe = self.mspe(x)
        F_sdab = self.stacked_sdab(F_mspe)
        F_agg, alpha = self.tgr(F_sdab, x_precip)

        if not return_intermediates:
            return self.pdm(F_agg, raw_input=x, return_intermediates=False)

        Y, pdm_info = self.pdm(F_agg, raw_input=x, return_intermediates=True)
        info = {
            "MSPE": F_mspe,
            "StackedSDAB": F_sdab,
            "F_agg": F_agg,
            "alpha": alpha,
            **pdm_info,
        }
        return Y, info


def build_mspformer(**kwargs) -> MSPformer:
    return MSPformer(**kwargs)
