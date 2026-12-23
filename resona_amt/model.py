"""Resona-AMT Core Architecture (2026):
- GPU Harmonic + Phase-Flux Front-End
- Pitch-Equivariant ConvNeXt-V2 2D Audio Stem (352 bins -> 88 pitch streams + 3 pedal tokens)
- Axial RoPE-Conformer Backbone (Freq Self-Attn + Time Conformer Conv + Time Self-Attn + SwiGLU)
- Banded Neural Semi-CRF Note Interval Head
- Sub-Frame Onset/Offset Regression (<2 ms timing), Distributional Velocity, and Continuous 3-Pedal Heads
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from resona_amt.config import ResonaConfig
from resona_amt.features import HarmonicPhaseFrontend
from resona_amt.semi_crf import BandedSemiCRFHead


class FusedRMSNorm(nn.Module):
    """AMP-friendly RMSNorm that casts weight to input dtype to unlock fused CUDA kernels."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


# ---------------------------------------------------------------------------
# Building Blocks: 1D RoPE, ConvNeXt-V2 2D, SwiGLU, Axial RoPE-Conformer
# ---------------------------------------------------------------------------


class RotaryEmbedding(nn.Module):
    """1D Rotary Position Embedding (RoPE) with automatic sequence caching."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self._cos: Optional[torch.Tensor] = None
        self._sin: Optional[torch.Tensor] = None

    def get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        if self._cos is None or seq_len > self._cached_len or self._cos.device != device:
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))  # [S, D/2]
            emb = torch.cat((freqs, freqs), dim=-1)  # [S, D]
            self._cos = emb.cos()[None, None, :, :]  # [1, 1, S, D]
            self._sin = emb.sin()[None, None, :, :]
            self._cached_len = seq_len
        return self._cos[:, :, :seq_len, :].to(dtype), self._sin[:, :, :seq_len, :].to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to `x: [B, H, S, D]`."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin


class RoPESelfAttention(nn.Module):
    """Multi-head self-attention with 1D RoPE, QK-Norm, SDPA, and NeurIPS 2025 Qwen Gated Attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        gated: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must divide n_heads ({n_heads})"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.gated = gated

        proj_mult = 4 if gated else 3
        self.qkv = nn.Linear(d_model, proj_mult * d_model, bias=False)
        self.q_norm = FusedRMSNorm(self.head_dim)
        self.k_norm = FusedRMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `[N, S, D]` -> `[N, S, D]`."""
        n, s, d = x.shape
        if self.gated:
            qkvg = self.qkv(x).view(n, s, 4, self.n_heads, self.head_dim)
            q, k, v, g = qkvg.unbind(dim=2)  # each [N, S, H, D_h]
        else:
            qkv = self.qkv(x).view(n, s, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            g = None

        q = self.q_norm(q).transpose(1, 2)  # [N, H, S, D_h]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rope.get_cos_sin(s, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        out = out.transpose(1, 2).contiguous().view(n, s, d)
        if g is not None:
            # Qwen NeurIPS 2025 G1 element-wise sigmoid gate right after SDPA
            out = out * torch.sigmoid(g.reshape(n, s, d))
        return self.out_proj(out)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network (modern LLM-grade FFN)."""

    def __init__(self, d_model: int, mult: float = 2.667, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = int(round(d_model * mult / 32.0) * 32)
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        if x1.dtype == torch.float16:
            # Compute quadratic SiLU(x1)*x2 and w3 projection in float32 on Turing FP16 GPUs:
            # preserves exact checkpoint compatibility while eliminating 65504 FP16 overflow permanently.
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                gated = F.silu(x1.float()) * x2.float()
                return self.w3(self.drop(gated))
        return self.w3(self.drop(F.silu(x1) * x2))


class ConformerTimeConv(nn.Module):
    """Conformer-style Gated Depthwise 1D Conv along time (fast, TPU/CUDA/ONNX native)."""

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd for symmetric padding"
        self.norm = FusedRMSNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model, bias=False)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self.gn = nn.GroupNorm(num_groups=min(8, d_model), num_channels=d_model)
        self.pw2 = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `[N, T, D]` -> `[N, T, D]`."""
        u, g = self.pw1(self.norm(x)).chunk(2, dim=-1)
        h = (u * torch.sigmoid(g)).transpose(1, 2)  # [N, D, T]
        h = F.silu(self.gn(self.dw(h))).transpose(1, 2)  # [N, T, D]
        return self.drop(self.pw2(h))


class GRN2d(nn.Module):
    """Global Response Normalization (from ConvNeXt V2) for sharp feature selectivity."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x.float(), p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return x + (self.gamma * (x * nx.to(x.dtype)) + self.beta)


class ConvNeXtV2Block2d(nn.Module):
    """Pitch-equivariant 2D ConvNeXt-V2 block operating on `[B, C, F, T]`."""

    def __init__(self, dim: int, kernel_size: tuple = (7, 5), dropout: float = 0.05) -> None:
        super().__init__()
        pad = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.dw = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = nn.GroupNorm(num_groups=min(8, dim), num_channels=dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.grn = GRN2d(dim * 2)
        self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = F.gelu(self.pw1(h))
        h = self.grn(h)
        h = self.drop(self.pw2(h))
        return x + h


class PitchEquivariantStem(nn.Module):
    """Downsamples `[B, C_in, 352, T]` -> `[B, T, 88, d_model]` while preserving pitch alignment."""

    def __init__(
        self,
        in_channels: int,
        d_model: int,
        stem_blocks: tuple = (2, 2),
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        mid_dim = max(64, d_model // 2)
        # Stage 1: 352 -> 176 frequency bins, time untouched
        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_dim, kernel_size=(4, 5), stride=(2, 1), padding=(1, 2)),
            nn.GroupNorm(min(8, mid_dim), mid_dim),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            *[ConvNeXtV2Block2d(mid_dim, kernel_size=(7, 5), dropout=dropout) for _ in range(stem_blocks[0])]
        )
        # Stage 2: 176 -> 88 piano keys, time untouched
        self.down2 = nn.Sequential(
            nn.Conv2d(mid_dim, d_model, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
            nn.GroupNorm(min(8, d_model), d_model),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            *[ConvNeXtV2Block2d(d_model, kernel_size=(5, 5), dropout=dropout) for _ in range(stem_blocks[1])]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C_in, 352, T]` -> `[B, T, 88, D]`."""
        x = self.stage1(self.down1(x))
        x = self.stage2(self.down2(x))
        return x.permute(0, 3, 2, 1).contiguous()  # [B, T, 88, D]


class AxialRoPEConformerBlock(nn.Module):
    """Factorized 2D Axial Time-Frequency Block:
    1. Frequency-Axis RoPE Self-Attention across the 88 piano keys + 3 pedal tokens.
    2. Time-Axis Conformer Gated Depthwise Conv (local transients & sustain envelopes).
    3. Time-Axis RoPE Self-Attention (long-range sustain, decay, and rhythm context).
    4. SwiGLU Feed-Forward Network.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: float = 2.667,
        conv_kernel_size: int = 15,
        dropout: float = 0.1,
        gated_attention: bool = True,
    ) -> None:
        super().__init__()
        self.norm_freq = FusedRMSNorm(d_model)
        self.attn_freq = RoPESelfAttention(d_model, n_heads, dropout=dropout, gated=gated_attention)

        self.time_conv = ConformerTimeConv(d_model, kernel_size=conv_kernel_size, dropout=dropout)

        self.norm_time = FusedRMSNorm(d_model)
        self.attn_time = RoPESelfAttention(d_model, n_heads, dropout=dropout, gated=gated_attention)

        self.norm_ffn = FusedRMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mult=ffn_mult, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `[B, T, P, D]` -> `[B, T, P, D]`."""
        b, t, p, d = x.shape

        # 1. Frequency axis: [B*T, P, D]
        xf = x.reshape(b * t, p, d)
        xf = xf + self.drop(self.attn_freq(self.norm_freq(xf)))
        x = xf.view(b, t, p, d)

        # 2. Time axis: [B*P, T, D]
        xt = x.permute(0, 2, 1, 3).contiguous().view(b * p, t, d)
        xt = xt + self.time_conv(xt)
        xt = xt + self.drop(self.attn_time(self.norm_time(xt)))
        x = xt.view(b, p, t, d).permute(0, 2, 1, 3).contiguous()

        # 3. Pointwise SwiGLU FFN
        x = x + self.drop(self.ffn(self.norm_ffn(x)))
        return x


# ---------------------------------------------------------------------------
# Full Model: ResonaAMT
# ---------------------------------------------------------------------------


class ResonaAMT(nn.Module):
    """Complete From-Scratch 2026 Piano Audio-to-MIDI Model."""

    def __init__(self, cfg: ResonaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        a_cfg = cfg.audio
        m_cfg = cfg.model

        self.frontend = HarmonicPhaseFrontend(a_cfg)
        self.stem = PitchEquivariantStem(
            in_channels=a_cfg.in_channels,
            d_model=m_cfg.d_model,
            stem_blocks=m_cfg.stem_blocks,
            dropout=m_cfg.dropout * 0.5,
        )

        # Learned pitch identity embeddings (lets model distinguish A0 timbre vs C8 timbre)
        self.pitch_embed = nn.Parameter(torch.randn(1, 1, a_cfg.n_keys, m_cfg.d_model) * 0.02)
        # 3 global pedal tokens (CC64 sustain, CC66 sostenuto, CC67 una corda)
        self.pedal_tokens = nn.Parameter(torch.randn(1, 1, m_cfg.n_pedals, m_cfg.d_model) * 0.02)
        self.pedal_pool_proj = nn.Linear(2 * m_cfg.d_model, m_cfg.d_model, bias=False)

        self.blocks = nn.ModuleList(
            [
                AxialRoPEConformerBlock(
                    d_model=m_cfg.d_model,
                    n_heads=m_cfg.n_heads,
                    ffn_mult=m_cfg.ffn_mult,
                    conv_kernel_size=m_cfg.conv_kernel_size,
                    dropout=m_cfg.dropout,
                    gated_attention=m_cfg.gated_attention,
                )
                for _ in range(m_cfg.n_layers)
            ]
        )
        self.final_norm = FusedRMSNorm(m_cfg.d_model)

        # Primary Event Head: Banded Neural Semi-CRF
        self.semi_crf = BandedSemiCRFHead(
            d_model=m_cfg.d_model,
            proj_dim=m_cfg.crf_proj_dim,
            max_len=m_cfg.max_note_frames,
        )

        # Auxiliary Frame / Onset / Offset logits (for deep supervision + 1D OT loss)
        self.aux_head = nn.Linear(m_cfg.d_model, 3)

        # Sub-frame timing regression head: (delta_onset, delta_offset) in [-0.5, +0.5] frames
        self.subframe_head = nn.Sequential(
            nn.Linear(m_cfg.d_model, m_cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(m_cfg.d_model // 2, 2),
        )

        # Distributional expressive velocity head (128 MIDI velocity classes)
        self.velocity_head = nn.Sequential(
            nn.Linear(m_cfg.d_model, m_cfg.d_model),
            nn.SiLU(),
            nn.Linear(m_cfg.d_model, m_cfg.n_velocity_bins),
        )

        # Continuous 3-pedal curve head (outputs in [0, 1] -> scaled to MIDI CC 0..127)
        self.pedal_head = nn.Sequential(
            nn.Linear(m_cfg.d_model, m_cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(m_cfg.d_model // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Depth-scaled residual output projections keep activation variance ~1 across layers
        res_std = 0.02 / math.sqrt(max(1, 2 * self.cfg.model.n_layers))
        for blk in self.blocks:
            nn.init.trunc_normal_(blk.attn_freq.out_proj.weight, std=res_std)
            nn.init.trunc_normal_(blk.attn_time.out_proj.weight, std=res_std)
            nn.init.trunc_normal_(blk.time_conv.pw2.weight, std=res_std)
            nn.init.trunc_normal_(blk.ffn.w3.weight, std=res_std)
        # Initialize aux logits slightly negative (piano roll is sparse)
        nn.init.constant_(self.aux_head.bias, -2.5)

    def _effective_ckpt_mode(self) -> str:
        mode = self.cfg.model.checkpoint_mode
        if mode == "none" and self.cfg.model.gradient_checkpointing:
            return "full"
        return mode

    def _apply_spec_time_mask(self, feat: torch.Tensor) -> torch.Tensor:
        """Gentle GPU SpecAugment time-masking (1-2 short 40-100ms bands per masked clip)."""
        p = self.cfg.model.spec_time_mask_prob
        if not self.training or p <= 0.0 or feat.shape[-1] < 16:
            return feat
        b, _, _, t_len = feat.shape
        mask = torch.ones((b, 1, 1, t_len), device=feat.device, dtype=feat.dtype)
        for bi in range(b):
            if torch.rand((), device=feat.device).item() < p:
                n_bands = 1 + int(torch.randint(0, 2, (1,), device=feat.device).item())
                for _ in range(n_bands):
                    w = int(torch.randint(2, 6, (1,), device=feat.device).item())  # 40-100 ms
                    t0 = int(torch.randint(0, max(1, t_len - w), (1,), device=feat.device).item())
                    mask[bi, :, :, t0 : t0 + w] = 0.0
        return feat * mask

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        wav: torch.Tensor,
        return_crf_scores: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass from raw waveform `[B, N]` to Semi-CRF + expressive predictions."""
        ckpt_mode = self._effective_ckpt_mode() if self.training else "none"
        ckpt_stem = ckpt_mode in ("stem", "full")
        ckpt_blocks = ckpt_mode == "full"

        feat = self.frontend(wav)  # [B, C_in, 352, T]
        feat = self._apply_spec_time_mask(feat)

        if ckpt_stem:
            h_keys = checkpoint(self.stem, feat, use_reentrant=False) + self.pitch_embed
        else:
            h_keys = self.stem(feat) + self.pitch_embed  # [B, T, 88, D]

        # Initialize 3 pedal tokens from global frame mean+max acoustic summary
        mean_pool = h_keys.mean(dim=2, keepdim=True)
        max_pool = h_keys.amax(dim=2, keepdim=True)
        global_ctx = self.pedal_pool_proj(torch.cat((mean_pool, max_pool), dim=-1))  # [B, T, 1, D]
        h_pedals = global_ctx.expand(-1, -1, self.cfg.model.n_pedals, -1) + self.pedal_tokens

        h = torch.cat((h_keys, h_pedals), dim=2)  # [B, T, 91, D]

        for blk in self.blocks:
            if ckpt_blocks:
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)

        h = self.final_norm(h)
        n_keys = self.cfg.audio.n_keys
        h_keys_out = h[:, :, :n_keys, :]  # [B, T, 88, D]
        h_ped_out = h[:, :, n_keys:, :]  # [B, T, 3, D]

        # Output heads in float32 for bulletproof FP16 logit stability on Turing GPUs
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h_keys_f = h_keys_out.float()
            h_ped_f = h_ped_out.float()
            aux = self.aux_head(h_keys_f).permute(0, 2, 1, 3)  # [B, 88, T, 3]
            subframe = 0.5 * torch.tanh(self.subframe_head(h_keys_f)).permute(0, 2, 1, 3)  # [B, 88, T, 2]
            if ckpt_stem:
                vel_logits = checkpoint(self.velocity_head, h_keys_f, use_reentrant=False).permute(0, 2, 1, 3)
            else:
                vel_logits = self.velocity_head(h_keys_f).permute(0, 2, 1, 3)  # [B, 88, T, 128]
            pedal_pred = torch.sigmoid(self.pedal_head(h_ped_f).squeeze(-1))  # [B, T, 3]

        out: Dict[str, torch.Tensor] = {
            "aux_frame_logits": aux[..., 0],
            "aux_onset_logits": aux[..., 1],
            "aux_offset_logits": aux[..., 2],
            "subframe_onset": subframe[..., 0],
            "subframe_offset": subframe[..., 1],
            "velocity_logits": vel_logits,
            "pedal_pred": pedal_pred,
        }

        if return_crf_scores:
            if ckpt_blocks:
                s_off, psi_band, e_frame, e_on, e_off = checkpoint(
                    self.semi_crf.compute_scores, h_keys_out, use_reentrant=False
                )
            else:
                s_off, psi_band, e_frame, e_on, e_off = self.semi_crf.compute_scores(h_keys_out)
            out["crf_s_off"] = s_off
            out["crf_psi_band"] = psi_band
            out["crf_e_frame"] = e_frame
            out["crf_e_on"] = e_on
            out["crf_e_off"] = e_off

        return out
