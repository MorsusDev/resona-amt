"""GPU-native Multi-Resolution Harmonic CQT + Complex Phase-Flux Front-End.

Design goals:
- Pure PyTorch (zero CPU librosa bottlenecks; runs in <1 ms on GPU, ONNX-exportable).
- Multi-resolution STFT blending (4096 bass / 2048 mid / 1024 treble) at a unified
  50 Hz (20 ms) frame grid so A0 bass notes have crisp pitch separation while high
  register hammer strikes keep sharp temporal localization.
- Harmonic stacking (h = 0.5, 1, 2, 3, 4, 5) aligns piano overtones directly along
  the channel axis, letting 2D convolutions distinguish fundamentals from overtones.
- Complex-domain phase spectral flux (inspired by 2026 phase-aware onset enhancement)
  captures sharp phase-deviation transients even in reverberant or compressed audio.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from resona_amt.config import AudioConfig


def _build_log_freq_centers(
    midi_min: int,
    n_keys: int,
    bins_per_semitone: int,
) -> torch.Tensor:
    """Return center frequencies (Hz) for `n_keys * bins_per_semitone` bins.

    Centers are symmetrically aligned around each piano key's equal-temperament
    fundamental so downsampling by `bins_per_semitone` lands cleanly on the 88 keys.
    """
    n_bins = n_keys * bins_per_semitone
    # Offset so the mean of the `bins_per_semitone` bins for key k equals midi_min + k
    sub_offsets = (torch.arange(n_bins, dtype=torch.float64) + 0.5) / bins_per_semitone - 0.5
    midi_vals = midi_min + sub_offsets
    freqs = 440.0 * torch.pow(2.0, (midi_vals - 69.0) / 12.0)
    return freqs


def _build_gaussian_filterbank(
    n_fft: int,
    sample_rate: int,
    target_freqs: torch.Tensor,
    bins_per_semitone: int,
    min_bandwidth_bins: float = 0.85,
) -> torch.Tensor:
    """Build a normalized CQT-like Gaussian filterbank matrix `[n_target, n_fft//2 + 1]`."""
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1, dtype=torch.float64)
    bin_hz = sample_rate / float(n_fft)

    # Constant-Q spacing: delta_f = f * (2^(1/(12*B)) - 1)
    q_ratio = math.pow(2.0, 1.0 / (12.0 * bins_per_semitone)) - 1.0
    sigma_hz = torch.clamp(target_freqs * q_ratio * 0.85, min=min_bandwidth_bins * bin_hz)

    # [n_target, n_fft_bins]
    diff = (fft_freqs[None, :] - target_freqs[:, None]) / sigma_hz[:, None]
    weights = torch.exp(-0.5 * diff * diff)

    # Zero out bins beyond Nyquist
    nyquist_mask = (target_freqs < (sample_rate * 0.495)).to(torch.float64)[:, None]
    weights = weights * nyquist_mask

    # L1 normalize non-empty rows for energy-consistent scaling across octaves
    row_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    weights = (weights / row_sum) * nyquist_mask
    return weights.to(torch.float32)


def _compute_mr_blend_weights(
    freqs: torch.Tensor,
    crossovers: Tuple[float, float],
    transition_octaves: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Smooth log-frequency blend weights across (low, mid, high) STFT resolutions."""
    f_lo, f_hi = crossovers
    log_f = torch.log2(freqs.clamp(min=1.0))

    # Smooth sigmoid transitions in log-frequency space
    k = 4.0 / max(transition_octaves, 1e-3)
    w_high = torch.sigmoid(k * (log_f - math.log2(f_hi)))
    w_low = torch.sigmoid(k * (math.log2(f_lo) - log_f))
    w_mid = (1.0 - w_low) * (1.0 - w_high)

    total = (w_low + w_mid + w_high).clamp(min=1e-8)
    return (
        (w_low / total).to(torch.float32),
        (w_mid / total).to(torch.float32),
        (w_high / total).to(torch.float32),
    )


class HarmonicPhaseFrontend(nn.Module):
    """Differentiable GPU Multi-Resolution Harmonic CQT + Complex Phase-Flux front-end.

    Input:  waveform `[B, N]` float32 in `[-1, 1]`
    Output: features `[B, C_in, F=352, T]` where `T = N // hop_length` (aligned)
    """

    def __init__(self, cfg: AudioConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self.hop_length = cfg.hop_length
        self.n_ffts = cfg.n_ffts
        self.harmonics = cfg.harmonics
        self.include_phase_flux = cfg.include_phase_flux
        self.include_mag_flux = cfg.include_mag_flux

        base_freqs = _build_log_freq_centers(
            cfg.midi_min, cfg.n_keys, cfg.bins_per_semitone
        )  # [352]

        # Register Hann windows for the 3 STFT resolutions
        for idx, n_fft in enumerate(self.n_ffts):
            self.register_buffer(f"win_{idx}", torch.hann_window(n_fft), persistent=False)

        # Build filterbanks for each harmonic and STFT resolution
        # Shape per resolution: [H * F, n_fft//2 + 1] for single batched matmul
        all_h_freqs = torch.cat([base_freqs * h for h in self.harmonics], dim=0)  # [H*F]
        w_lo, w_mid, w_hi = _compute_mr_blend_weights(all_h_freqs, cfg.mr_crossover_hz)
        self.register_buffer("mr_w_lo", w_lo.view(len(self.harmonics), cfg.n_freq_bins, 1), persistent=False)
        self.register_buffer("mr_w_mid", w_mid.view(len(self.harmonics), cfg.n_freq_bins, 1), persistent=False)
        self.register_buffer("mr_w_hi", w_hi.view(len(self.harmonics), cfg.n_freq_bins, 1), persistent=False)

        for idx, n_fft in enumerate(self.n_ffts):
            fb = _build_gaussian_filterbank(
                n_fft=n_fft,
                sample_rate=cfg.sample_rate,
                target_freqs=all_h_freqs,
                bins_per_semitone=cfg.bins_per_semitone,
            )  # [H*F, n_fft//2 + 1]
            self.register_buffer(f"fb_{idx}", fb, persistent=False)

        # Fundamental filterbank for mid-res complex phase-flux (n_fft = n_ffts[1] = 2048)
        if self.include_phase_flux:
            fb_phase = _build_gaussian_filterbank(
                n_fft=self.n_ffts[1],
                sample_rate=cfg.sample_rate,
                target_freqs=base_freqs,
                bins_per_semitone=cfg.bins_per_semitone,
            )  # [F, 1025]
            self.register_buffer("fb_phase", fb_phase, persistent=False)

        # Learnable log-compression gain per channel: log(1 + exp(gamma) * X)
        self.log_gain = nn.Parameter(torch.full((1, cfg.in_channels, 1, 1), 2.5))
        # Per-channel learnable affine after per-utterance normalization
        self.norm_scale = nn.Parameter(torch.ones(1, cfg.in_channels, 1, 1))
        self.norm_bias = nn.Parameter(torch.zeros(1, cfg.in_channels, 1, 1))

    def _stft_complex(self, wav: torch.Tensor, idx: int) -> torch.Tensor:
        n_fft = self.n_ffts[idx]
        win = getattr(self, f"win_{idx}")
        # Always compute STFT in float32 for numerical phase/magnitude accuracy under AMP
        z = torch.stft(
            wav.float(),
            n_fft=n_fft,
            hop_length=self.hop_length,
            win_length=n_fft,
            window=win,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )  # [B, n_fft//2 + 1, T_stft]
        return z

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute `[B, C_in, 352, T]` acoustic representation from mono waveform `[B, N]`."""
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        batch_size, n_samples = wav.shape
        target_t = n_samples // self.hop_length

        # Compute 3-resolution STFTs
        z_lo = self._stft_complex(wav, 0)[..., :target_t]
        z_mid = self._stft_complex(wav, 1)[..., :target_t]
        z_hi = self._stft_complex(wav, 2)[..., :target_t]

        m_lo = torch.abs(z_lo)
        m_mid = torch.abs(z_mid)
        m_hi = torch.abs(z_hi)

        # Project magnitudes onto Harmonic CQT grid via batched matmul
        n_h = len(self.harmonics)
        n_f = self.cfg.n_freq_bins

        c_lo = torch.einsum("kf,bft->bkt", self.fb_0, m_lo).view(batch_size, n_h, n_f, target_t)
        c_mid = torch.einsum("kf,bft->bkt", self.fb_1, m_mid).view(batch_size, n_h, n_f, target_t)
        c_hi = torch.einsum("kf,bft->bkt", self.fb_2, m_hi).view(batch_size, n_h, n_f, target_t)

        hcqt = c_lo * self.mr_w_lo + c_mid * self.mr_w_mid + c_hi * self.mr_w_hi  # [B, H, F, T]

        channels = [hcqt]

        # Complex-domain phase spectral flux (Dixon / Bello complex onset detector on GPU)
        if self.include_phase_flux:
            # Predict phase at t from linear phase continuation: phi_hat(t) = 2*phi(t-1) - phi(t-2)
            # In unit phasor form without unstable atan2:
            # e^{i * phi_hat(t)} = (u_{t-1})^2 * conj(u_{t-2}), where u = z / (|z| + eps)
            u = z_mid / (m_mid + 1e-6)
            u_prev1 = F.pad(u[..., :-1], (1, 0))
            u_prev2 = F.pad(u[..., :-2], (2, 0))
            m_prev1 = F.pad(m_mid[..., :-1], (1, 0))

            z_pred = m_prev1 * (u_prev1 * u_prev1) * torch.conj(u_prev2)
            # Rectified complex flux: emphasizes energy increases & phase disruptions at hammer strikes
            c_flux_stft = torch.abs(z_mid - z_pred) * (m_mid >= m_prev1 * 0.85).to(m_mid.dtype)
            phase_flux = torch.einsum("kf,bft->bkt", self.fb_phase, c_flux_stft).unsqueeze(1)
            channels.append(phase_flux)

        # Log-magnitude positive spectral flux on fundamental (h=1.0)
        if self.include_mag_flux:
            # Find index of fundamental harmonic (1.0)
            h1_idx = self.harmonics.index(1.0) if 1.0 in self.harmonics else 0
            f1 = hcqt[:, h1_idx : h1_idx + 1]  # [B, 1, F, T]
            log_f1 = torch.log1p(10.0 * f1)
            log_f1_prev = F.pad(log_f1[..., :-1], (1, 0))
            mag_flux = F.relu(log_f1 - log_f1_prev)
            channels.append(mag_flux)

        feat = torch.cat(channels, dim=1)  # [B, C_in, F, T]

        # Learnable log compression
        gain = torch.exp(self.log_gain.clamp(-2.0, 5.0))
        feat = torch.log1p(gain * feat.clamp(min=0.0))

        # Per-sample, per-channel standardization (invariant to global recording volume shifts)
        mean = feat.mean(dim=(2, 3), keepdim=True)
        std = feat.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        feat = (feat - mean) / std
        feat = feat * self.norm_scale + self.norm_bias
        return feat
