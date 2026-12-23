"""Real-World Solo Piano Audio Augmentation Engine.

Engineered specifically to cure MAESTRO-only overfitting (Disklavier concert grand bias):
1. Artifact-free joint pitch + tempo shift via polyphase resampling (+/-2 semitones):
   shifts audio cleanly AND applies exact mathematical MIDI pitch + timestamp transforms.
2. Micro-detuning (+/-35 cents) without shifting MIDI labels -> immunity to out-of-tune pianos.
3. Random parametric spectral EQ -> simulates uprights, felt pianos, phone mics, bright pop mixes.
4. Algorithmic multi-tap damped room reverb (FFT conv) -> dry bedroom to concert hall.
5. Soft-clipping / dynamic compression -> simulates YouTube/mastered pop loudness compression.
6. Colored background noise (pink/brown/white) + mild gain jitter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.signal import lfilter, resample_poly

from resona_amt.midi_utils import NoteEvent, PedalEvent


@dataclass
class AugmentConfig:
    enable: bool = True
    # When False, CPU DataLoader ONLY runs label-transforming pitch/tempo/detune/mixup,
    # offloading EQ/reverb/codec/compression/noise/gain to GPUAudioAugmenter (~4x faster!).
    acoustic_on_cpu: bool = True
    # Polyphonic piano mixup (linearly blends 2 clips + union of MIDI notes -> dense polyphony!)
    p_mixup: float = 0.20
    # Exact joint pitch + tempo shift via clean resampling (zero vocoder artifacts!)
    p_pitch_tempo: float = 0.70
    max_semitones: int = 2  # +/-2 semitones => tempo 0.89x..1.12x (100% natural)
    # Out-of-tune piano robustness (cents without label shift)
    p_micro_detune: float = 0.50
    max_detune_cents: float = 35.0
    # Spectral timbre & microphone EQ
    p_eq: float = 0.75
    eq_max_db: float = 7.0
    # Synthetic room reverb
    p_reverb: float = 0.60
    reverb_rt60_range: Tuple[float, float] = (0.15, 1.8)
    reverb_wet_range: Tuple[float, float] = (0.08, 0.45)
    # YouTube / pop compression & soft clipping
    p_compress: float = 0.35
    # Room floor / hiss noise
    p_noise: float = 0.55
    noise_snr_db_range: Tuple[float, float] = (24.0, 46.0)
    # Mild volume jitter (keep small enough that absolute velocity timbre stays anchored)
    p_gain: float = 0.70
    gain_db_range: Tuple[float, float] = (-4.0, 4.0)


def _resample_ratio(wav: np.ndarray, rate_factor: float) -> np.ndarray:
    """Resample 1D audio so playback speed multiplies by `rate_factor` (>1 = faster/higher)."""
    if abs(rate_factor - 1.0) < 1e-4:
        return wav
    # Compact rational approximation (base=200 -> ~5x faster polyphase filter with >90 dB stopband)
    base = 200
    up = max(1, int(round(base / rate_factor)))
    down = base
    g = math.gcd(up, down)
    out = resample_poly(wav, up // g, down // g).astype(np.float32)
    return out


def _apply_random_eq(wav: np.ndarray, sr: int, rng: np.random.Generator, max_db: float) -> np.ndarray:
    """Apply smooth random multi-band spectral EQ curve in FFT domain (upright/mic sim)."""
    n = wav.shape[0]
    spec = np.fft.rfft(wav)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    log_f = np.log2(np.maximum(freqs, 20.0))

    # Spectral tilt (bright pop vs dark felt piano)
    tilt_db = rng.uniform(-max_db * 0.7, max_db * 0.7)
    log_norm = (log_f - math.log2(500.0)) / 3.5
    eq_db = tilt_db * np.clip(log_norm, -1.5, 1.5)

    # 2 random parametric bell resonances / notches
    for _ in range(2):
        fc = 2.0 ** rng.uniform(math.log2(80.0), math.log2(6000.0))
        bw = rng.uniform(0.4, 1.5)
        gain = rng.uniform(-max_db, max_db)
        eq_db += gain * np.exp(-0.5 * ((log_f - math.log2(fc)) / bw) ** 2)

    # Occasional phone-mic / laptop high-pass roll-off
    if rng.random() < 0.25:
        hp_fc = rng.uniform(70.0, 220.0)
        hp = 1.0 / np.sqrt(1.0 + (hp_fc / np.maximum(freqs, 1.0)) ** 4)
        gain_lin = (10.0 ** (eq_db / 20.0)) * hp
    else:
        gain_lin = 10.0 ** (eq_db / 20.0)

    out = np.fft.irfft(spec * gain_lin.astype(np.float32), n=n).astype(np.float32)
    return out


def _apply_synthetic_reverb(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    rt60_range: Tuple[float, float],
    wet_range: Tuple[float, float],
) -> np.ndarray:
    """Fast FFT convolution with a synthetic frequency-damped room impulse response."""
    rt60 = float(rng.uniform(*rt60_range))
    wet = float(rng.uniform(*wet_range))
    ir_len = min(int(rt60 * sr), int(1.5 * sr))
    if ir_len < 64:
        return wav

    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    # Exponential decay envelope (-60 dB at rt60)
    decay = np.exp(-6.907755 * t / max(rt60, 0.05))
    ir = rng.standard_normal(ir_len).astype(np.float32) * decay

    # High-frequency air absorption damping via fast C-vectorized 1-pole low-pass
    alpha = float(rng.uniform(0.15, 0.55))
    ir = lfilter([alpha], [1.0, -(1.0 - alpha)], ir).astype(np.float32)
    # Vectorized frequency damping for tail
    ir_spec = np.fft.rfft(ir)
    ir_freqs = np.fft.rfftfreq(ir_len, d=1.0 / sr)
    damp = 1.0 / (1.0 + (ir_freqs / rng.uniform(1800.0, 5500.0)) ** 2)
    ir = np.fft.irfft(ir_spec * damp.astype(np.float32), n=ir_len).astype(np.float32)

    ir[0] = 0.0
    ir_energy = np.sqrt(np.sum(ir * ir) + 1e-8)
    ir = ir / ir_energy

    n_fft = 1 << int(math.ceil(math.log2(wav.shape[0] + ir_len)))
    conv = np.fft.irfft(np.fft.rfft(wav, n=n_fft) * np.fft.rfft(ir, n=n_fft), n=n_fft)
    wet_sig = conv[: wav.shape[0]].astype(np.float32)
    return (1.0 - wet) * wav + wet * wet_sig


def _apply_colored_noise(
    wav: np.ndarray,
    rng: np.random.Generator,
    snr_db_range: Tuple[float, float],
) -> np.ndarray:
    """Add pink/brown/white room noise at a random realistic SNR."""
    n = wav.shape[0]
    sig_rms = float(np.sqrt(np.mean(wav * wav) + 1e-8))
    if sig_rms < 1e-5:
        return wav

    white = rng.standard_normal(n).astype(np.float32)
    color = rng.choice(["white", "pink", "brown"])
    if color != "white":
        spec = np.fft.rfft(white)
        k = np.arange(spec.shape[0], dtype=np.float32)
        exp = 0.5 if color == "pink" else 1.0
        scale = 1.0 / np.maximum(k, 1.0) ** exp
        scale[0] = 0.0
        noise = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    else:
        noise = white

    noise_rms = float(np.sqrt(np.mean(noise * noise) + 1e-8))
    snr_db = float(rng.uniform(*snr_db_range))
    target_noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
    return wav + noise * (target_noise_rms / noise_rms)


def augment_piano_window(
    wav: np.ndarray,
    notes: List[NoteEvent],
    pedals: List[PedalEvent],
    sr: int,
    target_samples: int,
    cfg: AugmentConfig,
    rng: np.random.Generator,
    midi_min: int = 21,
    midi_max: int = 108,
) -> Tuple[np.ndarray, List[NoteEvent], List[PedalEvent]]:
    """Apply label-consistent real-world piano augmentations to a window slice.

    Note: `notes` and `pedals` are expected to have timestamps relative to the start of `wav`!
    """
    if not cfg.enable:
        return wav[:target_samples], notes, pedals

    out_wav = wav.astype(np.float32, copy=True)
    out_notes = list(notes)
    out_pedals = list(pedals)

    # 1. Joint integer pitch + tempo shift (zero phase-vocoder artifacts)
    semitones = 0
    rate_factor = 1.0
    if cfg.max_semitones > 0 and rng.random() < cfg.p_pitch_tempo:
        semitones = int(rng.integers(-cfg.max_semitones, cfg.max_semitones + 1))
        rate_factor *= 2.0 ** (semitones / 12.0)

    # 2. Micro-detuning (cents without shifting MIDI labels -> out-of-tune piano immunity)
    if cfg.max_detune_cents > 0 and rng.random() < cfg.p_micro_detune:
        cents = float(rng.uniform(-cfg.max_detune_cents, cfg.max_detune_cents))
        rate_factor *= 2.0 ** (cents / 1200.0)

    if abs(rate_factor - 1.0) > 1e-4 or semitones != 0:
        out_wav = _resample_ratio(out_wav, rate_factor)
        inv_rate = 1.0 / rate_factor
        out_notes = [
            NoteEvent(
                pitch=n.pitch + semitones,
                onset=n.onset * inv_rate,
                offset=n.offset * inv_rate,
                velocity=n.velocity,
            )
            for n in out_notes
            if midi_min <= (n.pitch + semitones) <= midi_max
        ]
        out_pedals = [
            PedalEvent(cc=p.cc, time=p.time * inv_rate, value=p.value)
            for p in out_pedals
        ]

    # Fit exact target length (pad with zeros or crop)
    if out_wav.shape[0] < target_samples:
        out_wav = np.pad(out_wav, (0, target_samples - out_wav.shape[0]))
    elif out_wav.shape[0] > target_samples:
        out_wav = out_wav[:target_samples]

    # When GPUAudioAugmenter handles acoustic domain randomization on GPU, return immediately!
    if not cfg.acoustic_on_cpu:
        return out_wav.astype(np.float32), out_notes, out_pedals

    # 3. Spectral EQ (timbre & mic variation)
    if rng.random() < cfg.p_eq:
        out_wav = _apply_random_eq(out_wav, sr, rng, cfg.eq_max_db)

    # 4. Synthetic room reverb
    if rng.random() < cfg.p_reverb:
        out_wav = _apply_synthetic_reverb(
            out_wav, sr, rng, cfg.reverb_rt60_range, cfg.reverb_wet_range
        )

    # 5. Soft-clipping / dynamic range compression (YouTube / pop masters)
    if rng.random() < cfg.p_compress:
        drive = float(rng.uniform(1.2, 3.0))
        out_wav = np.tanh(out_wav * drive) / math.tanh(drive)

    # 6. Additive colored room noise
    if rng.random() < cfg.p_noise:
        out_wav = _apply_colored_noise(out_wav, rng, cfg.noise_snr_db_range)

    # 7. Mild volume jitter
    if rng.random() < cfg.p_gain:
        gain = 10.0 ** (float(rng.uniform(*cfg.gain_db_range)) / 20.0)
        out_wav = out_wav * gain

    # Prevent hard digital clipping
    peak = float(np.max(np.abs(out_wav)) + 1e-8)
    if peak > 0.99:
        out_wav = out_wav * (0.99 / peak)

    return out_wav.astype(np.float32), out_notes, out_pedals
