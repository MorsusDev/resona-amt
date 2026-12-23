"""Model, audio, and training configurations for Resona-AMT."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Tuple


@dataclass
class AudioConfig:
    sample_rate: int = 24000
    hop_length: int = 480  # 20.0 ms -> 50 Hz frame rate
    n_keys: int = 88
    midi_min: int = 21  # A0 (27.5 Hz)
    midi_max: int = 108  # C8 (4186.0 Hz)
    bins_per_semitone: int = 4  # 88 * 4 = 352 log-frequency bins
    harmonics: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
    n_ffts: Tuple[int, int, int] = (4096, 2048, 1024)
    # Frequency crossover boundaries (Hz) for multi-resolution STFT blending
    mr_crossover_hz: Tuple[float, float] = (350.0, 1800.0)
    include_phase_flux: bool = True
    include_mag_flux: bool = True

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length

    @property
    def frame_duration_sec(self) -> float:
        return self.hop_length / self.sample_rate

    @property
    def n_freq_bins(self) -> int:
        return self.n_keys * self.bins_per_semitone

    @property
    def in_channels(self) -> int:
        return len(self.harmonics) + int(self.include_phase_flux) + int(self.include_mag_flux)


@dataclass
class ModelConfig:
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    ffn_mult: float = 2.667  # SwiGLU hidden dim (~512 for d_model=192)
    conv_kernel_size: int = 15  # 15 * 20 ms = 300 ms local time receptive field
    stem_blocks: Tuple[int, int] = (2, 2)
    dropout: float = 0.1
    # Semi-CRF interval head
    crf_proj_dim: int = 64
    max_note_frames: int = 384  # 7.68 seconds max single interval (at 50 Hz)
    # Expressive heads
    n_velocity_bins: int = 128
    n_pedals: int = 3  # CC64 sustain, CC66 sostenuto, CC67 una corda
    # 2025-2026 Frontier upgrades:
    # - Qwen NeurIPS 2025 Best Paper Gated Attention (eliminates attention sinks + enables long-window extrapolation)
    gated_attention: bool = True
    # - Selective checkpointing: "none" | "stem" (fast T4 B=4!) | "full" (minimal VRAM)
    checkpoint_mode: str = "none"
    gradient_checkpointing: bool = False  # legacy alias for checkpoint_mode="full"
    # - Gentle GPU SpecAugment time-masking probability during training
    spec_time_mask_prob: float = 0.0


@dataclass
class LossConfig:
    # Mathematically rebalanced from live MAESTRO v3 gradient telemetry (and kept at ~O(1)
    # total magnitude so Turing T4 FP16 GradScaler never overflows on step 0):
    # note detection (CRF + Onset + Offset + OT + Frame) drives ~55-65% of total loss
    # instead of being drowned out by dense per-onset velocity CE (ln 128 ~ 4.85).
    w_crf: float = 6.0
    w_crf_z: float = 0.005  # Quadratic Semi-CRF potential z-loss (prevents gauge drift / logit explosion)
    w_aux_frame: float = 1.5
    w_aux_onset: float = 4.0
    w_aux_offset: float = 2.5
    w_ot_onset: float = 2.5  # 1D Optimal Transport (Wasserstein) onset alignment
    w_subframe: float = 0.5  # Sharp <3 ms onset/offset timing without drowning out CRF/offset gradients
    w_velocity: float = 0.05
    w_pedal: float = 0.12
    velocity_sigma: float = 2.0  # Gaussian soft-label std in MIDI velocity units


@dataclass
class ResonaConfig:
    name: str = "resona-base"
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    calibrated_note_bias: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ResonaConfig":
        audio_d = dict(data.get("audio", {}))
        if "harmonics" in audio_d:
            audio_d["harmonics"] = tuple(audio_d["harmonics"])
        if "n_ffts" in audio_d:
            audio_d["n_ffts"] = tuple(audio_d["n_ffts"])
        if "mr_crossover_hz" in audio_d:
            audio_d["mr_crossover_hz"] = tuple(audio_d["mr_crossover_hz"])

        model_d = dict(data.get("model", {}))
        if "stem_blocks" in model_d:
            model_d["stem_blocks"] = tuple(model_d["stem_blocks"])
        # Backward compatibility: legacy V1 configs saved before V2 had no gated_attention key
        if "gated_attention" not in model_d and data.get("name"):
            model_d["gated_attention"] = False

        loss_d = dict(data.get("loss", {}))
        return cls(
            name=data.get("name", "resona-custom"),
            audio=AudioConfig(**audio_d),
            model=ModelConfig(**model_d),
            loss=LossConfig(**loss_d),
            calibrated_note_bias=float(data.get("calibrated_note_bias", 0.0)),
        )


def get_config(preset: str = "base") -> ResonaConfig:
    """Return predefined architecture presets.

    - tiny  (~0.75M params): Instant local RTX 3050 debugging & overfit tests
    - base  (~10.5M params): Fast Kaggle Dual-T4 training (recommended starting SOTA run)
    - large (~21.5M params): Maximum capacity SOTA (Kaggle Dual-T4 / Colab L4 / H100)
    """
    preset = preset.lower()
    if preset == "tiny":
        return ResonaConfig(
            name="resona-tiny",
            model=ModelConfig(
                d_model=96,
                n_layers=3,
                n_heads=4,
                conv_kernel_size=11,
                stem_blocks=(1, 1),
                crf_proj_dim=32,
                max_note_frames=256,
                dropout=0.05,
            ),
        )
    if preset == "base":
        return ResonaConfig(
            name="resona-base",
            model=ModelConfig(
                d_model=256,
                n_layers=6,
                n_heads=8,
                conv_kernel_size=15,
                stem_blocks=(2, 2),
                crf_proj_dim=64,
                max_note_frames=384,
                dropout=0.1,
            ),
        )
    if preset == "large":
        return ResonaConfig(
            name="resona-large",
            model=ModelConfig(
                d_model=320,
                n_layers=8,
                n_heads=8,
                conv_kernel_size=15,
                stem_blocks=(2, 3),
                crf_proj_dim=64,
                max_note_frames=384,
                dropout=0.1,
                gradient_checkpointing=True,
            ),
        )
    raise ValueError(f"Unknown preset '{preset}'. Choose from: tiny, base, large.")
