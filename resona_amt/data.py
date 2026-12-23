"""Fast Streaming Piano Dataset + Built-in Synthetic Piano Generator for Verification.

Reads compressed 24 kHz FLAC/WAV slices directly via `soundfile.SoundFile.seek()` so
training uses minimal RAM and fast disk I/O on Kaggle Notebooks and Colab NVMe SSDs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from resona_amt.augment import AugmentConfig, augment_piano_window
from resona_amt.config import ResonaConfig
from resona_amt.midi_utils import NoteEvent, PedalEvent, parse_piano_midi, rasterize_window_targets


@dataclass
class TrackEntry:
    audio_path: str
    midi_path: str
    duration: float
    split: str
    weight: float = 1.0


def load_manifest(manifest_path: str | Path, split: str) -> List[TrackEntry]:
    """Load a prepared JSONL or JSON manifest filtered by `split`."""
    p = Path(manifest_path)
    base_dir = p.parent
    raw_items: List[Dict] = []

    if p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_items.append(json.loads(line))
    else:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
            raw_items = data if isinstance(data, list) else data.get("tracks", [])

    entries: List[TrackEntry] = []
    for item in raw_items:
        if split != "all" and item.get("split") != split:
            continue
        a_path = Path(item["audio_path"])
        m_path = Path(item["midi_path"])
        if not a_path.is_absolute():
            a_path = base_dir / a_path
        if not m_path.is_absolute():
            m_path = base_dir / m_path
        entries.append(
            TrackEntry(
                audio_path=str(a_path),
                midi_path=str(m_path),
                duration=float(item["duration"]),
                split=str(item.get("split", split)),
                weight=float(item.get("weight", 1.0)),
            )
        )
    return entries


def read_audio_slice(
    audio_path: str,
    start_sec: float,
    dur_sec: float,
    target_sr: int,
) -> np.ndarray:
    """Fast seek-and-read mono audio slice resampled to `target_sr` if needed."""
    with sf.SoundFile(audio_path, mode="r") as f:
        src_sr = f.samplerate
        start_sample = max(0, int(round(start_sec * src_sr)))
        n_read = int(math.ceil(dur_sec * src_sr)) + 32
        f.seek(min(start_sample, max(0, len(f) - 1)))
        wav = f.read(frames=n_read, dtype="float32", always_2d=True)

    # Convert to mono
    mono = wav.mean(axis=1).astype(np.float32)

    if src_sr != target_sr:
        g = math.gcd(target_sr, src_sr)
        mono = resample_poly(mono, target_sr // g, src_sr // g).astype(np.float32)

    target_n = int(round(dur_sec * target_sr))
    if mono.shape[0] < target_n:
        mono = np.pad(mono, (0, target_n - mono.shape[0]))
    elif mono.shape[0] > target_n:
        mono = mono[:target_n]
    return mono


class PianoTranscriptionDataset(Dataset):
    """Duration-weighted random-crop dataset (train) or deterministic strided dataset (val)."""

    def __init__(
        self,
        entries: List[TrackEntry],
        cfg: ResonaConfig,
        window_frames: int = 512,
        samples_per_epoch: Optional[int] = None,
        augment_cfg: Optional[AugmentConfig] = None,
        extend_pedal: bool = False,
        deterministic: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.entries = entries
        self.cfg = cfg
        self.window_frames = window_frames
        self.window_sec = window_frames * cfg.audio.frame_duration_sec
        self.target_samples = window_frames * cfg.audio.hop_length
        self.augment_cfg = augment_cfg or AugmentConfig(enable=False)
        self.extend_pedal = extend_pedal
        self.deterministic = deterministic
        self.seed = seed

        # Cache parsed MIDI notes/pedals in RAM (tiny: ~200h MAESTRO MIDI is <40 MB in RAM!)
        self._midi_cache: Dict[int, Tuple[List[NoteEvent], List[PedalEvent]]] = {}

        if deterministic:
            # Build deterministic non-overlapping validation chunks across all tracks
            self.chunks: List[Tuple[int, float]] = []
            for idx, tr in enumerate(entries):
                t = 0.0
                while t + 1.0 < tr.duration:
                    self.chunks.append((idx, t))
                    t += self.window_sec
            self._length = len(self.chunks)
        else:
            # Duration-weighted sampling probabilities
            weights = np.array([max(1.0, tr.duration) * tr.weight for tr in entries], dtype=np.float64)
            self.probs = weights / weights.sum()
            total_hours = sum(tr.duration for tr in entries) / 3600.0
            default_samples = max(64, int(round((total_hours * 3600.0) / self.window_sec)))
            self._length = samples_per_epoch or default_samples

    def __len__(self) -> int:
        return self._length

    def _get_midi(self, track_idx: int) -> Tuple[List[NoteEvent], List[PedalEvent]]:
        cached = self._midi_cache.get(track_idx)
        if cached is None:
            cached = parse_piano_midi(
                self.entries[track_idx].midi_path,
                midi_min=self.cfg.audio.midi_min,
                midi_max=self.cfg.audio.midi_max,
                extend_pedal=self.extend_pedal,
            )
            self._midi_cache[track_idx] = cached
        return cached

    def _load_window_item(
        self,
        track_idx: int,
        start_sec: float,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, List[NoteEvent], List[PedalEvent]]:
        tr = self.entries[track_idx]
        notes, pedals = self._get_midi(track_idx)

        margin_mult = 1.20 if (not self.deterministic and self.augment_cfg.enable) else 1.0
        read_sec = self.window_sec * margin_mult
        wav = read_audio_slice(tr.audio_path, start_sec, read_sec, self.cfg.audio.sample_rate)

        rel_notes = [
            NoteEvent(
                pitch=n.pitch,
                onset=n.onset - start_sec,
                offset=n.offset - start_sec,
                velocity=n.velocity,
            )
            for n in notes
            if n.offset > start_sec and n.onset < start_sec + read_sec
        ]
        rel_pedals = [
            PedalEvent(cc=p.cc, time=p.time - start_sec, value=p.value)
            for p in pedals
            if p.time <= start_sec + read_sec
        ]

        if not self.deterministic and self.augment_cfg.enable:
            wav, rel_notes, rel_pedals = augment_piano_window(
                wav=wav,
                notes=rel_notes,
                pedals=rel_pedals,
                sr=self.cfg.audio.sample_rate,
                target_samples=self.target_samples,
                cfg=self.augment_cfg,
                rng=rng,
                midi_min=self.cfg.audio.midi_min,
                midi_max=self.cfg.audio.midi_max,
            )
        else:
            wav = wav[: self.target_samples]
            if wav.shape[0] < self.target_samples:
                wav = np.pad(wav, (0, self.target_samples - wav.shape[0]))
        return wav, rel_notes, rel_pedals

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + index if self.deterministic else None)

        if self.deterministic:
            track_idx, start_sec = self.chunks[index]
        else:
            track_idx = int(rng.choice(len(self.entries), p=self.probs))
            tr = self.entries[track_idx]
            max_start = max(0.0, tr.duration - self.window_sec * 0.85)
            start_sec = float(rng.uniform(0.0, max_start)) if max_start > 0 else 0.0

        wav, rel_notes, rel_pedals = self._load_window_item(track_idx, start_sec, rng)

        # Polyphonic Piano Mixup: linearly combine a 2nd clip + union of MIDI notes
        if (
            not self.deterministic
            and self.augment_cfg.enable
            and self.augment_cfg.p_mixup > 0.0
            and len(self.entries) > 1
            and rng.random() < self.augment_cfg.p_mixup
        ):
            idx2 = int(rng.choice(len(self.entries), p=self.probs))
            tr2 = self.entries[idx2]
            max_start2 = max(0.0, tr2.duration - self.window_sec * 0.85)
            start2 = float(rng.uniform(0.0, max_start2)) if max_start2 > 0 else 0.0
            wav2, notes2, pedals2 = self._load_window_item(idx2, start2, rng)

            alpha = float(rng.uniform(0.35, 0.65))
            wav = (alpha * wav + (1.0 - alpha) * wav2).astype(np.float32)
            # Combine notes (encode_intervals_to_crf_targets resolves any same-pitch collisions cleanly)
            rel_notes = sorted(rel_notes + notes2, key=lambda n: (n.onset, n.pitch))
            # Rasterize both pedal timelines and take element-wise max (either piano depressing pedal)
            t1 = rasterize_window_targets(
                notes=rel_notes,
                pedals=rel_pedals,
                window_start=0.0,
                n_frames=self.window_frames,
                audio_cfg=self.cfg.audio,
                max_note_frames=self.cfg.model.max_note_frames,
            )
            t2 = rasterize_window_targets(
                notes=[],
                pedals=pedals2,
                window_start=0.0,
                n_frames=self.window_frames,
                audio_cfg=self.cfg.audio,
                max_note_frames=self.cfg.model.max_note_frames,
            )
            t1["gt_pedal"] = torch.maximum(t1["gt_pedal"], t2["gt_pedal"])
            t1["wav"] = torch.from_numpy(wav)
            return t1

        targets = rasterize_window_targets(
            notes=rel_notes,
            pedals=rel_pedals,
            window_start=0.0,
            n_frames=self.window_frames,
            audio_cfg=self.cfg.audio,
            max_note_frames=self.cfg.model.max_note_frames,
        )
        targets["wav"] = torch.from_numpy(wav)
        return targets


# ---------------------------------------------------------------------------
# Built-In Physically-Inspired Synthetic Piano Generator (For Zero-Data Sanity & Overfit Tests)
# ---------------------------------------------------------------------------


def synthesize_harmonic_piano(
    notes: List[NoteEvent],
    duration_sec: float,
    sample_rate: int = 24000,
) -> np.ndarray:
    """Synthesize a surprisingly realistic additive-inharmonic piano waveform (zero external deps).

    Models piano string inharmonicity (B * n^2), velocity-dependent brightness (more upper
    harmonics at high velocity), percussive hammer attack transient, and pitch-dependent decay.
    """
    n_samples = int(round(duration_sec * sample_rate))
    wav = np.zeros(n_samples, dtype=np.float32)

    for n in notes:
        i0 = max(0, int(round(n.onset * sample_rate)))
        i1 = min(n_samples, int(round((n.offset + 0.08) * sample_rate)))
        if i1 <= i0:
            continue

        length = i1 - i0
        t = np.arange(length, dtype=np.float32) / float(sample_rate)
        f0 = 440.0 * (2.0 ** ((n.pitch - 69.0) / 12.0))
        vel_norm = n.velocity / 127.0

        # Pitch-dependent inharmonicity coefficient B and natural decay rate
        inharm_b = 1e-4 * (2.0 ** ((n.pitch - 60.0) / 18.0))
        decay_base = 1.2 + 0.06 * max(0, n.pitch - 40)

        # Attack + key-hold + release damper envelope
        hold_dur = max(0.02, n.offset - n.onset)
        attack = 1.0 - np.exp(-t / 0.004)
        release = np.where(t > hold_dur, np.exp(-(t - hold_dur) / 0.025), 1.0)

        sig = np.zeros(length, dtype=np.float32)
        n_harm = min(10, int((sample_rate * 0.45) / max(f0, 20.0)))
        for h in range(1, n_harm + 1):
            fh = h * f0 * math.sqrt(1.0 + inharm_b * h * h)
            # Higher velocity excites brighter upper harmonics
            amp = (vel_norm ** (0.6 + 0.25 * h)) / (h ** (1.25 - 0.35 * vel_norm))
            env = np.exp(-t * decay_base * (1.0 + 0.35 * (h - 1)))
            sig += amp * env * np.sin(2.0 * math.pi * fh * t)

        # Subtle hammer thump transient
        hammer = 0.06 * vel_norm * np.exp(-t / 0.006) * np.sin(2.0 * math.pi * min(f0 * 2.5, 2200.0) * t)
        wav[i0:i1] += (sig + hammer) * attack * release

    peak = float(np.max(np.abs(wav)) + 1e-8)
    if peak > 0.9:
        wav = wav * (0.9 / peak)
    return wav


def make_synthetic_piano_clip(
    cfg: ResonaConfig,
    n_frames: int = 256,
    seed: int = 0,
) -> Tuple[np.ndarray, List[NoteEvent], List[PedalEvent]]:
    """Create a polyphonic piano clip (chords + melody + bass + sustain pedal) for testing."""
    rng = np.random.default_rng(seed)
    dur_sec = n_frames * cfg.audio.frame_duration_sec

    # Musical C-major / A-minor chord progression with arpeggios and repeated notes
    chords = [
        [48, 55, 60, 64, 67],
        [45, 52, 57, 60, 64],
        [41, 48, 53, 57, 60],
        [43, 50, 55, 59, 62],
    ]
    notes: List[NoteEvent] = []
    pedals: List[PedalEvent] = []

    step = 0.40
    t = 0.15
    c_idx = 0
    while t + 0.35 < dur_sec:
        chord = chords[c_idx % len(chords)]
        # Sustain pedal down at chord change
        pedals.append(PedalEvent(cc=64, time=max(0.0, t - 0.02), value=0.0))
        pedals.append(PedalEvent(cc=64, time=t + 0.02, value=float(rng.uniform(0.65, 1.0))))

        # Play 2-4 notes from chord with slight human micro-timing jitter (tests sub-frame head!)
        k_play = int(rng.integers(2, min(5, len(chord) + 1)))
        chosen = rng.choice(chord, size=k_play, replace=False)
        for p in chosen:
            on = t + float(rng.uniform(-0.008, 0.008))
            off = min(dur_sec - 0.04, on + float(rng.uniform(0.18, min(0.75, step * 1.4))))
            vel = int(rng.integers(45, 115))
            notes.append(NoteEvent(pitch=int(p), onset=max(0.02, on), offset=off, velocity=vel))

        # Add an upper melody note
        mel_p = int(rng.choice([72, 74, 76, 77, 79, 81, 83, 84]))
        m_on = t + step * 0.5 + float(rng.uniform(-0.006, 0.006))
        if m_on + 0.18 < dur_sec:
            notes.append(
                NoteEvent(
                    pitch=mel_p,
                    onset=m_on,
                    offset=min(dur_sec - 0.04, m_on + float(rng.uniform(0.14, 0.32))),
                    velocity=int(rng.integers(60, 120)),
                )
            )
        t += step
        c_idx += 1

    # Deduplicate same-pitch overlaps cleanly
    notes.sort(key=lambda x: (x.onset, x.pitch))
    last_by_pitch: Dict[int, NoteEvent] = {}
    clean_notes: List[NoteEvent] = []
    for n in notes:
        prev = last_by_pitch.get(n.pitch)
        if prev is not None and prev.offset >= n.onset - 0.01:
            prev.offset = max(prev.onset + 0.04, n.onset - 0.01)
        if n.offset > n.onset + 0.03:
            clean_notes.append(n)
            last_by_pitch[n.pitch] = n

    wav = synthesize_harmonic_piano(clean_notes, dur_sec, sample_rate=cfg.audio.sample_rate)
    return wav, clean_notes, pedals
