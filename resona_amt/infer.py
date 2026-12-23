"""Overlap-add full-song audio-to-MIDI inference engine & CLI for Resona-AMT."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from resona_amt.config import ResonaConfig
from resona_amt.eval import decode_outputs_to_notes
from resona_amt.midi_utils import NoteEvent, PedalEvent, extend_notes_with_sustain, write_piano_midi
from resona_amt.model import ResonaAMT

DEFAULT_HF_REPO = "Morsus/resona-amt"
DEFAULT_CHECKPOINT_NAME = "resona_amt_v1.0.safetensors"


@dataclass
class TranscriptionResult:
    """Structured output returned by `ResonaTranscriber.transcribe` and `transcribe`."""

    notes: List[NoteEvent]
    pedals: np.ndarray
    duration_sec: float
    elapsed_sec: float
    realtime_factor: float
    output_path: Optional[Path] = None


def resolve_checkpoint(
    checkpoint_path: Optional[str | Path] = None,
    repo_id: str = DEFAULT_HF_REPO,
    filename: str = DEFAULT_CHECKPOINT_NAME,
) -> Path:
    """Resolve a local checkpoint or auto-download pretrained V1.0 weights from Hugging Face Hub."""
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    # Check common local repository paths first (zero-network local dev experience)
    pkg_root = Path(__file__).resolve().parent.parent
    local_candidates = [
        Path.cwd() / "checkpoints" / filename,
        pkg_root / "checkpoints" / filename,
    ]
    for cand in local_candidates:
        if cand.exists() and cand.with_suffix(".json").exists():
            return cand

    # Fallback: auto-download from Hugging Face Hub
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "No local checkpoint found and `huggingface_hub` is not installed. "
            "Install it with `pip install huggingface_hub` or pass `--checkpoint /path/to/resona_amt_v1.0.safetensors`."
        ) from exc

    cfg_name = Path(filename).with_suffix(".json").name
    weights_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    hf_hub_download(repo_id=repo_id, filename=cfg_name)
    return weights_path


def load_audio_mono(path: str | Path, target_sr: int = 24000) -> np.ndarray:
    """Load any audio format (WAV/FLAC/OGG via soundfile, MP3/M4A via ffmpeg fallback)."""
    p = Path(path)
    try:
        wav, sr = sf.read(str(p), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1).astype(np.float32)
        if sr != target_sr:
            g = math.gcd(target_sr, sr)
            mono = resample_poly(mono, target_sr // g, sr // g).astype(np.float32)
        return mono
    except Exception:
        # Fallback to ffmpeg for MP3/AAC/M4A/Opus
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(p),
                    "-ac", "1", "-ar", str(target_sr), "-f", "wav", str(tmp_path),
                ],
                check=True,
            )
            wav, _ = sf.read(str(tmp_path), dtype="float32", always_2d=False)
            return wav.astype(np.float32)
        finally:
            tmp_path.unlink(missing_ok=True)


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> Tuple[ResonaAMT, ResonaConfig]:
    """Load either a `.pt` training checkpoint (prefers EMA weights) or `.safetensors`."""
    p = Path(checkpoint_path)
    if p.suffix == ".safetensors":
        import json
        from safetensors.torch import load_file

        cfg_path = p.with_suffix(".json")
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = ResonaConfig.from_dict(json.load(f))
        model = ResonaAMT(cfg).to(device)
        state = load_file(str(p), device=str(device))
        model.load_state_dict(state, strict=True)
    else:
        ckpt = torch.load(str(p), map_location=device, weights_only=False)
        cfg = ResonaConfig.from_dict(ckpt["config"])
        model = ResonaAMT(cfg).to(device)
        state = ckpt.get("ema_model") or ckpt.get("model") or ckpt
        model.load_state_dict(state, strict=True)

    model.eval()
    return model, cfg


@torch.no_grad()
def _transcribe_single_pass(
    model: ResonaAMT,
    cfg: ResonaConfig,
    wav: np.ndarray,
    device: torch.device,
    window_frames: int = 1024,
    margin_frames: int = 128,
    batch_size: int = 2,
    use_amp: bool = True,
    note_bias: Optional[float] = None,
) -> Tuple[List[NoteEvent], np.ndarray]:
    """Single overlap-keep pass over `wav`."""
    eff_bias = cfg.calibrated_note_bias if note_bias is None else float(note_bias)
    hop = cfg.audio.hop_length
    dt = cfg.audio.frame_duration_sec
    total_frames = int(math.ceil(len(wav) / hop))
    if total_frames == 0:
        return [], np.zeros((0, cfg.model.n_pedals), dtype=np.float32)

    core_frames = max(64, window_frames - 2 * margin_frames)
    window_samples = window_frames * hop

    pad_samples = margin_frames * hop
    wav_padded = np.pad(wav, (pad_samples, pad_samples + window_samples), mode="constant")

    chunk_starts: List[int] = []
    f_cursor = 0
    while f_cursor < total_frames:
        chunk_starts.append(f_cursor)
        f_cursor += core_frames

    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    all_notes: List[NoteEvent] = []
    pedal_accum = np.zeros((total_frames, cfg.model.n_pedals), dtype=np.float32)
    pedal_weight = np.zeros((total_frames, 1), dtype=np.float32)

    for i in range(0, len(chunk_starts), batch_size):
        batch_starts = chunk_starts[i : i + batch_size]
        batch_wavs = []
        for f0 in batch_starts:
            s0 = f0 * hop
            batch_wavs.append(wav_padded[s0 : s0 + window_samples])

        x = torch.from_numpy(np.stack(batch_wavs, axis=0)).to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=(use_amp and device.type == "cuda"),
        ):
            outputs = model(x, return_crf_scores=True)

        notes_b, pedals_b = decode_outputs_to_notes(model, outputs, cfg, note_bias=eff_bias)

        for local_idx, f0 in enumerate(batch_starts):
            core_start_sec = margin_frames * dt
            core_end_sec = (margin_frames + core_frames) * dt
            global_offset_sec = (f0 - margin_frames) * dt

            for n in notes_b[local_idx]:
                if core_start_sec <= n.onset < core_end_sec:
                    g_on = n.onset + global_offset_sec
                    g_off = min(total_frames * dt, n.offset + global_offset_sec)
                    if g_off > g_on + 0.015:
                        all_notes.append(
                            NoteEvent(
                                pitch=n.pitch,
                                onset=max(0.0, g_on),
                                offset=g_off,
                                velocity=n.velocity,
                            )
                        )

            f_end = min(total_frames, f0 + core_frames)
            valid_len = f_end - f0
            pedal_accum[f0:f_end] += pedals_b[local_idx, margin_frames : margin_frames + valid_len]
            pedal_weight[f0:f_end] += 1.0

    all_notes.sort(key=lambda x: (x.onset, x.pitch))
    cleaned: List[NoteEvent] = []
    last_by_pitch = {}
    for n in all_notes:
        prev = last_by_pitch.get(n.pitch)
        if prev is not None and prev.offset > n.onset:
            prev.offset = max(prev.onset + 0.015, n.onset)
        cleaned.append(n)
        last_by_pitch[n.pitch] = n

    pedal_final = pedal_accum / np.maximum(pedal_weight, 1.0)
    return cleaned, pedal_final


def _merge_tta_notes(
    per_shift_notes: List[List[NoteEvent]],
    onset_tol_sec: float = 0.035,
) -> List[NoteEvent]:
    """Consensus voting + timing/velocity averaging across Pitch-Shift TTA passes."""
    n_views = len(per_shift_notes)
    min_votes = max(1, (n_views + 1) // 2)  # >=2 of 3 views
    by_pitch: dict[int, List[Tuple[int, NoteEvent]]] = {}
    for view_idx, notes in enumerate(per_shift_notes):
        for n in notes:
            by_pitch.setdefault(n.pitch, []).append((view_idx, n))

    merged: List[NoteEvent] = []
    for pitch, items in by_pitch.items():
        items.sort(key=lambda x: x[1].onset)
        clusters: List[List[Tuple[int, NoteEvent]]] = []
        for view_idx, n in items:
            placed = False
            for cl in reversed(clusters):
                if n.onset - cl[0][1].onset <= onset_tol_sec and all(v != view_idx for v, _ in cl):
                    cl.append((view_idx, n))
                    placed = True
                    break
                if n.onset - cl[0][1].onset > onset_tol_sec:
                    break
            if not placed:
                clusters.append([(view_idx, n)])

        for cl in clusters:
            if len(cl) < min_votes:
                continue
            avg_on = float(np.mean([n.onset for _, n in cl]))
            avg_off = float(np.mean([n.offset for _, n in cl]))
            avg_vel = int(np.clip(round(float(np.mean([n.velocity for _, n in cl]))), 1, 127))
            merged.append(NoteEvent(pitch=pitch, onset=avg_on, offset=max(avg_on + 0.015, avg_off), velocity=avg_vel))

    merged.sort(key=lambda x: (x.onset, x.pitch))
    # Prevent overlap on same pitch
    final: List[NoteEvent] = []
    last_by_pitch = {}
    for n in merged:
        prev = last_by_pitch.get(n.pitch)
        if prev is not None and prev.offset > n.onset:
            prev.offset = max(prev.onset + 0.015, n.onset)
        final.append(n)
        last_by_pitch[n.pitch] = n
    return final


@torch.no_grad()
def transcribe_waveform(
    model: ResonaAMT,
    cfg: ResonaConfig,
    wav: np.ndarray,
    device: torch.device,
    window_frames: int = 1024,
    margin_frames: int = 128,
    batch_size: int = 2,
    use_amp: bool = True,
    note_bias: Optional[float] = None,
    tta_semitones: Tuple[int, ...] = (0,),
) -> Tuple[List[NoteEvent], np.ndarray]:
    """Transcribe an arbitrary-length mono waveform with optional Pitch-Shift TTA (`(-1, 0, 1)`)."""
    eff_bias = cfg.calibrated_note_bias if note_bias is None else float(note_bias)
    if len(tta_semitones) <= 1 and (not tta_semitones or tta_semitones[0] == 0):
        return _transcribe_single_pass(
            model, cfg, wav, device, window_frames, margin_frames, batch_size, use_amp, eff_bias
        )

    base_frames = int(math.ceil(len(wav) / cfg.audio.hop_length))
    if base_frames == 0:
        return [], np.zeros((0, cfg.model.n_pedals), dtype=np.float32)

    all_view_notes: List[List[NoteEvent]] = []
    pedal_sum = np.zeros((base_frames, cfg.model.n_pedals), dtype=np.float32)
    base_grid = np.linspace(0.0, 1.0, base_frames, dtype=np.float32)

    for s in tta_semitones:
        if s == 0:
            w_s = wav
            time_scale = 1.0
        else:
            r = 2.0 ** (s / 12.0)
            base = 200
            up = max(1, int(round(base / r)))
            g = math.gcd(up, base)
            w_s = resample_poly(wav, up // g, base // g).astype(np.float32)
            # Use exact actual length ratio so long songs (5+ min) have 0.0 ms TTA time drift!
            time_scale = float(len(wav)) / float(max(1, len(w_s)))

        notes_s, ped_s = _transcribe_single_pass(
            model, cfg, w_s, device, window_frames, margin_frames, batch_size, use_amp, eff_bias
        )

        unshifted = [
            NoteEvent(
                pitch=n.pitch - s,
                onset=n.onset * time_scale,
                offset=n.offset * time_scale,
                velocity=n.velocity,
            )
            for n in notes_s
            if cfg.audio.midi_min <= (n.pitch - s) <= cfg.audio.midi_max
        ]
        all_view_notes.append(unshifted)

        if len(ped_s) > 0:
            src_grid = np.linspace(0.0, 1.0, len(ped_s), dtype=np.float32)
            for c_idx in range(cfg.model.n_pedals):
                pedal_sum[:, c_idx] += np.interp(base_grid, src_grid, ped_s[:, c_idx]).astype(np.float32)

    merged_notes = _merge_tta_notes(all_view_notes)
    return merged_notes, pedal_sum / float(len(tta_semitones))


class ResonaTranscriber:
    """Reusable high-level piano transcription interface (keeps model loaded across songs)."""

    def __init__(
        self,
        checkpoint: Optional[str | Path] = None,
        device: Optional[str | torch.device] = None,
        repo_id: str = DEFAULT_HF_REPO,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt_path = resolve_checkpoint(checkpoint, repo_id=repo_id)
        self.checkpoint_path = ckpt_path
        self.model, self.cfg = load_checkpoint(ckpt_path, self.device)

    def transcribe(
        self,
        audio_path: str | Path,
        output_midi: Optional[str | Path] = None,
        *,
        tta: bool = False,
        note_bias: Optional[float] = None,
        extend_pedal: bool = True,
        window_frames: int = 1024,
        batch_size: int = 2,
    ) -> TranscriptionResult:
        """Transcribe an audio file (WAV/FLAC/MP3/OGG/M4A) to expressive piano MIDI."""
        wav = load_audio_mono(audio_path, target_sr=self.cfg.audio.sample_rate)
        audio_dur = len(wav) / float(self.cfg.audio.sample_rate)

        t0 = time.perf_counter()
        notes, pedals = transcribe_waveform(
            self.model,
            self.cfg,
            wav,
            device=self.device,
            window_frames=window_frames,
            batch_size=batch_size,
            note_bias=note_bias,
            tta_semitones=(-1, 0, 1) if tta else (0,),
        )
        if extend_pedal and len(pedals) > 0:
            dt = self.cfg.audio.frame_duration_sec
            cc64_events = [PedalEvent(cc=64, time=t * dt, value=float(pedals[t, 0])) for t in range(len(pedals))]
            notes = extend_notes_with_sustain(notes, cc64_events)
        elapsed = time.perf_counter() - t0
        rtf = audio_dur / max(elapsed, 1e-6)

        out_p: Optional[Path] = None
        if output_midi is not None:
            out_p = Path(output_midi)
            write_piano_midi(notes, out_p, pedal_curves=pedals, frame_duration_sec=self.cfg.audio.frame_duration_sec)

        return TranscriptionResult(
            notes=notes,
            pedals=pedals,
            duration_sec=audio_dur,
            elapsed_sec=elapsed,
            realtime_factor=rtf,
            output_path=out_p,
        )


def transcribe(
    audio_path: str | Path,
    output_midi: Optional[str | Path] = None,
    *,
    checkpoint: Optional[str | Path] = None,
    device: Optional[str | torch.device] = None,
    tta: bool = False,
    note_bias: Optional[float] = None,
    extend_pedal: bool = True,
    window_frames: int = 1024,
    batch_size: int = 2,
) -> TranscriptionResult:
    """One-call convenience API: transcribe a solo piano recording into expressive MIDI."""
    if output_midi is None:
        output_midi = Path(audio_path).with_suffix(".mid")
    transcriber = ResonaTranscriber(checkpoint=checkpoint, device=device)
    return transcriber.transcribe(
        audio_path,
        output_midi=output_midi,
        tta=tta,
        note_bias=note_bias,
        extend_pedal=extend_pedal,
        window_frames=window_frames,
        batch_size=batch_size,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="resona-amt",
        description="Transcribe solo piano audio into expressive MIDI with Resona-AMT",
    )
    parser.add_argument("input_audio", type=str, help="Path to input audio (WAV/FLAC/MP3/OGG/M4A)")
    parser.add_argument(
        "output_midi",
        type=str,
        nargs="?",
        default=None,
        help="Path to output .mid file (defaults to <input_stem>.mid)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to .safetensors/.pt checkpoint (auto-loads local or Hugging Face V1.0 if omitted)",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--window-frames", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2, help="Window batch size (2 fits cleanly in 6 GB VRAM)")
    parser.add_argument(
        "--note-bias",
        type=float,
        default=None,
        help="Semi-CRF note sensitivity bias (defaults to checkpoint calibrated_note_bias, +1.2 for V1.0)",
    )
    parser.add_argument("--tta", action="store_true", help="Enable 3-pass Pitch-Shift TTA (-1, 0, +1 st) for studio accuracy")
    parser.add_argument(
        "--extend-pedal",
        dest="extend_pedal",
        action="store_true",
        default=True,
        help="Extend note offsets by predicted CC64 sustain pedal (default: enabled)",
    )
    parser.add_argument(
        "--no-extend-pedal",
        dest="extend_pedal",
        action="store_false",
        help="Keep raw finger key-up note offsets without CC64 sustain extension",
    )
    args = parser.parse_args()

    out_midi = Path(args.output_midi) if args.output_midi else Path(args.input_audio).with_suffix(".mid")
    transcriber = ResonaTranscriber(checkpoint=args.checkpoint, device=args.device)
    res = transcriber.transcribe(
        args.input_audio,
        output_midi=out_midi,
        tta=args.tta,
        note_bias=args.note_bias,
        extend_pedal=args.extend_pedal,
        window_frames=args.window_frames,
        batch_size=args.batch_size,
    )
    eff_bias = transcriber.cfg.calibrated_note_bias if args.note_bias is None else args.note_bias
    print(
        f"Transcribed {res.duration_sec:.1f}s -> {len(res.notes)} notes in {res.elapsed_sec:.2f}s "
        f"({res.realtime_factor:.1f}x real-time | device={transcriber.device} | bias={eff_bias:+.2f}) -> {res.output_path}"
    )


if __name__ == "__main__":
    main()
