"""Standard `mir_eval` Piano Transcription Evaluation Suite & Semi-CRF Note Decoder.

Computes exact apples-to-apples benchmark metrics comparable to Transkun V2, Aria-AMT,
hFT-Transformer, and Kong et al. (MAESTRO v3 / MAPS):
- Note Onset (P / R / F1, 50 ms tolerance)
- Note + Offset (P / R / F1, max(50 ms, 20% duration) tolerance)
- Note + Offset + Velocity (P / R / F1, 0.1 normalized velocity tolerance)
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import mir_eval
import numpy as np
import torch
import torch.nn.functional as F

from resona_amt.config import ResonaConfig
from resona_amt.midi_utils import NoteEvent
from resona_amt.model import ResonaAMT


@torch.no_grad()
def decode_outputs_to_notes(
    model: ResonaAMT,
    outputs: Dict[str, torch.Tensor],
    cfg: ResonaConfig,
    note_bias: float = 0.0,
) -> Tuple[List[List[NoteEvent]], np.ndarray]:
    """Decode model outputs via exact Banded Semi-CRF Viterbi + sub-frame timing + velocity.

    Returns:
        batch_notes:  List of length B, each a sorted list of `NoteEvent`.
        pedal_curves: `[B, T, 3]` float32 numpy array in `[0, 1]`.
    """
    b = outputs["aux_frame_logits"].shape[0]
    dt = cfg.audio.frame_duration_sec
    midi_min = cfg.audio.midi_min
    n_keys = cfg.audio.n_keys

    intervals_batch = model.semi_crf.decode_viterbi(
        outputs["crf_s_off"],
        outputs["crf_psi_band"],
        batch_size=b,
        n_keys=n_keys,
        note_bias=note_bias,
    )

    sub_on = outputs["subframe_onset"].float().cpu().numpy()  # [B, 88, T]
    sub_off = outputs["subframe_offset"].float().cpu().numpy()  # [B, 88, T]

    # Expected velocity from distributional logits: E[v] = sum(v * softmax(logits))
    vel_probs = F.softmax(outputs["velocity_logits"].float(), dim=-1)  # [B, 88, T, 128]
    bins = torch.arange(vel_probs.shape[-1], device=vel_probs.device, dtype=torch.float32)
    vel_expected = (vel_probs * bins).sum(dim=-1).cpu().numpy()  # [B, 88, T]

    pedal_curves = outputs["pedal_pred"].float().cpu().numpy()  # [B, T, 3]

    batch_notes: List[List[NoteEvent]] = []
    for b_idx in range(b):
        notes: List[NoteEvent] = []
        for k_idx in range(n_keys):
            pitch = midi_min + k_idx
            for s_idx, e_idx in intervals_batch[b_idx][k_idx]:
                t_on = (s_idx + float(sub_on[b_idx, k_idx, s_idx])) * dt
                t_off = (e_idx + float(sub_off[b_idx, k_idx, e_idx - 1])) * dt
                t_on = max(0.0, t_on)
                t_off = max(t_on + 0.015, t_off)
                vel = int(np.clip(round(float(vel_expected[b_idx, k_idx, s_idx])), 1, 127))
                notes.append(NoteEvent(pitch=pitch, onset=t_on, offset=t_off, velocity=vel))
        notes.sort(key=lambda x: (x.onset, x.pitch))
        batch_notes.append(notes)

    return batch_notes, pedal_curves


def _notes_to_mir_eval(
    notes: Sequence[NoteEvent],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not notes:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    intervals = np.array([[n.onset, n.offset] for n in notes], dtype=np.float64)
    pitches_hz = np.array(
        [440.0 * (2.0 ** ((n.pitch - 69.0) / 12.0)) for n in notes], dtype=np.float64
    )
    velocities = np.array([float(n.velocity) for n in notes], dtype=np.float64)
    return intervals, pitches_hz, velocities


def evaluate_note_transcription(
    ref_notes: Sequence[NoteEvent],
    est_notes: Sequence[NoteEvent],
    onset_tolerance: float = 0.05,
    offset_ratio: float = 0.2,
    offset_min_tolerance: float = 0.05,
) -> Dict[str, float]:
    """Compute official `mir_eval` Note, Note+Offset, and Note+Offset+Velocity P/R/F1."""
    ref_int, ref_pitch, ref_vel = _notes_to_mir_eval(ref_notes)
    est_int, est_pitch, est_vel = _notes_to_mir_eval(est_notes)

    if len(ref_notes) == 0 and len(est_notes) == 0:
        return {
            "note_p": 1.0, "note_r": 1.0, "note_f1": 1.0,
            "note_off_p": 1.0, "note_off_r": 1.0, "note_off_f1": 1.0,
            "note_off_vel_p": 1.0, "note_off_vel_r": 1.0, "note_off_vel_f1": 1.0,
        }
    if len(ref_notes) == 0 or len(est_notes) == 0:
        return {
            "note_p": 0.0, "note_r": 0.0, "note_f1": 0.0,
            "note_off_p": 0.0, "note_off_r": 0.0, "note_off_f1": 0.0,
            "note_off_vel_p": 0.0, "note_off_vel_r": 0.0, "note_off_vel_f1": 0.0,
        }

    # 1. Note Onset only (offset_ratio=None)
    p_on, r_on, f1_on, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_int, ref_pitch, est_int, est_pitch,
        onset_tolerance=onset_tolerance,
        offset_ratio=None,
    )

    # 2. Note + Offset
    p_off, r_off, f1_off, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_int, ref_pitch, est_int, est_pitch,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
    )

    # 3. Note + Offset + Velocity
    p_vel, r_vel, f1_vel, _ = mir_eval.transcription_velocity.precision_recall_f1_overlap(
        ref_int, ref_pitch, ref_vel, est_int, est_pitch, est_vel,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
    )

    return {
        "note_p": float(p_on),
        "note_r": float(r_on),
        "note_f1": float(f1_on),
        "note_off_p": float(p_off),
        "note_off_r": float(r_off),
        "note_off_f1": float(f1_off),
        "note_off_vel_p": float(p_vel),
        "note_off_vel_r": float(r_vel),
        "note_off_vel_f1": float(f1_vel),
    }


@torch.no_grad()
def calibrate_crf_note_bias(
    model: ResonaAMT,
    cached_outputs: Sequence[Dict[str, torch.Tensor]],
    ref_batches: Sequence[List[List[NoteEvent]]],
    cfg: ResonaConfig,
    candidates: Sequence[float] = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0),
) -> Tuple[float, float]:
    """Grid-search scalar Semi-CRF `note_bias` on cached validation outputs for free F1 gain."""
    best_bias = 0.0
    best_score = -1.0
    for bias in candidates:
        scores: List[float] = []
        for out, ref_b in zip(cached_outputs, ref_batches):
            est_b, _ = decode_outputs_to_notes(model, out, cfg, note_bias=float(bias))
            for ref_n, est_n in zip(ref_b, est_b):
                if len(ref_n) == 0 and len(est_n) == 0:
                    continue
                m = evaluate_note_transcription(ref_n, est_n)
                scores.append(0.5 * m["note_f1"] + 0.5 * m["note_off_f1"])
        mean_score = float(np.mean(scores)) if scores else 0.0
        if mean_score > best_score:
            best_score = mean_score
            best_bias = float(bias)
    return best_bias, best_score
