"""Exact Piano MIDI & Pedal parsing, writing, and frame/Semi-CRF target rasterization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
import torch

from resona_amt.config import AudioConfig
from resona_amt.semi_crf import encode_intervals_to_crf_targets

PEDAL_CCS = (64, 66, 67)  # Sustain, Sostenuto, Una Corda


@dataclass
class NoteEvent:
    pitch: int       # MIDI pitch 21..108
    onset: float     # seconds
    offset: float    # seconds
    velocity: int    # 1..127


@dataclass
class PedalEvent:
    cc: int          # 64, 66, or 67
    time: float      # seconds
    value: float     # normalized [0.0, 1.0]


def extend_notes_with_sustain(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalEvent],
    sustain_threshold: float = 0.5,
) -> List[NoteEvent]:
    """Optionally extend note offsets while sustain pedal (CC64) is held (standard MAESTRO eval option).

    A sustained note ends at the earliest of:
    - when CC64 drops below `sustain_threshold`, OR
    - the next onset of the same pitch (re-articulation).
    """
    cc64 = sorted([p for p in pedals if p.cc == 64], key=lambda x: x.time)
    if not cc64:
        return list(notes)

    # Build sustain-ON intervals [(t_down, t_up), ...]
    sustain_spans: List[Tuple[float, float]] = []
    down_t: Optional[float] = None
    for ev in cc64:
        if ev.value >= sustain_threshold and down_t is None:
            down_t = ev.time
        elif ev.value < sustain_threshold and down_t is not None:
            sustain_spans.append((down_t, ev.time))
            down_t = None
    if down_t is not None:
        max_t = max((n.offset for n in notes), default=down_t)
        sustain_spans.append((down_t, max(max_t, down_t)))

    # Group by pitch to prevent overlap with subsequent same-pitch onset
    by_pitch: Dict[int, List[NoteEvent]] = {}
    for n in notes:
        by_pitch.setdefault(n.pitch, []).append(n)

    out: List[NoteEvent] = []
    for pitch, p_notes in by_pitch.items():
        p_notes.sort(key=lambda x: x.onset)
        for idx, n in enumerate(p_notes):
            new_off = n.offset
            for s_down, s_up in sustain_spans:
                if s_down <= n.offset <= s_up:
                    new_off = max(new_off, s_up)
                    break
            if idx + 1 < len(p_notes):
                new_off = min(new_off, p_notes[idx + 1].onset)
            new_off = max(new_off, n.onset + 0.01)
            out.append(NoteEvent(pitch=pitch, onset=n.onset, offset=new_off, velocity=n.velocity))

    out.sort(key=lambda x: (x.onset, x.pitch))
    return out


def parse_piano_midi(
    midi_path: str | Path,
    midi_min: int = 21,
    midi_max: int = 108,
    extend_pedal: bool = False,
) -> Tuple[List[NoteEvent], List[PedalEvent]]:
    """Parse a piano MIDI file into cleaned NoteEvents and PedalEvents."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes: List[NoteEvent] = []
    pedals: List[PedalEvent] = []

    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if midi_min <= n.pitch <= midi_max and n.end > n.start:
                notes.append(
                    NoteEvent(
                        pitch=int(n.pitch),
                        onset=float(n.start),
                        offset=float(n.end),
                        velocity=int(np.clip(n.velocity, 1, 127)),
                    )
                )
        for cc in inst.control_changes:
            if cc.number in PEDAL_CCS:
                pedals.append(
                    PedalEvent(
                        cc=int(cc.number),
                        time=float(cc.time),
                        value=float(np.clip(cc.value / 127.0, 0.0, 1.0)),
                    )
                )

    notes.sort(key=lambda x: (x.onset, x.pitch))
    pedals.sort(key=lambda x: x.time)

    # Resolve any overlapping same-pitch notes (rare MIDI glitches)
    deduped: List[NoteEvent] = []
    last_by_pitch: Dict[int, NoteEvent] = {}
    for n in notes:
        prev = last_by_pitch.get(n.pitch)
        if prev is not None and prev.offset > n.onset:
            prev.offset = max(prev.onset + 0.005, n.onset)
        deduped.append(n)
        last_by_pitch[n.pitch] = n

    if extend_pedal:
        deduped = extend_notes_with_sustain(deduped, pedals)

    return deduped, pedals


def write_piano_midi(
    notes: Sequence[NoteEvent],
    output_path: str | Path,
    pedal_curves: Optional[np.ndarray] = None,
    frame_duration_sec: float = 0.02,
    pedal_change_thresh: int = 10,
) -> None:
    """Write NoteEvents and optional `[T, 3]` continuous pedal curves to a `.mid` file."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    piano = pretty_midi.Instrument(program=0, is_drum=False, name="Resona-AMT Piano")

    for n in sorted(notes, key=lambda x: (x.onset, x.pitch)):
        if n.offset <= n.onset:
            continue
        piano.notes.append(
            pretty_midi.Note(
                velocity=int(np.clip(round(n.velocity), 1, 127)),
                pitch=int(np.clip(n.pitch, 21, 108)),
                start=max(0.0, float(n.onset)),
                end=max(float(n.onset) + 0.01, float(n.offset)),
            )
        )

    if pedal_curves is not None and pedal_curves.size > 0:
        t_len = pedal_curves.shape[0]
        for p_idx, cc_num in enumerate(PEDAL_CCS):
            if p_idx >= pedal_curves.shape[1]:
                break
            raw = np.clip(pedal_curves[:, p_idx], 0.0, 1.0)
            # Gentle 3-frame smoothing + endpoint snapping + hysteresis eliminates CC chatter in DAWs
            if t_len >= 3:
                padded = np.pad(raw, (1, 1), mode="edge")
                raw = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
            vals = np.clip(np.round(raw * 127.0), 0, 127).astype(np.int32)
            vals[vals < 10] = 0
            vals[vals > 118] = 127
            last_v = -999
            pedal_down = False
            for t in range(t_len):
                v = int(vals[t])
                switched_on = (not pedal_down) and (v >= 68)
                switched_off = pedal_down and (v <= 56)
                crossed_hyst = switched_on or switched_off
                if abs(v - last_v) >= pedal_change_thresh or crossed_hyst or (v in (0, 127) and v != last_v):
                    piano.control_changes.append(
                        pretty_midi.ControlChange(number=cc_num, value=v, time=t * frame_duration_sec)
                    )
                    last_v = v
                    if switched_on:
                        pedal_down = True
                    elif switched_off:
                        pedal_down = False

    pm.instruments.append(piano)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(out_p))


def rasterize_window_targets(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalEvent],
    window_start: float,
    n_frames: int,
    audio_cfg: AudioConfig,
    max_note_frames: int,
) -> Dict[str, torch.Tensor]:
    """Rasterize notes + continuous pedals inside `[window_start, window_start + T*dt]`."""
    dt = audio_cfg.frame_duration_sec
    n_keys = audio_cfg.n_keys
    midi_min = audio_cfg.midi_min
    window_end = window_start + n_frames * dt

    gt_frame = torch.zeros((n_keys, n_frames), dtype=torch.float32)
    gt_onset = torch.zeros((n_keys, n_frames), dtype=torch.float32)
    gt_offset = torch.zeros((n_keys, n_frames), dtype=torch.float32)
    gt_note_end_dur = torch.full((n_keys, n_frames), -1, dtype=torch.int16)
    gt_trans_type = torch.full((n_keys, n_frames), -1, dtype=torch.int8)
    gt_subframe_onset = torch.zeros((n_keys, n_frames), dtype=torch.float32)
    gt_subframe_offset = torch.zeros((n_keys, n_frames), dtype=torch.float32)
    gt_velocity = torch.zeros((n_keys, n_frames), dtype=torch.float32)

    # Group window-overlapping notes per piano key
    per_key_notes: List[List[Tuple[int, int, float, float, int]]] = [[] for _ in range(n_keys)]
    for n in notes:
        if n.offset <= window_start or n.onset >= window_end:
            continue
        k = n.pitch - midi_min
        if not (0 <= k < n_keys):
            continue

        rel_on = n.onset - window_start
        rel_off = n.offset - window_start

        f_on = rel_on / dt
        f_off = rel_off / dt

        s_idx = int(np.clip(round(f_on), 0, n_frames - 1))
        e_idx = int(np.clip(round(f_off), s_idx + 1, n_frames))

        sub_on = float(np.clip(f_on - s_idx, -0.5, 0.5)) if rel_on >= -0.5 * dt else 0.0
        sub_off = float(np.clip(f_off - e_idx, -0.5, 0.5)) if rel_off <= (n_frames + 0.5) * dt else 0.0
        per_key_notes[k].append((s_idx, e_idx, sub_on, sub_off, n.velocity))

    for k in range(n_keys):
        items = sorted(per_key_notes[k], key=lambda x: x[0])
        intervals: List[Tuple[int, int]] = []
        last_e = 0
        for s_idx, e_idx, sub_on, sub_off, vel in items:
            s_idx = max(s_idx, last_e)
            if e_idx <= s_idx:
                continue
            intervals.append((s_idx, e_idx))
            gt_onset[k, s_idx] = 1.0
            gt_offset[k, e_idx - 1] = 1.0
            gt_subframe_onset[k, s_idx] = sub_on
            gt_subframe_offset[k, e_idx - 1] = sub_off
            gt_velocity[k, s_idx] = float(vel)
            last_e = e_idx

        f_t, dur_t, tr_t = encode_intervals_to_crf_targets(intervals, n_frames, max_note_frames)
        gt_frame[k] = f_t
        gt_note_end_dur[k] = dur_t
        gt_trans_type[k] = tr_t

    # Rasterize continuous 3-pedal curves `[T, 3]` (sample-and-hold)
    gt_pedal = np.zeros((n_frames, len(PEDAL_CCS)), dtype=np.float32)
    if pedals:
        for p_idx, cc_num in enumerate(PEDAL_CCS):
            ev_list = [p for p in pedals if p.cc == cc_num]
            if not ev_list:
                continue
            cur_val = 0.0
            ev_ptr = 0
            # Advance to state just before window_start
            while ev_ptr < len(ev_list) and ev_list[ev_ptr].time <= window_start:
                cur_val = ev_list[ev_ptr].value
                ev_ptr += 1
            for t in range(n_frames):
                t_sec = window_start + (t + 0.5) * dt
                while ev_ptr < len(ev_list) and ev_list[ev_ptr].time <= t_sec:
                    cur_val = ev_list[ev_ptr].value
                    ev_ptr += 1
                gt_pedal[t, p_idx] = cur_val

    return {
        "gt_frame": gt_frame,
        "gt_onset": gt_onset,
        "gt_offset": gt_offset,
        "gt_note_end_dur": gt_note_end_dur,
        "gt_trans_type": gt_trans_type,
        "gt_subframe_onset": gt_subframe_onset,
        "gt_subframe_offset": gt_subframe_offset,
        "gt_velocity": gt_velocity,
        "gt_pedal": torch.from_numpy(gt_pedal),
    }
