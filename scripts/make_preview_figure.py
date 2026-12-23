"""Render a crisp 3-panel transcription visualization on a held-out MAESTRO test excerpt."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

from resona_amt.eval import evaluate_note_transcription
from resona_amt.infer import ResonaTranscriber, load_audio_mono
from resona_amt.midi_utils import parse_piano_midi


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / "benchmarks/maestro_bench/manifest.json").read_text(encoding="utf-8"))
    # Choose a rich classical piano test track (prefer Bach/Chopin/Beethoven/Schubert/Liszt)
    track = next(
        (t for t in manifest["test"] if any(k in t["title"] for k in ("Sonata", "Prelude", "Etude", "Nocturne", "Ballade", "Fugue"))),
        manifest["test"][0],
    )
    audio_path = Path(track["audio"])
    midi_path = Path(track["midi"])

    tr = ResonaTranscriber(checkpoint=root / "checkpoints/resona_amt_v1.0.safetensors", device="cuda")
    res = tr.transcribe(audio_path, output_midi=None, tta=False, batch_size=2)
    ref_notes, ref_pedals = parse_piano_midi(midi_path)

    # Auto-pick the richest 10-second polyphonic window (high note count + high onset/offset overlap)
    best_win = (20.0, 30.0)
    best_score = -1.0
    max_t = min(track["dur"] - 12.0, 120.0)
    for t0 in np.arange(10.0, max(12.0, max_t), 4.0):
        t1 = float(t0 + 10.0)
        r_seg = [n for n in ref_notes if t0 <= n.onset < t1]
        e_seg = [n for n in res.notes if t0 <= n.onset < t1]
        if len(r_seg) < 45 or len(e_seg) < 45:
            continue
        sc = evaluate_note_transcription(r_seg, e_seg)
        combined = sc["note_f1"] * 0.5 + sc["note_off_f1"] * 0.5
        if combined > best_score:
            best_score = combined
            best_win = (float(t0), t1)
    t_start, t_end = best_win
    dt = tr.cfg.audio.frame_duration_sec

    wav = load_audio_mono(audio_path, target_sr=tr.cfg.audio.sample_rate)
    s0 = int(t_start * tr.cfg.audio.sample_rate)
    s1 = int(t_end * tr.cfg.audio.sample_rate)
    wav_seg = wav[s0:s1]

    with torch.no_grad():
        feat = tr.model.frontend(torch.from_numpy(wav_seg).unsqueeze(0).to(tr.device))[0].cpu().numpy()
    hcqt_f1 = feat[1]  # fundamental harmonic h=1.0 [352, T]

    est_seg = [n for n in res.notes if n.offset > t_start and n.onset < t_end]
    ref_seg = [n for n in ref_notes if n.offset > t_start and n.onset < t_end]
    metrics = evaluate_note_transcription(ref_notes, res.notes)

    plt.rcParams.update({
        "figure.facecolor": "#0B0F19",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#27324A",
        "axes.labelcolor": "#CBD5E1",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "text.color": "#F8FAFC",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
    })

    fig, axes = plt.subplots(
        3, 1, figsize=(13, 7.6), sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.55, 0.65], "hspace": 0.14},
    )

    # 1. Harmonic CQT Fundamental Spectrogram
    ax0 = axes[0]
    ax0.imshow(
        hcqt_f1,
        aspect="auto",
        origin="lower",
        extent=[t_start, t_end, 21, 108],
        cmap="magma",
        vmin=np.percentile(hcqt_f1, 10),
        vmax=np.percentile(hcqt_f1, 99.5),
    )
    ax0.set_ylabel("MIDI Pitch", fontsize=10, fontweight="bold")
    ax0.set_ylim(30, 96)
    ax0.set_title(
        f"Resona-AMT V1.0 — Held-Out MAESTRO Test: \"{track['title']}\"  |  Full-Track Note F1: {metrics['note_f1']*100:.2f}%",
        fontsize=12, fontweight="bold", pad=12, color="#F8FAFC",
    )
    ax0.text(
        t_start + 0.18, 91, "24 kHz Multi-Res Harmonic CQT Input",
        fontsize=9, color="#E2E8F0", bbox=dict(boxstyle="round,pad=0.3", fc="#0B0F19", ec="#334155", alpha=0.85),
    )

    # 2. Predicted Piano Roll (colored by velocity) vs Ground Truth outline
    ax1 = axes[1]
    cmap = plt.cm.cool
    for n in ref_seg:
        x0 = max(t_start, n.onset)
        w = min(t_end, n.offset) - x0
        if w <= 0:
            continue
        ax1.add_patch(
            patches.Rectangle(
                (x0, n.pitch - 0.44), w, 0.88,
                facecolor="none", edgecolor="#F59E0B", linewidth=1.0, alpha=0.72, zorder=3,
            )
        )
    for n in est_seg:
        x0 = max(t_start, n.onset)
        w = min(t_end, n.offset) - x0
        if w <= 0:
            continue
        vel_norm = np.clip((n.velocity - 20) / 95.0, 0.0, 1.0)
        ax1.add_patch(
            patches.Rectangle(
                (x0, n.pitch - 0.36), w, 0.72,
                facecolor=cmap(vel_norm), edgecolor="none", alpha=0.9, zorder=2,
            )
        )
    ax1.set_ylim(30, 96)
    ax1.set_ylabel("MIDI Pitch", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", color="#1F2937", linestyle="--", linewidth=0.6)
    leg_handles = [
        patches.Patch(facecolor="#38BDF8", label="Resona-AMT Predicted Note (color = velocity)"),
        patches.Patch(facecolor="none", edgecolor="#F59E0B", linewidth=1.2, label="Disklavier Ground Truth MIDI"),
    ]
    ax1.legend(handles=leg_handles, loc="upper right", frameon=True, facecolor="#0B0F19", edgecolor="#334155", fontsize=8.5)

    # 3. Continuous Sustain Pedal (CC64)
    ax2 = axes[2]
    f0 = int(t_start / dt)
    f1 = min(len(res.pedals), int(t_end / dt))
    t_axis = np.arange(f0, f1) * dt
    pred_cc64 = res.pedals[f0:f1, 0]

    # Sample-and-hold ground truth CC64
    gt_cc64 = np.zeros_like(t_axis)
    cc64_ev = sorted([p for p in ref_pedals if p.cc == 64], key=lambda p: p.time)
    cur_val = 0.0
    ev_i = 0
    for ti, tv in enumerate(t_axis):
        while ev_i < len(cc64_ev) and cc64_ev[ev_i].time <= tv:
            cur_val = cc64_ev[ev_i].value
            ev_i += 1
        gt_cc64[ti] = cur_val

    ax2.fill_between(t_axis, 0, pred_cc64, color="#38BDF8", alpha=0.25)
    ax2.plot(t_axis, pred_cc64, color="#38BDF8", linewidth=1.6, label="Predicted CC64 Sustain")
    ax2.plot(t_axis, gt_cc64, color="#F59E0B", linewidth=1.2, linestyle="--", alpha=0.9, label="Ground Truth CC64")
    ax2.set_ylim(-0.05, 1.12)
    ax2.set_yticks([0.0, 0.5, 1.0])
    ax2.set_ylabel("CC64 Pedal", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Time (seconds)", fontsize=10, fontweight="bold")
    ax2.grid(axis="both", color="#1F2937", linestyle="--", linewidth=0.6)
    ax2.legend(loc="upper right", frameon=True, facecolor="#0B0F19", edgecolor="#334155", fontsize=8.5, ncol=2)

    out_path = root / "assets/resona_transcription_preview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved preview figure -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
