"""End-to-end mathematical & GPU verification suite for Resona-AMT."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
import torch

from resona_amt.augment import AugmentConfig, augment_piano_window
from resona_amt.config import get_config
from resona_amt.data import make_synthetic_piano_clip
from resona_amt.eval import calibrate_crf_note_bias, decode_outputs_to_notes, evaluate_note_transcription
from resona_amt.gpu_augment import GPUAudioAugmenter, GPUAugmentConfig
from resona_amt.infer import transcribe_waveform
from resona_amt.losses import ResonaLoss
from resona_amt.midi_utils import parse_piano_midi, rasterize_window_targets, write_piano_midi
from resona_amt.model import ResonaAMT
from resona_amt.optim import apply_lr_multiplier, build_optimizer, compute_lr_multiplier
from resona_amt.semi_crf import (
    BandedSemiCRFHead,
    _banded_semicrf_log_partition,
    encode_intervals_to_crf_targets,
)


def _enumerate_all_segmentations(t_len: int, max_len: int) -> List[List[Tuple[int, int, int]]]:
    """Brute-force enumerate all valid segmentations: list of (state, start, end)."""
    results: List[List[Tuple[int, int, int]]] = []

    def dfs(pos: int, path: List[Tuple[int, int, int]]) -> None:
        if pos == t_len:
            results.append(list(path))
            return
        # Option 0: OFF step of length 1
        path.append((0, pos, pos + 1))
        dfs(pos + 1, path)
        path.pop()
        # Option 1: ON interval of length d in [1, min(max_len, t_len - pos)]
        for d in range(1, min(max_len, t_len - pos) + 1):
            path.append((1, pos, pos + d))
            dfs(pos + d, path)
            path.pop()

    dfs(0, [])
    return results


def _score_segmentation(
    seg: List[Tuple[int, int, int]],
    s_off: torch.Tensor,
    psi_band: torch.Tensor,
    trans: torch.Tensor,
) -> float:
    score = 0.0
    prev_state = 0  # virtual <BOS> OFF
    for state, s, e in seg:
        score += float(trans[prev_state, state].item())
        if state == 0:
            score += float(s_off[s].item())
        else:
            d_idx = (e - s) - 1
            score += float(psi_band[e - 1, d_idx].item())
        prev_state = state
    return score


def test_semicrf_matches_brute_force_exact() -> None:
    """Prove Banded Semi-CRF logZ, gold-path NLL, and Viterbi match exact enumeration."""
    torch.manual_seed(123)
    t_len = 6
    max_len = 4
    head = BandedSemiCRFHead(d_model=16, proj_dim=8, max_len=max_len)

    s_off = torch.randn(1, t_len)
    psi_band = torch.randn(1, t_len, max_len)
    trans = head.trans.detach().clone()

    # 1. Exact logZ via brute force
    all_segs = _enumerate_all_segmentations(t_len, max_len)
    scores = torch.tensor(
        [_score_segmentation(seg, s_off[0], psi_band[0], trans) for seg in all_segs],
        dtype=torch.float64,
    )
    bf_log_z = float(torch.logsumexp(scores, dim=0).item())
    dp_log_z = float(_banded_semicrf_log_partition(s_off, psi_band, trans)[0].item())
    assert abs(bf_log_z - dp_log_z) < 1e-4, f"logZ mismatch: bf={bf_log_z}, dp={dp_log_z}"

    # 2. Exact gold-path NLL (including zero-gap ON->ON repeated note!)
    gold_intervals = [(0, 2), (2, 3), (4, 6)]
    gold_seg = [(1, 0, 2), (1, 2, 3), (0, 3, 4), (1, 4, 6)]
    bf_gold = _score_segmentation(gold_seg, s_off[0], psi_band[0], trans)
    expected_nll = (bf_log_z - bf_gold) / float(t_len)

    gt_f, gt_dur, gt_tr = encode_intervals_to_crf_targets(gold_intervals, t_len, max_len)
    dp_nll = float(
        head.nll_loss(
            s_off,
            psi_band,
            gt_f.view(1, 1, t_len),
            gt_dur.view(1, 1, t_len),
            gt_tr.view(1, 1, t_len),
        ).item()
    )
    assert abs(expected_nll - dp_nll) < 1e-4, f"NLL mismatch: bf={expected_nll}, dp={dp_nll}"

    # 3. Exact Viterbi decoding
    best_idx = int(torch.argmax(scores).item())
    bf_best_notes = [(s, e) for st, s, e in all_segs[best_idx] if st == 1]
    dp_best_notes = head.decode_viterbi(s_off, psi_band, batch_size=1, n_keys=1)[0][0]
    assert dp_best_notes == bf_best_notes, f"Viterbi mismatch: bf={bf_best_notes}, dp={dp_best_notes}"

    # 4. Exact analytical backward gradient proof via finite-difference gradcheck!
    s_off_d = torch.randn(2, t_len, dtype=torch.float64, requires_grad=True)
    psi_d = torch.randn(2, t_len, max_len, dtype=torch.float64, requires_grad=True)
    tr_d = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        _banded_semicrf_log_partition, (s_off_d, psi_d, tr_d), eps=1e-6, atol=1e-4
    )


def test_presets_and_cuda_amp_forward_backward() -> None:
    """Verify parameter counts, FP16/BF16 AMP stability, and VRAM usage on local GPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for preset in ("tiny", "base", "large"):
        cfg = get_config(preset)
        m = ResonaAMT(cfg)
        n_params = m.count_parameters()
        print(f"\n[preset={preset}] params = {n_params / 1e6:.2f}M")
        assert n_params > 500_000

    # Test forward + backward on base model with gradient checkpointing (fits 6GB RTX 3050 & 16GB T4!)
    cfg = get_config("base")
    cfg.model.gradient_checkpointing = True
    model = ResonaAMT(cfg).to(device)
    criterion = ResonaLoss(cfg.loss)

    n_frames = 256
    wav, notes, pedals = make_synthetic_piano_clip(cfg, n_frames=n_frames, seed=7)
    targets = rasterize_window_targets(notes, pedals, 0.0, n_frames, cfg.audio, cfg.model.max_note_frames)
    batch = {k: v.unsqueeze(0).to(device) for k, v in targets.items()}
    batch["wav"] = torch.from_numpy(wav).unsqueeze(0).to(device)

    # Test FP16 + GradScaler explicitly (matches Kaggle T4!)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        outputs = model(batch["wav"], return_crf_scores=True)
        loss, metrics = criterion(outputs, batch, model.semi_crf)

    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    scaler.scale(loss).backward()

    grad_nonzero = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grad_nonzero == sum(1 for p in model.parameters() if p.requires_grad)

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"[base + grad_ckpt, T=256, FP16] peak VRAM = {peak_mb:.1f} MB | loss = {metrics['loss']:.4f}")
        assert peak_mb < 4500.0


def test_overfit_synthetic_piano_clip() -> None:
    """End-to-end proof: train Resona-AMT from scratch on a polyphonic clip -> >=95% mir_eval F1."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    cfg = get_config("tiny")
    n_frames = 256  # 5.12 seconds of polyphonic chords + melody + pedal
    wav, ref_notes, ref_pedals = make_synthetic_piano_clip(cfg, n_frames=n_frames, seed=101)
    assert len(ref_notes) >= 20

    targets = rasterize_window_targets(
        ref_notes, ref_pedals, 0.0, n_frames, cfg.audio, cfg.model.max_note_frames
    )
    batch = {k: v.unsqueeze(0).to(device) for k, v in targets.items()}
    batch["wav"] = torch.from_numpy(wav).unsqueeze(0).to(device)

    model = ResonaAMT(cfg).to(device)
    criterion = ResonaLoss(cfg.loss)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    t0 = time.perf_counter()
    model.train()
    for step in range(120):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            outputs = model(batch["wav"], return_crf_scores=True)
            loss, _ = criterion(outputs, batch, model.semi_crf)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    train_sec = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        outputs = model(batch["wav"], return_crf_scores=True)
    est_notes_batch, _ = decode_outputs_to_notes(model, outputs, cfg)
    scores = evaluate_note_transcription(ref_notes, est_notes_batch[0])
    print(
        f"\n[overfit 120 steps in {train_sec:.1f}s on {device}] "
        f"Note F1={scores['note_f1']*100:.2f}% | "
        f"Note+Off F1={scores['note_off_f1']*100:.2f}% | "
        f"Note+Off+Vel F1={scores['note_off_vel_f1']*100:.2f}%"
    )

    assert scores["note_f1"] >= 0.95, f"Expected >=95% Note F1, got {scores['note_f1']:.4f}"
    assert scores["note_off_f1"] >= 0.90, f"Expected >=90% Note+Off F1, got {scores['note_off_f1']:.4f}"
    assert scores["note_off_vel_f1"] >= 0.85, f"Expected >=85% Vel F1, got {scores['note_off_vel_f1']:.4f}"


def test_overlap_add_inference_and_midi_io(tmp_path: Path) -> None:
    """Verify full-song sliding-window inference, MIDI round-trip, and RTX 3050 speed."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_config("base")
    model = ResonaAMT(cfg).to(device).eval()

    # 30 seconds of piano audio -> benchmark real-time factor
    wav, ref_notes, _ = make_synthetic_piano_clip(cfg, n_frames=1500, seed=9)
    # Warm up CUDA kernels
    _ = transcribe_waveform(model, cfg, wav[: 512 * cfg.audio.hop_length], device=device, window_frames=512, margin_frames=64, batch_size=2)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    notes, pedals = transcribe_waveform(
        model, cfg, wav, device=device, window_frames=512, margin_frames=64, batch_size=2
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    rtf = (len(wav) / cfg.audio.sample_rate) / max(elapsed, 1e-6)
    print(f"\n[Resona-Base 30s inference on {device}] {elapsed:.2f}s -> {rtf:.1f}x real-time")

    mid_out = tmp_path / "test_out.mid"
    write_piano_midi(ref_notes, mid_out, pedal_curves=pedals, frame_duration_sec=cfg.audio.frame_duration_sec)
    parsed_notes, _ = parse_piano_midi(mid_out)
    assert len(parsed_notes) == len(ref_notes)


def test_augmentation_pipeline() -> None:
    """Verify real-world piano augmentations preserve exact length and valid MIDI ranges."""
    cfg = get_config("tiny")
    n_frames = 256
    target_samples = n_frames * cfg.audio.hop_length
    wav, notes, pedals = make_synthetic_piano_clip(cfg, n_frames=int(n_frames * 1.25), seed=55)

    aug_cfg = AugmentConfig(enable=True, p_pitch_tempo=1.0, p_micro_detune=1.0, p_eq=1.0, p_reverb=1.0, p_compress=1.0, p_noise=1.0, p_gain=1.0)
    rng = np.random.default_rng(1234)
    aug_wav, aug_notes, aug_pedals = augment_piano_window(
        wav, notes, pedals, sr=cfg.audio.sample_rate, target_samples=target_samples, cfg=aug_cfg, rng=rng
    )
    assert aug_wav.shape == (target_samples,)
    assert np.isfinite(aug_wav).all()
    assert all(21 <= n.pitch <= 108 for n in aug_notes)
    assert len(aug_pedals) == len(pedals)


def test_gpu_augmenter_speed_and_validity() -> None:
    """Verify batched GPU EQ/reverb/codec/compression/noise/gain runs fast with finite outputs."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_config("tiny")
    wav, _, _ = make_synthetic_piano_clip(cfg, n_frames=320, seed=77)
    batch_wav = torch.from_numpy(np.stack([wav] * 4, axis=0)).to(device)

    aug = GPUAudioAugmenter(
        GPUAugmentConfig(
            enable=True,
            sample_rate=cfg.audio.sample_rate,
            p_eq=1.0,
            p_reverb=1.0,
            p_codec=1.0,
            p_compress=1.0,
            p_noise=1.0,
            p_gain=1.0,
        )
    ).to(device).train()

    # Warmup
    _ = aug(batch_wav)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        out = aug(batch_wav)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_batch = (time.perf_counter() - t0) * 100.0
    print(f"\n[GPUAudioAugmenter B=4, T=320 on {device}] {ms_per_batch:.2f} ms/batch")
    assert out.shape == batch_wav.shape
    assert torch.isfinite(out).all()
    assert float(out.abs().max().item()) <= 1.0


def test_muon_wsd_gated_attention_and_tta() -> None:
    """Verify V2 stack: Muon+AuxAdam, WSD schedule, Qwen Gated Attention, CRF calibration & TTA."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    cfg = get_config("tiny")
    cfg.model.gated_attention = True
    n_frames = 256
    wav, ref_notes, ref_pedals = make_synthetic_piano_clip(cfg, n_frames=n_frames, seed=202)
    targets = rasterize_window_targets(
        ref_notes, ref_pedals, 0.0, n_frames, cfg.audio, cfg.model.max_note_frames
    )
    batch = {k: v.unsqueeze(0).to(device) for k, v in targets.items()}
    batch["wav"] = torch.from_numpy(wav).unsqueeze(0).to(device)

    model = ResonaAMT(cfg).to(device)
    criterion = ResonaLoss(cfg.loss)
    opt = build_optimizer(model, optimizer_name="muon", lr=2.5e-3, muon_lr=0.02, weight_decay=1e-4)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    total_steps = 80
    model.train()
    t0 = time.perf_counter()
    for step in range(total_steps):
        mult = compute_lr_multiplier(step, total_steps, warmup_steps=10, schedule="wsd", decay_frac=0.2)
        apply_lr_multiplier(opt, mult)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            outputs = model(batch["wav"], return_crf_scores=True)
            loss, _ = criterion(outputs, batch, model.semi_crf)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    train_sec = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        outputs = model(batch["wav"], return_crf_scores=True)
    est_notes_batch, _ = decode_outputs_to_notes(model, outputs, cfg)
    scores = evaluate_note_transcription(ref_notes, est_notes_batch[0])
    print(
        f"\n[V2 Muon+WSD+GatedAttn 80 steps in {train_sec:.1f}s] "
        f"Note F1={scores['note_f1']*100:.2f}% | "
        f"Note+Off F1={scores['note_off_f1']*100:.2f}% | "
        f"Note+Off+Vel F1={scores['note_off_vel_f1']*100:.2f}%"
    )
    assert scores["note_f1"] >= 0.95
    assert scores["note_off_f1"] >= 0.90

    # Verify CRF bias calibration & Pitch-Shift TTA run cleanly
    best_bias, best_score = calibrate_crf_note_bias(
        model, [outputs], [[ref_notes]], cfg, candidates=(-0.5, 0.0, 0.5)
    )
    assert best_score >= 0.92
    tta_notes, tta_ped = transcribe_waveform(
        model, cfg, wav, device=device, window_frames=256, margin_frames=32, batch_size=2,
        note_bias=best_bias, tta_semitones=(-1, 0, 1)
    )
    assert len(tta_ped) == n_frames
    assert isinstance(tta_notes, list)
