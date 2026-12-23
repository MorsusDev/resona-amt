"""Production Multi-GPU (Kaggle Dual-T4 DDP) & Single-GPU (RTX 3050 / Colab) Trainer for Resona-AMT.

Features:
- Automatic DDP when launched via `torchrun --nproc_per_node=2 -m resona_amt.train ...`
- Smart AMP: BF16 on Ampere/Ada/Hopper (RTX 3050 / L4 / A100 / H100), FP16 + GradScaler on Turing (Kaggle T4)
- Exponential Moving Average (EMA) weights for higher F1 & stability
- Kaggle 12-hour safe-stop (`--max-hours 11.2`) + full `--resume` support
- Optional automatic checkpoint sync to a private Hugging Face Hub repo (`--hf-repo`)
- Live `mir_eval` Note / Note+Offset / Note+Offset+Velocity F1 evaluation every validation pass
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from resona_amt.augment import AugmentConfig
from resona_amt.config import ResonaConfig, get_config
from resona_amt.data import PianoTranscriptionDataset, load_manifest
from resona_amt.eval import decode_outputs_to_notes, evaluate_note_transcription
from resona_amt.gpu_augment import GPUAudioAugmenter, GPUAugmentConfig
from resona_amt.losses import ResonaLoss
from resona_amt.midi_utils import NoteEvent, PedalEvent, extend_notes_with_sustain
from resona_amt.model import ResonaAMT
from resona_amt.optim import apply_lr_multiplier, build_optimizer, compute_lr_multiplier


class ModelEMA:
    """Exponential Moving Average tracker for model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        # Ramp decay smoothly during early steps so EMA doesn't lag random init
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.device), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def is_main() -> bool:
    return get_rank() == 0


def setup_distributed() -> tuple[torch.device, int]:
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return torch.device("cuda", local_rank), local_rank
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, 0


def _gt_batch_to_notes(batch: Dict[str, torch.Tensor], cfg: ResonaConfig) -> List[List[NoteEvent]]:
    """Reconstruct exact reference NoteEvents from rasterized validation batch tensors."""
    dt = cfg.audio.frame_duration_sec
    midi_min = cfg.audio.midi_min
    gt_dur = batch["gt_note_end_dur"].numpy()  # [B, 88, T]
    gt_sub_on = batch["gt_subframe_onset"].numpy()
    gt_sub_off = batch["gt_subframe_offset"].numpy()
    gt_vel = batch["gt_velocity"].numpy()

    b, n_keys, t_len = gt_dur.shape
    out: List[List[NoteEvent]] = []
    for b_idx in range(b):
        notes: List[NoteEvent] = []
        for k_idx in range(n_keys):
            end_positions = np.where(gt_dur[b_idx, k_idx] >= 0)[0]
            for end_idx in end_positions:
                dur = int(gt_dur[b_idx, k_idx, end_idx]) + 1
                start_idx = max(0, int(end_idx) + 1 - dur)
                t_on = max(0.0, (start_idx + float(gt_sub_on[b_idx, k_idx, start_idx])) * dt)
                t_off = max(t_on + 0.015, (int(end_idx) + 1 + float(gt_sub_off[b_idx, k_idx, end_idx])) * dt)
                vel = int(np.clip(round(float(gt_vel[b_idx, k_idx, start_idx])), 1, 127))
                notes.append(NoteEvent(pitch=midi_min + k_idx, onset=t_on, offset=t_off, velocity=vel))
        notes.sort(key=lambda x: (x.onset, x.pitch))
        out.append(notes)
    return out


@torch.no_grad()
def evaluate_loader(
    model: ResonaAMT,
    criterion: ResonaLoss,
    loader: DataLoader,
    cfg: ResonaConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_batches: int = 40,
) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    note_f1s: List[float] = []
    off_f1s: List[float] = []
    vel_f1s: List[float] = []
    ped_off_f1s: List[float] = []
    dt = cfg.audio.frame_duration_sec

    for b_idx, batch in enumerate(loader):
        if b_idx >= max_batches:
            break
        batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            outputs = model(batch_gpu["wav"], return_crf_scores=True)
            loss, _ = criterion(outputs, batch_gpu, model.semi_crf)
        losses.append(float(loss.item()))

        est_batch, est_pedals = decode_outputs_to_notes(model, outputs, cfg)
        ref_batch = _gt_batch_to_notes(batch, cfg)
        gt_pedals = batch["gt_pedal"].numpy()  # [B, T, 3]
        for idx_b, (ref_n, est_n) in enumerate(zip(ref_batch, est_batch)):
            if len(ref_n) == 0 and len(est_n) == 0:
                continue
            m = evaluate_note_transcription(ref_n, est_n)
            note_f1s.append(m["note_f1"])
            off_f1s.append(m["note_off_f1"])
            vel_f1s.append(m["note_off_vel_f1"])

            # Official MAESTRO sustain-extended Note+Off F1 (apples-to-apples with Transkun V2)
            ref_cc64 = [PedalEvent(cc=64, time=t * dt, value=float(gt_pedals[idx_b, t, 0])) for t in range(gt_pedals.shape[1])]
            est_cc64 = [PedalEvent(cc=64, time=t * dt, value=float(est_pedals[idx_b, t, 0])) for t in range(est_pedals.shape[1])]
            ref_ext = extend_notes_with_sustain(ref_n, ref_cc64)
            est_ext = extend_notes_with_sustain(est_n, est_cc64)
            m_ext = evaluate_note_transcription(ref_ext, est_ext)
            ped_off_f1s.append(m_ext["note_off_f1"])

    return {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_note_f1": float(np.mean(note_f1s)) if note_f1s else 0.0,
        "val_off_f1": float(np.mean(off_f1s)) if off_f1s else 0.0,
        "val_vel_f1": float(np.mean(vel_f1s)) if vel_f1s else 0.0,
        "val_ped_off_f1": float(np.mean(ped_off_f1s)) if ped_off_f1s else 0.0,
    }


def save_checkpoint(
    out_dir: Path,
    tag: str,
    raw_model: ResonaAMT,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: ResonaConfig,
    epoch: int,
    global_step: int,
    best_f1: float,
    hf_repo: Optional[str] = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{tag}.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "model": raw_model.state_dict(),
            "ema_model": ema.ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_f1": best_f1,
        },
        str(ckpt_path),
    )

    if tag == "best":
        sf_path = out_dir / "best.safetensors"
        save_file({k: v.contiguous().cpu() for k, v in ema.ema.state_dict().items()}, str(sf_path))
        with (out_dir / "best.json").open("w", encoding="utf-8") as f:
            json.dump(cfg.to_dict(), f, indent=2)

    if hf_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            api.upload_file(
                path_or_fileobj=str(ckpt_path),
                path_in_repo=ckpt_path.name,
                repo_id=hf_repo,
                repo_type="model",
            )
            if tag == "best":
                api.upload_file(
                    path_or_fileobj=str(out_dir / "best.safetensors"),
                    path_in_repo="best.safetensors",
                    repo_id=hf_repo,
                    repo_type="model",
                )
                api.upload_file(
                    path_or_fileobj=str(out_dir / "best.json"),
                    path_in_repo="best.json",
                    repo_id=hf_repo,
                    repo_type="model",
                )
        except Exception as exc:
            print(f"[warn] Hugging Face upload skipped: {exc}")

    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Resona-AMT (Single-GPU or Kaggle Dual-T4 DDP)")
    parser.add_argument("--manifest", type=str, required=True, help="Path to primary manifest.jsonl (MAESTRO)")
    parser.add_argument("--extra-manifest", type=str, default=None, help="Optional extra multi-piano/synthetic train manifest.jsonl")
    parser.add_argument("--extra-ratio", type=float, default=0.30, help="Target sampling fraction for --extra-manifest (e.g. 0.30 = 70/30 mix)")
    parser.add_argument("--out-dir", type=str, default="checkpoints/resona-base")
    parser.add_argument("--preset", type=str, default="base", choices=["tiny", "base", "large"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--samples-per-epoch", type=int, default=16000)
    parser.add_argument("--window-frames", type=int, default=512, help="512=10.24s, 1024=20.48s")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-GPU batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--optimizer", type=str, default="muon", choices=["muon", "adamw"])
    parser.add_argument("--lr", type=float, default=5e-4, help="Primary AdamW LR (also aux LR for Muon)")
    parser.add_argument("--muon-lr", type=float, default=2e-3, help="2D hidden matrix LR for Muon (Moonlight RMS-scaled)")
    parser.add_argument("--muon-wd", type=float, default=0.05, help="Decoupled weight decay for Muon 2D matrices")
    parser.add_argument("--min-lr-ratio", type=float, default=0.03, help="Final LR / peak LR ratio")
    parser.add_argument("--schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    parser.add_argument("--decay-frac", type=float, default=0.15, help="WSD final cooldown fraction")
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint-mode", type=str, default="none", choices=["none", "stem", "full"])
    parser.add_argument("--grad-ckpt", action="store_true", help="Legacy alias for --checkpoint-mode full")
    parser.add_argument("--no-gated-attn", action="store_true", help="Disable Qwen Gated Attention (V1 compat)")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--gpu-augment", action="store_true", help="Run acoustic EQ/reverb/codec/noise on GPU (3-4x faster!)")
    parser.add_argument("--ir-dir", type=str, default=None, help="Optional folder of real Room IR .wav files")
    parser.add_argument("--p-mixup", type=float, default=0.20, help="Polyphonic piano mixup probability")
    parser.add_argument("--spec-mask-prob", type=float, default=0.25, help="GPU SpecAugment time-masking prob")
    parser.add_argument("--extend-pedal", action="store_true", help="Extend note offsets by sustain pedal CC64")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume")
    parser.add_argument("--reset-optimizer", action="store_true", help="Reset optimizer & step counter when resuming (e.g. cooldown stage)")
    parser.add_argument("--max-hours", type=float, default=11.2, help="Safe-stop timer for Kaggle 12h sessions")
    parser.add_argument("--val-batches", type=int, default=30)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--hf-repo", type=str, default=None, help="Optional HF repo ID for auto-backup")
    parser.add_argument("--save-epoch-snapshots", action="store_true", help="Save compact EMA .safetensors every epoch for Model Soup")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device, local_rank = setup_distributed()
    torch.manual_seed(args.seed + get_rank())
    np.random.seed(args.seed + get_rank())
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = get_config(args.preset)
    if args.no_gated_attn:
        cfg.model.gated_attention = False
    if args.checkpoint_mode != "none":
        cfg.model.checkpoint_mode = args.checkpoint_mode
    elif args.grad_ckpt:
        cfg.model.checkpoint_mode = "full"
    cfg.model.spec_time_mask_prob = 0.0 if args.no_augment else float(args.spec_mask_prob)

    # Smart precision selection: native BF16 ONLY on Ampere+ (sm_80+, e.g. 3050/L4/A100/H100),
    # FP16 + GradScaler on Turing (sm_75, e.g. Kaggle Tesla T4) to use fast FP16 Tensor Cores!
    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16

    train_entries = load_manifest(args.manifest, split="train")
    val_entries = load_manifest(args.manifest, split="validation")
    if not val_entries:
        val_entries = train_entries[: max(1, len(train_entries) // 10)]

    if args.extra_manifest and Path(args.extra_manifest).exists():
        extra_entries = load_manifest(args.extra_manifest, split="train")
        if extra_entries and 0.0 < args.extra_ratio < 1.0:
            main_mass = sum(max(1.0, e.duration) * e.weight for e in train_entries)
            extra_mass = sum(max(1.0, e.duration) * e.weight for e in extra_entries)
            if main_mass > 0 and extra_mass > 0:
                # Re-weight extra tracks so sampling ratio is exactly (1 - extra_ratio) : extra_ratio
                scale = (main_mass / extra_mass) * (args.extra_ratio / (1.0 - args.extra_ratio))
                for e in extra_entries:
                    e.weight *= scale
                train_entries = train_entries + extra_entries
                if is_main():
                    print(
                        f"[data] Blended {len(extra_entries)} extra tracks from {args.extra_manifest} "
                        f"at exact {100*(1-args.extra_ratio):.0f}/{100*args.extra_ratio:.0f} mix!",
                        flush=True,
                    )

    cpu_aug = AugmentConfig(
        enable=not args.no_augment,
        acoustic_on_cpu=not args.gpu_augment,
        p_mixup=0.0 if args.no_augment else float(args.p_mixup),
    )
    gpu_augmenter = GPUAudioAugmenter(
        GPUAugmentConfig(
            enable=(not args.no_augment and args.gpu_augment),
            sample_rate=cfg.audio.sample_rate,
            ir_dir=args.ir_dir,
        )
    ).to(device)
    gpu_augmenter.train()

    train_ds = PianoTranscriptionDataset(
        entries=train_entries,
        cfg=cfg,
        window_frames=args.window_frames,
        samples_per_epoch=args.samples_per_epoch,
        augment_cfg=cpu_aug,
        extend_pedal=args.extend_pedal,
        deterministic=False,
        seed=args.seed,
    )
    val_ds = PianoTranscriptionDataset(
        entries=val_entries,
        cfg=cfg,
        window_frames=args.window_frames,
        extend_pedal=args.extend_pedal,
        deterministic=True,
        seed=args.seed,
    )
    # Evenly stride validation windows across ALL validation tracks (not just the first 2-3 pieces!)
    target_val_samples = args.val_batches * args.batch_size
    if len(val_ds) > target_val_samples:
        stride_idx = np.linspace(0, len(val_ds) - 1, target_val_samples, dtype=np.int64).tolist()
        val_eval_ds = Subset(val_ds, stride_idx)
    else:
        val_eval_ds = val_ds

    train_sampler = DistributedSampler(train_ds, shuffle=True) if is_dist() else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(2, args.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    raw_model = ResonaAMT(cfg).to(device)
    ema = ModelEMA(raw_model, decay=0.999)
    optimizer = build_optimizer(
        raw_model,
        optimizer_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        muon_wd=args.muon_wd,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 14, enabled=use_scaler)
    criterion = ResonaLoss(cfg.loss)

    start_epoch = 0
    global_step = 0
    best_f1 = 0.0

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if args.reset_optimizer and "ema_model" in ckpt:
            raw_model.load_state_dict(ckpt["ema_model"], strict=True)
            ema.ema.load_state_dict(ckpt["ema_model"], strict=True)
        else:
            raw_model.load_state_dict(ckpt["model"], strict=True)
            if "ema_model" in ckpt:
                ema.ema.load_state_dict(ckpt["ema_model"], strict=True)
        if not args.reset_optimizer:
            if "optimizer" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer"])
                except Exception as exc:
                    if is_main():
                        print(f"[resume] Optimizer state skipped (different optimizer/groups): {exc}")
            if "scaler" in ckpt and use_scaler:
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            global_step = int(ckpt.get("global_step", 0))
            best_f1 = float(ckpt.get("best_f1", 0.0))
        else:
            best_f1 = 0.0
        if is_main():
            print(f"[resume] Loaded {args.resume} -> epoch {start_epoch}, step {global_step}, best_f1={best_f1:.4f}")

    model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank], output_device=local_rank) if is_dist() else raw_model
    )

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = args.epochs * steps_per_epoch

    if is_main():
        print(
            f"[Resona-AMT V2] preset={cfg.name} | params={raw_model.count_parameters()/1e6:.2f}M | "
            f"opt={args.optimizer} sched={args.schedule} ckpt={cfg.model.checkpoint_mode} "
            f"gated={cfg.model.gated_attention} gpu_aug={args.gpu_augment} | "
            f"device={device} world={dist.get_world_size() if is_dist() else 1} amp={amp_dtype} | "
            f"tracks={len(train_entries)} train / {len(val_entries)} val",
            flush=True,
        )

    t_start = time.time()
    out_dir = Path(args.out_dir)

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running = {"loss": 0.0, "crf": 0.0, "crfz": 0.0, "onset": 0.0, "ot": 0.0, "vel": 0.0, "ped": 0.0}
        n_logged = 0
        skipped_in_window = 0
        consec_skipped = 0
        micro_had_nonfinite = False
        ep_t0 = time.time()
        log_t0 = time.time()

        for step_idx, batch in enumerate(train_loader):
            batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            if gpu_augmenter.cfg.enable:
                batch_gpu["wav"] = gpu_augmenter(batch_gpu["wav"])

            is_sync_step = ((step_idx + 1) % args.grad_accum == 0) or (step_idx + 1 == len(train_loader))

            sync_ctx = model.no_sync() if (is_dist() and not is_sync_step) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")
                ):
                    outputs = model(batch_gpu["wav"], return_crf_scores=True)
                    loss, metrics = criterion(outputs, batch_gpu, raw_model.semi_crf)
                    loss_scaled = loss / float(args.grad_accum)

                if torch.isfinite(loss):
                    scaler.scale(loss_scaled).backward()
                    for k in running:
                        running[k] += metrics.get(k, 0.0)
                    n_logged += 1
                else:
                    micro_had_nonfinite = True
                    # Keep DDP gradient synchronization intact with a zero-loss backward
                    zero_loss = sum(p.sum() * 0.0 for p in raw_model.parameters() if p.requires_grad)
                    zero_loss.backward()

            if is_sync_step:
                mult = compute_lr_multiplier(
                    step=global_step,
                    total_steps=total_steps,
                    warmup_steps=args.warmup_steps,
                    schedule=args.schedule,
                    decay_frac=args.decay_frac,
                    min_ratio=args.min_lr_ratio,
                )
                lr_now = apply_lr_multiplier(optimizer, mult)

                if is_dist():
                    nf_t = torch.tensor([1 if micro_had_nonfinite else 0], device=device, dtype=torch.int32)
                    dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
                    micro_had_nonfinite = bool(nf_t.item() > 0)

                if micro_had_nonfinite:
                    step_executed = False
                    micro_had_nonfinite = False
                    optimizer.zero_grad(set_to_none=True)
                else:
                    scale_before = scaler.get_scale() if use_scaler else 1.0
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    step_executed = (
                        bool(torch.isfinite(grad_norm).item())
                        and ((not use_scaler) or (scaler.get_scale() >= scale_before))
                    )

                if step_executed:
                    ema.update(raw_model, global_step)
                    global_step += 1
                    consec_skipped = 0
                else:
                    skipped_in_window += 1
                    consec_skipped += 1
                    if is_main() and (consec_skipped <= 3 or consec_skipped % 10 == 0):
                        sc_str = f"{scaler.get_scale():.0f}" if use_scaler else "off"
                        print(
                            f"[warn] Skipped non-finite step (consec={consec_skipped}, scale={sc_str}) "
                            f"at ep {epoch:03d} step {global_step:06d}",
                            flush=True,
                        )
                    if consec_skipped >= 30:
                        if is_main():
                            print(
                                "[error] 30 consecutive skipped steps -> aborting early to save GPU quota!",
                                flush=True,
                            )
                        if is_dist():
                            dist.barrier(device_ids=[local_rank]) if device.type == "cuda" else dist.barrier()
                            dist.destroy_process_group()
                        return

                if is_main() and step_executed and global_step % args.log_every == 0:
                    avg = {k: v / max(1, n_logged) for k, v in running.items()}
                    sec_per_step = (time.time() - log_t0) / float(args.log_every)
                    sc_tag = f" sc={scaler.get_scale():.0f}" if use_scaler else ""
                    sk_tag = f" skip={skipped_in_window}" if skipped_in_window > 0 else ""
                    print(
                        f"ep {epoch:03d} | step {global_step:06d} | {sec_per_step:.2f}s/st | lr {lr_now:.2e} | "
                        f"loss {avg['loss']:.4f} (crf {avg['crf']:.4f} z {avg['crfz']:.2f} on {avg['onset']:.4f} "
                        f"ot {avg['ot']:.4f} vel {avg['vel']:.3f} ped {avg['ped']:.3f}){sc_tag}{sk_tag}",
                        flush=True,
                    )
                    running = {k: 0.0 for k in running}
                    n_logged = 0
                    skipped_in_window = 0
                    log_t0 = time.time()

            # Safe-stop guard for Kaggle 12h sessions
            elapsed_hrs = (time.time() - t_start) / 3600.0
            if elapsed_hrs >= args.max_hours:
                if is_main():
                    print(f"[safe-stop] Reached {elapsed_hrs:.2f}h limit. Saving latest.pt and exiting cleanly.")
                    save_checkpoint(
                        out_dir, "latest", raw_model, ema, optimizer, scaler, cfg,
                        epoch, global_step, best_f1, hf_repo=args.hf_repo,
                    )
                if is_dist():
                    dist.barrier(device_ids=[local_rank]) if device.type == "cuda" else dist.barrier()
                    dist.destroy_process_group()
                return

        if is_main():
            val_metrics = evaluate_loader(
                ema.ema, criterion, val_loader, cfg, device, amp_dtype, max_batches=args.val_batches
            )
            ep_min = (time.time() - ep_t0) / 60.0
            print(
                f"=== Epoch {epoch:03d} done ({ep_min:.1f} min) | "
                f"val_loss={val_metrics['val_loss']:.4f} | "
                f"Note F1={val_metrics['val_note_f1']*100:.2f}% | "
                f"Note+Off F1={val_metrics['val_off_f1']*100:.2f}% (PedOff={val_metrics['val_ped_off_f1']*100:.2f}%) | "
                f"Note+Off+Vel F1={val_metrics['val_vel_f1']*100:.2f}% ===",
                flush=True,
            )
            save_checkpoint(
                out_dir, "latest", raw_model, ema, optimizer, scaler, cfg,
                epoch, global_step, best_f1, hf_repo=args.hf_repo,
            )
            if args.save_epoch_snapshots:
                ep_sf = out_dir / f"ep_{epoch:03d}.safetensors"
                save_file({k: v.contiguous().cpu() for k, v in ema.ema.state_dict().items()}, str(ep_sf))
                print(f"[soup] Saved EMA snapshot -> {ep_sf.name}", flush=True)
            score = 0.5 * val_metrics["val_note_f1"] + 0.5 * val_metrics["val_off_f1"]
            if score >= best_f1:
                best_f1 = score
                save_checkpoint(
                    out_dir, "best", raw_model, ema, optimizer, scaler, cfg,
                    epoch, global_step, best_f1, hf_repo=args.hf_repo,
                )
                print(f"[best] New best combined F1 = {best_f1*100:.2f}% saved!", flush=True)

        if is_dist():
            dist.barrier(device_ids=[local_rank]) if device.type == "cuda" else dist.barrier()

    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
