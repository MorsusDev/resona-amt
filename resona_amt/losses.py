"""2026 Multi-Task Loss Suite for Resona-AMT:
1. Exact Banded Semi-CRF Negative Log-Likelihood (holistic note interval parsing).
2. Class-Balanced Focal BCE on auxiliary Frame / Onset / Offset heads (fast backbone convergence).
3. Local 1D Optimal Transport (Wasserstein-1 CDF) Onset Loss (ICASSP 2026 inspired:
   handles minor temporal jitter smoothly instead of punishing 1-frame shifts quadratically).
4. Masked Sub-Frame Timing Smooth-L1 Loss (recovers <2 ms onset & offset accuracy).
5. Gaussian Soft-Label KL-Divergence Loss for expressive MIDI velocity (0..127).
6. Smooth-L1 + Temporal Smoothness Loss for continuous 3-pedal curves (CC64/66/67).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from resona_amt.config import LossConfig
from resona_amt.semi_crf import BandedSemiCRFHead


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 4.0,
    gamma: float = 1.5,
) -> torch.Tensor:
    """Focal binary cross-entropy tailored for sparse piano onset/offset events."""
    logits_f = logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    prob = torch.sigmoid(logits_f)
    p_t = prob * targets_f + (1.0 - prob) * (1.0 - targets_f)
    modulating = (1.0 - p_t).pow(gamma)
    weight = torch.where(targets_f > 0.5, pos_weight, 1.0)
    return (weight * modulating * bce).mean()


def local_wasserstein1_onset_loss(
    onset_logits: torch.Tensor,
    gt_onset: torch.Tensor,
    window_size: int = 32,
) -> torch.Tensor:
    """Closed-form 1D Optimal Transport (Wasserstein-1 / Earth Mover's) loss over local windows.

    Computes the exact L1 distance between cumulative mass curves in sliding local windows
    along time for each key. Unlike point-wise BCE, transporting an onset by 1 frame (20 ms)
    costs proportionally 1 unit instead of hitting a flat cliff, dramatically smoothing
    optimization against real-world Disklavier alignment jitter.

    Args:
        onset_logits: `[B, 88, T]`
        gt_onset:     `[B, 88, T]` binary
    """
    b, k, t = onset_logits.shape
    # Pad T to a clean multiple of window_size
    rem = t % window_size
    if rem != 0:
        pad = window_size - rem
        onset_logits = F.pad(onset_logits, (0, pad), value=-10.0)
        gt_onset = F.pad(gt_onset, (0, pad), value=0.0)
        t = onset_logits.shape[-1]

    n_win = t // window_size
    p_pred = torch.sigmoid(onset_logits.float()).view(b, k, n_win, window_size)
    p_true = gt_onset.float().view(b, k, n_win, window_size)

    # Unnormalized local cumulative mass matching (handles both count mismatch & shift!)
    cdf_pred = torch.cumsum(p_pred, dim=-1)
    cdf_true = torch.cumsum(p_true, dim=-1)

    # Weight windows that contain at least one true or predicted onset more strongly
    has_event = ((p_true.sum(dim=-1, keepdim=True) > 0.5) | (p_pred.sum(dim=-1, keepdim=True) > 0.25)).float()
    loss_map = torch.abs(cdf_pred - cdf_true) / float(window_size)
    denom = has_event.sum().clamp(min=1.0) * float(window_size)
    return (loss_map * (0.1 + 0.9 * has_event)).sum() / denom


def gaussian_soft_velocity_loss(
    vel_logits: torch.Tensor,
    gt_velocity: torch.Tensor,
    onset_mask: torch.Tensor,
    sigma: float = 2.0,
) -> torch.Tensor:
    """Gaussian-smoothed cross-entropy on 128 MIDI velocity bins at ground-truth onsets."""
    mask = onset_mask > 0.5
    n_onsets = int(mask.sum().item())
    if n_onsets == 0:
        return vel_logits.sum() * 0.0

    logits_sel = vel_logits[mask].float()  # [M, 128]
    v_true = gt_velocity[mask].float().clamp(0.0, 127.0)  # [M]
    bins = torch.arange(logits_sel.shape[-1], device=vel_logits.device, dtype=torch.float32)

    diff = bins[None, :] - v_true[:, None]
    soft_targets = torch.exp(-0.5 * (diff / sigma) ** 2)
    soft_targets = soft_targets / soft_targets.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    log_probs = F.log_softmax(logits_sel, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


class ResonaLoss(nn.Module):
    """Combined multi-task loss for Resona-AMT."""

    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        semi_crf: BandedSemiCRFHead,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        c = self.cfg

        # 1. Banded Neural Semi-CRF exact NLL + potential z-loss (prevents gauge drift & overconfidence)
        loss_crf = semi_crf.nll_loss(
            s_off=outputs["crf_s_off"],
            psi_band=outputs["crf_psi_band"],
            gt_frame=batch["gt_frame"],
            gt_note_end_dur=batch["gt_note_end_dur"],
            gt_trans_type=batch["gt_trans_type"],
        )
        z_terms = [outputs["crf_s_off"].float().pow(2).mean()]
        for z_key in ("crf_e_on", "crf_e_off", "crf_e_frame"):
            if z_key in outputs:
                z_terms.append(outputs[z_key].float().pow(2).mean())
        loss_crf_z = sum(z_terms) / float(len(z_terms))

        # 2. Auxiliary frame / onset / offset focal BCE
        loss_frame = focal_bce_with_logits(outputs["aux_frame_logits"], batch["gt_frame"], pos_weight=2.0)
        loss_onset = focal_bce_with_logits(outputs["aux_onset_logits"], batch["gt_onset"], pos_weight=6.0)
        loss_offset = focal_bce_with_logits(outputs["aux_offset_logits"], batch["gt_offset"], pos_weight=6.0)

        # 3. 1D Optimal Transport onset alignment loss
        loss_ot = local_wasserstein1_onset_loss(outputs["aux_onset_logits"], batch["gt_onset"])

        # 4. Sub-frame onset & offset timing regression (masked to true events)
        on_mask = batch["gt_onset"] > 0.5
        off_mask = batch["gt_offset"] > 0.5
        if on_mask.any():
            loss_sub_on = F.smooth_l1_loss(
                outputs["subframe_onset"][on_mask].float(),
                batch["gt_subframe_onset"][on_mask].float(),
                beta=0.1,
            )
        else:
            loss_sub_on = outputs["subframe_onset"].sum() * 0.0

        if off_mask.any():
            loss_sub_off = F.smooth_l1_loss(
                outputs["subframe_offset"][off_mask].float(),
                batch["gt_subframe_offset"][off_mask].float(),
                beta=0.1,
            )
        else:
            loss_sub_off = outputs["subframe_offset"].sum() * 0.0
        loss_sub = loss_sub_on + loss_sub_off

        # 5. Expressive distributional velocity loss
        loss_vel = gaussian_soft_velocity_loss(
            outputs["velocity_logits"],
            batch["gt_velocity"],
            batch["gt_onset"],
            sigma=c.velocity_sigma,
        )

        # 6. Continuous 3-pedal curve loss + temporal smoothness
        ped_pred = outputs["pedal_pred"].float()
        ped_true = batch["gt_pedal"].float()
        loss_ped = F.smooth_l1_loss(ped_pred, ped_true, beta=0.05)
        if ped_pred.shape[1] > 1:
            diff_pred = ped_pred[:, 1:] - ped_pred[:, :-1]
            diff_true = ped_true[:, 1:] - ped_true[:, :-1]
            loss_ped = loss_ped + 0.25 * F.smooth_l1_loss(diff_pred, diff_true, beta=0.05)

        total = (
            c.w_crf * loss_crf
            + c.w_crf_z * loss_crf_z
            + c.w_aux_frame * loss_frame
            + c.w_aux_onset * loss_onset
            + c.w_aux_offset * loss_offset
            + c.w_ot_onset * loss_ot
            + c.w_subframe * loss_sub
            + c.w_velocity * loss_vel
            + c.w_pedal * loss_ped
        )

        metrics = {
            "loss": float(total.detach().item()),
            "crf": float(loss_crf.detach().item()),
            "crfz": float(loss_crf_z.detach().item()),
            "frame": float(loss_frame.detach().item()),
            "onset": float(loss_onset.detach().item()),
            "ot": float(loss_ot.detach().item()),
            "sub": float(loss_sub.detach().item()),
            "vel": float(loss_vel.detach().item()),
            "ped": float(loss_ped.detach().item()),
        }
        return total, metrics
