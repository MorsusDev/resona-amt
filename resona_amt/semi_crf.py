"""Banded Neural Semi-Markov Conditional Random Field (Semi-CRF) for Piano Notes.

Mathematical formulation (exact globally normalized sequence model per piano key):
- Silent (`OFF`) frames are unit-length Markov steps covering `[t, t+1)` with score `s_off[t]`.
- Active (`ON`) notes are Semi-Markov intervals `[i, j)` of duration `d = j - i in [1, L_max]`
  scored holistically via:
    psi(i, j) = (Q_on[i] . K_off[j-1]) / sqrt(D_k)
                + dur_bias[d - 1]
                + e_on[i] + e_off[j-1]
                + (sum_{k=i}^{j-1} e_frame[k]) / sqrt(d)
- Learned 2x2 transition matrix `A[prev_state, next_state]` models OFF->OFF, OFF->ON,
  ON->OFF, and ON->ON (zero-gap repeated note re-articulation).
- Custom `torch.autograd.Function` with TorchScript-compiled exact Forward-Backward DP
  runs in true O(T * L_max) time and O(T) DP memory (no autograd tape across time steps!).
- Viterbi decoding recovers the exact globally optimal non-overlapping note sequence.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _optional_jit_script(fn):
    """Use TorchScript when available (PyTorch 2.3-2.9), falling back cleanly to eager on PyTorch 2.10+."""
    script_fn = getattr(getattr(torch, "jit", None), "script", None)
    if script_fn is None:
        return fn
    try:
        return script_fn(fn)
    except Exception:
        return fn


@_optional_jit_script
def _semicrf_forward_dp(
    s_off: torch.Tensor,
    psi_band: torch.Tensor,
    trans: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact no-grad Forward DP for Banded Semi-CRF (zero cat/copy overhead)."""
    n_seq, n_frames, max_len = psi_band.shape
    neg_inf = -1.0e9
    dtype = s_off.dtype
    device = s_off.device

    alpha_off = torch.empty((n_seq, n_frames + 1), dtype=dtype, device=device)
    alpha_on = torch.empty((n_seq, n_frames + 1), dtype=dtype, device=device)
    prev_to_off = torch.empty((n_seq, n_frames), dtype=dtype, device=device)
    prev_to_on = torch.empty((n_seq, n_frames), dtype=dtype, device=device)

    alpha_off[:, 0] = 0.0
    alpha_on[:, 0] = neg_inf

    t00 = trans[0, 0]
    t01 = trans[0, 1]
    t10 = trans[1, 0]
    t11 = trans[1, 1]

    for t in range(n_frames):
        ao = alpha_off[:, t]
        an = alpha_on[:, t]
        p_off = torch.logaddexp(ao + t00, an + t10)
        p_on = torch.logaddexp(ao + t01, an + t11)
        prev_to_off[:, t] = p_off
        prev_to_on[:, t] = p_on

        alpha_off[:, t + 1] = p_off + s_off[:, t]

        span = t + 1 if (t + 1) < max_len else max_len
        # prev_to_on[t - d_idx] for d_idx = 0..span-1 is prev_to_on[t - span + 1 : t + 1] reversed
        p_slice = prev_to_on[:, t + 1 - span : t + 1].flip(1)
        alpha_on[:, t + 1] = torch.logsumexp(p_slice + psi_band[:, t, :span], dim=1)

    log_z = torch.logaddexp(alpha_off[:, n_frames], alpha_on[:, n_frames])
    return log_z, alpha_off, alpha_on, prev_to_off, prev_to_on


@_optional_jit_script
def _semicrf_backward_dp(
    s_off: torch.Tensor,
    psi_start: torch.Tensor,
    trans: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact no-grad Reverse DP computing `beta_off`, `beta_on`, `exit_off`, `exit_on`."""
    n_seq, n_frames, max_len = psi_start.shape
    dtype = s_off.dtype
    device = s_off.device

    beta_off = torch.empty((n_seq, n_frames + 1), dtype=dtype, device=device)
    beta_on = torch.empty((n_seq, n_frames + 1), dtype=dtype, device=device)
    exit_off = torch.empty((n_seq, n_frames), dtype=dtype, device=device)
    exit_on = torch.empty((n_seq, n_frames), dtype=dtype, device=device)

    beta_off[:, n_frames] = 0.0
    beta_on[:, n_frames] = 0.0

    t00 = trans[0, 0]
    t01 = trans[0, 1]
    t10 = trans[1, 0]
    t11 = trans[1, 1]

    for step in range(n_frames):
        t = n_frames - 1 - step
        e_off = s_off[:, t] + beta_off[:, t + 1]
        exit_off[:, t] = e_off

        rem = n_frames - t
        span = rem if rem < max_len else max_len
        # Interval [t, t + d) has psi_start[:, t, d-1] and lands at position t + d
        e_on = torch.logsumexp(psi_start[:, t, :span] + beta_on[:, t + 1 : t + 1 + span], dim=1)
        exit_on[:, t] = e_on

        beta_off[:, t] = torch.logaddexp(t00 + e_off, t01 + e_on)
        beta_on[:, t] = torch.logaddexp(t10 + e_off, t11 + e_on)

    return beta_off, beta_on, exit_off, exit_on


class _BandedSemiCRFLogZ(torch.autograd.Function):
    """Exact O(T * L) analytical Forward-Backward autograd op for Banded Semi-CRF logZ."""

    @staticmethod
    def forward(
        ctx,
        s_off: torch.Tensor,
        psi_band: torch.Tensor,
        trans: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            log_z, alpha_off, alpha_on, prev_to_off, prev_to_on = _semicrf_forward_dp(
                s_off, psi_band, trans
            )
        ctx.save_for_backward(s_off, psi_band, trans, log_z, alpha_off, alpha_on, prev_to_on)
        return log_z

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        s_off, psi_band, trans, log_z, alpha_off, alpha_on, prev_to_on = ctx.saved_tensors
        n_seq, n_frames, max_len = psi_band.shape
        device = psi_band.device
        dtype = psi_band.dtype

        # Build start-indexed view: psi_start[n, t, d] = psi_band[n, t + d, d] for t + d < T
        t_idx = torch.arange(n_frames, device=device)[:, None]
        d_idx = torch.arange(max_len, device=device)[None, :]
        end_t = t_idx + d_idx  # [T, L]
        valid_start = end_t < n_frames
        safe_end_t = end_t.clamp(max=n_frames - 1).unsqueeze(0).expand(n_seq, -1, -1)
        psi_start = psi_band.gather(dim=1, index=safe_end_t)
        psi_start = psi_start.masked_fill(~valid_start.unsqueeze(0), -1.0e9)

        beta_off, beta_on, exit_off, exit_on = _semicrf_backward_dp(s_off, psi_start, trans)

        g_out = grad_output.to(dtype)  # [N]
        lz = log_z.unsqueeze(1)  # [N, 1]

        # 1. Exact marginal for s_off: P(OFF at t) = exp(alpha_off[t+1] + beta_off[t+1] - logZ)
        p_off = torch.exp((alpha_off[:, 1:] + beta_off[:, 1:] - lz).clamp(max=0.0))
        grad_s_off = g_out.unsqueeze(1) * p_off

        # 2. Exact marginal for psi_band: P(ON [t - d, t + 1)) = exp(prev_to_on[t - d] + psi[t, d] + beta_on[t+1] - logZ)
        if max_len > 1:
            p_on_pad = F.pad(prev_to_on, (max_len - 1, 0), value=-1.0e9)
            p_on_win = p_on_pad.unfold(1, max_len, 1).flip(-1)  # [N, T, L]
        else:
            p_on_win = prev_to_on.unsqueeze(-1)

        valid_band = d_idx <= t_idx  # [T, L]
        log_p_psi = p_on_win + psi_band + beta_on[:, 1:].unsqueeze(-1) - lz.unsqueeze(-1)
        p_psi = torch.exp(log_p_psi.clamp(max=0.0)) * valid_band.unsqueeze(0).to(dtype)
        grad_psi_band = g_out.view(n_seq, 1, 1) * p_psi

        # 3. Exact expected transition counts for trans[2, 2]
        a_off_t = alpha_off[:, :-1]  # [N, T]
        a_on_t = alpha_on[:, :-1]    # [N, T]
        w = g_out.unsqueeze(1)       # [N, 1]

        g00 = (w * torch.exp((a_off_t + trans[0, 0] + exit_off - lz).clamp(max=0.0))).sum()
        g01 = (w * torch.exp((a_off_t + trans[0, 1] + exit_on - lz).clamp(max=0.0))).sum()
        g10 = (w * torch.exp((a_on_t + trans[1, 0] + exit_off - lz).clamp(max=0.0))).sum()
        g11 = (w * torch.exp((a_on_t + trans[1, 1] + exit_on - lz).clamp(max=0.0))).sum()
        grad_trans = torch.stack((torch.stack((g00, g01)), torch.stack((g10, g11))))

        return grad_s_off, grad_psi_band, grad_trans


def _banded_semicrf_log_partition(
    s_off: torch.Tensor,
    psi_band: torch.Tensor,
    trans: torch.Tensor,
) -> torch.Tensor:
    """Differentiable exact log-partition function `log Z` via analytical Forward-Backward."""
    return _BandedSemiCRFLogZ.apply(s_off, psi_band, trans)


@_optional_jit_script
def _banded_semicrf_viterbi_tables(
    s_off: torch.Tensor,
    psi_band: torch.Tensor,
    trans: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact Viterbi DP tables and backpointers on GPU (zero cat overhead)."""
    n_seq, n_frames, max_len = psi_band.shape
    neg_inf = -1.0e9
    dtype = s_off.dtype
    device = s_off.device

    a_off = torch.zeros((n_seq,), dtype=dtype, device=device)
    a_on = torch.full((n_seq,), neg_inf, dtype=dtype, device=device)
    prev_to_on = torch.empty((n_seq, n_frames), dtype=dtype, device=device)

    back_off_prev = torch.zeros((n_seq, n_frames), dtype=torch.int8, device=device)
    back_on_prev = torch.zeros((n_seq, n_frames), dtype=torch.int8, device=device)
    back_on_dur = torch.zeros((n_seq, n_frames), dtype=torch.int16, device=device)

    t00 = trans[0, 0]
    t01 = trans[0, 1]
    t10 = trans[1, 0]
    t11 = trans[1, 1]

    for t in range(n_frames):
        cand_off_0 = a_off + t00
        cand_off_1 = a_on + t10
        off_from_on = cand_off_1 > cand_off_0
        prev_to_off = torch.where(off_from_on, cand_off_1, cand_off_0)
        back_off_prev[:, t] = off_from_on.to(torch.int8)

        cand_on_0 = a_off + t01
        cand_on_1 = a_on + t11
        on_from_on = cand_on_1 > cand_on_0
        p_on = torch.where(on_from_on, cand_on_1, cand_on_0)
        prev_to_on[:, t] = p_on
        back_on_prev[:, t] = on_from_on.to(torch.int8)

        a_off = prev_to_off + s_off[:, t]

        span = t + 1 if (t + 1) < max_len else max_len
        p_slice = prev_to_on[:, t + 1 - span : t + 1].flip(1)
        a_on, best_d_idx = torch.max(p_slice + psi_band[:, t, :span], dim=1)
        back_on_dur[:, t] = best_d_idx.to(torch.int16)

    return a_off, a_on, back_off_prev, back_on_prev, back_on_dur


def encode_intervals_to_crf_targets(
    intervals: List[Tuple[int, int]],
    n_frames: int,
    max_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert sorted non-overlapping `(start, end)` frame intervals into CRF target tensors.

    Intervals longer than `max_len` are automatically split into contiguous segments of at
    most `max_len` frames (bridged by the ON->ON re-articulation transition) so training
    targets are always 100% representable within the band.
    """
    gt_frame = torch.zeros((n_frames,), dtype=torch.float32)
    gt_note_end_dur = torch.full((n_frames,), -1, dtype=torch.int16)
    gt_trans_type = torch.full((n_frames,), -1, dtype=torch.int8)

    clean: List[Tuple[int, int]] = []
    last_end = 0
    for s, e in sorted(intervals):
        s = max(s, last_end)
        e = min(e, n_frames)
        if e <= s:
            continue
        cur = s
        while cur < e:
            seg_end = min(cur + max_len, e)
            clean.append((cur, seg_end))
            cur = seg_end
        last_end = e

    prev_state = 0
    cursor = 0
    for s, e in clean:
        for t in range(cursor, s):
            gt_trans_type[t] = 0 if prev_state == 0 else 2
            prev_state = 0
        gt_frame[s:e] = 1.0
        gt_trans_type[s] = 1 if prev_state == 0 else 3
        gt_note_end_dur[e - 1] = (e - s) - 1
        prev_state = 1
        cursor = e

    for t in range(cursor, n_frames):
        gt_trans_type[t] = 0 if prev_state == 0 else 2
        prev_state = 0

    return gt_frame, gt_note_end_dur, gt_trans_type


class BandedSemiCRFHead(nn.Module):
    """Scaled Inner-Product Interval Scorer + Banded Neural Semi-CRF Head."""

    def __init__(self, d_model: int, proj_dim: int = 64, max_len: int = 384) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj_dim = proj_dim
        self.max_len = max_len
        self.scale = proj_dim ** -0.5

        self.q_on = nn.Linear(d_model, proj_dim, bias=False)
        self.k_off = nn.Linear(d_model, proj_dim, bias=False)
        self.q_norm = nn.RMSNorm(proj_dim)
        self.k_norm = nn.RMSNorm(proj_dim)

        self.unary = nn.Linear(d_model, 4)
        self.dur_bias = nn.Parameter(torch.zeros(max_len))
        self.trans = nn.Parameter(torch.tensor([[0.5, -1.5], [0.0, -2.5]], dtype=torch.float32))

    def compute_scores(
        self, h_keys: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Semi-CRF potentials from `h_keys: [B, T, 88, D]` in float32 for FP16 stability."""
        b, t_len, n_keys, d = h_keys.shape
        max_l = min(self.max_len, t_len)

        with torch.amp.autocast(device_type=h_keys.device.type, enabled=False):
            x = h_keys.float().permute(0, 2, 1, 3).contiguous().view(b * n_keys, t_len, d)

            q_raw = self.q_on(x)
            k_raw = self.k_off(x)
            q = F.rms_norm(q_raw, (self.proj_dim,), self.q_norm.weight.float(), 1e-6)
            k = F.rms_norm(k_raw, (self.proj_dim,), self.k_norm.weight.float(), 1e-6)

            unary = self.unary(x)
            s_off = unary[..., 0]
            e_on = unary[..., 1]
            e_off = unary[..., 2]
            e_frame = unary[..., 3]

            # Compute banded onset-offset inner product in float32 via cuBLAS bmm (zero FP16 overflow):
            # Process in chunks along time if T is large so peak memory stays tiny even at T=1024+
            chunk_size = min(t_len, max(256, max_l))
            d_offsets = torch.arange(max_l, device=h_keys.device)  # [L]
            if t_len <= chunk_size:
                # full_sim[n, t, s] = k[n, t] . q[n, s] -> [N, T, T]
                full_sim = torch.bmm(k, q.transpose(1, 2)) * self.scale
                full_pad = F.pad(full_sim, (max_l - 1, 0))  # [N, T, T + L - 1]
                t_grid = torch.arange(t_len, device=h_keys.device)[:, None]
                s_idx = (t_grid + (max_l - 1) - d_offsets[None, :]).unsqueeze(0).expand(b * n_keys, -1, -1)
                pair_score = full_pad.gather(dim=2, index=s_idx)  # [N, T, L]
            else:
                q_pad_c = F.pad(q, (0, 0, max_l - 1, 0))  # [N, T + L - 1, D_k]
                chunks = []
                for t0 in range(0, t_len, chunk_size):
                    t1 = min(t_len, t0 + chunk_size)
                    c_len = t1 - t0
                    k_c = k[:, t0:t1, :]  # [N, C, D_k]
                    q_c = q_pad_c[:, t0 : t1 + max_l - 1, :]  # [N, C + L - 1, D_k]
                    sim_c = torch.bmm(k_c, q_c.transpose(1, 2)) * self.scale  # [N, C, C + L - 1]
                    t_local = torch.arange(c_len, device=h_keys.device)[:, None]
                    s_idx = (t_local + (max_l - 1) - d_offsets[None, :]).unsqueeze(0).expand(b * n_keys, -1, -1)
                    chunks.append(sim_c.gather(dim=2, index=s_idx))
                pair_score = torch.cat(chunks, dim=1)  # [N, T, L]

            if max_l > 1:
                e_on_win = F.pad(e_on, (max_l - 1, 0)).unfold(1, max_l, 1).flip(-1)
            else:
                e_on_win = e_on.unsqueeze(-1)

            cum = F.pad(torch.cumsum(e_frame, dim=1), (1, 0))
            cum_end = cum[:, 1:].unsqueeze(-1)
            if max_l > 1:
                cum_start_pad = F.pad(cum[:, :-1], (max_l - 1, 0))
                cum_start = cum_start_pad.unfold(1, max_l, 1).flip(-1)
            else:
                cum_start = cum[:, :-1].unsqueeze(-1)

            durs = torch.arange(1, max_l + 1, device=h_keys.device, dtype=torch.float32)
            frame_sum = (cum_end - cum_start) / torch.sqrt(durs).view(1, 1, max_l)

            psi_band = (
                pair_score
                + e_on_win
                + e_off.unsqueeze(-1)
                + frame_sum
                + self.dur_bias[:max_l].float().view(1, 1, max_l)
            )

        return (
            s_off,
            psi_band,
            e_frame.view(b, n_keys, t_len),
            e_on.view(b, n_keys, t_len),
            e_off.view(b, n_keys, t_len),
        )

    def nll_loss(
        self,
        s_off: torch.Tensor,
        psi_band: torch.Tensor,
        gt_frame: torch.Tensor,
        gt_note_end_dur: torch.Tensor,
        gt_trans_type: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Banded Semi-CRF Negative Log-Likelihood averaged per frame and key."""
        n_seq, n_frames, max_l = psi_band.shape
        trans = self.trans.float()

        log_z = _banded_semicrf_log_partition(s_off, psi_band, trans)

        gt_f = gt_frame.reshape(n_seq, n_frames).float()
        gt_dur = gt_note_end_dur.reshape(n_seq, n_frames).long()
        gt_tr = gt_trans_type.reshape(n_seq, n_frames).long()

        gold_off = (s_off * (1.0 - gt_f)).sum(dim=1)

        end_mask = (gt_dur >= 0) & (gt_dur < max_l)
        safe_dur = gt_dur.clamp(min=0, max=max_l - 1).unsqueeze(-1)
        gathered_psi = psi_band.gather(dim=2, index=safe_dur).squeeze(-1)
        gold_on = (gathered_psi * end_mask.float()).sum(dim=1)

        tr_mask = gt_tr >= 0
        safe_tr = gt_tr.clamp(min=0, max=3)
        gold_tr = (trans.reshape(4)[safe_tr] * tr_mask.float()).sum(dim=1)

        gold_score = gold_off + gold_on + gold_tr
        nll = (log_z - gold_score).clamp(min=0.0) / float(n_frames)
        return nll.mean()

    @torch.no_grad()
    def decode_viterbi(
        self,
        s_off: torch.Tensor,
        psi_band: torch.Tensor,
        batch_size: int,
        n_keys: int = 88,
        note_bias: float = 0.0,
    ) -> List[List[List[Tuple[int, int]]]]:
        """Decode globally optimal non-overlapping note intervals `(start_frame, end_frame)`."""
        psi_eff = (psi_band + float(note_bias)) if note_bias != 0.0 else psi_band
        a_off, a_on, back_off_prev, back_on_prev, back_on_dur = _banded_semicrf_viterbi_tables(
            s_off, psi_eff, self.trans.float()
        )
        n_seq, n_frames = s_off.shape

        end_on = (a_on > a_off).cpu().tolist()
        b_off = back_off_prev.cpu().numpy()
        b_on = back_on_prev.cpu().numpy()
        b_dur = back_on_dur.cpu().numpy()

        results: List[List[List[Tuple[int, int]]]] = [
            [[] for _ in range(n_keys)] for _ in range(batch_size)
        ]

        for seq_idx in range(n_seq):
            b_idx = seq_idx // n_keys
            k_idx = seq_idx % n_keys
            intervals: List[Tuple[int, int]] = []

            t = n_frames
            state = 1 if end_on[seq_idx] else 0
            while t > 0:
                t_idx = t - 1
                if state == 0:
                    state = int(b_off[seq_idx, t_idx])
                    t -= 1
                else:
                    dur = int(b_dur[seq_idx, t_idx]) + 1
                    start = max(0, t - dur)
                    intervals.append((start, t))
                    state = int(b_on[seq_idx, start])
                    t = start

            intervals.reverse()
            results[b_idx][k_idx] = intervals

        return results
