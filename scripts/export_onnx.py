"""Export Resona-AMT acoustic backbone to ONNX (opset 17) and verify numerical parity + CPU speed."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from resona_amt.infer import load_checkpoint
from resona_amt.model import RotaryEmbedding


def _onnx_safe_rms_norm(
    x: torch.Tensor,
    normalized_shape: Tuple[int, ...],
    weight: torch.Tensor | None = None,
    eps: float | None = None,
) -> torch.Tensor:
    eps_val = 1e-6 if eps is None else float(eps)
    out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps_val)
    if weight is not None:
        out = out * weight.to(x.dtype)
    return out


class ResonaBackboneONNX(nn.Module):
    """Pure real-valued dynamic-length backbone wrapper (`features [B, 8, 352, T]` -> heads).

    Exports 100% of the neural compute (ConvNeXt-V2 stem, 6-layer 2D Axial RoPE-Conformer with
    Gated Attention, and Semi-CRF + subframe + velocity + 3-pedal linear heads) with dynamic
    batch and time dimensions (`T <= 2048`) using standard opset-17 primitives.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, feat: torch.Tensor
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        m = self.model
        h_keys = m.stem(feat) + m.pitch_embed  # [B, T, 88, D]
        mean_pool = h_keys.mean(dim=2, keepdim=True)
        max_pool = h_keys.amax(dim=2, keepdim=True)
        global_ctx = m.pedal_pool_proj(torch.cat((mean_pool, max_pool), dim=-1))
        h_pedals = global_ctx.expand(-1, -1, m.cfg.model.n_pedals, -1) + m.pedal_tokens
        h = torch.cat((h_keys, h_pedals), dim=2)
        for blk in m.blocks:
            h = blk(h)
        h = m.final_norm(h)
        n_keys = m.cfg.audio.n_keys
        h_keys_f = h[:, :, :n_keys, :].float()  # [B, T, 88, D]
        h_ped_f = h[:, :, n_keys:, :].float()   # [B, T, 3, D]

        subframe = 0.5 * torch.tanh(m.subframe_head(h_keys_f)).permute(0, 2, 1, 3)
        vel_logits = m.velocity_head(h_keys_f).permute(0, 2, 1, 3)
        pedal_pred = torch.sigmoid(m.pedal_head(h_ped_f).squeeze(-1))

        # Semi-CRF unary + normalized onset/offset query-key projections
        hk_perm = h_keys_f.permute(0, 2, 1, 3)  # [B, 88, T, D]
        crf_unary = m.semi_crf.unary(hk_perm)   # [B, 88, T, 4] -> (s_off, e_frame, e_on, e_off)
        crf_q = _onnx_safe_rms_norm(m.semi_crf.q_on(hk_perm), (m.semi_crf.proj_dim,), m.semi_crf.q_norm.weight.float(), 1e-6)
        crf_k = _onnx_safe_rms_norm(m.semi_crf.k_off(hk_perm), (m.semi_crf.proj_dim,), m.semi_crf.k_norm.weight.float(), 1e-6)
        return crf_unary, crf_q, crf_k, subframe[..., 0], subframe[..., 1], vel_logits, pedal_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Resona-AMT backbone to ONNX and verify parity")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/resona_amt_v1.0.safetensors",
        help="Path to .safetensors or .pt checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints/resona_amt_v1.0.onnx",
        help="Destination .onnx file path",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument("--max-frames", type=int, default=2048, help="Pre-cached RoPE max length")
    args = parser.parse_args()

    device = torch.device("cpu")
    model, cfg = load_checkpoint(args.checkpoint, device=device)

    # Pre-warm RoPE tables to `max_frames` so dynamic time slices work up to 40.96s per window
    for mod in model.modules():
        if isinstance(mod, RotaryEmbedding):
            mod.get_cos_sin(args.max_frames, device=device, dtype=torch.float32)

    wrapper = ResonaBackboneONNX(model).eval()
    dummy_feat = torch.randn(1, cfg.audio.in_channels, cfg.audio.n_freq_bins, 256, dtype=torch.float32)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    output_names = [
        "crf_unary",
        "crf_q",
        "crf_k",
        "subframe_onset",
        "subframe_offset",
        "velocity_logits",
        "pedal_pred",
    ]

    print(f"Exporting Resona-AMT backbone to {out_path} (opset={args.opset})...")
    orig_rms_norm = F.rms_norm
    try:
        with torch.no_grad():
            pt_outs = wrapper(dummy_feat)
            F.rms_norm = _onnx_safe_rms_norm
            torch.onnx.export(
                wrapper,
                (dummy_feat,),
                str(out_path),
                input_names=["features"],
                output_names=output_names,
                dynamic_axes={
                    "features": {0: "batch", 3: "time"},
                    "crf_unary": {0: "batch", 2: "time"},
                    "crf_q": {0: "batch", 2: "time"},
                    "crf_k": {0: "batch", 2: "time"},
                    "subframe_onset": {0: "batch", 2: "time"},
                    "subframe_offset": {0: "batch", 2: "time"},
                    "velocity_logits": {0: "batch", 2: "time"},
                    "pedal_pred": {0: "batch", 1: "time"},
                },
                opset_version=args.opset,
                do_constant_folding=True,
                dynamo=False,
            )
    finally:
        F.rms_norm = orig_rms_norm

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX: {out_path} ({size_mb:.2f} MB)")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    # Verify numerical parity at BOTH traced length (256) and unseen dynamic length (512)!
    for t_check in (256, 512):
        test_feat = torch.randn(1, cfg.audio.in_channels, cfg.audio.n_freq_bins, t_check, dtype=torch.float32)
        with torch.no_grad():
            pt_ref = wrapper(test_feat)
        ort_out = sess.run(output_names, {"features": test_feat.numpy()})
        max_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_ref, ort_out))
        print(f"  dynamic T={t_check:4d} parity max_abs_diff = {max_diff:.2e}")
        assert max_diff < 1e-3, f"ONNX parity mismatch at T={t_check}: {max_diff}"

    # CPU speed benchmark on a 10.24s window (T=512)
    bench_feat = torch.randn(1, cfg.audio.in_channels, cfg.audio.n_freq_bins, 512, dtype=torch.float32)
    bench_np = bench_feat.numpy()
    _ = sess.run(output_names, {"features": bench_np})
    t0 = time.perf_counter()
    _ = sess.run(output_names, {"features": bench_np})
    ort_sec = time.perf_counter() - t0
    with torch.no_grad():
        _ = wrapper(bench_feat)
        t1 = time.perf_counter()
        _ = wrapper(bench_feat)
        pt_cpu_sec = time.perf_counter() - t1

    win_sec = 512 * cfg.audio.frame_duration_sec
    print(
        f"CPU Speed (10.24s window): ONNX Runtime = {ort_sec:.2f}s ({win_sec / ort_sec:.2f}x RT) | "
        f"PyTorch CPU = {pt_cpu_sec:.2f}s ({win_sec / pt_cpu_sec:.2f}x RT)"
    )


if __name__ == "__main__":
    main()
