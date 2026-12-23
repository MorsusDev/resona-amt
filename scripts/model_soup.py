"""Model Soup Utility for Resona-AMT: average weights across multiple checkpoints (0% extra inference cost!).

Usage:
    python scripts/model_soup.py --inputs ckpt1.pt ckpt2.pt best.safetensors --out checkpoints/soup.safetensors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file


def _load_state_and_cfg(path: Path) -> Tuple[Dict[str, torch.Tensor], Optional[Dict]]:
    if path.suffix == ".safetensors":
        state = load_file(str(path), device="cpu")
        cfg_path = path.with_suffix(".json")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else None
        return state, cfg
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    state = ckpt.get("ema_model") or ckpt.get("model") or ckpt
    cfg = ckpt.get("config")
    return state, cfg


def build_model_soup(paths: List[Path], weights: Optional[List[float]] = None) -> Tuple[Dict[str, torch.Tensor], Optional[Dict]]:
    assert len(paths) >= 2, "Provide at least 2 checkpoints to average."
    if weights is None:
        weights = [1.0 / len(paths)] * len(paths)
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    soup: Dict[str, torch.Tensor] = {}
    ref_cfg = None
    for idx, (p, w) in enumerate(zip(paths, weights)):
        state, cfg = _load_state_and_cfg(p)
        if ref_cfg is None and cfg is not None:
            ref_cfg = cfg
        for k, v in state.items():
            if idx == 0:
                soup[k] = v.float() * w if v.dtype.is_floating_point else v.clone()
            elif v.dtype.is_floating_point:
                soup[k].add_(v.float(), alpha=w)

    return {k: v.contiguous() for k, v in soup.items()}, ref_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a uniform or weighted Model Soup from Resona-AMT checkpoints")
    parser.add_argument("--inputs", nargs="+", required=True, help="List of .pt or .safetensors checkpoints")
    parser.add_argument("--weights", nargs="*", type=float, default=None, help="Optional relative weights")
    parser.add_argument("--out", type=str, required=True, help="Output .safetensors path")
    args = parser.parse_args()

    in_paths = [Path(p) for p in args.inputs]
    soup, cfg = build_model_soup(in_paths, args.weights)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(soup, str(out_path))
    if cfg is not None:
        out_path.with_suffix(".json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Saved Model Soup ({len(in_paths)} checkpoints) -> {out_path}")


if __name__ == "__main__":
    main()
