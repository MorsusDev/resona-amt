"""Prepare MAESTRO v3.0.0 for fast Kaggle / Colab / Local training.

Two modes:
1. `--compress-flac` (Recommended for building a compact ~15 GB Kaggle Dataset / Drive mirror):
   Converts 120 GB 44.1 kHz stereo WAV -> ~15 GB 24 kHz mono FLAC + `manifest.jsonl`.
2. Direct mode (default):
   Reads `maestro-v3.0.0.csv` directly in-place (e.g. from `/kaggle/input/maestro-v3`) and
   writes `manifest.jsonl` in seconds with zero extra disk usage.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm


def _convert_one(args: Tuple[str, str, int]) -> Tuple[str, float]:
    src_wav, dst_flac, target_sr = args
    dst_p = Path(dst_flac)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if dst_p.exists():
        info = sf.info(str(dst_p))
        return str(dst_p), float(info.duration)

    wav, sr = sf.read(src_wav, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if sr != target_sr:
        g = math.gcd(target_sr, sr)
        mono = resample_poly(mono, target_sr // g, sr // g).astype("float32")
    sf.write(str(dst_p), mono, target_sr, format="FLAC", subtype="PCM_16")
    return str(dst_p), float(len(mono) / target_sr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MAESTRO v3.0.0 manifest (and optional 24kHz FLAC)")
    parser.add_argument("--maestro-dir", type=str, required=True, help="Root folder containing maestro-v3.0.0.csv")
    parser.add_argument("--out-dir", type=str, required=True, help="Output folder for manifest.jsonl (and FLACs)")
    parser.add_argument("--compress-flac", action="store_true", help="Re-encode WAV -> 24 kHz mono FLAC (~15 GB)")
    parser.add_argument("--sr", type=int, default=24000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    root = Path(args.maestro_dir)
    csv_path = root / "maestro-v3.0.0.csv"
    if not csv_path.exists():
        matches = list(root.rglob("maestro-v3.0.0.csv"))
        if not matches:
            raise FileNotFoundError(f"Could not find maestro-v3.0.0.csv under {root}")
        csv_path = matches[0]
        root = csv_path.parent

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    manifest_entries = []
    if args.compress_flac:
        tasks = []
        meta = []
        for r in rows:
            src_wav = root / r["audio_filename"]
            src_mid = root / r["midi_filename"]
            if not src_wav.exists() or not src_mid.exists():
                continue
            dst_flac = out_dir / "audio_24k_flac" / Path(r["audio_filename"]).with_suffix(".flac")
            tasks.append((str(src_wav), str(dst_flac), args.sr))
            meta.append((r, dst_flac, src_mid))

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(tqdm(ex.map(_convert_one, tasks), total=len(tasks), desc="Compressing FLAC"))

        for (r, dst_flac, src_mid), (_, dur) in zip(meta, results):
            manifest_entries.append(
                {
                    "audio_path": str(dst_flac.resolve()),
                    "midi_path": str(src_mid.resolve()),
                    "duration": dur,
                    "split": r["split"],
                    "composer": r.get("canonical_composer", ""),
                    "title": r.get("canonical_title", ""),
                }
            )
    else:
        for r in tqdm(rows, desc="Indexing MAESTRO"):
            src_wav = root / r["audio_filename"]
            src_mid = root / r["midi_filename"]
            if not src_wav.exists() or not src_mid.exists():
                continue
            manifest_entries.append(
                {
                    "audio_path": str(src_wav.resolve()),
                    "midi_path": str(src_mid.resolve()),
                    "duration": float(r["duration"]),
                    "split": r["split"],
                    "composer": r.get("canonical_composer", ""),
                    "title": r.get("canonical_title", ""),
                }
            )

    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for item in manifest_entries:
            f.write(json.dumps(item) + "\n")

    by_split: Dict[str, int] = {}
    hrs = 0.0
    for item in manifest_entries:
        by_split[item["split"]] = by_split.get(item["split"], 0) + 1
        hrs += item["duration"] / 3600.0
    print(f"Wrote {len(manifest_entries)} tracks ({hrs:.1f} hrs) to {manifest_path} | splits={by_split}")


if __name__ == "__main__":
    main()
