"""Stream MAESTRO v3.0.0 directly from Google's official GCS bucket into compact 24 kHz mono FLAC.

Uses HTTP Range requests (`remotezip`) so you NEVER need 120 GB of free disk space:
- Reads one WAV+MIDI at a time directly into RAM over Google's backbone
- Converts 44.1 kHz stereo WAV -> 24 kHz mono FLAC (~15 GB total for all 198.7 hours!)
- Writes `manifest.jsonl` preserving official MAESTRO v3.0.0 train/validation/test splits
- Resumable: skips tracks already converted on disk
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import soundfile as sf
from remotezip import RemoteZip
from scipy.signal import resample_poly
from tqdm import tqdm

MAESTRO_V3_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
_tls = threading.local()


def _get_rz(url: str, timeout: int = 90) -> RemoteZip:
    rz = getattr(_tls, "rz", None)
    if rz is None:
        rz = RemoteZip(url, timeout=timeout)
        _tls.rz = rz
    return rz


def _process_row(
    row: Dict[str, str],
    url: str,
    out_dir: Path,
    target_sr: int,
) -> Optional[Dict]:
    audio_rel = row["audio_filename"]
    midi_rel = row["midi_filename"]
    zip_audio = f"maestro-v3.0.0/{audio_rel}"
    zip_midi = f"maestro-v3.0.0/{midi_rel}"

    dst_flac = out_dir / "audio_24k_flac" / Path(audio_rel).with_suffix(".flac")
    dst_midi = out_dir / "midi" / midi_rel
    dst_flac.parent.mkdir(parents=True, exist_ok=True)
    dst_midi.parent.mkdir(parents=True, exist_ok=True)

    if dst_flac.exists() and dst_midi.exists():
        info = sf.info(str(dst_flac))
        return {
            "audio_path": str(dst_flac.resolve()),
            "midi_path": str(dst_midi.resolve()),
            "duration": float(info.duration),
            "split": row["split"],
            "composer": row.get("canonical_composer", ""),
            "title": row.get("canonical_title", ""),
        }

    for attempt in range(3):
        try:
            rz = _get_rz(url)
            midi_bytes = rz.read(zip_midi)
            wav_bytes = rz.read(zip_audio)

            dst_midi.write_bytes(midi_bytes)
            wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
            mono = wav.mean(axis=1)
            if sr != target_sr:
                g = math.gcd(target_sr, sr)
                mono = resample_poly(mono, target_sr // g, sr // g).astype("float32")
            sf.write(str(dst_flac), mono, target_sr, format="FLAC", subtype="PCM_16")
            dur = float(len(mono) / target_sr)

            return {
                "audio_path": str(dst_flac.resolve()),
                "midi_path": str(dst_midi.resolve()),
                "duration": dur,
                "split": row["split"],
                "composer": row.get("canonical_composer", ""),
                "title": row.get("canonical_title", ""),
            }
        except Exception:
            # Reset thread-local connection and retry
            _tls.rz = None
            if attempt == 2:
                return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream official MAESTRO v3.0.0 -> 24 kHz mono FLAC")
    parser.add_argument("--out-dir", type=str, required=True, help="Output folder (e.g. /kaggle/temp/maestro_24k)")
    parser.add_argument("--manifest-out", type=str, default=None, help="Optional separate manifest path")
    parser.add_argument("--url", type=str, default=MAESTRO_V3_URL)
    parser.add_argument("--sr", type=int, default=24000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-tracks", type=int, default=0, help="0 = all 1276 tracks")
    parser.add_argument("--relative-paths", action="store_true", help="Store paths relative to manifest dir (portable Kaggle Dataset!)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading MAESTRO v3.0.0 metadata from {args.url} ...", flush=True)
    with RemoteZip(args.url, timeout=90) as rz:
        csv_bytes = rz.read("maestro-v3.0.0/maestro-v3.0.0.csv")

    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    if args.max_tracks > 0:
        # Take shortest tracks first when testing a small subset
        rows = sorted(rows, key=lambda r: float(r["duration"]))[: args.max_tracks]

    entries: List[Dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_row, r, args.url, out_dir, args.sr) for r in rows]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Streaming MAESTRO v3 -> 24k FLAC"):
            res = fut.result()
            if res is not None:
                entries.append(res)

    entries.sort(key=lambda x: x["audio_path"])
    manifest_path = Path(args.manifest_out) if args.manifest_out else (out_dir / "manifest.jsonl")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    total_gb = sum(Path(e["audio_path"]).stat().st_size for e in entries) / 1e9
    base_dir = manifest_path.parent.resolve()
    with manifest_path.open("w", encoding="utf-8") as f:
        for item in entries:
            out_item = dict(item)
            if args.relative_paths:
                out_item["audio_path"] = Path(item["audio_path"]).resolve().relative_to(base_dir).as_posix()
                out_item["midi_path"] = Path(item["midi_path"]).resolve().relative_to(base_dir).as_posix()
            f.write(json.dumps(out_item) + "\n")

    total_hrs = sum(e["duration"] for e in entries) / 3600.0
    by_split: Dict[str, int] = {}
    for e in entries:
        by_split[e["split"]] = by_split.get(e["split"], 0) + 1
    print(
        f"Done! {len(entries)}/{len(rows)} tracks ({total_hrs:.1f} hrs, {total_gb:.2f} GB FLAC) -> {manifest_path} | splits={by_split}",
        flush=True,
    )


if __name__ == "__main__":
    main()
