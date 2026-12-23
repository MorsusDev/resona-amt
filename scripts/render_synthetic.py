"""Stage-1 Multi-Timbre Synthetic Piano Renderer (FluidSynth / SoundFonts -> 24 kHz FLAC).

Renders any folder of expressive piano MIDIs (e.g. ATEPP, GiantMIDI, Lakh, MAESTRO train)
through multiple diverse piano SoundFonts (grand, upright, felt, electric) with 0.0 ms exact
alignment to cure MAESTRO Disklavier overfitting.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import soundfile as sf
from tqdm import tqdm


def _render_one(args: Tuple[str, str, str, int]) -> Optional[Tuple[str, str, float]]:
    mid_path, sf2_path, out_flac, sr = args
    out_p = Path(out_flac)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        info = sf.info(str(out_p))
        return str(out_p), mid_path, float(info.duration)

    tmp_wav = out_p.with_suffix(".tmp.wav")
    try:
        subprocess.run(
            [
                "fluidsynth", "-ni", "-q", "-F", str(tmp_wav),
                "-r", str(sr), sf2_path, mid_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wav, read_sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        sf.write(str(out_p), mono, read_sr, format="FLAC", subtype="PCM_16")
        return str(out_p), mid_path, float(len(mono) / read_sr)
    except Exception:
        return None
    finally:
        tmp_wav.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render MIDI corpus across multiple SF2 pianos for Stage-1 pretraining")
    parser.add_argument("--midi-dir", type=str, required=True)
    parser.add_argument("--sf2-dir", type=str, required=True, help="Directory of .sf2 piano SoundFonts")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--sr", type=int, default=24000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-files", type=int, default=0, help="0 = render all")
    args = parser.parse_args()

    midis = sorted(list(Path(args.midi_dir).rglob("*.mid")) + list(Path(args.midi_dir).rglob("*.midi")))
    if args.max_files > 0:
        midis = midis[: args.max_files]
    sf2s = sorted(Path(args.sf2_dir).rglob("*.sf2"))
    if not sf2s:
        raise FileNotFoundError(f"No .sf2 files found in {args.sf2_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, str, str, int]] = []
    for idx, mid in enumerate(midis):
        sf2 = sf2s[idx % len(sf2s)]
        dst = out_dir / "synth_flac" / f"{sf2.stem}_{mid.stem}.flac"
        tasks.append((str(mid), str(sf2), str(dst), args.sr))

    entries = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in tqdm(ex.map(_render_one, tasks), total=len(tasks), desc="Rendering synthetic piano"):
            if res is None:
                continue
            a_path, m_path, dur = res
            if dur >= 5.0:
                entries.append(
                    {"audio_path": a_path, "midi_path": m_path, "duration": dur, "split": "train", "weight": 0.6}
                )

    manifest_p = out_dir / "synthetic_manifest.jsonl"
    with manifest_p.open("w", encoding="utf-8") as f:
        for item in entries:
            f.write(json.dumps(item) + "\n")
    print(f"Rendered {len(entries)} synthetic tracks ({sum(e['duration'] for e in entries)/3600:.1f} hrs) -> {manifest_p}")


if __name__ == "__main__":
    main()
