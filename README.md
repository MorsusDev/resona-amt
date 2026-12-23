<div align="center">

<img alt="Resona-AMT: Solo Piano Audio-to-MIDI" src="assets/banner.webp" width="100%">

<br/>

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Morsus%2Fresona--amt-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/Morsus/resona-amt)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-0284C7?style=flat-square)](LICENSE)
[![Weights: CC BY-NC-SA 4.0](https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-4F46E5?style=flat-square)](LICENSE-WEIGHTS.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Opset 17](https://img.shields.io/badge/ONNX-37.9%20MB-005CED?style=flat-square&logo=onnx&logoColor=white)](scripts/export_onnx.py)

<p>
  <a href="#quick-start">Quick Start</a> •
  <a href="#benchmarks">Benchmarks</a> •
  <a href="#speed-and-memory">Speed</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#training">Training</a> •
  <a href="#license">License</a>
</p>

</div>

Resona-AMT is a small (9.7M parameter, 38.8 MB) solo-piano audio-to-MIDI model built from scratch in PyTorch. Give it a piano recording and it outputs an expressive MIDI file with tight note timing, 128-level velocity, and continuous sustain, sostenuto, and soft pedal curves (`CC64`, `CC66`, `CC67`).

I built and trained this from scratch on free Kaggle T4 GPUs (about 43 GPU hours total) because I wanted a compact transcriber that runs fast on a normal laptop GPU and still holds up on real upright/practice-room recordings, not just clean concert Disklaviers.

<p align="center">
  <img src="assets/resona_transcription_preview.png" alt="Resona-AMT transcription preview on a held-out MAESTRO test track" width="100%">
</p>

> [!NOTE]
> Want a desktop app built around this model? Check out **[Resona Studio](https://github.com/MorsusDev/resona-studio)**, a free local piano app with falling notes, sheet music, practice drills, MIDI/acoustic piano support, and automatic Resona-AMT V1.0 setup.

---

## Why Resona-AMT?

- **Small and fast.** The full checkpoint is 38.8 MB (`resona_amt_v1.0.safetensors`) and uses around 3.3 GB VRAM on a 6 GB RTX 3050 laptop GPU at 12.2x real-time. Even on CPU with no GPU, it runs faster than real-time (1.46x in PyTorch, 1.08x in ONNX Runtime).
- **Competitive with much bigger models.** Gets **98.19% Note Onset F1** on held-out MAESTRO v3 test tracks while being about 5x smaller than Aria-AMT and 2x smaller than ByteDance's CRNN.
- **Doesn't fall apart outside MAESTRO.** Trained on a 70/30 mix of MAESTRO v3 and non-MAESTRO pianos (real acoustic practice recordings from PianoVAM, POP909, and multiple studio SoundFonts) plus 270 real MIT room impulse responses. On the full untouched PianoVAM test set, it hits **99.22% Note Onset F1**.
- **Clean MIDI output.** Uses an exact Banded Neural Semi-CRF to decode note intervals directly instead of thresholding noisy frame probabilities, plus smoothed pedal curves without excessive CC64 spam.

---

## Quick Start

### Install

```bash
git clone https://github.com/MorsusDev/resona-amt.git
cd resona-amt
pip install -e .
```

<details>
<summary>Need <code>.mp3</code> or <code>.m4a</code> support? (<code>ffmpeg</code>)</summary>

`.wav`, `.flac`, and `.ogg` work out of the box via `soundfile`. For `.mp3`, `.m4a`, or `.aac`, make sure `ffmpeg` is on your PATH:

```bash
# Windows
winget install Gyan.FFmpeg

# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt update && sudo apt install ffmpeg
```

</details>

### CLI

```bash
# Standard mode (fast, uses calibrated v1.0 settings automatically)
resona-amt recording.mp3 output.mid

# Higher accuracy mode (3-pass pitch-shift TTA: -1, 0, +1 semitone consensus)
resona-amt recording.mp3 output.mid --tta

# Optional: keep raw finger key-up note offsets without sustain pedal extension
resona-amt recording.mp3 output.mid --no-extend-pedal
```

If `checkpoints/resona_amt_v1.0.safetensors` is in your repo folder (or once published on Hugging Face), you don't need to pass `--checkpoint`. The calibrated `note_bias` (`+1.2`) in `resona_amt_v1.0.json` is picked up automatically.

### Python API

Single file:

```python
from resona_amt import transcribe

res = transcribe("recording.mp3", "output.mid")
print(f"{len(res.notes)} notes in {res.elapsed_sec:.2f}s ({res.realtime_factor:.1f}x real-time)")
```

Multiple files (keeps the model in memory between tracks):

```python
from resona_amt import ResonaTranscriber

transcriber = ResonaTranscriber(device="cuda")  # or "cpu"
for path in ["chopin.flac", "debussy.mp3"]:
    transcriber.transcribe(path, f"{path}.mid", tta=True)
```

---

## Benchmarks

All Resona-AMT numbers below were measured using full-song overlap-add inference (20.48s windows with 2.56s discard margins) and standard `mir_eval` tolerances (50 ms onset, max(50 ms, 20%) offset, 0.1 velocity). None of the test tracks were ever used during training or tuning.

### MAESTRO v3 (Held-Out Test)

| Model | Params | Size | Note Onset F1 | Note + PedOff F1 | Note + PedOff + Vel F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ByteDance Kong et al. (2020)¹ | ~20.0M | 172 MB | 96.72% | 82.47% | 80.92% |
| EleutherAI Aria-AMT (2025)¹ | ~49.0M | 196 MB | ~97.0% | - | - |
| Sony hFT-Transformer (2023)¹ | ~5.5M | 22 MB | 97.44% | 86.25% | 84.85% |
| Transkun V2 (2024)¹ | ~11.0M | 44 MB | **98.32%** | **93.49%** | **92.96%** |
| **Resona-AMT V1.0 (Ours)²** | **9.70M** | **38.8 MB** | **98.19%** | **88.12%** | **87.35%** |

<sub>¹ Numbers reported by each project on the full MAESTRO v3 test split.<br/>² Measured on 12 strided full-length MAESTRO v3 test pieces covering 2004-2017 (48.4 min total, Precision 99.36%, Recall 97.09%, raw finger-lift Note+Off 82.88%). On the 6-track MAESTRO v3 validation split used to pick the model soup and calibrate `note_bias=+1.2`, V1.0 gets 98.61% Note F1 / 93.10% PedOff F1 / 92.03% PedOff+Vel F1.</sub>

### Real Acoustic Practice Pianos (PianoVAM Official Test)

Tested on **all 9 official test recordings** from [PianoVAM (ISMIR 2025)](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1), which were recorded on real practice pianos by amateur players and never touched during training:

| Model | Note Onset F1 | Precision / Recall | Raw Finger-Lift Off F1 | PedOff F1 | PedOff + Vel F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PianoVAM Paper Baseline (ISMIR 2025) | 95.8% | - | 60.4% | - | - |
| **Resona-AMT V1.0 (Ours)** | **99.22%** | **99.76% / 98.68%** | **65.99%** | **89.05%** | **86.86%** |

---

## Speed and Memory

Benchmarked on a regular laptop with an **RTX 3050 6 GB Laptop GPU** (`batch_size=2`, `T=1024`) and on CPU (10.24s window):

| Mode | Hardware | Speed | 3-Min Song | Peak Memory |
| :--- | :--- | :---: | :---: | :---: |
| **PyTorch AMP (Standard)** | RTX 3050 6 GB Laptop | **12.2x RT** | ~15 sec | 3.3 GB VRAM |
| **PyTorch AMP (`--tta`, 3-pass)** | RTX 3050 6 GB Laptop | **4.3x RT** | ~42 sec | 3.3 GB VRAM |
| **PyTorch FP32 (CPU)** | Laptop CPU | **1.46x RT** | ~2.1 min | ~0.7 GB RAM |
| **ONNX Runtime FP32 (Opset 17)** | Laptop CPU | **1.08x RT** | ~2.8 min | ~0.5 GB RAM |

---

## How It Works

```mermaid
flowchart LR
    A["24 kHz Mono Audio"] --> B["Multi-Res Harmonic CQT (6 Harmonics) + Phase & Mag Flux"]
    B --> C["ConvNeXt-V2 Stem (352 bins -> 88 Keys + 3 Pedal Tokens)"]
    C --> D["6x 2D Axial RoPE-Conformer (Freq Attn + Time Conv + Gated Time Attn + SwiGLU)"]
    D --> E["Exact Banded Neural Semi-CRF (Viterbi Intervals)"]
    D --> F["Sub-Frame Timing + 128-Bin Velocity + 3-Pedal Heads"]
    E --> G["Expressive Piano MIDI (.mid)"]
    F --> G
```

Audio is resampled to 24 kHz and passed through a 3-resolution STFT (`4096 / 2048 / 1024`) projected onto 6 harmonics plus analytical complex phase flux to catch sharp hammer attacks. A ConvNeXt-V2 stem reduces the 352 quarter-tone bins down to 88 per-key streams plus 3 global pedal tokens. Six 2D Axial RoPE-Conformer blocks with Gated Attention handle both harmonic relationships across keys and long-range timing across 20-second windows. At the output, a TorchScript `O(T·L)` Banded Neural Semi-CRF decodes clean note intervals via Viterbi while separate heads predict sub-frame onset/offset offsets, velocity distributions, and pedal curves.

### Released Checkpoints

| File | Format | Size | Compute Spent | SHA256 (short) |
| :--- | :--- | :---: | :--- | :--- |
| `resona_amt_v1.0.safetensors` | SafeTensors (FP32) | 38.8 MB | 43h free Kaggle Dual-T4 ($0) | `3a75128e` |
| `resona_amt_v1.0.onnx` | ONNX (Opset 17, dynamic `B, T`) | 37.9 MB | Exported via `scripts/export_onnx.py` | - |

---

## Training

The full model was trained across 6 free Kaggle Dual-T4 sessions using Hybrid Muon + Aux AdamW, a quadratic Semi-CRF z-loss to stop potential drift, live GPU audio augmentations with 270 real room IRs, and a final weight-averaged Model Soup of the last two sessions.

<details>
<summary>Training docs, ONNX export, and tests</summary>

- Full training notes and Kaggle reproduction guide: [`docs/TRAINING.md`](docs/TRAINING.md)
- Export the ONNX backbone and verify numerical parity (`max_abs_diff <= 3.1e-4`):
  ```bash
  python scripts/export_onnx.py --checkpoint checkpoints/resona_amt_v1.0.safetensors
  ```
- Run the full test suite (exact Semi-CRF `gradcheck`, FP16 AMP, GPU aug, MIDI round-trip, and synthetic overfit test):
  ```bash
  pytest -q tests/test_resona.py
  ```

</details>

---

## License

- **Code** (`resona_amt/`, `scripts/`, `notebooks/`, `tests/`): [MIT License](LICENSE). Use it however you want, including commercial projects.
- **Pretrained weights** (`resona_amt_v1.0.*`): [CC BY-NC-SA 4.0](LICENSE-WEIGHTS.md), since they were trained on [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) (`CC BY-NC-SA 4.0`) and [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) (`CC BY-NC 4.0`).

## Citation

```bibtex
@misc{morsusdev2026resona,
  title  = {Resona-AMT: Compact Solo Piano Audio-to-MIDI Transcription with 2D Axial RoPE-Conformers and Exact Banded Neural Semi-CRFs},
  author = {MorsusDev},
  year   = {2026},
  url    = {https://github.com/MorsusDev/resona-amt}
}
```
