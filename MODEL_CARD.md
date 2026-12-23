---
license: cc-by-nc-sa-4.0
inference: false
thumbnail: https://huggingface.co/Morsus/resona-amt/resolve/main/assets/banner.webp
tags:
- audio
- music
- automatic-music-transcription
- audio-to-midi
- piano
- piano-transcription
- midi
- mir
- pytorch
- safetensors
- onnx
- conformer
- semi-crf
datasets:
- projectlosangeles/maestro-v3.0.0
- PianoVAM/PianoVAM_v1
metrics:
- f1
model-index:
- name: Resona-AMT V1.0
  results:
  - task:
      type: audio-to-midi
      name: Automatic Piano Transcription
    dataset:
      name: MAESTRO v3.0.0 (12-track strided test subset)
      type: projectlosangeles/maestro-v3.0.0
      split: test
    metrics:
    - type: f1
      value: 98.19
      name: Note Onset F1
    - type: f1
      value: 88.12
      name: Note + PedOff F1
    - type: f1
      value: 87.35
      name: Note + PedOff + Velocity F1
  - task:
      type: audio-to-midi
      name: Automatic Piano Transcription
    dataset:
      name: PianoVAM v1 (Official Test, all 9 tracks)
      type: PianoVAM/PianoVAM_v1
      split: test
    metrics:
    - type: f1
      value: 99.22
      name: Note Onset F1
    - type: f1
      value: 89.05
      name: Note + PedOff F1
    - type: f1
      value: 86.86
      name: Note + PedOff + Velocity F1
---

# Resona-AMT V1.0

<img alt="Resona-AMT: Solo Piano Audio-to-MIDI" src="assets/banner.webp" width="100%">

<div style="display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 16px 0;">
  <a href="https://github.com/MorsusDev/resona-amt"><img src="https://img.shields.io/badge/GitHub-MorsusDev%2Fresona--amt-181717?style=flat-square&logo=github" alt="GitHub"></a>
  <a href="https://github.com/MorsusDev/resona-amt/blob/main/LICENSE"><img src="https://img.shields.io/badge/Code-MIT-0284C7?style=flat-square" alt="Code License: MIT"></a>
  <a href="https://huggingface.co/Morsus/resona-amt/blob/main/LICENSE-WEIGHTS.md"><img src="https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-4F46E5?style=flat-square" alt="Weights License: CC BY-NC-SA 4.0"></a>
  <img src="https://img.shields.io/badge/Params-9.70M%20(38.8%20MB)-059669?style=flat-square" alt="Parameters: 9.70M">
  <img src="https://img.shields.io/badge/ONNX-Opset%2017%20(39.7%20MB)-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Opset 17">
</div>

**Resona-AMT** is a compact **9.70M-parameter** (`38.8 MB`) solo-piano Audio-to-MIDI transcription model built from scratch in PyTorch. Feed it a piano recording and it outputs an expressive MIDI file with sub-frame note timing, 128-level velocity, and continuous sustain, sostenuto, and soft pedal curves (`CC64`, `CC66`, `CC67`).

I trained it from scratch across ~43 hours of free Kaggle Dual-T4 GPUs ($0 compute) to get a small, fast piano transcriber that runs comfortably on a normal laptop GPU (or CPU) and still holds up on real upright and practice-room pianos, not just studio concert Disklaviers.

[Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Speed & Hardware](#speed-and-hardware) · [Files](#files-and-checksums) · [Architecture](#architecture) · [Training](#training-details) · [Limitations](#uses-and-limitations) · [License](#license-and-attribution)

<img alt="Resona-AMT V1.0 transcription preview on held-out MAESTRO test track Scarlatti Sonata K. 132" src="assets/resona_transcription_preview.png" width="100%">
<br/>
<sub>Held-out MAESTRO v3 test track (Scarlatti, Sonata in C Major, K. 132): 99.01% full-track Note Onset F1 against the Disklavier ground truth.</sub>

---

## Model Details

| Field | Value |
| :--- | :--- |
| **Author** | [MorsusDev](https://github.com/MorsusDev) |
| **Task** | Solo-Piano Automatic Music Transcription (Audio-to-MIDI) |
| **Architecture** | 24 kHz Multi-Res Harmonic CQT + Complex Phase Flux -> ConvNeXt-V2 Stem -> 6-layer 2D Axial RoPE-Conformer (Gated Attention) -> Exact `O(T·L)` Banded Neural Semi-CRF |
| **Parameters** | 9,700,000 (FP32) |
| **Input** | Mono or stereo audio (`.wav`, `.flac`, `.ogg`, or `.mp3`/`.m4a` via `ffmpeg`), resampled internally to 24 kHz mono |
| **Output** | Standard `.mid` file: 88 piano keys (`A0`-`C8`), sub-frame onset/offset timing, 128-bin velocity, continuous `CC64` / `CC66` / `CC67` pedals |
| **Checkpoints** | SafeTensors (`38.8 MB`), ONNX Opset 17 dynamic `B, T` (`39.7 MB`), calibrated JSON config (`note_bias=+1.2`) |
| **Code Repository** | [github.com/MorsusDev/resona-amt](https://github.com/MorsusDev/resona-amt) (`MIT`) |
| **Weights License** | [CC BY-NC-SA 4.0](https://huggingface.co/Morsus/resona-amt/blob/main/LICENSE-WEIGHTS.md) |

---

## Quick Start

### 1. Install

```bash
pip install git+https://github.com/MorsusDev/resona-amt.git
```

`.wav`, `.flac`, and `.ogg` work out of the box via `soundfile`. For `.mp3`, `.m4a`, or `.aac`, make sure `ffmpeg` is installed on your PATH.

### 2. CLI

The first run automatically downloads `resona_amt_v1.0.safetensors` and `resona_amt_v1.0.json` (including the calibrated `note_bias=+1.2`) from this repo.

```bash
# Standard mode (fast, 12.2x real-time on an RTX 3050 6 GB laptop GPU)
resona-amt piano_recording.mp3 output.mid

# Higher-accuracy 3-pass pitch-shift TTA (-1, 0, +1 semitone consensus)
resona-amt piano_recording.mp3 output.mid --tta

# Optional: keep raw finger key-up note offsets without sustain pedal extension
resona-amt piano_recording.mp3 output.mid --no-extend-pedal
```

### 3. Python API

```python
from resona_amt import transcribe

res = transcribe("piano_recording.mp3", "output.mid")
print(f"{len(res.notes)} notes in {res.elapsed_sec:.2f}s ({res.realtime_factor:.1f}x real-time)")
```

For multiple files, keep the model loaded in memory:

```python
from resona_amt import ResonaTranscriber

transcriber = ResonaTranscriber(device="cuda")  # or "cpu"
for path in ["chopin.flac", "debussy.mp3"]:
    transcriber.transcribe(path, f"{path}.mid", tta=True)
```

### 4. Direct Download via `huggingface_hub` (SafeTensors or ONNX)

If you only want the raw weights or ONNX backbone for your own runtime:

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download(repo_id="Morsus/resona-amt", filename="resona_amt_v1.0.safetensors")
config  = hf_hub_download(repo_id="Morsus/resona-amt", filename="resona_amt_v1.0.json")
onnx    = hf_hub_download(repo_id="Morsus/resona-amt", filename="resona_amt_v1.0.onnx")
```

> [!NOTE]
> The ONNX file exports the neural backbone (`audio/features -> crf_unary, crf_q, crf_k, subframe, vel, pedal`) with verified numerical parity (`max_abs_diff <= 3.05e-4`). Pair it with the Semi-CRF Viterbi decoder in [`resona_amt/semi_crf.py`](https://github.com/MorsusDev/resona-amt/blob/main/resona_amt/semi_crf.py) when decoding notes.

---

## Benchmarks

Evaluated with full-song overlap-add inference (20.48s windows, 2.56s discard margins) and standard `mir_eval` tolerances (50 ms onset, `max(50 ms, 20%)` offset, `0.1` velocity). None of the test tracks were used for training, soup selection, or threshold calibration.

### MAESTRO v3 (Held-Out Test)

| Model | Params | Size | Note Onset F1 | Note + PedOff F1 | Note + PedOff + Vel F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ByteDance Kong et al. (2020)¹ | ~20.0M | 172 MB | 96.72% | 82.47% | 80.92% |
| EleutherAI Aria-AMT (2025)¹ | ~49.0M | 196 MB | ~97.0% | - | - |
| Sony hFT-Transformer (2023)¹ | ~5.5M | 22 MB | 97.44% | 86.25% | 84.85% |
| Transkun V2 (2024)¹ | ~11.0M | 44 MB | **98.32%** | **93.49%** | **92.96%** |
| **Resona-AMT V1.0 (Ours)²** | **9.70M** | **38.8 MB** | **98.19%** | **88.12%** | **87.35%** |

<sub>¹ Scores reported by each project on the full MAESTRO v3 test split.<br/>² Measured on 12 strided full-length MAESTRO v3 test tracks spanning 2004-2017 (48.4 min total; Precision 99.36%, Recall 97.09%, raw finger-lift Note+Off 82.88%). On the 6-track MAESTRO v3 validation subset used to pick the S5+S6 model soup and calibrate `note_bias=+1.2`, V1.0 scores 98.61% Note F1 / 93.10% PedOff F1 / 92.03% PedOff+Vel F1.</sub>

### Real Acoustic Practice Pianos (PianoVAM Official Test)

Evaluated on **all 9 official test recordings** from [`PianoVAM/PianoVAM_v1`](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) (ISMIR 2025), recorded on real acoustic practice pianos by amateur players and kept completely out of training:

| Model | Note Onset F1 | Precision / Recall | Raw Finger-Lift Off F1 | PedOff F1 | PedOff + Vel F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PianoVAM Paper Baseline (ISMIR 2025) | 95.8% | - | 60.4% | - | - |
| **Resona-AMT V1.0 (Ours)** | **99.22%** | **99.76% / 98.68%** | **65.99%** | **89.05%** | **86.86%** |

---

## Speed and Hardware

Measured on a standard laptop with an **RTX 3050 6 GB Laptop GPU** (`batch_size=2`, `T=1024`) and on laptop CPU (10.24s window):

| Runtime & Mode | Hardware | Speed | 3-Min Song | Peak Memory |
| :--- | :--- | :---: | :---: | :---: |
| **PyTorch AMP (Standard)** | RTX 3050 6 GB Laptop | **12.2x RT** | ~15 sec | 3.3 GB VRAM |
| **PyTorch AMP (`--tta`, 3-pass)** | RTX 3050 6 GB Laptop | **4.3x RT** | ~42 sec | 3.3 GB VRAM |
| **PyTorch FP32 (CPU)** | Laptop CPU | **1.46x RT** | ~2.1 min | ~0.7 GB RAM |
| **ONNX Runtime FP32 (Opset 17)** | Laptop CPU | **1.08x RT** | ~2.8 min | ~0.5 GB RAM |

---

## Files and Checksums

| File | Format / Role | Size | SHA256 |
| :--- | :--- | :---: | :--- |
| `resona_amt_v1.0.safetensors` | FP32 PyTorch weights (default) | 38.8 MB | `3a75128ef45c0668a5d1c650154b6d3337a59e60650dd401dd6a357eb8ca3a30` |
| `resona_amt_v1.0.json` | Model config + calibrated `note_bias` (`+1.2`) | 1.2 KB | `5e6f450a51180f0acc5e07f6d088e284badf9ccc1990f9d94e22af13a616257a` |
| `resona_amt_v1.0.onnx` | Dynamic `B, T` ONNX Opset 17 backbone | 39.7 MB | `9134320e536be50e0e87ce988d8ea7fad4a98a78b65e2e0ac765cb7e1bc41a89` |

---

## Architecture

1. **Front-end (24 kHz, 20 ms hop / 50 Hz frames):** Three-resolution STFT (`4096 / 2048 / 1024`, crossovers at `350 Hz` and `1800 Hz`) projected onto 6 harmonics (`0.5x, 1x, 2x, 3x, 4x, 5x`) across 352 quarter-tone bins, stacked with analytical complex phase flux and magnitude flux to sharpen hammer-attack transients.
2. **ConvNeXt-V2 Stem:** Compresses the 352 frequency bins down to 88 per-key streams (`d_model=256`) plus 3 learnable global pedal tokens.
3. **6x 2D Axial RoPE-Conformer:** Alternates frequency-axis self-attention (capturing chords and overtones across keys), depthwise temporal convolution (`kernel_size=15`), Qwen-style gated time-axis self-attention with RoPE (modeling 20.48s phrases), and SwiGLU FFNs.
4. **Exact `O(T·L)` Banded Neural Semi-CRF + Expression Heads:** Decodes non-overlapping note intervals directly via Viterbi (up to `384` frames = 7.68s per note) instead of thresholding independent frame probabilities, paired with sub-frame onset/offset regression, 128-bin Gaussian-smoothed velocity, and continuous 3-pedal (`CC64`, `CC66`, `CC67`) heads.

---

## Training Details

### Compute

| Item | Details |
| :--- | :--- |
| **Hardware** | Kaggle Dual Tesla T4 (`2 x 16 GB`) |
| **Total Time** | ~43 GPU hours across 6 sessions |
| **Total Compute Cost** | $0 (free tier) |
| **Optimizer & Schedule** | Hybrid Muon (2D matrix weights) + Aux AdamW (1D/biases/heads), WSD warmup/stable -> Cosine cooldown |
| **Stabilization & Merge** | Quadratic Semi-CRF z-loss (`w_crf_z=0.005`), live GPU audio augmentation, S5+S6 Model Soup |

### Training Data

Trained on a **70/30 mix** with strict test-split isolation:

- **70% MAESTRO v3 (`train` split only):** Concert Disklavier performances from [`projectlosangeles/maestro-v3.0.0`](https://huggingface.co/datasets/projectlosangeles/maestro-v3.0.0) (original dataset by Magenta).
- **30% Multi-Piano Generalization Blend:** 98 non-test recordings from [`PianoVAM/PianoVAM_v1`](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1), 909 pop piano arrangements from POP909, and 350 MAESTRO-train MIDI re-renders across 6 studio SoundFonts.
- **Acoustics & Augmentations:** Convolved on GPU with 270 real MIT room impulse responses, plus pitch shift, EQ/tone shaping, mic/room noise, and dynamic-range jitter.

Full training logs, hyperparameter tables, and Kaggle notebooks are in [`docs/TRAINING.md`](https://github.com/MorsusDev/resona-amt/blob/main/docs/TRAINING.md).

---

## Uses and Limitations

### Intended Use

- Transcribing solo piano recordings (concert grand, studio, upright, or phone/home recordings) into expressive MIDI.
- Building practice tools, falling-notes players, or sheet-music engraving pipelines (this model powers the **[Resona Studio](https://github.com/MorsusDev/resona-studio)** desktop app, which downloads and runs Resona-AMT V1.0 locally on launch).

### Out-of-Scope Use

- **Full-band / multi-instrument tracks:** Resona-AMT is trained strictly on solo piano. Vocals, drums, bass, or strings will cause false notes unless you isolate the piano stem first (for example with Demucs or BS-Roformer).
- **Commercial redistribution of the weights:** The pretrained weights are `CC BY-NC-SA 4.0`. Commercial use of the code (`MIT`) with your own independently trained weights is fine, but the released checkpoint weights are non-commercial.

### Known Limitations

- **Raw finger-lift offsets vs. pedaled offsets:** Acoustic sustain makes it hard to pinpoint the exact moment a finger leaves a key while the damper pedal is held down. Note onset F1 is very high (`98.2%-99.2%`), and pedaled offset F1 is strong (`88.1%-89.1%`), but raw unpedaled finger-lift offset F1 is lower on heavily pedaled practice pianos (`65.99%` on PianoVAM). Use `--extend-pedal` if your downstream tool expects pedal-extended note lengths.
- **Dense fast passages & extreme acoustics:** Very fast chromatic runs, heavy hall reverb, clip distortion, or pianos tuned far from `A4 = 440 Hz` can still produce occasional missed or split notes. Running with `--tta` helps noticeably on tricky recordings.

---

## License and Attribution

- **Source code** (`resona_amt/`, `scripts/`, `notebooks/`, `tests/`): [MIT License](https://github.com/MorsusDev/resona-amt/blob/main/LICENSE).
- **Pretrained weights** (`resona_amt_v1.0.*`): [CC BY-NC-SA 4.0](https://huggingface.co/Morsus/resona-amt/blob/main/LICENSE-WEIGHTS.md), required by upstream training datasets:
  - [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) (Hawthorne et al., `CC BY-NC-SA 4.0`)
  - [PianoVAM v1](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) (KAIST MAC Lab & Georgia Tech, `CC BY-NC 4.0`)

---

## Citation

```bibtex
@misc{morsusdev2026resona,
  title  = {Resona-AMT: Compact Solo Piano Audio-to-MIDI Transcription with 2D Axial RoPE-Conformers and Exact Banded Neural Semi-CRFs},
  author = {MorsusDev},
  year   = {2026},
  url    = {https://github.com/MorsusDev/resona-amt}
}
```
