# Pretrained Weights License

The **source code** in this repository is licensed under the **MIT License** (see `LICENSE`), while the **pretrained model weights** (`resona_amt_v1.0.safetensors`, `resona_amt_v1.0.onnx`) are licensed under **CC BY-NC-SA 4.0**.

## Why two licenses?

Resona-AMT V1.0 was trained on public research datasets with non-commercial licenses:

- **MAESTRO v3.0.0** (Google Magenta) — [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **PianoVAM** (KAIST MAC Lab, ISMIR 2025) — [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- **POP909** (rendered through open SoundFonts) — MIT
- **MIT Acoustical Reverberation Scene Statistics Survey** — open research room IRs

To respect those licenses cleanly:

1. **Source code (`resona_amt/`, `scripts/`, `notebooks/`, `tests/`):** MIT License. You can use it in commercial or non-commercial projects, and train your own commercial weights on your own data.
2. **Pretrained weights (`resona_amt_v1.0.*`):** CC BY-NC-SA 4.0. Free for personal practice, study, research, and non-commercial tools with attribution.
3. **Your MIDI outputs:** Any MIDI you transcribe from your own recordings belongs to you.

Full license text: https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode
