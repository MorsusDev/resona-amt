# Training Resona-AMT V1.0 on Free Kaggle GPUs

Resona-AMT V1.0 (9.7M parameters) was trained from scratch for $0 across 6 free Kaggle Dual-T4 sessions (~43 GPU hours total). Here is the exact data pipeline, training schedule, and a few stability lessons I ran into along the way.

---

## 1. Data Prep (Free Kaggle CPU, 0 GPU Hours)

To avoid wasting GPU quota on downloads or audio resampling, I pre-converted everything into 24 kHz mono FLAC in two CPU-only Kaggle notebooks:

1. **MAESTRO v3.0.0 (`notebooks/kaggle_cache_maestro_cpu.ipynb`)**
   Streams all 1,276 performances into 24 kHz FLAC (199.2 hours, 12.82 GB) while keeping the official `train` (962), `validation` (137), and `test` (177) splits untouched.
2. **Non-MAESTRO Multi-Piano + Real Room IRs (`notebooks/kaggle_render_multipiano_cpu.ipynb`)**
   Built with zero overlap against `MAESTRO val/test` or `PianoVAM test` (109.3 hours, 8.28 GB):
   - 98 real practice-piano tracks from `PianoVAM` (`train` + `val` only; all 9 official `test` tracks stayed completely untouched)
   - 909 `POP909` piano tracks rendered across 6 open Grand and Upright SoundFonts with FluidSynth
   - 350 `MAESTRO train` tracks re-rendered through diverse non-Disklavier SoundFonts
   - 270 real 24 kHz MIT room impulse responses for live GPU reverb augmentation

---

## 2. Training Schedule

| Stage | Time | Data | Window (`T`) | Optimizer / Schedule | What Happened |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Sessions 1-3** | ~24h | 100% MAESTRO v3 | `384` (7.68s) | Hybrid Muon (`6e-4`, `wd=0.05`) + Aux AdamW (`2e-4`), WSD | Fast convergence up to 95.66% clipped-window Note F1 |
| **Sessions 4-5** | ~22h | 70% MAESTRO + 30% Multi-Piano + GPU Aug + 270 MIT IRs | `384` (7.68s) | Added Quadratic Semi-CRF Z-Loss (`w_crf_z=0.005`) | Fixed Semi-CRF potential drift (`z: 548 -> 0.11`), pushed full-song val F1 to 98.05% |
| **Session 6** | ~7.5h | 70/30 Multi-Piano + MIT IRs | `512` (10.24s) | Cosine decay (`2e-4 -> 4.35e-6`) with epoch snapshots | Lowest train losses (`crf=0.0075`, `vel=3.072`), full-song val F1 reached 98.16% |
| **Model Soup** | <5s CPU | — | — | `0.50 * S5 Best + 0.25 * S6 Ep3 + 0.25 * S6 Ep4` | Beat every individual checkpoint (98.29% raw, 98.61% calibrated val F1) |

---

## 3. Running Training Yourself

### Local (Single or Multi-GPU)

```bash
# Convert local MAESTRO v3 into a 24 kHz FLAC manifest
python scripts/prepare_maestro.py --maestro-dir /path/to/maestro-v3.0.0 --out-dir data/maestro_24k

# Train with DDP + Hybrid Muon + GPU augmentations
torchrun --nproc_per_node=2 -m resona_amt.train \
  --manifest data/maestro_24k/manifest.jsonl \
  --extra-manifest data/multipiano_24k/manifest.jsonl \
  --ir-dir data/multipiano_24k/mit_irs \
  --preset base \
  --optimizer muon \
  --muon-lr 6e-4 \
  --muon-wd 0.05 \
  --lr 2e-4 \
  --schedule wsd \
  --window-frames 384 \
  --batch-size 4 \
  --grad-accum 2 \
  --checkpoint-mode stem \
  --amp-dtype fp16 \
  --save-dir checkpoints/resona-v2-base
```

### Kaggle Notebooks

- Main WSD training run: [`notebooks/kaggle_train_resona.ipynb`](../notebooks/kaggle_train_resona.ipynb)
- Long-window cosine cooldown: [`notebooks/kaggle_cooldown_resona.ipynb`](../notebooks/kaggle_cooldown_resona.ipynb)
- Weight averaging (Model Soup): [`scripts/model_soup.py`](../scripts/model_soup.py)

---

## 4. Things That Broke (And How I Fixed Them)

1. **FP16 SwiGLU overflow on Tesla T4:** Running `F.silu(gate) * up` in raw FP16 on Turing GPUs occasionally produced silent `NaN` spikes. Casting just that product to FP32 fixed it completely with basically zero speed hit.
2. **Semi-CRF unary gauge drift:** Because exact Semi-CRF NLL is shift-invariant, the unary potential weights slowly crept upward over multi-day training (`s_off` drifted past +40). Adding a tiny quadratic z-loss (`w_crf_z=0.005`) on `(s_off, e_on, e_off, e_frame)` pinned them cleanly around `O(1)` and let `GradScaler` double to `32768`.
3. **Clipped windows lie about real accuracy:** Short 7.68s validation windows look ~2-3% worse than the model actually is because notes cut off at window borders get penalized. Evaluating with full-song overlap-add (`T=1024`, 128-frame margins) gives the true numbers.
4. **Calibrating `note_bias`:** Sweeping a single scalar bias on the Semi-CRF note score using only the validation split (`+1.2` for V1.0) improved both MAESTRO test and PianoVAM test scores without changing any weights.
