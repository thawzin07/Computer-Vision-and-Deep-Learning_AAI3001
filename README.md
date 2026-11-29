# ASL Live — Real-Time ASL to English Web Translator

An academic Deep Learning & Computer Vision system for real-time **American Sign Language (ASL)** recognition across both **15 dynamic words** and **26 fingerspelled letters (`A–Z`)**, served through a minimalist responsive browser interface powered by **FastAPI**, **WebSockets**, **ONNX Runtime (`ORT_ENABLE_ALL`, FP32 + INT8)**, and **MediaPipe Tasks**.

* **Live Cloud Web App (Vercel):** https://asl-live-aai3001.vercel.app/
* **Submission Deliverables:** [Poster (PDF)](submissions/AAI3001_ASL_Live_Poster.pdf) · [Group Contributions & AI Reflection (PDF)](submissions/AAI3001_Group_Contributions_and_AI_Reflection.pdf)
* **Team (AAI3001 Tri 1, 2026):** Thaw Zin Htun (`2502712`), Wilson Teng Hao Feng (`2503002`), Zayar Hpoun Myint (`2502688`), Siyona Shailesh Naik (`2502714`), Troy Ang Songze (`2503451`)

---

## Key Capabilities & Model Benchmarks

| Track | Active Model Architecture | Size (FP32 → INT8) | Local CPU Latency (FP32 / INT8) | Held-Out Test Performance |
| :--- | :--- | :--- | :--- | :--- |
| **Words (15)** | **v2 Dual Architecture + SupCon** (`asl_words_conformer.onnx` + `_int8.onnx`) | `9.185 MB → 5.650 MB` (`-38.5%`) | `3.32 ms` / `4.33 ms` | **100.00% Top-1 · 100.00% Macro-F1** (5-Fold CV: **97.68% ± 2.17%**) |
| **Letters (`A–Z`)** | **HybridHandNet v2 (ModDrop + Aux + SupCon)** (`asl_letters_hybrid.onnx` + `_int8.onnx`) | `17.931 MB → 4.888 MB` (`-72.7%`) | `4.39 ms` / `86.71 ms` | **99.84% Top-1 · 99.84% Macro-F1** (INT8: `95.21%` · OOD: `50.24%`) |

*(Original v1 baseline weights — `90.78%` Words, `99.90%` Letters — are preserved in [`models/packs/v1_legacy/`](models/packs/v1_legacy/pack_manifest.json) and can be switched live in the header **Pack** selector.)*

**15 Supported ASL Words:**
`eat`, `family`, `finish`, `friend`, `hello`, `help`, `love`, `more`, `no`, `please`, `stop`, `thank you`, `want`, `water`, `yes`

---

## Project Structure

```text
.
├── colab/
│   ├── 01_Train_ASL_Words_Conformer.ipynb              # Executed v1 Word Conformer notebook
│   ├── 01_Train_ASL_Words_Conformer_2026-11-19.ipynb   # v2 balanced Conformer + BiGRU ensemble & 5-fold CV
│   ├── 02_Train_ASL_Letters_Hybrid.ipynb               # Executed v1 HybridHandNet notebook
│   └── 02_Train_ASL_Letters_Hybrid_2026-11-19.ipynb    # v2 Modality Dropout + Synthetic->Real OOD benchmark
├── demo_images/                             # Reference diagrams for 15 ASL words + A–Z Alphabet Chart (`asl_alphabet_chart.jpg`)
├── submissions/                             # Final AAI3001 poster & group contribution/AI reflection PDFs
├── models/                                  # Active v2 FP32+INT8 ONNX weights, configs & MediaPipe .task bundles
│   ├── asl_words_conformer.onnx
│   ├── asl_words_conformer_int8.onnx
│   ├── word_model_config.json
│   ├── asl_letters_hybrid.onnx
│   ├── asl_letters_hybrid_int8.onnx
│   ├── letter_model_config.json
│   ├── optimization_report.json
│   ├── packs/                               # Pluggable packs (includes preserved `v1_legacy/` baseline)
│   └── mediapipe/
│       ├── hand_landmarker.task
│       └── pose_landmarker_lite.task
├── docs/
│   ├── DEPLOYMENT.md                        # Local & Hugging Face Spaces Docker deployment + INT8 guide
│   └── ARCHITECTURE_AND_SCALABILITY.md      # Pipeline diagram, pack spec & annotation schema
├── scripts/                                 # Reproducible notebook generators, validator & ORT optimizer
│   ├── build_notebooks.py
│   ├── nb_common.py
│   ├── nb_letters.py
│   ├── nb_letters_v2.py
│   ├── nb_words.py
│   ├── nb_words_v2.py
│   └── optimize_models.py
├── Dockerfile                               # Cloud container deployment (port 7860, non-headless OpenCV libs)
├── docker-compose.yml
├── src/asl_live/                            # Shared feature extraction, landmarks, ONNX, calibration & stabilizers
├── tests/                                   # Automated unit & API tests
├── web/static/                              # Minimalist white-theme frontend (HTML / CSS / JS)
│   ├── index.html
│   ├── app.css
│   └── app.js
├── web_app.py                               # FastAPI + WebSocket server entrypoint
├── check_environment.py                     # Local Python, MediaPipe, ONNX & webcam diagnostic
├── requirements.txt
└── README.md
```

---

## Quick Start (For Teammates)

All trained ONNX models, JSON configs, and MediaPipe `.task` bundles are included in `models/`, so you can run the translator immediately after cloning.

### 1. Install Dependencies
Tested on Windows with Python 3.10–3.14:

```powershell
pip install -r requirements.txt
```

### 2. Verify Local Environment
```powershell
python check_environment.py
```

### 3. Launch the Web App
```powershell
python web_app.py
```

This starts the local server at **`http://127.0.0.1:8000`** and opens your browser automatically *(optional flags: `--host`, `--port`, `--models-dir`, `--no-browser`)*.

---

## Web App Features

- **Words (15) Mode:**
  - Live browser webcam inference streamed over WebSocket (`/ws/live`) with camera switcher dropdown, crisp `<canvas>` skeleton overlay, active-signing border pulse, **Mirror**, and **Skeleton** toggles.
  - Switch between **Auto Motion Gate** (sign then pause briefly) and **Manual Capture** (**Start Sign** → **Stop & Predict**).
  - Drag-and-drop or **Upload Video** (`.mp4`, `.mov`, `.avi`, `.webm`, `.mkv`) for full-clip word evaluation via `POST /api/predict/video`.
  - Live **Top-3 Probabilities**, **Hand Motion Energy** gauge, and auto-highlighting 15-word grid.
- **Letters (`A–Z`) Mode:**
  - Live webcam fingerspelling with hold-to-confirm stabilization, isolated per-session dynamic `J`/`Z` motion stroke detection, an inline **ASL Alphabet Chart** beneath Recognition, and a responsive side-by-side **Transcript + 26-Letter Grid** across desktop, tablet, and mobile viewports.
  - Drag-and-drop or **Upload Image** for single-frame hand crop classification via `POST /api/predict/image`.
- **Live Tuning & Team Dataset Annotation Studio:**
  - Click **Tune** to adjust word confidence, word motion gate, letter confidence, and letter hold duration live over WebSocket.
  - Click **Dataset & Annotate** to record 2s trimmed word clips (`POST /api/calibration/word`) or snapshots (`POST /api/calibration/letter`) with `signer_id`, `lighting`, `background`, `handedness`, and custom new sign labels, manage recent recordings (`DELETE /api/calibration/sample/{id}`), and download `calibration_data.zip` containing `annotations.csv` + `annotations.jsonl`.
- **Cloud Deployment, Precision Switch & Model Packs:**
  - Live on **Vercel** (`https://asl-live-aai3001.vercel.app/`), local edge (`python web_app.py`), and containerized **Docker** (`Dockerfile`, port `7860`, `/health`, CORS).
  - Switch live between **FP32** and **INT8** quantized ONNX sessions (`POST /api/precision`) and swap pluggable model packs (`General ASL` v2 default vs. preserved `v1_legacy` baseline in `models/packs/`, `POST /api/packs/select`) directly from the header bar.
- **Demo Signs Guide (`Demo Signs` Tab):**
  - Switch between **Words (15)** (illustrated guides from `demo_images/`) and **Letters (A–Z)** (full A–Z reference chart banner + individual handshape descriptions and dynamic `J`/`Z` motion tags) with keyword filtering and one-click **Practice** jumps.
- **Transcript Builder & Model Hot-Reload:**
  - Built-in **Auto-append** transcript with optional **Polish English** formatting, **Space**, **Undo**, **Clear**, **Copy**, and browser **Speak** (`speechSynthesis`).
  - Click **Reload Models** (`POST /api/reload`) anytime updated ONNX files are placed in `models/`.

---

## AAI3001 Rubric Alignment Summary

| Criterion | Implemented Evidence | Details & Guides |
| :--- | :--- | :--- |
| **1. Dataset & Annotation** | Multi-source ASL curation (`ASL Citizen`, `WLASL`, `Lexset`, `Grassknoted`, external OOD) + own team-recorded/annotated webcam dataset via **Dataset & Annotate Studio** (`signer_id`, `lighting`, `background`, `handedness`, clip trimming, custom labels, `annotations.csv`/`.jsonl`) ingested into strictly signer-disjoint Colab v2 splits | [docs/ARCHITECTURE_AND_SCALABILITY.md](docs/ARCHITECTURE_AND_SCALABILITY.md) |
| **2. Model Development** | Novel `48×688` kinematics + `GroupNorm ConformerV2` + `BiGRU` + `SupConLoss` + `WeightedRandomSampler` (**90.78% → 100.00%** held-out, **97.68% ± 2.17%** 5-fold CV) and `HybridHandNetV2` (`EfficientNet-B0` + 98d geo + Modality Dropout + Aux Heads + `LetterSupConLoss` + `DynamicJZDetector`, **99.84%** test / **50.24%** OOD) | [colab/01_Train_ASL_Words_Conformer_2026-11-19.ipynb](colab/01_Train_ASL_Words_Conformer_2026-11-19.ipynb) · [colab/02_Train_ASL_Letters_Hybrid_2026-11-19.ipynb](colab/02_Train_ASL_Letters_Hybrid_2026-11-19.ipynb) |
| **3. Deployment & Optimization** | **Both Cloud** (`https://asl-live-aai3001.vercel.app/` + `Dockerfile`, `/health`, CORS) **and Local Edge** (`ORT_ENABLE_ALL` graph fusion, `max_abs_diff = 4.74e-06` parity, FP32 `3.32 / 4.39 ms` vs. INT8 `-38.5% / -72.7%` compression + live FP32/INT8 toggle, `scripts/optimize_models.py`) | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) · [models/optimization_report.json](models/optimization_report.json) |
| **4. User Interface** | Responsive minimalist white SPA across desktop/tablet/mobile with live webcam/upload inference, dismissible onboarding tips, **Demo Signs + ASL Alphabet Chart** guides, live threshold sliders, TTS transcript builder, and team annotation studio | [web/static/index.html](web/static/index.html) |
| **5. Scalability** | Live pluggable `models/packs/<pack_id>/` registry (`General ASL` v2 ↔ preserved `v1_legacy` comparison, dynamically adaptable to `N` classes/domains such as Medical ASL or SgSL) + custom-label annotation studio + 11/11 automated `pytest` checks | [docs/ARCHITECTURE_AND_SCALABILITY.md](docs/ARCHITECTURE_AND_SCALABILITY.md) · [tests/test_features_and_logic.py](tests/test_features_and_logic.py) |

---

## Datasets, Curation & Data Processing

### 1. Public Datasets Used for Training & OOD Evaluation

| Track | Dataset Source | Domain / Purpose | Link |
| :--- | :--- | :--- | :--- |
| **Words (15)** | **ASL Citizen** (Microsoft Research) | Diverse community-sourced isolated dynamic ASL word videos (selectively streamed for the 15 target words) | https://www.microsoft.com/en-us/research/project/asl-citizen/ |
| **Words (15)** | **WLASL Processed** | Word-level American Sign Language multi-signer enrichment clips | https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed |
| **Letters (`A–Z`)** | **Synthetic ASL Alphabet** (Lexset) | Clean rendered 3D handshapes across controlled camera angles & lighting (`Experiment A` source domain) | https://www.kaggle.com/datasets/lexset/synthetic-asl-alphabet |
| **Letters (`A–Z`)** | **ASL Alphabet** (Grassknoted) | Real human webcam hands across varied backgrounds (`Experiment A` target real domain + `Experiment B` production) | https://www.kaggle.com/datasets/grassknoted/asl-alphabet |
| **Letters (`A–Z`)** | **ASL Alphabet Test** (`danrasband`) *(fallback: `debashishsau`)* | Strictly held-out unseen real-signer test benchmark | https://www.kaggle.com/datasets/danrasband/asl-alphabet-test · [mirror](https://www.kaggle.com/datasets/debashishsau/aslamerican-sign-language-aplhabet-dataset) |

### 2. Data Curation, Cleaning & Feature Formatting Pipeline

* **Words Track (`src/asl_live/features.py` & `scripts/nb_words_v2.py`):**
  * **Gloss Normalization & Deduplication:** Maps variant raw gloss labels (e.g., `THANKYOU` / `THANK YOU`) onto the canonical 15-word vocabulary (`normalize_gloss`) and removes duplicate clip paths.
  * **Class Balancing:** Applies uniform per-word archive sampling (`150` clips/word) plus `WeightedRandomSampler` and inverse-sqrt class weights to eliminate v1's 2× majority skew toward `eat` and `want`.
  * **Quality Filtering & Temporal Cleaning:** Discards corrupted or short clips (`< 6` frames), caps long clips uniformly at `96` frames, filters low-visibility clips with `< 18%` MediaPipe hand-detection rate, linearly interpolates across brief landmark dropouts (`max_gap=3`), and resamples cleanly to `48` fixed frames (`WORD_SEQ_LEN`).
  * **Biomechanical Representation (`48 × 688`):** Formats each frame into shoulder-width normalized upper-body pose + dual hands, wrist-relative hand locals, `30` finger-joint angle cosines, `16` fingertip/face/inter-hand distances, presence flags, plus temporal velocity and acceleration, split strictly by `StratifiedGroupKFold` (`0` signer overlap across Train/Val/Test).
* **Letters Track (`src/asl_live/features.py` & `scripts/nb_letters_v2.py`):**
  * **Border-Safe Landmark Filtering:** Pads raw images (`18%` replicate border) before `MediaPipe HandLandmarker` inference and automatically rejects images with zero detected hands.
  * **Left/Right Canonicalization:** Unifies handedness by horizontally flipping left-hand crops and reflecting landmarks (`1.0 - x`), producing tight `1.45×` square `224 × 224` RGB (`uint8`) hand crops paired with `98-dim` scale- and translation-invariant 3D hand geometry (plus domain-randomized color, perspective, blur, and erasing augmentations during training).

### 3. Team Webcam Calibration & Annotation *(Privacy-Preserving)*

* **Privacy Note:** Raw team webcam videos and hand snapshots recorded under `calibration_data/` are **intentionally excluded from this public repository** via `.gitignore` (only `calibration_data/.gitkeep` is committed) to protect contributor privacy.
* **In-Browser Curation, Cleaning & Structured Annotation:** Using our built-in **Dataset & Annotate Studio** (`src/asl_live/calibration.py`), team contributors recorded real webcam samples under varied `lighting` (`normal`, `bright`, `low_light`, `backlit`), `background` (`plain`, `cluttered`), and `handedness` (`right`, `left`, `both`), trimmed clip start/end boundaries (`trim_start_pct` / `trim_end_pct`), removed poor takes (`DELETE /api/calibration/sample/{sample_id}`), and exported structured provenance logs (`annotations.csv` and `annotations.jsonl`) with real `signer_id` tags so Colab v2 ingested team recordings directly into signer-disjoint training splits (`3×`–`4×` train adaptation weight, strictly isolated from Test).

---

## Training Notebooks Overview (`colab/`)

| Notebook | Role & Summary |
| :--- | :--- |
| [01_Train_ASL_Words_Conformer.ipynb](colab/01_Train_ASL_Words_Conformer.ipynb) | **Words v1 (Executed Baseline — Preserved):** Initial 688-dim Kinematic Conformer (`90.78%` Top-1 / `91.04%` Macro-F1); diagnostic plots revealed `eat`/`want` class imbalance and small-split Conformer overfitting. |
| [01_Train_ASL_Words_Conformer_2026-11-19.ipynb](colab/01_Train_ASL_Words_Conformer_2026-11-19.ipynb) | **Words v2 (Active Production):** Reuses v1 Drive caches + ingests team `annotations.csv`; adds `WeightedRandomSampler`, `GroupNorm ConformerV2` + `DropPath` + warm-up EMA, **`SupConLoss`**, 6-model ablation (`100.00%` held-out), 5-fold signer-independent CV (`97.68% ± 2.17%`), and **FP32 + INT8 ONNX** export. |
| [02_Train_ASL_Letters_Hybrid.ipynb](colab/02_Train_ASL_Letters_Hybrid.ipynb) | **Letters v1 (Executed Baseline — Preserved):** Dual-branch `HybridHandNetV1` (`EfficientNet-B0` + 98-dim geometry, `99.90%` multi-source accuracy). |
| [02_Train_ASL_Letters_Hybrid_2026-11-19.ipynb](colab/02_Train_ASL_Letters_Hybrid_2026-11-19.ipynb) | **Letters v2 (Active Production):** Upgrades to `HybridHandNetV2` (**Modality Dropout + Auxiliary Heads + `LetterSupConLoss`**), domain-randomized augmentations, **Experiment A** (`Synthetic → Real` OOD `50.24%`), **Experiment B** 5-way ablation (`99.84%`), Grad-CAM + gate + UMAP analysis, and **FP32 + INT8 ONNX** export. |

---

## Retraining on Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and upload the dated v2 notebooks:
   - [01_Train_ASL_Words_Conformer_2026-11-19.ipynb](colab/01_Train_ASL_Words_Conformer_2026-11-19.ipynb)
   - [02_Train_ASL_Letters_Hybrid_2026-11-19.ipynb](colab/02_Train_ASL_Letters_Hybrid_2026-11-19.ipynb)
2. Select **Runtime → Change runtime type → GPU (`A100` / `L4`) + High-RAM**.
3. Run all cells — both v2 notebooks automatically reuse your existing v1 Google Drive feature caches if present, ingest any uploaded team `annotations.csv` calibration data, run ablations (including `SupervisedContrastiveLoss`) / 5-fold signer-independent CV / Synthetic→Real OOD evaluation, generate report figures, and download updated FP32 + INT8 export bundles (`asl_words_export_v2_2026-11-25.zip` / `asl_letters_export_v2_2026-11-25.zip`).
4. Replace `asl_words_conformer.onnx` (+ `_int8.onnx`), `word_model_config.json`, `asl_letters_hybrid.onnx` (+ `_int8.onnx`), and `letter_model_config.json` in `models/` and click **Reload Models** in the web app.

*(To regenerate the dated v2 `.ipynb` sources programmatically after modifying `scripts/nb_*_v2.py`, run `python scripts/build_notebooks.py`.)*

---

## Running Tests

```powershell
pytest -v
```
