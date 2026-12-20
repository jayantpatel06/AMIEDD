# AMIEDD — Step-by-Step Setup Guide (For Zip Users)

Follow these steps **one by one** after downloading and extracting the **AMIEDD** `.zip` archive to start from scratch.

> **What is already inside the zip:** Source code (`src/`, `scripts/`, `tests/`), FastAPI backend (`server.py`), pre-built React frontend (`frontend/dist/` — **no Node.js needed**), 3 sample chest X-rays (`frontend/public/samples/`), and calibration config (`configs/calibration.json`).
> **What is NOT inside the zip:** Trained model weights (`checkpoints/`) and the Kaggle Chest X-Ray dataset (`data/chest_xray/`).

---

## Step 1 — Unzip & Open Terminal in the Project Folder

1. Extract the `.zip` file anywhere on your machine.
2. Open a terminal (PowerShell / Command Prompt / Terminal) inside the extracted `AMIEDD` folder:
   ```bash
   cd AMIEDD
   ```

---

## Step 2 — Create a Python Environment & Install Dependencies (`Python >= 3.10`)

Create a virtual environment and install all required Python packages:

```bash
python -m venv venv
```

Activate the environment:
- **Windows (PowerShell / CMD):**
  ```powershell
  venv\Scripts\activate
  ```
- **Linux / macOS:**
  ```bash
  source venv/bin/activate
  ```

Install the project in editable mode:
```bash
pip install -e .
```

---

## Step 3 — Verify Installation (Run Tests)

Run the unit and end-to-end test suite to confirm your Python environment is working (this uses built-in procedural phantoms and needs **no checkpoints** and **no dataset**):

```bash
python -m pytest tests/ -v
```

You should see **`15 passed`**.

---

## Step 4 — Get Model Checkpoints (`checkpoints/`)

Choose **either** **Option A** (download pretrained weights — fastest) **or** **Option B** (train from scratch).

### Option A — Download Pretrained Checkpoints from Google Drive *(Recommended)*

1. Download the `checkpoints` folder from Google Drive:
   - **Google Drive Link:** **[Download Checkpoints Folder](https://drive.google.com/drive/folders/1qzjl2FQtGvn7w_wtZx_z5Yb9rZosYDVZ?usp=sharing)**
2. Place the downloaded files inside `AMIEDD/checkpoints/` with this exact structure:
   ```text
   AMIEDD/
   └── checkpoints/
       ├── detector/
       │   └── best_detector.pth
       ├── enhancer/
       │   └── best_enhancer.pth
       └── disease_models/
           ├── efficientnet_b0.pth
           ├── densenet121.pth
           └── resnet50.pth
   ```
3. Once these 5 `.pth` files are in place, **skip to Step 6** to launch the web app (the Kaggle dataset in Step 5 is **not** needed to run the web UI).

### Option B — Train Your Own Checkpoints from Scratch *(Skip if you did Option A)*

If you want to train all models yourself instead of downloading from Google Drive:
1. First complete **Step 5** below to download the Kaggle dataset into `data/chest_xray/`.
2. Train Model 1 (Degradation Detector) and Model 2 (FiLM Adaptive U-Net):
   ```bash
   python scripts/run_full_pipeline.py --mode all
   ```
   *(For a quick smoke test on fewer epochs, run `python scripts/run_full_pipeline.py --mode all --quick_run`.)*
3. Fine-tune and calibrate Model 3 (3-Radiologist Consensus Ensemble):
   ```bash
   python scripts/finetune_classifiers.py
   ```
4. Proceed to **Step 6**.

---

## Step 5 — Download the Kaggle Dataset *(Only Needed for Training from Scratch or Full 624-Scan Benchmark)*

The web app comes with 3 real sample X-rays in `frontend/public/samples/`, so **you only need this step if you are training from scratch (Step 4 Option B) or running `scripts/run_step3_eval.py`**.

- **Kaggle Dataset Page:** **https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia**

### Option 1 — Manual Download from Browser
1. Download and extract the dataset zip from the Kaggle link above.
2. Move `train/`, `val/`, and `test/` directly under `AMIEDD/data/chest_xray/`:
   ```text
   AMIEDD/
   └── data/
       └── chest_xray/
           ├── train/
           │   ├── NORMAL/
           │   └── PNEUMONIA/
           ├── val/
           │   ├── NORMAL/
           │   └── PNEUMONIA/
           └── test/
               ├── NORMAL/
               └── PNEUMONIA/
   ```
   *(If extracting produces a nested `data/chest_xray/chest_xray/train/` folder, move `train/`, `val/`, and `test/` up one level into `data/chest_xray/`.)*

### Option 2 — Automatic Download via Kaggle CLI
1. Install the Kaggle CLI:
   ```bash
   pip install kaggle
   ```
2. On Kaggle, go to **Account → Settings → API → Create New Token** to download `kaggle.json`, and place it at:
   - **Windows:** `%USERPROFILE%\.kaggle\kaggle.json`
   - **Linux / macOS:** `~/.kaggle/kaggle.json`
3. Run the dataset downloader from inside `AMIEDD`:
   ```bash
   python -c "from src.data.download_kaggle import setup_kaggle_dataset; setup_kaggle_dataset('data/chest_xray')"
   ```

### Option 3 — Procedural Phantoms *(No Kaggle Account Needed — Smoke Testing Only)*
```bash
python -c "from src.data.download_kaggle import generate_synthetic_samples; generate_synthetic_samples('data/chest_xray')"
```

---

## Step 6 — Start the Web Application

Make sure your virtual environment is still activated, then start the FastAPI server (serves the pre-built React UI from `frontend/dist/`):

```bash
python server.py
```

1. Wait until the terminal prints:
   `[API Server] All models (Detector + Enhancer + 3-Model Radiologist Panel) ready!`
2. Open your browser to **http://localhost:8000**.
3. Go to **Testing Studio**, pick one of the 3 bundled chest X-rays (or upload your own `.png` / `.jpg`), adjust the degradation sliders, and click **Send to AI Pipeline**.

*(Optional health check in another terminal: `curl http://localhost:8000/api/health` should show `"models_ready": true`.)*

---

## Step 7 — Optional: CLI Demo, Full Benchmark & Frontend Rebuild

- **Run single-image 5-panel visual comparison** (works without Kaggle dataset using a bundled sample X-ray):
  ```bash
  python scripts/demo_single_image.py --image frontend/public/samples/bacterial_pneumonia.jpeg --noise 0.6 --blur 0.5 --contrast 0.3 --compression 0.4
  ```
- **Run full 624-scan benchmark evaluation** (requires `data/chest_xray/` from Step 5):
  ```bash
  python scripts/run_step3_eval.py
  ```
- **Rebuild or edit the React frontend** *(only needed if you modify files in `frontend/src/`; requires `Node.js >= 20.19` or `>= 22.12`)*:
  ```bash
  cd frontend
  npm install
  npm run build
  cd ..
  ```
