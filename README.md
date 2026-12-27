# KrishiSahayak — Integrated Smart Assistance Portal for Farmers (Madhya Pradesh)

> **Dual-Model Machine Learning & Computer Vision Agri-Portal** covering **all 55 districts of Madhya Pradesh** across **7 agro-climatic zones**, featuring a farmer-friendly **English / हिंदी / Hinglish** UI, interactive **Kisan Mitra** voice guide, **13-algorithm Crop Recommendation Arena**, **Depthwise Separable Leaf Doctor CNN**, **Live Weather**, and **MP e-Mandi Bhav** analytics.

---

## Key Features

- **55 MP Districts & 7 Agro-Climatic Zones**: Calibrated soil baselines, seasonal weather alerts, and mandi benchmarks across Madhya Pradesh.
- **Farmer-First Trilingual UX (`English` / `हिंदी` / `Hinglish`)**: Visual soil tiles, Bigha/Hectare chips, low-cognitive-load workflow, and animated **Kisan Mitra** interactive voice assistant.
- **3-Mode Soil Input + Strict Quarantine Gate (`HTTP 422`)**:
  1. **Soil Health Card (SHC) OCR Photo Upload** (with regex/fuzzy fallback parser)
  2. **Manual NPK & pH Entry**
  3. **"I Don't Have a Soil Card" Easy Mode** (district soil baseline estimation)
  - Rejects out-of-range pH (`< 3.0` or `> 10.0`), negative NPK, or invalid plot area and logs anomalies in SQLite `quarantine_logs`.
- **Multi-Model AI Crop Recommendation & XAI**:
  - Evaluates **13 ML algorithms** (Soft-Voting Meta-Ensemble, Random Forest, Extra Trees, XGBoost, LightGBM, Gradient Boosting, HistGradientBoosting, SVM, MLP, Gaussian Naive Bayes, Logistic Regression, KNN, Decision Tree) across **5,350 unified Global + MP rows (25 crops)**.
  - Returns Top-3 primary crops, diverse regional/global crops, **SHAP-style feature contributions**, and a **Smart NPK Fertilizer Dosage Calculator** (exact Urea, DAP, and MOP bag counts).
- **Multi-Crop Leaf Disease Detection ("Leaf Doctor")**:
  - Lightweight **MobileNetV3-inspired Depthwise Separable CNN (`SeparableConv2D`)** supporting 8 crops (`Soybean`, `Wheat`, `Maize`, `Rice`, `Chickpea`, `Mustard`, `Pigeon Pea`, `Cotton`).
  - Strict file validation (`HTTP 400` on invalid/empty files) and **Confidence Threshold Gate (`tau = 0.60`)** to prompt a clearer photo on blurry uploads.
- **Stage-Wise Advisory, Yield Forecast, Live Weather & e-Mandi Bhav**:
  - Germination-to-harvest checklist, quintal/revenue estimation, district weather forecast, mandi-wise price board, cross-mandi comparison, and 7-day price trend analytics.
- **SQLite 3 Persistence**: Local database (`krishisahayak_backend/krishisahayak.db`) storing users, soil profiles, predictions, quarantine logs, disease predictions, and harvest feedback.

---

## Tech Stack

- **Frontend**: HTML5, Tailwind CSS, Vanilla ES6+ JavaScript ([`krishisahayak/Frontent/`](krishisahayak/Frontent/))
- **Backend**: Python, FastAPI, Uvicorn, Pydantic ([`krishisahayak_backend/backend/`](krishisahayak_backend/backend/))
- **Machine Learning & Vision**: Scikit-learn, XGBoost, LightGBM, TensorFlow/Keras, Pillow, Joblib
- **Database**: SQLite 3 (`krishisahayak.db`)
- **Testing**: Pytest (`21/21` automated validation, quarantine, ML/CNN, latency, and API tests)

---

## Quick Start (Run Locally in 3 Steps)

### 1. Clone the Repository
```bash
git clone https://github.com/rahuldhakadanalyst/KrishiSahayak-MP-AgriPortal.git
cd KrishiSahayak-MP-AgriPortal/krishisahayak_backend
```

### 2. Install Python Dependencies
> Requires Python 3.10+ (tested on Python 3.14).

```bash
pip install -r requirements.txt
```

### 3. Start the Full-Stack Server
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser. FastAPI serves both the REST API (`/api/...`) and the frontend (`/`).

### Demo Login Credentials
| Role | Identifier | Password |
| :--- | :--- | :--- |
| **Farmer (1-Click Demo)** | `9876543210` | `farmer123` |
| **Farmer (Email)** | `ramesh@krishi.in` | `kisan123` |
| **Admin** | `admin@krishi.in` | `admin123` |

---

## Run Automated Tests

```bash
cd krishisahayak_backend
pytest -v tests/test_validation_suite.py
```

---

## Optional: Retrain Models from Scratch

Pre-trained compressed model bundles are already included in `krishisahayak_backend/saved_models/`, so the portal runs immediately after cloning. To retrain models locally:

```bash
cd krishisahayak_backend
python ml_training/generate_and_train_rf.py
python ml_training/train_all_crop_models.py
python ml_training/build_cnn_model.py
```

To re-download raw global datasets (`data/raw/`, excluded from Git due to >1.6 GB size), run:
```bash
python ml_training/download_and_prepare_data.py
```

---

## Project Structure

```text
├── krishisahayak/
│   ├── Frontent/                    # Responsive Trilingual Farmer & Admin UI (index.html, app.js, styles.css)
│   ├── KrishiSahayak_Final_Report.pdf
│   ├── KrishiSahayak_Final_Report.docx
│   └── KrishiSahayak_Poster.pdf
├── krishisahayak_backend/
│   ├── backend/                     # FastAPI app (main.py), SQLite (database.py), Gates (validation.py), ML (ml_service.py), MP data (regional_data.py)
│   ├── datasets/                    # Cleaned CSVs (mp_crop_dataset.csv, Crop_recommendation.csv, unified_crop_dataset.csv)
│   ├── ml_training/                 # Training & dataset scripts
│   ├── saved_models/                # Pre-trained ML (.pkl), CNN (.keras), and benchmark JSON artifacts
│   ├── tests/                       # Pytest validation suite (21 tests)
│   ├── krishisahayak.db             # Seeded SQLite database
│   └── requirements.txt
├── data/processed/                  # Cleaned tabular splits for training & ablation
├── Documents/                       # Project synopsis, research paper, and patent draft
├── UPGRADE_BENCHMARK_REPORT.md      # Detailed ML/Vision benchmarks & architecture documentation
├── .gitignore
└── README.md
```

---

## Team & Academic Credit

**B.Tech Computer Science & Engineering Minor Project (July–Dec 2026)**  
**Acropolis Institute of Technology & Research, Indore** (Affiliated to RGPV, Bhopal)

- **Team Members**: Rahul Dhakad (`0827CS241202`), Rishikesh Prajapat (`0827CS241218`), Rajvardhan Singh Kushwah (`0827CS241206`), Ritik Thakur (`0827CS241220`)
- **Project Guides**: Prof. Narendra Pal Singh Rathore & Prof. Priyanka Jangde
