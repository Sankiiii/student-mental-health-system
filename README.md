# Campus MindCare — Early Mental Health Detection & Support System

A six-layer Python web application and hybrid Machine Learning + Fuzzy Logic system designed to detect early academic and emotional distress among university students using a 48-question screening instrument.

Built in pure Python (Flask, NumPy, SciPy, scikit-learn, SQLite) with zero external CDN dependencies so it runs smoothly offline on **Windows, macOS, and Linux**.

---

## System Architecture (6 Layers)

1. **Layer 1 — User Interface (`templates/`, `static/`)**
   - **Student Portal:** Account registration, informed consent, 48-question Likert screening matrix, visual Output Graphs, personalized intervention plan, and longitudinal score tracking.
   - **Counselor Dashboard:** Risk-prioritized triage queue, live Safety Rule Engine alert banner, detailed case explainability view, human review notes, and follow-up tracking.
2. **Layer 2 — Secure Data Collection & Scoring (`core/questionnaire.py`, `data/questionnaire_48.json`)**
   - 48 declarative statements grouped into **6 Domains (A–F)**:
     - **Domain A:** Stress & Anxiety (Emotional Status)
     - **Domain B:** Sleep Disorder (Resting & Sleep Nature)
     - **Domain C:** Social Connectedness & Belonging
     - **Domain D:** Depression
     - **Domain E:** Current Physical State (Physical Well-Being)
     - **Domain F:** Areas of Distress & Academic Impact
   - **Uniform 0–4 Scoring Scale:** `Never = 0`, `Rarely = 1`, `Occasionally = 2`, `Often = 3`, `Always = 4`.
   - **Automatic Reverse Scoring:** Positive statements (9 items across Domains A–F) are automatically reverse-scored using `4 - raw_score`.
   - **Domain-Wise Classification:** Each domain's final score (0–100%) is classified into **Low (0–25%)**, **Moderate (25–50%)**, **High (50–75%)**, or **Very High (75–100%)**, and passed along with the reverse-scored item vector into the AI engines.
   - Enforces informed consent, mandatory safety screening statements, and safe within-domain mean imputation for isolated missing non-safety answers.
3. **Layer 3 — Assessment & AI Engine (`core/`)**
   - **Mamdani Fuzzy Inference System (`core/mamdani_fuzzy.py`):** Uses 4 Gaussian membership functions (*Low / Moderate / High / Very High*) per domain, a 26-rule interpretable `IF-THEN` rule base with automated structural & coverage validation, `min/max` Mamdani implication, and centroid defuzzification.
   - **Gaussian RBF Kernel & Hilbert Space Distance + ML (`core/kernel_hilbert.py`):** Combines the 48 reverse-scored items with the 6 final domain scores (54 features) to compute Gaussian Radial Basis Function kernel similarity $K(x, y) = \exp(-\gamma \|x - y\|^2)$ and Reproducing Kernel Hilbert Space (RKHS) distance $d_{\mathcal{H}}(x, y) = \sqrt{2(1 - K(x, y))}$ to each risk-tier centroid, paired with a 5-fold cross-validated **RBF-Kernel SVM** (benchmarked against Random Forest and Logistic Regression).
   - **Deterministic Safety Rule Engine (`core/safety_rules.py`):** Classifies urgent risk checks into `CLASS_A_CRITICAL`, `CLASS_B_HIGH_PRIORITY`, and `CLASS_C_MONITORING` with a strict upward safety override and automated alert trigger.
   - **Explainability Module (`core/explainability.py`):** Reports fired Mamdani rules, ranked subscale profiles, Hilbert Space distances, and top elevated questionnaire items.
4. **Layer 4 — Risk Stratification & Decision Support (`core/assessment_engine.py`)**
   - Stratifies each screening into four tiers: **Lower Concern**, **Needs Further Assessment**, **High Concern**, and **Urgent Safety Concern**, accompanied by interactive offline SVG Output Graphs.
5. **Layer 5 — Intervention & Referral (`core/interventions.py`)**
   - Provides tiered stress-release methods, meditation, physical exercise routines, non-stigmatizing psychoeducation, self-help guides, professional referral guidance, and 24/7 crisis contacts (Tele-MANAS 14416, KIRAN 1800-599-0019).
6. **Layer 6 — Monitoring & Governance (`backend/database.py`, `templates/governance.html`)**
   - Shared SQLite backend, role-based authentication (`student` / `counselor`), longitudinal follow-up & outcome tracking, model validation metrics, and immutable audit logs.

---

## Project Structure

```text
student-mental-health-system/
├── app.py                      # Main Flask application & REST API entrypoint
├── config.py                   # Cross-platform paths and configuration
├── requirements.txt            # Python package dependencies
├── run_windows.bat             # One-click Windows setup & launcher
├── run_mac_linux.sh            # One-click macOS / Linux setup & launcher
├── README.md                   # Documentation and cross-platform run guide
├── backend/
│   ├── auth.py                 # Role-based access control decorators
│   └── database.py             # SQLite schema, CRUD, safety alerts, follow-ups, audit logs
├── core/
│   ├── questionnaire.py        # Layer 2: 48-item loader, validation & missing-value handling
│   ├── mamdani_fuzzy.py        # Layer 3a: Gaussian Mamdani FIS + rule validation
│   ├── kernel_hilbert.py       # Layer 3b: Gaussian RBF kernel, Hilbert distance & ML models
│   ├── safety_rules.py         # Layer 3c: Safety rule engine & rule classification
│   ├── explainability.py       # Layer 3d: Factor and rule explainability builder
│   ├── assessment_engine.py    # Layer 3-4: End-to-end assessment & risk stratification
│   └── interventions.py        # Layer 5: Tiered interventions and referral plans
├── data/
│   ├── questionnaire_48.json   # Editable 48-question survey definition
│   ├── generate_dataset.py     # Reproducible 600-student dataset generator
│   └── student_survey_600.csv  # Training & validation survey dataset
├── docs/
│   └── screenshots/            # Desktop screenshots of all 11 application views
├── static/
│   ├── css/style.css           # Clean institutional stylesheet
│   └── js/charts.js            # Offline SVG charts (Radar, Fuzzy curve, Hilbert bars, Trend)
├── templates/                  # Student Portal, Counselor Dashboard, and Governance pages
└── tests/
    └── test_pipeline.py        # Automated unit & integration tests across all 6 layers
```

---

## Requirements

- **Python 3.9 or higher** (tested on Python 3.9–3.13)
- Works on **Windows 10/11**, **macOS**, and **Linux**
- Internet connection is needed **only once** to install Python packages from `requirements.txt`. After that, the application runs completely offline.

---

## How to Run on Windows (Including After Copying to Another PC)

> **Important when moving this project from macOS/Linux to Windows (or between PCs):**
> Do **not** copy the `.venv` folder across operating systems. Delete `.venv` if present before zipping/copying, then let the target PC create its own clean virtual environment using the steps below.

### Method 1 — One-Click Launcher (Easiest on Windows)
1. Install **Python 3.9+** from [python.org](https://www.python.org/downloads/) (check **"Add Python to PATH"** during setup).
2. Extract/open the `student-mental-health-system` folder.
3. Double-click **`run_windows.bat`**.
   - On the first run, it creates `.venv`, installs dependencies, trains/loads the RBF-SVM model, seeds the local SQLite database, and opens `http://127.0.0.1:5000` in your browser automatically.

### Method 2 — Manual Run via Windows Command Prompt (`cmd`)
```cmd
cd path\to\student-mental-health-system
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Then open your browser and visit: **http://127.0.0.1:5000**

### Method 3 — Manual Run via Windows PowerShell
```powershell
cd path\to\student-mental-health-system
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```
*(If PowerShell blocks script activation, run `.\.venv\Scripts\python.exe app.py` directly without activating.)*

---

## How to Run on macOS or Linux

### Method 1 — Launcher Script
```bash
cd /path/to/student-mental-health-system
chmod +x run_mac_linux.sh
./run_mac_linux.sh
```

### Method 2 — Manual Terminal Commands
```bash
cd /path/to/student-mental-health-system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open your browser and visit: **http://127.0.0.1:5000**

*(Note for macOS users: if macOS AirPlay Receiver uses port 5000, run with `SMHS_PORT=5050 ./run_mac_linux.sh` and open **http://127.0.0.1:5050**.)*

---

## Full Walkthrough Video & Application Screenshots

- **Full Module-by-Module Walkthrough Video (1440x900, H.264 MP4, ~2 min):** [`docs/Campus_MindCare_Walkthrough.mp4`](docs/Campus_MindCare_Walkthrough.mp4)

### 1. Public Overview & Authentication
**Overview Page (`/`)** — 6-layer architecture summary, validated Mamdani rule count, RBF-SVM cross-validated AUC, and demo credentials:
![Overview Page](docs/screenshots/01_overview.png)

**Sign In (`/login`)** — Shared role-based authentication for students and campus counselors:
![Sign In Page](docs/screenshots/02_login.png)

**Student Registration (`/register`)** — Confidential account creation with department and semester details:
![Student Registration Page](docs/screenshots/03_register.png)

---

### 2. Student Portal (Layers 1, 2, 4 & 5)
**Longitudinal Screening History (`/student/history`)** — Tracks composite distress changes across multiple check-ins over the semester:
![Student History](docs/screenshots/04_student_history.png)

**Layer 2 — Informed Consent & Confidentiality Notice (`/student/consent`)** — Required disclosure before opening the 48-question screening:
![Informed Consent](docs/screenshots/05_student_consent.png)

**Layer 2 — 48-Question Likert Screening Matrix (`/student/assessment`)** — Six research subscales with sticky progress bar and missing-answer handling:
![48-Question Assessment](docs/screenshots/06_student_assessment.png)

**Layers 4 & 5 — Screening Summary, Output Graphs & Support Plan (`/student/result/1`)** — Six-subscale radar chart, Mamdani fuzzy centroid defuzzification curve, explainability factors, and personalized stress-release/psychoeducation plan:
![Student Screening Result](docs/screenshots/07_student_result.png)

**Urgent Safety Concern Escalation View (`/student/result/4`)** — Immediate 24/7 crisis support banner (Tele-MANAS, KIRAN, Campus Wellness Desk) triggered by the Safety Rule Engine:
![Urgent Safety Concern Result](docs/screenshots/08_student_urgent_result.png)

---

### 3. Counselor Dashboard & Governance (Layers 1, 3, 5 & 6)
**Counselor Triage Dashboard (`/counselor/dashboard`)** — Active Safety Rule Engine alerts pinned at top, risk-tier KPIs, and prioritized triage queue:
![Counselor Triage Dashboard](docs/screenshots/09_counselor_dashboard.png)

**Detailed Case Review (`/counselor/case/4`)** — Subscale radar chart, Mamdani fuzzy output curve, Gaussian RBF Kernel & Hilbert Space distance ($d_{\mathcal{H}}$) table and chart, fired Mamdani rules, human review notes, and follow-up scheduler:
![Counselor Case Review](docs/screenshots/10_counselor_case_review.png)

**Layer 6 — Monitoring, Model Validation & Governance (`/counselor/governance`)** — Mamdani rule validation status, 5-fold CV classifier benchmarks, RBF-SVM confusion matrix, pairwise Hilbert Space centroid separation matrix, top predictive features, and immutable audit logs:
![Governance and Model Validation](docs/screenshots/11_governance_validation.png)

---

## Demo Accounts (Pre-Seeded on First Run)

| Role | Username | Password | Included Demo Data |
| :--- | :--- | :--- | :--- |
| **Counselor** | `counselor` | `counselor123` | Triage queue, active safety alert, follow-ups, governance panel |
| **Student** | `student1` | `student123` | MCA Sem 2 — two longitudinal check-ins showing improvement |
| **Student** | `student2` | `student123` | B.Tech CSE Sem 4 — High Concern profile |
| **Student** | `student3` | `student123` | MBA Sem 2 — Urgent Safety Concern (alert triggered) |
| **Student** | `student4` | `student123` | MCA Sem 2 — Sub-threshold / Needs Further Assessment |

You can also click **Student Register** to create any new student account and submit a fresh 48-question screening.

---

## Customizing With Your Own Questionnaire or Survey Data

1. **Edit the 48 questions:** Update the text or subscale labels inside `data/questionnaire_48.json` while keeping item IDs `Q01`–`Q48` and marking urgent safety items with `"is_safety": true`.
2. **Retrain with your real collected student responses:** Replace `data/student_survey_600.csv` with your CSV using columns `student_code, department, semester, Q01..Q48, risk_tier`, delete `models/risk_model.joblib`, and restart `python app.py` (the system automatically retrains and updates the 5-fold cross-validation report).

---

## Running Automated Tests

To verify all 6 layers (validation, Mamdani Fuzzy rules, Gaussian RBF kernel & Hilbert Space distance, Safety Rule overrides, database persistence, and Flask routes):

**macOS / Linux:**
```bash
.venv/bin/python -m unittest discover -s tests -v
```

**Windows:**
```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## REST API Endpoints

- `GET /api/health` — Backend health check
- `GET /api/questionnaire` — Returns the 48-question JSON schema
- `GET /api/model/metrics` — Returns Mamdani rule validation and 5-fold CV ML/RKHS metrics
- `POST /api/assess` — Accepts a JSON payload `{ "Q01": 2, ..., "Q48": 0 }` and returns the full Layer 3–5 evaluation JSON
