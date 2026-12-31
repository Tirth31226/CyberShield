# CyberShield – Intelligent Phishing Detection System

**An ML-powered URL security system that detects potentially malicious phishing URLs using machine learning and advanced URL feature analysis.**

![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Machine Learning](https://img.shields.io/badge/ML-Random%20Forest-orange)
![Tests](https://img.shields.io/badge/Tests-29%20Passed-brightgreen)
![Version](https://img.shields.io/badge/Model-V2-blueviolet)

## Overview

CyberShield is an intelligent phishing detection system designed to analyze URLs and classify them as legitimate or potentially malicious.

The system uses a trained Random Forest machine learning model with 24 numerical URL features to identify suspicious URL characteristics and estimate phishing probability.

It combines machine learning, backend API development, URL validation, security controls, and an interactive web dashboard.

## Key Features

- Machine learning-based URL classification.
- 24 engineered URL features.
- Phishing probability estimation.
- Confidence score calculation.
- Interactive security dashboard.
- URL scanning and scan history.
- REST API powered by FastAPI.
- Input validation and malformed URL rejection.
- API rate limiting.
- HTTP security headers.
- Automated testing with Pytest.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Machine Learning | Scikit-learn, Random Forest |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| API Testing | Pytest, FastAPI TestClient |
| Model Storage | Joblib, Git LFS |
| Development | VS Code, PowerShell |

## Machine Learning

### Model Architecture

CyberShield uses a Random Forest classifier trained on URL-based numerical features.

**Active model:**
- Algorithm: Random Forest
- Model version: 2.0-candidate
- Number of features: 24
- Number of estimators: 200
- Classification threshold: 0.5
- Class balancing: Balanced class weights

### Feature Engineering

The original model uses 22 URL features.

Two additional features were introduced in V2:

1. `subdomain_length`
2. `subdomain_entropy`

These features capture additional characteristics of URL subdomains.

### Model Evaluation

The V2 candidate achieved the following validation results:

| Metric | V2 Result |
|---|---:|
| Accuracy | 97.76% |
| Precision | 89.80% |
| Recall | 95.24% |
| F1 Score | 92.44% |
| ROC-AUC | 99.40% |

**Validation confusion matrix:**

| | Predicted Legitimate | Predicted Phishing |
|---|---:|---:|
| Actual Legitimate | 19,368 | 359 |
| Actual Phishing | 158 | 3,160 |

These are validation results, not a guarantee of real-world detection performance. The previously inspected outer test partition was excluded from V2 feature selection and training.

## Dataset

The project uses the URL-Phish Mendeley Version 2 dataset.

Processed dataset:
- Total records: 115,230
- Legitimate URLs: 98,640
- Phishing URLs: 16,590
- Original features: 22

Domain-grouped stratified splitting was used to reduce domain leakage between training and validation data.

## System Architecture

```text
                 USER
                   |
                   v
          CYBERSHIELD WEB UI
                   |
                   v
             FASTAPI BACKEND
                   |
                   v
            URL VALIDATION
                   |
                   v
         FEATURE EXTRACTION
             (24 FEATURES)
                   |
                   v
          RANDOM FOREST V2
                   |
                   v
          CLASSIFICATION
                   |
          +--------+--------+
          |                 |
          v                 v
       LEGITIMATE        PHISHING
          |                 |
          +--------+--------+
                   |
                   v
          RESULTS DASHBOARD
```


## 📸 Application Screenshots

## 🎥 Project Demonstration

Watch CyberShield in action:

[![CyberShield Demo](docs/screenshots/dashboard.jpg)](https://youtu.be/qWm3cu3i7nU)

▶️ [Watch the Full Demo on YouTube](https://youtu.be/qWm3cu3i7nU)

### Security Dashboard

![CyberShield Dashboard](docs/screenshots/dashboard.jpg)

### URL Security Scanner

![CyberShield URL Scanner](docs/screenshots/url-scanner.jpg)

### Detection Results

![CyberShield Detection Results](docs/screenshots/legitimate-result.jpg)

### Scan History

![CyberShield Scan History](docs/screenshots/scan-history.jpg)

## Project Structure

```text
CyberShield/
│
├── backend/
│   ├── main.py
│   └── main_v1_backup.py
│
├── frontend/
│   ├── index.html
│   ├── assets/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
│
├── dataset/
│   ├── raw/
│   │   └── Dataset.csv
│   └── processed/
│       └── cleaned_dataset.csv
│
├── ml/
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── experiment_features.py
│   ├── ablation_experiment.py
│   ├── threshold_optimization.py
│   ├── train_model_v2_candidate.py
│   └── phishing_model_v2_candidate.pkl
│
├── tests/
│   ├── test_api.py
│   ├── test_api_edge_cases.py
│   ├── test_rate_limit.py
│   ├── test_security.py
│   ├── validate_url_flags.py
│   └── validate_all_features.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/Tirth31226/CyberShield.git
cd CyberShield
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 3. Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Download the Machine Learning Model

CyberShield uses Git LFS to manage its trained machine learning model.

Install Git LFS if it is not already installed:

```powershell
git lfs install
git lfs pull
```

Ensure the model file is available:

`ml/phishing_model_v2_candidate.pkl`

### 6. Start the Backend

Open the first PowerShell terminal in the project root directory.

Activate the virtual environment and run:

```powershell
python -m uvicorn backend.main:app --reload
```

Backend URL:

`http://127.0.0.1:8000`

API Documentation:

`http://127.0.0.1:8000/docs`

### 7. Start the Frontend

Open a second PowerShell terminal in the project root directory.

Run:

```powershell
python -m http.server 5500
```

Frontend URL:

`http://127.0.0.1:5500/frontend/`

### 8. Access CyberShield

Open the frontend in your browser:

**http://127.0.0.1:5500/frontend/**

Both backend and frontend servers must remain running while using the application.

## API Documentation

### Health Check

**Endpoint:** `GET /health`

Example response:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "Random Forest",
  "model_version": "2.0-candidate",
  "feature_count": 24,
  "threshold": 0.5
}
```

### URL Prediction

**Endpoint:** `POST /predict`

Example request:

```json
{
  "url": "https://www.google.com"
}
```

Example response:

```json
{
  "success": true,
  "url": "https://www.google.com",
  "prediction": "Legitimate",
  "label": 0,
  "phishing_probability": 0.000837,
  "confidence": 0.999163,
  "threshold": 0.5,
  "model": "Random Forest",
  "model_version": "2.0-candidate",
  "feature_count": 24
}
```

## Security Implementation

CyberShield includes several backend security measures:

- HTTP and HTTPS scheme validation.
- Malformed URL and port validation.
- Rejection of unsupported URL schemes.
- Input length restrictions.
- Rejection of whitespace and control characters.
- Rejection of unexpected JSON fields.
- API rate limiting.
- CORS origin restrictions.
- Security response headers.
- Generic internal server error responses.

**Important:** CyberShield is a URL classification tool, not a guarantee that a website is safe. Users should avoid entering credentials or sensitive information on suspicious websites.

## Automated Testing

The project uses Pytest to validate backend functionality and security.

Run:

```powershell
python -m pytest tests/ -v
```

Latest verified results:

- Total tests: 29
- Passed: 29
- Failed: 0

## Limitations

- Model predictions depend on the quality and representativeness of the training dataset.
- Previously unseen phishing techniques may not be detected.
- A legitimate classification does not guarantee website safety.
- Real-world deployment requires ongoing monitoring, retraining, and security assessment.

## Future Scope

- Real-time threat intelligence integration.
- Expanded phishing datasets.
- Additional model comparison and optimization.
- Domain reputation analysis.
- Browser extension integration.
- Cloud deployment.
- Continuous model monitoring.

## Author

**Tirth Gediya**

B.Tech – Computer Science and Engineering

Marwadi University, Rajkot, Gujarat

- GitHub: https://github.com/Tirth31226
- LinkedIn: https://www.linkedin.com/in/tirth-gediya-327019368/

---

*CyberShield – Building a safer digital environment through intelligent URL security.*

## Dataset Attribution

This project uses the URL-Phish: A Feature-Engineered Dataset for Phishing Detection (Version 2) dataset.

**Original authors:** Linh Dam Minh and Hung Tran Cong

**Source:** https://data.mendeley.com/datasets/65z9twcx3r/2

**DOI:** https://doi.org/10.17632/65z9twcx3r.2

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The original dataset was cleaned and processed for this project. The processed dataset contains 115,230 records.

The original dataset is credited to its authors. Modifications and preprocessing performed for this project are separate from the original work.
