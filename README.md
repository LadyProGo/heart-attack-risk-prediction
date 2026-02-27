# Heart Attack Risk Prediction: End-to-End Machine Learning System

## Project Overview

This project implements a complete end-to-end machine learning system for predicting heart attack risk using patient data such as age, lifestyle habits, health indicators, and blood test results. It demonstrates the full lifecycle:

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Correlation analysis
- Model training and evaluation
- Model selection and threshold tuning
- Separation of training and inference layers
- API development with FastAPI
- Containerization using Docker

The final result is a production-ready inference service that runs independently inside a Docker container.

---

# Problem Context

Cardiovascular diseases remain one of the leading causes of mortality worldwide. Early identification of high-risk individuals can support preventive medical decisions.

The objective of this project was to build a binary classification model that predicts heart attack risk based on structured clinical and lifestyle indicators.

This system is designed as a clinical decision-support prototype and not as a replacement for medical diagnosis.

---

# Dataset Description

The dataset includes structured patient-level features grouped into:

- Demographic variables (age, gender, income)
- Biochemical markers (cholesterol, triglycerides, blood sugar)
- Vital signs (heart rate, systolic/diastolic blood pressure)
- Lifestyle indicators (smoking, alcohol consumption, exercise frequency, sedentary hours)
- Health history flags (diabetes, family history, obesity)

Important note: The dataset is fully anonymized, and numerical features were originally provided in normalized format within the range [0,1]. Raw data redistribution is not permitted.

---

## Data Preprocessing, EDA & Correlation Analysis

The following steps were performed:

- Data cleaning (removal of unnecessary columns, standardization of column names, handling duplicates and missing values, data type corrections)
- Analysis of numerical features
- Analysis of categorical and binary features
- Correlation analysis using φ_k to assess feature relationships
- Evaluation of feature-target relationships
- Assessment of class imbalance

### Key Findings

- The target variable in the training set was moderately imbalanced (approximately 2:1).
- Individual features showed relatively weak predictive power, indicating the need for nonlinear ensemble models capable of capturing feature interactions.

---

## Modeling Strategy

### Data Preparation

Before model training, the dataset was carefully prepared to ensure consistency, robustness, and prevention of data leakage.

The following steps were performed:

- Removal of features with potential target leakage (`troponin`, `ck_mb`, `previous_heart_problems`)
- Treatment of rare zero values in medical measurements (`cholesterol`, `bmi`, `triglycerides`, `blood_sugar`, `ck_mb`, `troponin`) as missing values
- Alignment of the `heart_rate` feature scale between training and test sets
- Encoding of ordinal discrete features (`stress_level`, `physical_activity_days_per_week`) as categorical variables
- Preservation of binary features as numerical flags (0/1)
- Handling of missing categorical values in the test set (about 3%)
- Addressing class imbalance using `class_weight='balanced'` and resampling techniques (including SMOTE during training)

All transformations were implemented in a structured and reproducible pipeline with strict separation between training and inference stages.

---

### Model Selection & Evaluation

Three models were selected for comparison:

- **RandomForest** - robust ensemble baseline resistant to noise and nonlinear effects
- **LightGBM** - gradient boosting model capable of capturing complex interactions efficiently
- **CatBoost** - boosting model with strong categorical handling and regularization

Given the medical context, evaluation focused on metrics sensitive to risk detection:

- Recall (Sensitivity)
- Precision
- F1-score
- F2-score (recall-weighted)
- ROC-AUC

This multi-metric evaluation allowed assessment from different perspectives: maximizing high-risk detection while controlling excessive false positives.

---

### Baseline Results

All models achieved extremely high recall (almost 100%), meaning almost no high-risk patients were missed. However, precision remained low (0.36-0.37), indicating a large number of false positives. The best overall balance (based on F2-score) was achieved by **RandomForest**:

- F2-score=0.748 (threshold about 0.26)
- ROC-AUC about 0.56-0.57

Confusion matrix analysis confirmed the expected trade-off:

- Very low false negatives
- High number of false positives
- Strong bias toward positive predictions

From a medical screening perspective, this trade-off is justified, as missing high-risk patients is more critical than generating additional alerts.

---

### Feature Importance & Model Refinement of the Best Model (baseline RandomForest)

- Feature importance analysis showed that removing low-impact features (`bmi`, `heart_rate`, `exercise_hours_per_week`, `diabetes`) had negligible impact on overall performance.
- Hyperparameter tuning (up to 600 trees) did not improve performance beyond the baseline, indicating the model was already near optimal within the explored parameter space.
- Additional engineered features (`bp_diff`, `bmi_age`, `active_ratio`, `bp_x_activity`) did not significantly improve the F2-score.

Thus, after comparative evaluation of all models and experiments, the **baseline RandomForest** was selected as the optimal model for this project due to its stable performance and best F2-score.

---

### Threshold Optimization

Instead of relying on the default 0.5 probability cutoff, a custom threshold (0.255) was selected based on validation performance. The selected threshold is stored in `metadata.json` and used during inference to ensure consistent decision logic across environments.

---

## Project Architecture

The project is intentionally divided into two independent layers.

### 1. Training Layer

Located in: notebooks/

Responsibilities:

- Data loading
- Cleaning and preprocessing
- Model training and comparison
- Threshold selection
- Saving final artifacts

Outputs:

- Trained model (rf_pipeline.joblib)
- metadata.json containing:
	- model name
	- version
	- threshold
	- feature list

---

### 2. Inference Layer

Located in: app/, templates/, model_artifacts/

Responsibilities:

- Loading trained artifacts
- Validating input features
- Performing inference
- Returning prediction and probability
- Providing clinician-oriented UI

This separation ensures clean deployment and prevents training code from being included in production.

---

## Project Structure

```

heart_attack_risk_prediction/

│

├── app/

│   ├── main.py

│   └── schemas.py

│

├── notebooks/

│   └── heart_attack_risk_prediction.ipynb

│

├── templates/

│   └── *.html

│

├── model_artifacts/

│   ├── rf_pipeline.joblib

│   └── metadata.json

│

├── .gitignore

├── Dockerfile

├── requirements.txt

└── README.md

```

Note: Large model artifacts are stored using Git LFS.

### Structure Explanation

- **app/** contains the FastAPI inference service and API schemas.
- **notebooks/** contains the complete training workflow including preprocessing, EDA, model training, evaluation, and threshold tuning.
- **templates/** provides the clinician-oriented UI built with Jinja2.
- **model_artifacts/** stores production-ready model artifacts used during inference.
- **.gitignore** prevents unnecessary files (caches, local artifacts,...) from being committed.
- **Dockerfile** defines the container environment for deployment.
- **requirements.txt** lists the project dependencies.
- **README.md** contains the project documentation.

---

## API Endpoints

The FastAPI service exposes:

- GET / - Root endpoint
- GET /health - Health check
- POST /predict - JSON-based prediction endpoint
- GET /ui - Clinician interface
- POST /ui/predict - Form-based prediction

---

## Docker Deployment

Build the image:
docker build -t heart-risk-api .

Run the container:
docker run -p 5005:8000 heart-risk-api

Access Swagger UI at:
http://127.0.0.1:5005/docs

The container runs independently of the training environment and loads only production artifacts.

---

## Design Decisions

Key architectural decisions:

- Separation of training and inference layers
- Metadata-driven threshold logic
- Removal of SMOTE from inference
- Docker containerization for environment consistency
- Explicit feature alignment during inference
- Clear project structure for reproducibility

These decisions reflect production-oriented machine learning system design.

---

## Future Improvements

Potential extensions:

- CI/CD integration
- Model registry versioning
- Monitoring and logging
- Cloud deployment
- Automated retraining pipeline

---

### Tech Stack

- Python
- Pandas/NumPy
- Matplotlib/Seaborn
- Scikit-learn
- φ_k (phik)
- Imbalanced-learn (SMOTE)
- SHAP
- RandomForest/LightGBM/CatBoost
- Joblib
- FastAPI
- Jinja2
- Docker

---

## Author

Tatiana Pletneva Chavand
Data Science & Machine Learning

**Keywords:** Machine Learning, Classification, Scikit-learn, Model Deployment, FastAPI, Docker

