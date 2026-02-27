from typing import Any, Dict
from pathlib import Path
import json
import sys
import types
import traceback
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.schemas import PredictRequest, PredictResponse


app = FastAPI(
    title="Heart Attack Risk Prediction API",
    description="Inference service for a trained ML pipeline (RandomForest).",
    version="1.0.0",
)

# -------------------------------------------------------------------
# Paths + globals
# -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model_artifacts"
MODEL_PATH = MODEL_DIR / "rf_pipeline.joblib"
META_PATH = MODEL_DIR / "metadata.json"

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

model = None
metadata = None

EXPECTED_COLS: list[str] = []
RENAME_MAP: dict[str, str] = {}

# ----------------------------------------------------------------
# Workarounds for joblib custom objects saved from notebook scope
# ----------------------------------------------------------------
def zero_to_nan_df(X, cols=None, **kwargs):
    """Replace zeros with NaN (DataFrame or array-like)."""
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        if cols is None:
            num_cols = df.select_dtypes(include=[np.number]).columns
            df[num_cols] = df[num_cols].replace(0, np.nan)
        else:
            use_cols = [c for c in cols if c in df.columns]
            df[use_cols] = df[use_cols].replace(0, np.nan)
        return df

    arr = np.asarray(X).copy()
    arr[arr == 0] = np.nan
    return arr


class Winsorizer(BaseEstimator, TransformerMixin):
    """
    Clip numeric values to quantile-based bounds to reduce outlier influence.
    Supports both `_clip_bounds__` and `_clip_bounds_` pickled variants.
    """
    def __init__(self, lower_quantile=0.01, upper_quantile=0.99, cols=None, limits=None, **kwargs):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.cols = cols
        self.limits = limits
        for k, v in kwargs.items():
            setattr(self, k, v)

        self._clip_bounds_ = None
        self._clip_bounds__ = None
        self._cols_ = None

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_clip_bounds__" not in self.__dict__ and "_clip_bounds_" in self.__dict__:
            self.__dict__["_clip_bounds__"] = self.__dict__["_clip_bounds_"]
        if "_clip_bounds_" not in self.__dict__ and "_clip_bounds__" in self.__dict__:
            self.__dict__["_clip_bounds_"] = self.__dict__["_clip_bounds__"]

    def _get_bounds(self):
        b = getattr(self, "_clip_bounds__", None)
        if b is None:
            b = getattr(self, "_clip_bounds_", None)
        return b

    def fit(self, X, y=None):
        if self.limits is not None:
            low_q, high_q = self.limits
        else:
            low_q = getattr(self, "low", self.lower_quantile)
            high_q = getattr(self, "high", self.upper_quantile)

        if isinstance(X, pd.DataFrame):
            df = X
            if self.cols is None:
                cols = df.select_dtypes(include=[np.number]).columns.tolist()
            else:
                cols = [c for c in self.cols if c in df.columns]
            self._cols_ = cols

            bounds = {}
            for c in cols:
                s = pd.to_numeric(df[c], errors="coerce")
                lo = np.nanquantile(s.values, low_q) if len(s) else np.nan
                hi = np.nanquantile(s.values, high_q) if len(s) else np.nan
                bounds[c] = (lo, hi)

            self._clip_bounds_ = bounds
            self._clip_bounds__ = bounds
            return self

        arr = np.asarray(X, dtype=float)
        lo = np.nanquantile(arr, low_q)
        hi = np.nanquantile(arr, high_q)

        self._clip_bounds_ = (lo, hi)
        self._clip_bounds__ = (lo, hi)
        return self

    def transform(self, X):
        bounds = self._get_bounds()
        if bounds is None:
            return X

        if isinstance(X, pd.DataFrame):
            df = X.copy()
            if isinstance(bounds, dict):
                for c, (lo, hi) in bounds.items():
                    if c in df.columns:
                        df[c] = pd.to_numeric(df[c], errors="coerce")
                        df[c] = df[c].clip(lower=lo, upper=hi)
            return df

        arr = np.asarray(X, dtype=float).copy()
        if isinstance(bounds, tuple) and len(bounds) == 2:
            lo, hi = bounds
            arr = np.clip(arr, lo, hi)
        return arr


def _inject_custom_objects_for_unpickle():
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        main_mod = types.ModuleType("__main__")
        sys.modules["__main__"] = main_mod

    setattr(main_mod, "zero_to_nan_df", zero_to_nan_df)
    setattr(main_mod, "Winsorizer", Winsorizer)


# -------------------------------------------------------------------
# Feature alignment helpers
# -------------------------------------------------------------------
def _normalize_name(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _extract_expected_columns_from_pipeline(pipeline) -> list[str]:
    cols = getattr(pipeline, "feature_names_in_", None)
    if cols is not None and len(cols) > 0:
        return list(cols)

    if hasattr(pipeline, "named_steps"):
        for _, step_obj in pipeline.named_steps.items():
            if hasattr(step_obj, "transformers_"):
                expected: list[str] = []
                for _, _, colspec in getattr(step_obj, "transformers_", []):
                    if isinstance(colspec, (list, tuple, np.ndarray)):
                        expected.extend([c for c in colspec if isinstance(c, str)])

                seen = set()
                out = []
                for c in expected:
                    if c not in seen:
                        out.append(c)
                        seen.add(c)
                if out:
                    return out

    return []


def _build_rename_map(ui_cols: list[str], expected_cols: list[str]) -> dict[str, str]:
    ui_norm = {_normalize_name(c): c for c in ui_cols}
    mapping: dict[str, str] = {}
    for exp in expected_cols:
        exp_norm = _normalize_name(exp)
        if exp_norm in ui_norm:
            ui_name = ui_norm[exp_norm]
            if ui_name != exp:
                mapping[ui_name] = exp
    return mapping


def _coerce_feature_types(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        converted = pd.to_numeric(out[c], errors="coerce")
        if converted.notna().any():
            out[c] = converted
    return out


def _align_to_expected_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if RENAME_MAP:
        out = out.rename(columns=RENAME_MAP)

    if EXPECTED_COLS:
        for c in EXPECTED_COLS:
            if c not in out.columns:
                out[c] = np.nan
        out = out[EXPECTED_COLS]

    return out


# -------------------------------------------------------------------
# Input validation/clipping for UI (server-side safety)
# -------------------------------------------------------------------
def _validate_and_clip_ui_features(features: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(features)

    def _clip(name: str, lo: float | None, hi: float | None, as_int: bool = False):
        if name not in out:
            return
        try:
            x = float(out[name])
        except Exception:
            return

        if lo is not None:
            x = max(lo, x)
        if hi is not None:
            x = min(hi, x)

        out[name] = int(round(x)) if as_int else float(x)

    # Ranges
    _clip("exercise_hours_per_week", 0.0, 168.0)
    _clip("sedentary_hours_per_day", 0.0, 24.0)
    _clip("sleep_hours_per_day", 0.0, 24.0)
    _clip("income", 0.0, None)
    _clip("physical_activity_days_per_week", 0.0, 7.0, as_int=True)
    _clip("stress_level", 1.0, 10.0, as_int=True)
    _clip("diet", 0.0, 3.0, as_int=True)

    # Binary flags -> 0/1
    for b in [
        "diabetes", "family_history", "smoking", "obesity",
        "medication_use", "alcohol_consumption", "gender"
    ]:
        if b in out:
            try:
                out[b] = 1 if int(float(out[b])) == 1 else 0
            except Exception:
                pass

    return out


# -------------------------------------------------------------------
# Startup: load artifacts + compute expected cols + mapping
# -------------------------------------------------------------------
@app.on_event("startup")
def load_artifacts():
    global model, metadata, EXPECTED_COLS, RENAME_MAP

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    if not META_PATH.exists():
        raise RuntimeError(f"Metadata file not found: {META_PATH}")

    _inject_custom_objects_for_unpickle()
    model = joblib.load(MODEL_PATH)

    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    ui_cols = metadata.get("features", [])
    EXPECTED_COLS = _extract_expected_columns_from_pipeline(model)
    RENAME_MAP = _build_rename_map(ui_cols, EXPECTED_COLS)


# -------------------------------------------------------------------
# API endpoints (core)
# -------------------------------------------------------------------
@app.get("/", summary="Root")
def root():
    return {"message": "API is running"}


@app.get("/health", summary="Health check")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "expected_cols_found": len(EXPECTED_COLS),
        "rename_map_size": len(RENAME_MAP),
    }


@app.post("/predict", response_model=PredictResponse, summary="Predict")
def predict(req: PredictRequest):
    if model is None or metadata is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    ui_cols = metadata.get("features")
    if not ui_cols:
        raise HTTPException(status_code=500, detail="Metadata has no 'features' list")

    try:
        X = pd.DataFrame([{c: req.features.get(c, np.nan) for c in ui_cols}])
        X = _coerce_feature_types(X)
        X_aligned = _align_to_expected_columns(X)

        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(X_aligned)[:, 1][0])
        elif hasattr(model, "decision_function"):
            score = float(model.decision_function(X_aligned)[0])
            proba = float(1.0 / (1.0 + np.exp(-score)))
        else:
            pred = int(model.predict(X_aligned)[0])
            proba = float(pred)

        thr = float(metadata.get("threshold", 0.5))
        pred_label = int(proba >= thr)

        return PredictResponse(
            prediction=pred_label,
            probability=proba,
            threshold=thr,
            model_name=metadata.get("model_name"),
            version=metadata.get("version"),
        )

    except Exception as e:
        tb = traceback.format_exc()
        raise HTTPException(status_code=500, detail={"error": str(e), "traceback": tb})


# -------------------------------------------------------------------
# Clinician UI helpers
# -------------------------------------------------------------------
def _ui_labels():
    return {
        "age": "Age (years)",
        "cholesterol": "Cholesterol (mg/dL)",
        "heart_rate": "Heart rate (BPM)",
        "diabetes": "Diabetes (0/1)",
        "family_history": "Family history (0/1)",
        "smoking": "Smoking (0/1)",
        "obesity": "Obesity (0/1)",
        "alcohol_consumption": "Alcohol consumption (0/1)",
        "exercise_hours_per_week": "Exercise hours per week (0-168)",
        "diet": "Diet type (0-3)",
        "medication_use": "Medication use (0/1)",
        "stress_level": "Stress level (1-10)",
        "sedentary_hours_per_day": "Sedentary hours per day (0-24)",
        "income": "Income (EUR per year)",
        "bmi": "BMI (kg/m²)",
        "triglycerides": "Triglycerides (mg/dL)",
        "physical_activity_days_per_week": "Physical activity days per week (0-7)",
        "sleep_hours_per_day": "Sleep hours per day (0-24)",
        "blood_sugar": "Blood sugar (mg/dL)",
        "gender": "Gender (0/1)",
        "systolic_blood_pressure": "Systolic blood pressure (mmHg)",
        "diastolic_blood_pressure": "Diastolic blood pressure (mmHg)",
    }


def _ui_defaults():
    # NOTE: these are illustrative only; in your demo you will input [0..1] for scaled numeric features.
    return {
        "age": 55,
        "cholesterol": 220,
        "heart_rate": 80,
        "diabetes": 0,
        "family_history": 0,
        "smoking": 0,
        "obesity": 0,
        "alcohol_consumption": 0,
        "exercise_hours_per_week": 2,
        "medication_use": 0,
        "stress_level": 5,
        "sedentary_hours_per_day": 8,
        "income": 40000,
        "bmi": 27.0,
        "triglycerides": 160,
        "physical_activity_days_per_week": 3,
        "sleep_hours_per_day": 7,
        "blood_sugar": 110,
        "gender": 1,
        "diet": 2,
        "systolic_blood_pressure": 150,
        "diastolic_blood_pressure": 95,
    }


def _make_recommendations(probability: float, threshold: float) -> list[str]:
    """
    Clinical-oriented recommendations based strictly on model threshold.
    Binary logic: high risk vs low risk.
    """

    if probability >= threshold:
        return [
            "Model output suggests elevated cardiovascular risk.",
            "Consider comprehensive clinical assessment of cardiovascular risk factors.",
            "Review blood pressure, glycemic control and lipid profile.",
            "Assess the need for further investigations based on clinical judgement.",
            "Reassess lifestyle factors and current treatment strategy.",
            "If acute symptoms are present, follow emergency protocol."
        ]

    return [
        "Model output suggests low predicted cardiovascular risk.",
        "Continue routine preventive care and regular monitoring.",
        "Maintain current treatment and follow-up plan if clinically stable.",
        "Reassess risk if new symptoms or clinical changes occur."
    ]


# -------------------------------------------------------------------
# Clinician UI endpoints
# -------------------------------------------------------------------
@app.get("/ui", response_class=HTMLResponse, summary="Clinician UI")
def ui_form(request: Request):
    feat_cols = metadata.get("features") if metadata else []
    ctx = {
        "request": request,
        "features": feat_cols,
        "labels": _ui_labels(),
        "defaults": _ui_defaults(),
    }
    return templates.TemplateResponse("index.html", ctx)


@app.post("/ui/predict", response_class=HTMLResponse, summary="Clinician UI prediction")
async def ui_predict(request: Request):
    if model is None or metadata is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    feat_cols = metadata.get("features")
    if not feat_cols:
        raise HTTPException(status_code=500, detail="Metadata has no 'features' list")

    form = await request.form()
    defaults = _ui_defaults()
    features_dict: Dict[str, Any] = {}

    int_fields = {
        "diabetes", "family_history", "smoking", "obesity", "medication_use",
        "alcohol_consumption", "gender", "diet",
        "physical_activity_days_per_week", "stress_level",
    }

    for c in feat_cols:
        v = form.get(c, None)
        if v is None or str(v).strip() == "":
            v = defaults.get(c, np.nan)

        try:
            features_dict[c] = int(float(v)) if c in int_fields else float(v)
        except Exception:
            features_dict[c] = v

    features_dict = _validate_and_clip_ui_features(features_dict)

    resp = predict(PredictRequest(features=features_dict))

    probability = float(resp.probability)
    threshold = float(resp.threshold)
    prediction = int(probability >= threshold)

    recommendations = _make_recommendations(probability, threshold)

    ctx = {
        "request": request,
        "prediction": prediction,
        "probability": round(probability, 4),
        "threshold": float(resp.threshold),
        "recommendations": recommendations,
    }
    return templates.TemplateResponse("result.html", ctx)