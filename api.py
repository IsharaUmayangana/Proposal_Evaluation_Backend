from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict

from db import init_db, save_proposal_evaluation, get_proposal_evaluation, list_proposal_evaluations
from predict_utils import (
    predict_investment,
    prepare_features,
    explain_prediction
)

from employment_predict_utils import (
    predict_employment,
    prepare_features as prepare_emp_features,
    explain_prediction as explain_emp
)

app = FastAPI(title="BOI Investment Predictor")

# --- CORS (Vite dev server) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()


class ProposalEvaluationSave(BaseModel):
    document_name: str
    sector: str
    credibility_score: float
    investment_prediction_score: float
    saved_at: Optional[datetime] = None


class ProposalEvaluationRecord(ProposalEvaluationSave):
    saved_at: datetime


# -------- Input Schema --------
class ProjectInput(BaseModel):
    product_description: str = ""
    sub_product: str = ""

    sector: str
    shareholder_type: str
    district: str
    factory_zone: str

    agreement_year: int

    estimated_total_investments_usd_mn: float = 0
    estimated_local_investments_usd_mn: float = 0
    estimated_foreign_investments_usd_mn: float = 0
    est_total_manpower_local: int = 0
    est_total_manpower_foreign: int = 0
    project_duration_months: int = 0
    
    # Debug/verbose flag
    verbose_embeddings: bool = False


# -------- Output Schema (optional but clean) --------
class Explanation(BaseModel):
    feature: str
    impact: float
    semantic: Optional[str] = None


class PredictionResponse(BaseModel):
    log_prediction: float
    predicted_investment_usd_mn: float
    explanations: Optional[List[Explanation]] = None

class EmploymentPredictionResponse(BaseModel):
    log_prediction: float
    predicted_employment: float
    explanations: Optional[List[Explanation]] = None


# -------- Investment Prediction Endpoint --------
@app.post("/predict", response_model=PredictionResponse)
def predict(data: ProjectInput):
    user_input = data.dict()

    # --- Log input data to backend console ---
    print("\n" + "="*60)
    print("📋 RECEIVED INPUT DATA:")
    for key, value in user_input.items():
        print(f"  {key}: {value}")
    print("="*60 + "\n")

    # --- Prediction ---
    log_pred, real_pred = predict_investment(user_input)

    # --- Explanation (SHAP) ---
    X = prepare_features(user_input)
    explanation_df = explain_prediction(X, top_k=6)

    explanations = [
        {"feature": row.feature, "impact": float(row.impact), "semantic": row.semantic}
        for row in explanation_df.itertuples()
    ]

    return {
        "log_prediction": float(log_pred),
        "predicted_investment_usd_mn": float(real_pred),
        "explanations": explanations
    }

# -------- Proposal Evaluation Persistence Endpoints --------
@app.post("/proposal_evaluation/save", response_model=ProposalEvaluationRecord)
def save_proposal_evaluation_endpoint(data: ProposalEvaluationSave):
    return save_proposal_evaluation(data.dict())


@app.get("/proposal_evaluation/{document_name}", response_model=ProposalEvaluationRecord)
def get_proposal_evaluation_endpoint(document_name: str):
    record = get_proposal_evaluation(document_name)

    if not record:
        raise HTTPException(status_code=404, detail="Proposal evaluation data not found")

    return record


@app.get("/proposal_evaluation", response_model=List[ProposalEvaluationRecord])
def list_proposal_evaluations_endpoint():
    return list_proposal_evaluations()

# -------- Employment Prediction Endpoint --------
@app.post("/predict_employment", response_model=EmploymentPredictionResponse)
def predict_employment_endpoint(data: ProjectInput):

    user_input = data.dict()

    log_pred, real_pred = predict_employment(user_input)

    X = prepare_emp_features(user_input)
    explanation_df = explain_emp(X, top_k=6)

    explanations = [
        {"feature": row.feature, "impact": float(row.impact)}
        for row in explanation_df.itertuples()
    ]

    return {
        "log_prediction": float(log_pred),
        "predicted_employment": float(real_pred),
        "explanations": explanations
    }