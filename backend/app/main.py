import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.ml.model import predict_meals
from app.ml.sample_data import DATA_SOURCE_LABEL
from app.planning import build_batch_plan
from app.schemas import (
    BatchPlanRequest,
    BatchPlanResponse,
    PredictRequest,
    PredictResponse,
)

app = FastAPI(
    title="Annam AI API",
    description="Meal demand forecasting and waste tracking for South Indian kitchens.",
    version="2.0.0",
)

# Comma-separated list of frontend URLs allowed to call this API.
origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"name": "Annam AI API", "version": "2.0.0", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    result = predict_meals(
        attendance=request.attendance,
        previous_consumption=request.previous_consumption,
        event=request.event,
    )
    return {**result, "data_source": DATA_SOURCE_LABEL}


@app.post("/batch-plan", response_model=BatchPlanResponse)
def batch_plan(request: BatchPlanRequest):
    return build_batch_plan(request.recommended_quantity)
