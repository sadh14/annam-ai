from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    attendance: int = Field(gt=0, le=10000, description="Expected customers")
    previous_consumption: int = Field(ge=0, le=10000, description="Meals served last time")
    event: bool = Field(default=False, description="Is there a special event?")


class PredictResponse(BaseModel):
    raw_prediction: int
    prediction: int
    recommended_quantity: int
    clamped: bool
    data_source: str


class BatchPlanRequest(BaseModel):
    recommended_quantity: int = Field(gt=0, le=20000, description="Total meals to prepare")


class BatchPlanResponse(BaseModel):
    total: int
    initial_batch: int
    reserve_batch: int
    rapid_batch: int
