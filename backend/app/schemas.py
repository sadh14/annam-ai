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
