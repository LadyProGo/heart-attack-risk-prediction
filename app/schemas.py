from pydantic import BaseModel, Field
from typing import Dict, Any


class PredictRequest(BaseModel):
    features: Dict[str, Any] = Field(
        ...,
        description="A dictionary of feature_name -> value (numbers/strings). Missing features will be treated as NaN."
    )


class PredictResponse(BaseModel):
    prediction: int = Field(..., description="0 = low risk, 1 = high risk")
    probability: float = Field(..., ge=0.0, le=1.0, description="Predicted probability of high risk")
    threshold: float = Field(..., ge=0.0, le=1.0, description="Decision threshold used to convert probability into class")
    model_name: str | None = Field(None, description="Model name from metadata")
    version: str | None = Field(None, description="Model version from metadata")