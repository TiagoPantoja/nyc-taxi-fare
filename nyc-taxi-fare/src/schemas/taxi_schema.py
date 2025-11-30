from pydantic import BaseModel, Field
from datetime import datetime

class TaxiRideInput(BaseModel):
    pickup_datetime: str = Field(..., example="2025-10-01 12:30:00 UTC")
    pickup_longitude: float = Field(..., example=-73.985)
    pickup_latitude: float = Field(..., example=40.758)
    dropoff_longitude: float = Field(..., example=-73.965)
    dropoff_latitude: float = Field(..., example=40.782)
    passenger_count: int = Field(..., ge=1, le=8, example=1)

class FarePredictionOutput(BaseModel):
    predicted_fare: float
    service_fee: float
    total_fare_estimated: float