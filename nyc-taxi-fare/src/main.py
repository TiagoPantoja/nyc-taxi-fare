from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from src.schemas.taxi_schema import TaxiRideInput, FarePredictionOutput
from src.services.pricer import PricingService

MODEL_PATH = "models/lgbm_taxi_fare.pkl"
pricer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pricer
    try:
        pricer = PricingService(MODEL_PATH)
        print("Modelo carregado")
    except Exception as e:
        print(f"Erro ao carregar modelo: {e}")
    yield
    pricer = None

app = FastAPI(title="NYC Taxi Fare Predictor", lifespan=lifespan)


@app.post("/predict", response_model=FarePredictionOutput)
def predict_fare(ride: TaxiRideInput):
    if not pricer:
        raise HTTPException(status_code=503, detail="Modelo não carregado")

    result = pricer.predict_price(ride.model_dump())
    return result