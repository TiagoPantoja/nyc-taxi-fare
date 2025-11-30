import joblib
import pandas as pd
from src.features.engineering import FeatureEngineer
from src.utils.math_ops import custom_increment

class PricingService:
    def __init__(self, model_path: str):
        self.model = joblib.load(model_path)

    def predict_price(self, input_data: dict) -> dict:
        df_raw = pd.DataFrame([input_data])

        X = FeatureEngineer.process(df_raw)

        fare = float(self.model.predict(X)[0])

        fare_plus_service = custom_increment(fare)

        return {
            "predicted_fare": round(fare, 2),
            "service_fee": 1.00,
            "total_fare_estimated": round(fare_plus_service, 2)
        }