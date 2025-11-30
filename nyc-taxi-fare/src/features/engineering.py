import pandas as pd
import numpy as np
from src.utils.math_ops import haversine_distance

class FeatureEngineer:

    @staticmethod
    def process(df: pd.DataFrame) -> pd.DataFrame:
        if not np.issubdtype(df['pickup_datetime'].dtype, np.datetime64):
            df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])

        df['hour'] = df['pickup_datetime'].dt.hour
        df['day_of_week'] = df['pickup_datetime'].dt.dayofweek
        df['year'] = df['pickup_datetime'].dt.year

        df['dist_km'] = haversine_distance(
            df['pickup_latitude'], df['pickup_longitude'],
            df['dropoff_latitude'], df['dropoff_longitude']
        )

        cols_to_keep = ['passenger_count', 'hour', 'day_of_week', 'year', 'dist_km']

        if 'fare_amount' in df.columns:
            return df[cols_to_keep + ['fare_amount']]
        else:
            return df[cols_to_keep]