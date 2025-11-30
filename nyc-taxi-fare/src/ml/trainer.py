import pandas as pd
import lightgbm as lgb
import joblib
import os
from sklearn.model_selection import train_test_split
from src.features.engineering import FeatureEngineer

DATA_PATH = "data/train.csv"
MODEL_PATH = "models/lgbm_taxi_fare.pkl"

def train_model():
    print("Carregando dataset")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Coloque train.csv em {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, nrows=500_000)

    print("Limpando dados")
    df = df.dropna()
    df = df[(df['fare_amount'] > 0) & (df['fare_amount'] < 200)]
    df = df[(df['pickup_longitude'] > -80) & (df['pickup_longitude'] < -70)]
    df = df[(df['pickup_latitude'] > 35) & (df['pickup_latitude'] < 45)]

    print("Gerando Features")
    df_processed = FeatureEngineer.process(df)

    # Separação X e y
    X = df_processed.drop('fare_amount', axis=1)
    y = df_processed['fare_amount']

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Treinando Regressor")
    model = lgb.LGBMRegressor(
        objective='regression',
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='rmse',
        callbacks=[lgb.early_stopping(stopping_rounds=10)]
    )

    print(f"Salvando modelo em {MODEL_PATH}")
    joblib.dump(model, MODEL_PATH)
    print("Treinamento concluído")


if __name__ == "__main__":
    train_model()