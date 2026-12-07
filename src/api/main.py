import os
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, FastAPI, Form

from house_price_mlops.model import load_model
from schemas.model import ModelFeatures, Prediction

app = FastAPI()


async def get_model():
    MODEL_PATH = Path(
        os.environ.get(
            "MODEL_PATH",
            Path(__file__).resolve().parents[2] / "artifacts" / "rfr.pkl",
        )
    )
    model = load_model(model_path=MODEL_PATH)
    return model


@app.get("/health")
async def get_health(model: Annotated[Any, Depends(get_model)]):
    if model:
        return {"health": "alive"}
    return {"health": "dead"}


@app.post("/predict")
async def predict(
    features: Annotated[ModelFeatures, Form()],
    model: Annotated[Any, Depends(get_model)],
) -> Prediction:
    df = pd.DataFrame([features.model_dump(by_alias=True)])
    value = float(model.predict(df)[0])

    if value is None:
        return Prediction(med_house_value=0.0)

    return Prediction(med_house_value=value)
