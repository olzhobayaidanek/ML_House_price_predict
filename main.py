from pyexpat import features

from fastapi import FastAPI
import joblib
from pydantic import BaseModel


app = FastAPI(title='Predict House Price')


model = joblib.load('hprice_model.pkl')
scaler = joblib.load('hprice_scaler.pkl')

class DataHouse(BaseModel):
    GrLivArea: int
    YearBuilt: int
    GarageCars: int
    TotalBsmtSF: int
    FullBaths: int
    OverallQual: int
    Neighborhood: str


@app.post('/predict', response_model=dict)
async def predict_price(data: DataHouse):
    new_data = data.dict()
    new_neighborhood = new_data.pop('Neighborhood')
    neighborhood_0_1 = [
        1 if new_neighborhood =='Blueste' else 0,
        1 if new_neighborhood == 'BrDale' else 0,
        1 if new_neighborhood == 'BrkSide' else 0,
        1 if new_neighborhood == 'ClearCr' else 0,
        1 if new_neighborhood == 'CollgCr' else 0,
        1 if new_neighborhood == 'Crawfor' else 0,
        1 if new_neighborhood == 'Edwards' else 0,
        1 if new_neighborhood == 'Gilbert' else 0,
        1 if new_neighborhood == 'IDOTRR' else 0,
        1 if new_neighborhood == 'MeadowV' else 0,
        1 if new_neighborhood == 'Mitchel' else 0,
        1 if new_neighborhood == 'NAmes' else 0,
        1 if new_neighborhood == 'NPkVill' else 0,
        1 if new_neighborhood == 'NWAmes' else 0,
        1 if new_neighborhood == 'NoRidge' else 0,
        1 if new_neighborhood == 'NridgHt' else 0,
        1 if new_neighborhood == 'OldTown' else 0,
        1 if new_neighborhood == 'SWISU' else 0,
        1 if new_neighborhood == 'Sawyer' else 0,
        1 if new_neighborhood == 'SawyerW' else 0,
        1 if new_neighborhood == 'Somerst' else 0,
        1 if new_neighborhood == 'StoneBr' else 0,
        1 if new_neighborhood == 'Timber' else 0,
        1 if new_neighborhood == 'Veenker' else 0,
    ]

    features = list(new_data.values()) + neighborhood_0_1
    scaled_features = scaler.transform([features])
    predict = model.predict(scaled_features)[0]
    return {'predict_price': predict}


