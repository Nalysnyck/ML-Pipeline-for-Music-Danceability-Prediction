import pandas as pd
import pickle
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.neural_network import MLPRegressor
from preprocessing import preprocess_train_data

def train_model(file_name: str, model_name: str):
    # loading data
    data = pd.read_csv('data/' + file_name)

    # preprocessing data
    data = preprocess_train_data(data)

    # split data
    X = data.drop(columns=['danceability'])
    Y = data['danceability']

    # models
    models = {
        'xgboost': XGBRegressor(verbosity=0),
        'lightgbm': LGBMRegressor(verbose=0),
        'neural_network': MLPRegressor(verbose=0)
    }

    # training model
    model = models[model_name]
    model.fit(X, Y)

    # saving model
    with open(f'models/{model_name}.pkl', 'wb') as f:
        pickle.dump(model, f)