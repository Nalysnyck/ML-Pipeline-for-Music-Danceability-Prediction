import pandas as pd
import pickle
from sklearn import metrics
from preprocessing import preprocess_testing_data

def test_model(file_name: str, model_name: str):
    # loading data
    data = pd.read_csv('data/' + file_name)

    # preprocessing data
    data = preprocess_testing_data(data)

    # split data
    X = data.drop(columns=['danceability'])
    Y = data['danceability']

    # testing model
    with open(f'models/{model_name}.pkl', 'rb') as f:
        model = pickle.load(f)

    predictions = model.predict(X)

    # saving predictions
    pd.DataFrame(predictions).to_csv('data/predictions.csv', index=False)

    # printing accuracy of predictions
    mae = metrics.mean_absolute_error(Y, predictions)
    print(f'Mean absolute error: {mae}')