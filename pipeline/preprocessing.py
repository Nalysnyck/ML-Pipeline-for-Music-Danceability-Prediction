import pandas as pd
import pickle
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.simplefilter('ignore')

def preprocess_train_data(data: pd.DataFrame) -> pd.DataFrame:
    # dropping unnecessary columns
    data = data.drop(['id', 'name', 'album', 'album_id', 'artists', 'artist_ids', 'track_number', 'disc_number', 'release_date', 'year'], axis=1)
    
    # encoding categorical columns
    ord_enc = OrdinalEncoder()
    data['explicit'] = ord_enc.fit_transform(data[['explicit']])

    ohe = OneHotEncoder(sparse=False)
    ohe_output = ohe.fit_transform(data[['key', 'time_signature']])
    ohe_output = pd.DataFrame(ohe_output, columns=ohe.get_feature_names_out(['key', 'time_signature']))
    data = pd.concat([data.drop(['key', 'time_signature'], axis=1), ohe_output], axis=1)

    # saving encoders in a file
    with open('pipeline/settings/one_hot_encoder.pkl', 'wb') as f:
        pickle.dump(ohe, f)
    with open('pipeline/settings/ordinal_encoder.pkl', 'wb') as f:
        pickle.dump(ord_enc, f)

    # scaling numerical columns
    numerical_cols = [col for col in data.columns if col != 'danceability']
    
    scaler = MinMaxScaler()

    scaled = scaler.fit_transform(data[numerical_cols])
    data = data.drop(columns=numerical_cols)
    data = pd.concat([data, pd.DataFrame(scaled, columns=numerical_cols)], axis=1)

    # saving scaler in a file
    with open('pipeline/settings/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    return data

def preprocess_testing_data(data: pd.DataFrame) -> pd.DataFrame:
    # dropping unnecessary columns
    data = data.drop(['id', 'name', 'album', 'album_id', 'artists', 'artist_ids', 'track_number', 'disc_number', 'release_date', 'year'], axis=1)
    
    # encoding categorical columns
    with open('pipeline/settings/ordinal_encoder.pkl', 'rb') as f:
        ordinal_encoder = pickle.load(f)
    with open('pipeline/settings/one_hot_encoder.pkl', 'rb') as f:
        one_hot_encoder = pickle.load(f)

    data['explicit'] = ordinal_encoder.transform(data[['explicit']])

    ohe_output = one_hot_encoder.transform(data[['key', 'time_signature']])
    ohe_output = pd.DataFrame(ohe_output, columns=one_hot_encoder.get_feature_names_out(['key', 'time_signature']))
    data = pd.concat([data.drop(['key', 'time_signature'], axis=1), ohe_output], axis=1)
    
    # scaling numerical columns
    numerical_cols = [col for col in data.columns if col != 'danceability']
    
    with open('pipeline/settings/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)

    scaled = scaler.transform(data[numerical_cols])
    data = data.drop(columns=numerical_cols)
    data = pd.concat([data, pd.DataFrame(scaled, columns=numerical_cols)], axis=1)

    return data