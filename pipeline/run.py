from train_model import train_model
from test_model import test_model

print('XGBoost:')
train_model(file_name='train.csv', model_name='xgboost')
test_model(file_name='test.csv', model_name='xgboost')

print('\nLightGBM:')
train_model(file_name='train.csv', model_name='lightgbm')
test_model(file_name='test.csv', model_name='lightgbm')

print('\nNeural Network:')
train_model(file_name='train.csv', model_name='neural_network')
test_model(file_name='test.csv', model_name='neural_network')