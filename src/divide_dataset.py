import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('data/tracks_features.csv')

# Split the dataset into training and testing sets
train, test = train_test_split(df, train_size=0.95, test_size=0.05, random_state=42)

# Save the datasets to CSV files
train.to_csv('data/train.csv', index=False)
test.to_csv('data/test.csv', index=False)

# Print the number of rows in each dataset
print('Train:', len(train))
print('Test:', len(test))