import pickle
import pandas as pd
from pathlib import Path
from docker import split_data

df = pd.read_csv('data/train.csv')

_, X_test, _, _ = split_data(df)

with open('model.pkl', 'rb') as file:
    pipeline = pickle.load(file)

predictions = pipeline.predict(X_test)

middle = len(predictions) // 2

Path('predictions').mkdir(exist_ok=True)

pd.DataFrame({
    'predicted_price': predictions[:middle]
}).to_csv('predictions/baseline.csv', index=False)

pd.DataFrame({
    'predicted_price': predictions[middle:]
}).to_csv('predictions/current.csv', index=False)