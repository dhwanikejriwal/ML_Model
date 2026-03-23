import pickle
import numpy as np

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Try different inputs
test_data = [
    [8, 110, 70],   # high
    [5, 85, 40],    # low
    [6, 100, 50],   # medium
]

for data in test_data:
    scaled = scaler.transform([data])
    pred = model.predict(scaled)
    print(data, "→", pred)