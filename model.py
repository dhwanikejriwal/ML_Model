import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import pickle
from sklearn.preprocessing import StandardScaler
# Load dataset
df = pd.read_csv('students_placement.csv')

# Split data
X = df.drop(columns=['placed'])
y = df['placed']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

# Train model
model = SVC(kernel='rbf')
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))
print("Model trained and saved!")