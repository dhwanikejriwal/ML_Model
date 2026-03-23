from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    cgpa = float(request.form['cgpa'])
    iq = float(request.form['iq'])
    profile = float(request.form['profile_score'])

    final = np.array([[cgpa, iq, profile]])
    final_scaled = scaler.transform(final)

    prediction = model.predict(final_scaled)

    result = "Placed ✅" if prediction[0] == 1 else "Not Placed ❌"

    return render_template('index.html', result=result)
if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8080)
