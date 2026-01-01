# app.py
from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load final_df to get last known values for lag and moving averages
# If you didn't save it, you can hardcode the last values (see below)
try:
    final_df = pd.read_pickle('final_df.pkl')
    last_row = final_df.iloc[-1]
    LAST_SALES = last_row['Sales']
    LAST_MA_3  = last_row['MA_3']
    LAST_MA_6  = last_row['MA_6']
    LAST_MA_12 = last_row['MA_12']
except FileNotFoundError:
    # If final_df.pkl not available, use these values from your last training run
    # Replace with actual last values from your notebook
    LAST_SALES = 50000   # Example - CHANGE THIS
    LAST_MA_3  = 48000
    LAST_MA_6  = 47000
    LAST_MA_12 = 46000

def create_future_features(month, holiday):
    holiday = 1 if holiday.lower() in ['yes', 'y', 'true'] else 0
    
    data = pd.DataFrame({
        'Month': [month],
        'Holiday': [holiday],
        'Lag_1': [LAST_SALES],
        'MA_3': [LAST_MA_3],
        'MA_6': [LAST_MA_6],
        'MA_12': [LAST_MA_12]
    })
    return data

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        store_name = data.get('store_name', 'Store')
        month = int(data['month'])
        year = int(data.get('year', 2025))
        holiday = data['holiday']

        if not (1 <= month <= 12):
            return jsonify({'error': 'Month must be between 1 and 12'}), 400

        future_x = create_future_features(month, holiday)
        prediction = model.predict(future_x)[0]

        result = {
            'status': 'success',
            'store': store_name,
            'month': month,
            'year': year,
            'holiday': 'Yes' if holiday else 'No',
            'predicted_sales': round(prediction, 2)
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)