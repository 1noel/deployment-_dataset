"""Flask app for the Isoko customer segmentation model (Question 1).

Routes
  GET  /                  dashboard (templates/index.html)
  GET  /api/data          all dashboard data (JSON)
  POST /api/predict       segment one customer, or a list of customers
  GET  /health            health check for Render
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / 'model' / 'isoko_model.joblib'
DATA_PATH = BASE / 'static' / 'dashboard_data.json'

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    import train_model
    train_model.main()

bundle = joblib.load(MODEL_PATH)
FEATURES = bundle['features']
LIMITS = {  # sensible input ranges, to reject impossible values
    'Age': (10, 100), 'MonthlyIncome_RWF': (0, 20_000_000), 'VisitsPerMonth': (0, 60),
    'AvgBasket_RWF': (0, 2_000_000), 'MoMoPayment_Percent': (0, 100),
    'Distance_km': (0, 100), 'Membership_Months': (0, 600),
}

app = Flask(__name__)


def predict_frame(frame):
    X = frame[FEATURES].astype(float).copy()
    X[bundle['skewed']] = np.log1p(X[bundle['skewed']])
    Xs = bundle['scaler'].transform(X)
    raw = bundle['kmeans'].predict(Xs)
    dists = bundle['kmeans'].transform(Xs)
    pcs = bundle['pca'].transform(Xs)[:, :2]
    out = []
    for i, label in enumerate(raw):
        c = int(bundle['relabel'][int(label)])
        seg = bundle['segments'][c]
        out.append({'cluster': c, 'segment': seg['name'], 'action': seg['action'],
                    'traits': seg['traits'],
                    'distance_to_centroid': round(float(dists[i, label]), 3),
                    'PC1': round(float(pcs[i, 0]), 3), 'PC2': round(float(pcs[i, 1]), 3)})
    return out


def parse_customer(rec):
    row, filled = {}, []
    for f in FEATURES:
        v = rec.get(f)
        if v is None or v == '':
            if f in bundle['medians']:
                row[f] = bundle['medians'][f]
                filled.append(f)
                continue
            raise ValueError(f'{f} is required')
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f'{f} must be a number')
        lo, hi = LIMITS[f]
        if not lo <= v <= hi:
            raise ValueError(f'{f} must be between {lo:,} and {hi:,}')
        row[f] = v
    return row, filled


@app.get('/')
def index():
    return render_template('index.html')


@app.get('/api/data')
def data():
    return send_from_directory(BASE / 'static', 'dashboard_data.json', mimetype='application/json')


@app.post('/api/predict')
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error='Send JSON: one customer object, or {"customers": [...]}'), 400
    records = payload.get('customers') if isinstance(payload, dict) and 'customers' in payload else payload
    single = isinstance(records, dict)
    if single:
        records = [records]
    if not isinstance(records, list) or not records or len(records) > 1000:
        return jsonify(error='Provide between 1 and 1000 customers'), 400
    rows, filled = [], []
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            return jsonify(error=f'Customer {i + 1} must be an object'), 400
        try:
            row, f = parse_customer(rec)
        except ValueError as e:
            return jsonify(error=f'Customer {i + 1}: {e}'), 400
        rows.append(row)
        filled.append(f)
    results = predict_frame(pd.DataFrame(rows))
    for res, rec, f in zip(results, records, filled):
        if rec.get('CustomerID'):
            res['CustomerID'] = str(rec['CustomerID'])
        if f:
            res['filled_with_median'] = f
    return jsonify(results[0] if single else {'results': results})


@app.get('/health')
def health():
    return {'status': 'ok'}


if __name__ == '__main__':
    app.run(debug=True, port=5000)
