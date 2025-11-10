"""
Python file for Heart Attack Prediction API

Author: Mahesh Tambe
EmpCode: 3199058
Email: mahesh.tambe@nagarro.com

Description:
    Home Assignment - Data Science, AI, and Machine Learning | NAGP 2025 Technology Band III Batch

Problem Objective:
    Based on given information, the ML model should be able to predict
    if a person is likely to have a heart attack or not.
"""

from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

#Load model and feature order
model = pickle.load(open("model/heart_attack_model.pkl", "rb"))
feature_order = pickle.load(open("model/feature_order.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    input_features = data.get("features", [])

    # Validate input length
    if len(input_features) != len(feature_order):
        return jsonify({
            "error": f"Expected {len(feature_order)} features, got {len(input_features)}"
        }), 400

    # Predict and return confidence
    input_array = np.array(input_features).reshape(1, -1)
    prediction = model.predict(input_array)[0]
    confidence = model.predict_proba(input_array)[0][int(prediction)]

    return jsonify({
        "HeartAttackRisk": int(prediction),
        "Confidence": round(confidence, 3)
    })

if __name__ == "__main__":
    app.run(debug=True)