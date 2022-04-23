"""
Customer Churn Prediction — Flask Web App
Run with: python app.py
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

def load_artifacts():
    with open("models/best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_artifacts()
    MODEL_LOADED = True
except:
    MODEL_LOADED = False

CONTRACT_MAP      = {"Month-to-month": 0, "One year": 1, "Two year": 2}
INTERNET_MAP      = {"DSL": 0, "Fiber optic": 1, "No": 2}
PAYMENT_MAP       = {"Bank transfer": 0, "Credit card": 1, "Electronic check": 2, "Mailed check": 3}
TENURE_GROUP_MAP  = {"0-1yr": 0, "1-2yr": 1, "2-4yr": 2, "4+yr": 3}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded. Run src/train.py first."}), 500
    try:
        data = request.get_json() if request.is_json else request.form.to_dict()

        tenure          = float(data.get("tenure", 12))
        monthly_charges = float(data.get("MonthlyCharges", 65))
        total_charges   = float(data.get("TotalCharges", tenure * monthly_charges))
        senior          = int(data.get("SeniorCitizen", 0))
        partner         = int(data.get("Partner", 0))
        dependents      = int(data.get("Dependents", 0))
        phone_service   = int(data.get("PhoneService", 1))
        internet        = INTERNET_MAP.get(data.get("InternetService", "DSL"), 0)
        contract        = CONTRACT_MAP.get(data.get("Contract", "Month-to-month"), 0)
        payment         = PAYMENT_MAP.get(data.get("PaymentMethod", "Electronic check"), 2)
        gender          = 1 if data.get("gender", "Male") == "Male" else 0

        charges_per_month    = total_charges / (tenure + 1)
        tenure_group         = 0 if tenure <= 12 else (1 if tenure <= 24 else (2 if tenure <= 48 else 3))
        is_new               = 1 if tenure <= 3 else 0
        is_long_term         = 1 if tenure >= 48 else 0

        features = np.array([[
            gender, senior, partner, dependents, tenure, phone_service,
            internet, contract, payment, monthly_charges, total_charges,
            charges_per_month, tenure_group, is_new, is_long_term
        ]])

        features_scaled = scaler.transform(features)
        prediction  = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1] if hasattr(model, "predict_proba") else None

        return jsonify({
            "churn"      : int(prediction),
            "result"     : "⚠️ Likely to Churn" if prediction == 1 else "✅ Likely to Stay",
            "probability": round(float(probability), 4) if probability else None,
            "risk_level" : "High" if probability and probability > 0.7 else ("Medium" if probability and probability > 0.4 else "Low"),
            "status"     : "success"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL_LOADED})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
