from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# DEMO ONLY: synthetic training data so the project runs immediately.
# Replace this with a real, permissioned historical railway dataset before research evaluation.
def make_demo_data(n=1800, seed=42):
    rng = np.random.default_rng(seed)
    waiting = rng.integers(1, 101, n)
    travel_class = rng.choice(["SL", "3AC", "2AC", "1AC"], n, p=[.45, .30, .18, .07])
    days = rng.integers(0, 31, n)
    cancel_rate = rng.uniform(0, 0.55, n)
    busy_period = rng.integers(0, 2, n)
    class_factor = pd.Series(travel_class).map({"SL": 0.04, "3AC": 0.0, "2AC": -0.04, "1AC": -0.08}).to_numpy()
    score = 2.0 - waiting * .035 + cancel_rate * 3.0 - busy_period * .45 + days * .012 + class_factor
    probability = 1 / (1 + np.exp(-score))
    confirmed = (rng.random(n) < probability).astype(int)
    return pd.DataFrame({
        "waiting_list": waiting, "travel_class": travel_class,
        "days_to_journey": days, "cancellation_rate": cancel_rate,
        "busy_period": busy_period, "confirmed": confirmed
    })

df = make_demo_data()
class_encoder = LabelEncoder()
class_encoder.fit(["1AC", "2AC", "3AC", "SL"])

def features(frame):
    x = frame.copy()
    x["travel_class"] = class_encoder.transform(x["travel_class"])
    return x[["waiting_list", "travel_class", "days_to_journey", "cancellation_rate", "busy_period"]]

X = features(df[["waiting_list", "travel_class", "days_to_journey", "cancellation_rate", "busy_period"]])
y = df["confirmed"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)

dt_model = DecisionTreeClassifier(max_depth=6, min_samples_leaf=8, random_state=42)
rf_model = RandomForestClassifier(n_estimators=120, max_depth=8, min_samples_leaf=5, random_state=42)
dt_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

dt_accuracy = accuracy_score(y_test, dt_model.predict(X_test))
rf_accuracy = accuracy_score(y_test, rf_model.predict(X_test))

@app.route("/")
def home():
    return render_template("index.html", dt_acc=round(dt_accuracy*100, 1), rf_acc=round(rf_accuracy*100, 1))

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    cls = data.get("travel_class", "3AC")
    if cls not in class_encoder.classes_:
        return jsonify({"error": "Choose SL, 3AC, 2AC or 1AC."}), 400
    row = pd.DataFrame([{
        "waiting_list": int(data.get("waiting_list", 1)),
        "travel_class": cls,
        "days_to_journey": int(data.get("days_to_journey", 7)),
        "cancellation_rate": float(data.get("cancellation_rate", 0.15)),
        "busy_period": int(bool(data.get("busy_period", False)))
    }])
    x = features(row)
    dt_p = float(dt_model.predict_proba(x)[0][1])
    rf_p = float(rf_model.predict_proba(x)[0][1])
    hybrid_p = (dt_p + rf_p) / 2
    return jsonify({
        "decision_tree_probability": round(dt_p*100, 1),
        "random_forest_probability": round(rf_p*100, 1),
        "hybrid_probability": round(hybrid_p*100, 1),
        "estimated_status": "Higher estimated possibility" if hybrid_p >= .5 else "Lower estimated possibility",
        "notice": "Demo estimate trained on synthetic data. It is not an official railway prediction or ticket confirmation."
    })

@app.route("/api/recommend", methods=["POST"])
def recommend():
    data = request.get_json(force=True)
    source = str(data.get("source", "")).strip()
    destination = str(data.get("destination", "")).strip()
    max_hours = float(data.get("max_hours", 10))
    budget = float(data.get("budget", 1500))
    # Illustrative catalogue for interface demonstration; replace with authorized live train data.
    trains = [
        {"train":"Chennai–Coimbatore Express (sample)","source":"Chennai","destination":"Coimbatore","hours":7.2,"fare":420,"class":"SL"},
        {"train":"Intercity Express (sample)","source":"Chennai","destination":"Coimbatore","hours":6.1,"fare":680,"class":"CC"},
        {"train":"Chennai–Bengaluru Express (sample)","source":"Chennai","destination":"Bengaluru","hours":6.5,"fare":510,"class":"SL"},
        {"train":"Superfast Express (sample)","source":"Chennai","destination":"Bengaluru","hours":5.8,"fare":850,"class":"3AC"},
    ]
    matches = [t for t in trains if t["source"].lower()==source.lower() and t["destination"].lower()==destination.lower()]
    for t in matches:
        t["match_reason"] = "Matches route; " + ("within" if t["hours"] <= max_hours else "above") + " preferred duration; " + ("within" if t["fare"] <= budget else "above") + " budget."
        t["suitability"] = round(max(0, 100 - abs(t["hours"]-max_hours)*5 - max(0,t["fare"]-budget)/max(budget,1)*20), 1)
    matches.sort(key=lambda z: z["suitability"], reverse=True)
    return jsonify({"recommendations": matches, "notice": "Illustrative sample train catalogue only; not live schedules, fares or availability."})

@app.route("/api/tatkal", methods=["POST"])
def tatkal():
    data = request.get_json(force=True)
    required = ["source", "destination", "journey_date", "train"]
    missing = [k for k in required if not str(data.get(k, "")).strip()]
    if missing:
        return jsonify({"ok": False, "message": "Please complete: " + ", ".join(missing)}), 400
    return jsonify({
        "ok": True,
        "checklist": [
            "Verify the journey date, train and class on the official railway booking platform.",
            "Keep passenger details ready and check spelling before submitting.",
            "Review the applicable Tatkal booking rules and opening time on the official platform.",
            "Complete booking and payment only on the authorized railway platform."
        ],
        "notice": "This module prepares a checklist only. It does not automate booking, bypass queues or issue tickets."
    })

if __name__ == "__main__":
    app.run(debug=True)
