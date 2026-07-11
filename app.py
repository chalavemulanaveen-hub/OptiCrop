from flask import Flask, render_template, request
import joblib
import numpy as np

from crop_info import crop_data
from database import create_database, save_prediction, get_history, total_predictions

app = Flask(__name__)

# Create Database
create_database()

# Load Model
model = joblib.load("saved_models/model.pkl")
scaler = joblib.load("saved_models/scaler.pkl")
encoder = joblib.load("saved_models/label_encoder.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/team")
def team():
    return render_template("team.html")


@app.route("/history")
def history():

    history = get_history()

    return render_template(
        "history.html",
        history=history
    )


@app.route("/dashboard")
def dashboard():

    history = get_history()

    total = total_predictions()

    return render_template(
        "dashboard.html",
        history=history,
        total=total
    )


@app.route("/predict", methods=["POST"])
def predict():

    N = float(request.form["N"])
    P = float(request.form["P"])
    K = float(request.form["K"])

    temperature = float(request.form["temperature"])
    humidity = float(request.form["humidity"])
    ph = float(request.form["ph"])
    rainfall = float(request.form["rainfall"])

    input_data = np.array([[
        N,
        P,
        K,
        temperature,
        humidity,
        ph,
        rainfall
    ]])

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)

    crop = encoder.inverse_transform(prediction)[0]

    save_prediction(
        N,
        P,
        K,
        temperature,
        humidity,
        ph,
        rainfall,
        crop
    )

    info = crop_data.get(crop, {})

    return render_template(
        "result.html",
        prediction=crop,
        info=info
    )


if __name__ == "__main__":
    app.run(debug=True)