from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("electricity_model (5).pkl")

# Feature order as per the model
feature_order = ['Fan','Refrigerator','AirConditioner','Television','Monitor','Month','MonthlyHours','TariffRate']

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error_message = None

    if request.method == "POST":
        try:
            # Get input values from form
            input_dict = {
                'Fan': float(request.form.get("Fan")),
                'Refrigerator': float(request.form.get("Refrigerator")),
                'AirConditioner': float(request.form.get("AirConditioner")),
                'Television': float(request.form.get("Television")),
                'Monitor': float(request.form.get("Monitor")),
                'Month': int(request.form.get("Month")),
                'MonthlyHours': float(request.form.get("MonthlyHours")),
                'TariffRate': float(request.form.get("TariffRate"))
            }

            # Create DataFrame and ensure correct column order
            df = pd.DataFrame([input_dict])[feature_order]

            # Predict electricity bill
            prediction = round(model.predict(df)[0], 2)

        except Exception as e:
            error_message = str(e)

    return render_template("index.html", prediction=prediction, error_message=error_message)


if __name__ == "__main__":
    app.run(debug=True)

