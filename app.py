from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# load trained files
model = joblib.load("price_model.pkl")
city_enc = joblib.load("city_encoder.pkl")
furnish_enc = joblib.load("furnish_encoder.pkl")
# load encoders for categorical features
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
# encode categorical features
    city = city_enc.transform([data["city"]])[0]
    furnishing = furnish_enc.transform([data["furnishing"]])[0]

    features = np.array([[
        city,
        int(data["bhk"]),
        int(data["area_sqft"]),
        furnishing,
        int(data["bathroom"]),
        1 if data["parking"] == "Yes" else 0,
        int(data["property_age"])
    ]])

    price = model.predict(features)[0]
# return the predicted price and price per sqft
    return jsonify({
        "predicted_price": round(price,2),
        "price_per_sqft": round(price*100000/int(data["area_sqft"]),2)
    })
# Run the Flask app
if __name__ == "__main__":
    app.run(port=5000, debug=True)