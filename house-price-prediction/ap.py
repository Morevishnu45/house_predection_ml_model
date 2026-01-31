from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model/house_price_model.pkl", "rb"))
columns = pickle.load(open("model/columns.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    total_sqft = float(request.form['total_sqft'])
    bhk = int(request.form['bhk'])
    bath = int(request.form['bath'])
    location = request.form['location']

    x = np.zeros(len(columns))
    x[0] = total_sqft
    x[1] = bath
    x[2] = bhk

    if location in columns:
        loc_index = columns.get_loc(location)
        x[loc_index] = 1

    price = model.predict([x])[0]

    return render_template(
        "index.html",
        prediction=round(price, 2)
    )

if __name__ == "__main__":
    app.run(debug=True)
