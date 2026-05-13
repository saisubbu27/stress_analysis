from flask import Flask, render_template, request
import pickle
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


# Home Page
@app.route("/")
def home():
    return render_template("home.html")


# Analysis Page
@app.route("/analyze")
def analyze():
    return render_template("analyze.html")


# Prediction Page
@app.route("/predict", methods=["POST"])
def predict():

    text = request.form["text"]

    # Convert text
    data = vectorizer.transform([text])

    # Predict
    prediction = model.predict(data)[0]

    # Probability
    probability = model.predict_proba(data)[0]

    stress_prob = round(probability[1] * 100, 2)
    relaxed_prob = round(probability[0] * 100, 2)

    # Result text
    if prediction == 1:
        result = "Student Stress Detected"
    else:
        result = "Student Looks Relaxed"

    # Create graph
    labels = ["Relaxed", "Stressed"]
    values = [relaxed_prob, stress_prob]

    plt.figure(figsize=(5, 4))
    plt.bar(labels, values)

    plt.ylabel("Probability %")
    plt.title("Student Stress Graph")

    plt.savefig("static/graph.png")
    plt.close()

    return render_template(
        "result.html",
        result=result,
        stress_prob=stress_prob,
        relaxed_prob=relaxed_prob
    )


# Graph Page
@app.route("/graph")
def graph():
    return render_template("graph.html")


if __name__ == "__main__":
    app.run(debug=True)