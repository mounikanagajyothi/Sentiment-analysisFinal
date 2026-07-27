from flask import Flask, request, jsonify

from predict import predict_sentiment

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    feedback = str(data.get("feedback", "")).strip()

    if not feedback:
        return jsonify({"error": "feedback is required"}), 400

    sentiment, confidence = predict_sentiment(feedback)

    return jsonify({
        "sentiment": sentiment,
        "score": round(confidence * 100),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
