from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# -------------------------
# Load model and metadata
# -------------------------
try:
    print("Loading models...")

    with open("iris_logistic_regression.pkl", "rb") as f:
        model = pickle.load(f)

    with open("feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)

    with open("target_names.pkl", "rb") as f:
        target_names = pickle.load(f)

    print("Models loaded successfully!")

except Exception as e:
    raise RuntimeError(f"Failed to load model files: {e}")


# -------------------------
# Routes
# -------------------------
@app.route("/")
def home():
    return render_template(
        "index.html",
        feature_names=feature_names,
        target_names=target_names
    )


@app.route("/api/info", methods=["GET"])
def get_info():
    return jsonify({
        "features": feature_names,
        "target_classes": list(target_names),
        "description": "Iris Flower Classification API",
        "feature_order": feature_names
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if data is None:
            return jsonify({"error": "Invalid or missing JSON"}), 400

        features = data.get("features")

        if features is None:
            return jsonify({"error": "Features are required"}), 400

        if not isinstance(features, list):
            return jsonify({"error": "Features must be a list"}), 400

        if len(features) != 4:
            return jsonify({"error": "Expected exactly 4 features"}), 400

        # Convert to float and validate
        try:
            features = [float(x) for x in features]
        except ValueError:
            return jsonify({"error": "All features must be numeric"}), 400

        features_array = np.array([features])

        # Prediction
        prediction_index = int(model.predict(features_array)[0])
        predicted_class = target_names[prediction_index]

        # Probabilities (if supported)
        probabilities = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features_array)[0]
            probabilities = {
                target_names[i]: float(probs[i])
                for i in range(len(target_names))
            }

        response = {
            "prediction": predicted_class,
            "prediction_index": prediction_index,
            "input_features": {
                feature_names[i]: features[i]
                for i in range(len(features))
            },
            "probabilities": probabilities
        }

        return jsonify(response), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


# -------------------------
# App entry point
# -------------------------
if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "true").lower() == "true"
    app.run(host="0.0.0.0", port=5000, debug=debug_mode)
