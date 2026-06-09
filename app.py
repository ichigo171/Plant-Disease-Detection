"""
Plant Disease Detection — Flask Web Application
================================================
Serves the premium web interface for disease prediction.
"""

import os
import uuid
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

import config
from models import load_model
from utils import predict_image
from disease_info import get_disease_info, get_severity_color

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max upload
app.config["UPLOAD_FOLDER"] = config.UPLOAD_DIR

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

# Cache loaded models
loaded_models = {}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_model(model_name: str):
    """Lazy-load and cache models."""
    if model_name not in loaded_models:
        try:
            loaded_models[model_name] = load_model(model_name)
            print(f"✅ Loaded {model_name} model")
        except Exception as e:
            print(f"❌ Failed to load {model_name}: {e}")
            return None
    return loaded_models[model_name]


@app.route("/")
def index():
    """Serve the main page."""
    return render_template("index.html",
                           class_names=config.CLASS_NAMES,
                           num_classes=config.NUM_CLASSES)


@app.route("/predict", methods=["POST"])
def predict():
    """Handle image upload and return prediction."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    # Get model choice
    model_name = request.form.get("model", "efficientnet")
    if model_name not in config.MODEL_CHOICES:
        return jsonify({"error": f"Invalid model. Choose: {config.MODEL_CHOICES}"}), 400

    # Load model
    model = get_model(model_name)
    if model is None:
        return jsonify({"error": f"Model '{model_name}' not available. Train it first."}), 503

    # Save uploaded file
    filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        # Run prediction
        results = predict_image(model, filepath, top_k=5)

        # Add disease info to top prediction
        top_class = results[0]["class_name"]
        disease = get_disease_info(top_class)
        disease["severity_color"] = get_severity_color(disease["severity"])

        response = {
            "success": True,
            "model": model_name,
            "predictions": results,
            "disease_info": disease,
        }

    except Exception as e:
        response = {"error": f"Prediction failed: {str(e)}"}
        return jsonify(response), 500

    finally:
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)

    return jsonify(response)


@app.route("/api/model-info")
def model_info():
    """Return model and dataset metadata."""
    available_models = []
    for name in config.MODEL_CHOICES:
        ckpt_path = config.get_checkpoint_path(name)
        available_models.append({
            "name": name,
            "available": os.path.exists(ckpt_path),
        })

    return jsonify({
        "classes": config.NUM_CLASSES,
        "class_names": [config.CLASS_LABELS[n] for n in config.CLASS_NAMES],
        "models": available_models,
        "device": str(config.DEVICE),
    })


if __name__ == "__main__":
    print("\n🌿 Plant Disease Detection — Web Server")
    print(f"   Device: {config.DEVICE}")
    print(f"   Classes: {config.NUM_CLASSES}")
    print(f"   Open: http://localhost:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
