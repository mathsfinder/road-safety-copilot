
import os
import cv2
import numpy as np

from flask_cors import CORS
from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv
from google import genai
from google.genai import types
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

load_dotenv()

app = Flask(__name__)
CORS(app, origins=["https://mathsfinder.github.io"])

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"
ROBOFLOW_MODEL = "pothole-detection-bqu6s-dwjbo/1"

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# Initialize Roboflow client
roboflow_client = None

if ROBOFLOW_API_KEY:
    roboflow_client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key=ROBOFLOW_API_KEY
    ).configure(
        InferenceConfiguration(api_key_transport="header")
    )


@app.route("/")
def home():
    return send_from_directory(".", "index.html")


# EXISTING FEATURE: Uploaded image analysis using Gemini
@app.route("/api/detect", methods=["POST"])
def detect():

    if not GEMINI_API_KEY:
        return jsonify({
            "error": "Gemini API key is missing."
        }), 500

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload a road image."
        }), 400

    image = request.files["image"]

    if not image.filename:
        return jsonify({
            "error": "No image selected."
        }), 400

    if image.mimetype not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        return jsonify({
            "error": "Please upload a JPG, PNG or WEBP image."
        }), 400

    image_data = image.read()

    if not image_data:
        return jsonify({
            "error": "The uploaded image is empty."
        }), 400

    prompt = """
    You are a road safety image analysis assistant.

    Carefully examine the uploaded photograph.

    Determine whether a pothole is visibly present.

    Give your response in this format:

    DETECTION: POTHOLE DETECTED / NO POTHOLE DETECTED / UNCERTAIN

    SEVERITY: LOW / MODERATE / HIGH / NOT APPLICABLE

    EXPLANATION: Briefly explain the visible evidence.

    SAFETY ADVICE: Give practical road safety advice.

    Important:
    - Do not assume every road defect is a pothole.
    - Do not invent details that cannot be seen.
    - If the image is unclear or does not show a road,
      return UNCERTAIN.
    - Severity is only a visual estimate, not an engineering assessment.
    """

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=image_data,
                    mime_type=image.mimetype
                )
            ]
        )

        analysis = response.text

        if not analysis:
            return jsonify({
                "error": "The AI returned an empty response."
            }), 502

        return jsonify({
            "analysis": analysis
        })

    except Exception as e:
        print("Gemini API error:", str(e))

        return jsonify({
            "error": "Gemini could not analyse the image."
        }), 502


# NEW FEATURE: Live camera frame detection using Roboflow
@app.route("/api/detect-frame", methods=["POST"])
def detect_frame():

    if not roboflow_client:
        return jsonify({
            "error": "Roboflow API key is missing."
        }), 500

    if "image" not in request.files:
        return jsonify({
            "error": "No camera frame received."
        }), 400

    image_file = request.files["image"]
    image_data = image_file.read()

    if not image_data:
        return jsonify({
            "error": "Empty camera frame."
        }), 400

    try:
        # Convert received image into an OpenCV frame
        frame = cv2.imdecode(
            np.frombuffer(image_data, np.uint8),
            cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({
                "error": "Could not read camera frame."
            }), 400

        height, width = frame.shape[:2]

        # Send frame to Roboflow
        result = roboflow_client.infer(
            frame,
            model_id=ROBOFLOW_MODEL
        )

        predictions = []

        for p in result.get("predictions", []):

            if p.get("class", "").lower() != "pothole":
                continue

            predictions.append({
                "x": p["x"],
                "y": p["y"],
                "width": p["width"],
                "height": p["height"],
                "confidence": p["confidence"],
                "class": p["class"]
            })

        return jsonify({
            "success": True,
            "image_width": width,
            "image_height": height,
            "predictions": predictions
        })

    except Exception as e:
        print("Roboflow detection error:", str(e))

        return jsonify({
            "error": "Live pothole detection failed. Please try again."
        }), 502


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Image must be smaller than 8 MB."
    }), 413


if __name__ == "__main__":
    app.run(debug=False)
