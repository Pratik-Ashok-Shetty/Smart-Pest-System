"""
Smart Pest Detection Dashboard - 5 Class Version
Classes: Aphid, Whitefly, Healthy, Tomato_Blight, Fall_Armyworm
"""

import os
import json
import uuid
import threading
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify
import paho.mqtt.client as mqtt
import ssl
from PIL import Image
import tensorflow as tf

# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
HIVEMQ_BROKER    = "4b9d5e262d014e23aa8494eba78564ab.s1.eu.hivemq.cloud"
HIVEMQ_PORT      = 8883
HIVEMQ_USER      = "esp32"
HIVEMQ_PASS      = "Esp321234"
HIVEMQ_CLIENT    = "Flask_Dashboard_001"

MODEL_PATH       = os.path.join("..", "ml_model", "pest_model.h5")
CLASS_NAMES_PATH = os.path.join("..", "ml_model", "class_names.json")
UPLOAD_FOLDER    = os.path.join("static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}
IMG_SIZE = (224, 224)

# Pest classes — any class not in this list = no spray
PEST_CLASSES = ["Aphid", "Whitefly", "Tomato_Blight", "Fall_Armyworm"]
HEALTHY_CLASSES = ["Healthy"]

# ─────────────────────────────────────────────
#  Flask App
# ─────────────────────────────────────────────
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ─────────────────────────────────────────────
#  Shared State
# ─────────────────────────────────────────────
state = {
    "sensors":    {"temperature": "--", "humidity": "--", "moisture": "--"},
    "prediction": {"pest": "--", "confidence": "--", "is_pest": False, "spraying": False},
    "servo":      {"angle": 0, "status": "Idle"},
    "pump":       {"status": "OFF"},
    "log":        [],
    "mqtt_connected": False
}

def add_log(message: str):
    entry = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
    state["log"].insert(0, entry)
    state["log"] = state["log"][:50]
    print(entry)

# ─────────────────────────────────────────────
#  ML Model
# ─────────────────────────────────────────────
model       = None
class_names = []

def load_model():
    global model, class_names
    try:
        if os.path.exists(MODEL_PATH):
            print("Loading ML model...")
            model = tf.keras.models.load_model(MODEL_PATH)
            print("ML model loaded successfully.")
        else:
            print(f"WARNING: Model not found at {MODEL_PATH}")
        if os.path.exists(CLASS_NAMES_PATH):
            with open(CLASS_NAMES_PATH) as f:
                class_names = json.load(f)
            print(f"Class names: {class_names}")
        else:
            class_names = ["Aphid", "Whitefly", "Healthy", "Tomato_Blight", "Fall_Armyworm"]
    except Exception as e:
        print(f"Model load error: {e}")

# ─────────────────────────────────────────────
#  MQTT
# ─────────────────────────────────────────────
mqtt_client = mqtt.Client(client_id=HIVEMQ_CLIENT, protocol=mqtt.MQTTv311)
mqtt_client.username_pw_set(HIVEMQ_USER, HIVEMQ_PASS)
mqtt_client.tls_set(cert_reqs=ssl.CERT_NONE)
mqtt_client.tls_insecure_set(True)

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        state["mqtt_connected"] = True
        add_log("MQTT Broker connected ✓")
        client.subscribe("pest/sensors")
        client.subscribe("pest/status")
    else:
        state["mqtt_connected"] = False
        add_log(f"MQTT failed RC={rc}")

def on_disconnect(client, userdata, rc):
    state["mqtt_connected"] = False
    add_log("MQTT disconnected.")

def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode("utf-8"))
    except:
        return
    if msg.topic == "pest/sensors":
        state["sensors"] = {
            "temperature": data.get("temperature", "--"),
            "humidity":    data.get("humidity",    "--"),
            "moisture":    data.get("moisture",    "--")
        }
    elif msg.topic == "pest/status":
        state["servo"]["angle"]  = data.get("servo_angle", 0)
        state["servo"]["status"] = data.get("servo_status", "Idle")
        state["pump"]["status"]  = data.get("pump_status", "OFF")
        state["prediction"]["spraying"] = (data.get("pump_status") == "ON")
        if data.get("servo_status") == "Done":
            state["prediction"]["spraying"] = False
            add_log("Sweep complete.")

mqtt_client.on_connect    = on_connect
mqtt_client.on_disconnect = on_disconnect
mqtt_client.on_message    = on_message

def mqtt_thread():
    try:
        mqtt_client.connect(HIVEMQ_BROKER, HIVEMQ_PORT, keepalive=60)
        mqtt_client.loop_forever()
    except Exception as e:
        add_log(f"MQTT error: {e}")

# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────
@app.route("/")
def dashboard():
    return render_template("dashboard.html")

@app.route("/api/state")
def api_state():
    return jsonify(state)

@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "image" not in request.files:
        return jsonify({"error": "No image"}), 400
    file = request.files["image"]
    ext  = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Invalid type"}), 400
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    add_log(f"Image uploaded: {filename}")
    return jsonify({"filename": filename, "url": f"/static/uploads/{filename}"})

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data     = request.get_json()
    filename = data.get("filename")
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    if not os.path.exists(filepath):
        return jsonify({"error": "File not found"}), 404

    # Demo mode
    if model is None:
        result = {"pest": "Aphid", "confidence": "96%", "is_pest": True, "demo": True}
        state["prediction"].update(result)
        send_spray_command()
        return jsonify(result)

    try:
        img   = Image.open(filepath).convert("RGB").resize(IMG_SIZE)
        arr   = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
        preds = model.predict(arr, verbose=0)[0]

        # Top prediction
        idx       = int(np.argmax(preds))
        conf      = float(np.max(preds))
        pest_name = class_names[idx]
        is_pest   = pest_name in PEST_CLASSES

        # Top 3 predictions for display
        top3_idx  = np.argsort(preds)[::-1][:3]
        top3      = [
            {"class": class_names[i], "confidence": f"{preds[i]*100:.1f}%"}
            for i in top3_idx
        ]

        result = {
            "pest":       pest_name,
            "confidence": f"{conf * 100:.1f}%",
            "is_pest":    is_pest,
            "top3":       top3,
            "demo":       False
        }

        state["prediction"].update(result)
        add_log(f"{'PEST' if is_pest else 'HEALTHY'}: {pest_name} ({conf*100:.1f}%)")

        if is_pest:
            send_spray_command()

        return jsonify(result)

    except Exception as e:
        add_log(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/spray", methods=["POST"])
def api_spray():
    send_spray_command()
    add_log("Manual spray triggered")
    return jsonify({"status": "Sweep command sent"})

@app.route("/api/home", methods=["POST"])
def api_home():
    mqtt_client.publish("pest/command", json.dumps({"action": "home"}))
    add_log("Home command sent")
    return jsonify({"status": "OK"})

def send_spray_command():
    payload = json.dumps({"action": "sweep_and_spray"})
    result  = mqtt_client.publish("pest/command", payload)
    if result.rc == mqtt.MQTT_ERR_SUCCESS:
        add_log("MQTT: sweep_and_spray sent to ESP32")
        state["prediction"]["spraying"] = True
    else:
        add_log(f"MQTT publish failed RC={result.rc}")

# ─────────────────────────────────────────────
#  Start
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("Smart Pest Detection Dashboard — 5 Classes")
    print("=" * 50)
    load_model()
    threading.Thread(target=mqtt_thread, daemon=True).start()
    print("\nDashboard: http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
