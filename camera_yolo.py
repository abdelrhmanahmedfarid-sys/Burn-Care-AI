"""
BurnScan AI — Raspberry Pi Detection Server
============================================
YOLOv4 via OpenCV DNN + Pi Camera Module (CSI)
Serves results on  http://<PI_IP>:5050/status

Requirements (install on Pi):
    pip install flask flask-cors opencv-python-headless numpy
    sudo apt install python3-picamera2   # or: pip install picamera2

Model files expected in same directory as this script:
    burn_model.cfg      ← YOLOv4 Darknet config
    burn_model.weights  ← YOLOv4 trained weights
    burn_model.names    ← one class name per line

If you have a .pt (PyTorch) file instead, see the NOTE at the bottom.
"""

import cv2
import numpy as np
import time
import threading
import json
import datetime
from flask import Flask, jsonify
from flask_cors import CORS

# ─────────────────────────────────────────
#  CONFIG — edit these paths if needed
# ─────────────────────────────────────────
MODEL_CFG     = "burn_model.cfg"
MODEL_WEIGHTS = "burn_model.weights"
MODEL_NAMES   = "burn_model.names"   # one class per line

CONF_THRESHOLD  = 0.45   # minimum detection confidence
NMS_THRESHOLD   = 0.40   # non-max suppression overlap threshold
INPUT_SIZE      = 416    # YOLOv4 default; try 608 for better accuracy (slower)
FLASK_PORT      = 5050
CAMERA_INDEX    = 0      # 0 = default Pi Camera via libcamera/v4l2

# ─────────────────────────────────────────
#  CLASS NAME → BURN DEGREE MAPPING
#  (handles the messy Roboflow names)
# ─────────────────────────────────────────
CLASS_MAP = {
    # exact names from data.yaml → clean website label
    "First-Degree":                   "First-Degree",
    "Second-Degree":                  "Second-Degree",
    "severe -burn-third- forth":      "Severe-Burn-Third-Forth",
    "PFA - v5 2024-05-21 2-10pm":     "First-Degree",   # PFA = first-aid ~ first degree
    "------------------------------":  None,             # ignore noise class
}

def map_class(raw_name: str) -> str | None:
    """Return cleaned burn degree label, or None to skip the detection."""
    clean = raw_name.strip()
    if clean in CLASS_MAP:
        return CLASS_MAP[clean]
    # Fuzzy fallback by keyword
    lc = clean.lower()
    if "first"  in lc:               return "First-Degree"
    if "second" in lc:               return "Second-Degree"
    if "third"  in lc or "forth" in lc or "severe" in lc:
        return "Severe-Burn-Third-Forth"
    return None   # unknown — skip

# ─────────────────────────────────────────
#  LOAD YOLO MODEL
# ─────────────────────────────────────────
def load_model():
    print("[BURNSCAN] Loading YOLOv4 model …")
    net = cv2.dnn.readNetFromDarknet(MODEL_CFG, MODEL_WEIGHTS)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)   # Pi has no GPU

    with open(MODEL_NAMES, "r") as f:
        class_names = [line.strip() for line in f.readlines()]

    layer_names   = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

    print(f"[BURNSCAN] Model loaded. Classes: {class_names}")
    return net, class_names, output_layers

# ─────────────────────────────────────────
#  PI CAMERA CAPTURE
# ─────────────────────────────────────────
def open_camera():
    """
    Try Picamera2 first (newer Pi OS), fall back to OpenCV VideoCapture.
    Returns an object with a .read() method that returns (success, frame).
    """
    try:
        from picamera2 import Picamera2
        class PiCam2Wrapper:
            def __init__(self):
                self.cam = Picamera2()
                cfg = self.cam.create_preview_configuration(
                    main={"size": (640, 480), "format": "BGR888"})
                self.cam.configure(cfg)
                self.cam.start()
                time.sleep(0.5)
            def read(self):
                frame = self.cam.capture_array()
                return True, frame
            def release(self):
                self.cam.stop()
        print("[BURNSCAN] Using Picamera2 (CSI ribbon)")
        return PiCam2Wrapper()
    except Exception as e:
        print(f"[BURNSCAN] Picamera2 not available ({e}), trying OpenCV VideoCapture …")
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            raise RuntimeError("Cannot open camera. Check connection and try again.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("[BURNSCAN] Using OpenCV VideoCapture")
        return cap

# ─────────────────────────────────────────
#  INFERENCE
# ─────────────────────────────────────────
def run_inference(frame, net, class_names, output_layers):
    """
    Returns list of dicts:
        [{"burn_degree": "First-Degree", "confidence": 93.2, "box": [x,y,w,h]}, …]
    """
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        frame, 1/255.0, (INPUT_SIZE, INPUT_SIZE),
        swapRB=True, crop=False)
    net.setInput(blob)
    layer_outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []
    for output in layer_outputs:
        for detection in output:
            scores     = detection[5:]
            class_id   = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence < CONF_THRESHOLD:
                continue
            cx, cy, dw, dh = detection[:4]
            x = int((cx - dw / 2) * w)
            y = int((cy - dh / 2) * h)
            boxes.append([x, y, int(dw * w), int(dh * h)])
            confidences.append(confidence)
            class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD)
    results = []
    if len(indices) > 0:
        for i in indices.flatten():
            raw_name = class_names[class_ids[i]] if class_ids[i] < len(class_names) else "Unknown"
            clean    = map_class(raw_name)
            if clean is None:
                continue   # skip noise/unknown class
            results.append({
                "burn_degree": clean,
                "confidence":  round(confidences[i] * 100, 1),
                "box":         boxes[i],
            })
    return results

# ─────────────────────────────────────────
#  DETECTION LOOP (runs in background thread)
# ─────────────────────────────────────────
latest_result = {}
result_lock   = threading.Lock()

def detection_loop():
    global latest_result
    net, class_names, output_layers = load_model()
    camera = open_camera()
    print("[BURNSCAN] Detection loop started …")

    while True:
        ok, frame = camera.read()
        if not ok or frame is None:
            print("[BURNSCAN] Camera read failed, retrying …")
            time.sleep(0.5)
            continue

        detections = run_inference(frame, net, class_names, output_layers)

        if detections:
            # Pick the detection with the highest confidence
            best = max(detections, key=lambda d: d["confidence"])
            payload = {
                "burn_degree": best["burn_degree"],
                "confidence":  best["confidence"],
                "timestamp":   datetime.datetime.now().isoformat(),
                "all_detections": detections,
            }
            with result_lock:
                latest_result = payload
            print(f"[BURNSCAN] {best['burn_degree']}  {best['confidence']}%")

        time.sleep(0.1)   # ~10 fps max; Pi may be slower naturally

# ─────────────────────────────────────────
#  FLASK API
# ─────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # allow cross-origin requests from the website

@app.route("/status")
def status():
    with result_lock:
        result = dict(latest_result)
    return jsonify({
        "ok":            True,
        "latest_result": result if result else None,
    })

@app.route("/health")
def health():
    return jsonify({"status": "running", "time": datetime.datetime.now().isoformat()})

# ─────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────
if __name__ == "__main__":
    # Start YOLO detection in background
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()

    print(f"[BURNSCAN] Flask server starting on port {FLASK_PORT} …")
    print(f"[BURNSCAN] Access from your PC:  http://<PI_IP>:{FLASK_PORT}/status")
    app.run(host="0.0.0.0", port=FLASK_PORT, debug=False)


# ─────────────────────────────────────────
#  NOTE: If your model is a .pt file
# ─────────────────────────────────────────
# Replace load_model() and run_inference() with:
#
#   from ultralytics import YOLO
#   model = YOLO("burn_model.pt")
#
#   def run_inference(frame, model, *_):
#       results = model(frame, conf=CONF_THRESHOLD)[0]
#       out = []
#       for box in results.boxes:
#           raw = results.names[int(box.cls)]
#           clean = map_class(raw)
#           if clean:
#               out.append({"burn_degree": clean,
#                           "confidence": round(float(box.conf)*100, 1),
#                           "box": box.xyxy[0].tolist()})
#       return out
