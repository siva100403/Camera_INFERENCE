import cv2
import json
import time
import threading
import numpy as np
import tensorflow as tf
from awscrt import mqtt5
from awsiot import mqtt5_client_builder

# =====================================================
# AWS IOT CONFIG
# =====================================================

ENDPOINT       = "ah1oq1ybo90e5-ats.iot.ap-south-1.amazonaws.com"
CLIENT_ID      = "Infclient001"
REQUEST_TOPIC  = "chewie/dev/v1/things/ChewieFE010014/InfReq"
RESPONSE_TOPIC = "chewie/dev/v1/things/ChewieFE010014/InfRes"

ROOT_CA     = r"D:\AWS Certificates for  AI Inference\AmazonRootCA1.pem"
CERT_FILE   = r"D:\AWS Certificates for  AI Inference\e13d3f178099ac32d50cda85b804ca5bf30e91317091bbb784d4df3ea030cc22-certificate.pem.crt"
PRIVATE_KEY = r"D:\AWS Certificates for  AI Inference\e13d3f178099ac32d50cda85b804ca5bf30e91317091bbb784d4df3ea030cc22-private.pem.key"

# =====================================================
# MODEL CONFIG
# =====================================================

MODEL_PATH = r"C:\Users\Admin\Downloads\VOC_Dataset\classification-precision-cpu-2026-06-04T17-36-47.011Z_in-float32_out-float32.tflite"

CLASSES = ["Empty", "Non-Empty"]

# =====================================================
# LOAD MODEL
# =====================================================

print("Loading TFLite model...")

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Model Loaded")

# =====================================================
# CAMERA  —  ONLY index 1, no fallback
# =====================================================

print("Opening Camera...")

cap = None

_cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if _cap.isOpened():
    _cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    _cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok = False
    for _ in range(10):
        ret, _ = _cap.read()
        if ret:
            ok = True
    if ok:
        cap = _cap
        print("Camera Ready (index 1)")
    else:
        _cap.release()
        print("ERROR: Camera index 1 found but could not read frames")
else:
    _cap.release()
    print("ERROR: Camera index 1 not connected")

CAMERA_AVAILABLE = cap is not None

# =====================================================
# CONTINUOUS FRAME READER THREAD
# =====================================================

_latest_frame      = None
_latest_frame_lock = threading.Lock()
_reader_running    = True

def frame_reader_thread():
    global _latest_frame, _reader_running
    while _reader_running:
        if cap is not None and cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                with _latest_frame_lock:
                    _latest_frame = frame.copy()
        else:
            time.sleep(0.05)

if CAMERA_AVAILABLE:
    reader_thread = threading.Thread(
        target=frame_reader_thread,
        daemon=True
    )
    reader_thread.start()
    time.sleep(1.0)
    print("Frame reader running")

# =====================================================
# DISPLAY STATE
# =====================================================

_display_frame = None
_display_crop  = None
_display_96    = None
_display_lock  = threading.Lock()

# =====================================================
# INFERENCE FUNCTION
# =====================================================

def run_inference():
    global _display_frame, _display_crop, _display_96

    if not CAMERA_AVAILABLE:
        return {"status": "camera_error", "prediction": "Invalid"}

    with _latest_frame_lock:
        if _latest_frame is None:
            return {"status": "camera_error", "prediction": "Invalid"}
        frame = _latest_frame.copy()

    # ── preprocessing ────────────────────────────────
    frame       = cv2.resize(frame, (640, 480))
    crop        = frame[:, 80:560]
    model_input = cv2.resize(crop, (96, 96))
    rgb         = cv2.cvtColor(model_input, cv2.COLOR_BGR2RGB)

    input_tensor = rgb.astype(np.float32)
    input_tensor = (input_tensor / 127.5) - 1.0
    input_tensor = np.expand_dims(input_tensor, axis=0)

    # ── inference ────────────────────────────────────
    t1 = time.perf_counter()
    interpreter.set_tensor(input_details[0]["index"], input_tensor)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]["index"])
    t2 = time.perf_counter()

    inference_ms = (t2 - t1) * 1000.0
    output       = np.squeeze(output)

    if abs(np.sum(output) - 1.0) < 0.05:
        probs = output
    else:
        exp_s = np.exp(output - np.max(output))
        probs = exp_s / np.sum(exp_s)

    empty_prob    = float(probs[0]) * 100
    nonempty_prob = float(probs[1]) * 100
    class_id      = int(np.argmax(probs))
    prediction    = CLASSES[class_id]

    print("\n========== RESULT ==========")
    print(f"Prediction : {prediction}")
    print(f"Empty      : {empty_prob:.2f}%")
    print(f"Non-Empty  : {nonempty_prob:.2f}%")
    print(f"Inference  : {inference_ms:.2f} ms")
    print("============================")

    # ── annotate frame ───────────────────────────────
    color     = (0, 255, 0) if prediction == "Empty" else (0, 0, 255)
    annotated = frame.copy()

    cv2.rectangle(annotated, (80, 0), (560, 480), color, 2)
    cv2.putText(annotated, f"Prediction: {prediction}",
                (10, 35),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(annotated, f"Empty: {empty_prob:.2f}%",
                (10, 75),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(annotated, f"Non-Empty: {nonempty_prob:.2f}%",
                (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(annotated, f"Inference: {inference_ms:.2f} ms",
                (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

    with _display_lock:
        _display_frame = annotated
        _display_crop  = crop
        _display_96    = model_input

    return {
        "status":       "success",
        "prediction":   prediction,
        "inference_ms": round(inference_ms, 2)
    }

# =====================================================
# PUBLISH RESPONSE
# =====================================================

def publish_response(response_dict):
    payload = json.dumps(response_dict)
    client.publish(
        mqtt5.PublishPacket(
            topic=RESPONSE_TOPIC,
            payload=payload,
            qos=mqtt5.QoS.AT_LEAST_ONCE
        )
    )
    print("\nPublished:", payload)

# =====================================================
# MQTT MESSAGE CALLBACK
# =====================================================

def on_message_received(publish_packet_data):

    publish_packet = publish_packet_data.publish_packet
    topic   = publish_packet.topic
    payload = publish_packet.payload.decode("utf-8")

    print(f"\nRequest Received | Topic: {topic}")
    print("Payload:", payload)

    ver        = 1
    msg_id     = ""
    ts         = ""
    thing_name = ""

    try:
        request    = json.loads(payload)
        ver        = request.get("ver",        1)
        msg_id     = request.get("msgId",     "")
        ts         = request.get("ts",        "")
        thing_name = request.get("thingName", "")

        result = run_inference()

        if result["status"] == "success":
            response = {
                "ver":       ver,
                "msgType":   "InfRes",
                "msgId":     msg_id,
                "ts":        ts,
                "thingName": thing_name,
                "payload": {
                    "AIModel":    "PresenceDetection",
                    "result":     "Success",
                    "InfOutcome": result["prediction"]
                }
            }
        else:
            # camera_error or any other failure
            response = {
                "ver":       ver,
                "msgType":   "InfRes",
                "msgId":     msg_id,
                "ts":        ts,
                "thingName": thing_name,
                "payload": {
                    "AIModel":    "PresenceDetection",
                    "result":     "Failure",
                    "InfOutcome": "Invalid"
                }
            }

    except Exception as e:
        print("ERROR:", str(e))
        response = {
            "ver":       ver,
            "msgType":   "InfRes",
            "msgId":     msg_id,
            "ts":        ts,
            "thingName": thing_name,
            "payload": {
                "AIModel":    "PresenceDetection",
                "result":     "Failure",
                "InfOutcome": "Invalid"
            }
        }

    publish_response(response)

# =====================================================
# MQTT LIFECYCLE
# =====================================================

def on_lifecycle_stopped(data):
    print("Connection stopped")

# =====================================================
# CREATE & CONNECT MQTT CLIENT
# =====================================================

client = mqtt5_client_builder.mtls_from_path(
    endpoint=ENDPOINT,
    cert_filepath=CERT_FILE,
    pri_key_filepath=PRIVATE_KEY,
    ca_filepath=ROOT_CA,
    client_id=CLIENT_ID,
    on_publish_received=on_message_received,
    on_lifecycle_stopped=on_lifecycle_stopped
)

print("Connecting to AWS IoT...")
client.start()
time.sleep(3)
print("Connected")

# =====================================================
# SUBSCRIBE
# =====================================================

client.subscribe(
    subscribe_packet=mqtt5.SubscribePacket(
        subscriptions=[
            mqtt5.Subscription(
                topic_filter=REQUEST_TOPIC,
                qos=mqtt5.QoS.AT_LEAST_ONCE
            )
        ]
    )
).result()

print("Subscribed:", REQUEST_TOPIC)

# =====================================================
# MAIN LOOP
# =====================================================

print("\nWaiting for inference requests...")
print(f"Publish requests to:\n  {REQUEST_TOPIC}")
print("Press ESC in any OpenCV window to exit.\n")

while True:

    with _display_lock:
        show_frame = _display_frame.copy() if _display_frame is not None else None
        show_crop  = _display_crop.copy()  if _display_crop  is not None else None
        show_96    = _display_96.copy()    if _display_96    is not None else None

    if show_frame is not None:
        cv2.imshow("Live Camera + AI", show_frame)

    if show_crop is not None:
        cv2.imshow("480x480 Crop", show_crop)

    if show_96 is not None:
        preview = cv2.resize(show_96, (384, 384),
                             interpolation=cv2.INTER_NEAREST)
        cv2.imshow("96x96 Model Input", preview)

    key = cv2.waitKey(30)
    if key == 27:
        break

# =====================================================
# CLEANUP
# =====================================================

_reader_running = False
client.stop()

if cap is not None:
    cap.release()

cv2.destroyAllWindows()
print("Exited cleanly.")