import os
import sys
import certifi 

# 🔥 THE SSL CERTIFICATE FIX
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

# 🔥 Silence the annoying console spam
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"

if getattr(sys, 'frozen', False):
    plugin_path = os.path.join(sys._MEIPASS, "cv2")
    os.environ["OPENCV_VIDEOIO_PLUGIN_PATH"] = plugin_path

import cv2
import threading
import onnxruntime as ort
import yt_dlp
import requests
import re
from ultralytics import YOLO
from flask import Flask, Response, redirect, request, jsonify
from flask_cors import CORS
from supabase import create_client, Client

# ==========================================
# 1. FLASK & SUPABASE SETUP
# ==========================================
app = Flask(__name__)
CORS(app) 

SUPABASE_URL = "https://pxfunakqsxeyaruxhdpg.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InB4ZnVuYWtxc3hleWFydXhoZHBnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3Nzc0NDkyMTksImV4cCI6MjA5MzAyNTIxOX0.saSkcN5Uh3tDrO3ZUZV7yqJKyDt-3pHUwFqlJlofL-Q"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ==========================================
# 2. ENGINE STATE VARIABLES 
# ==========================================
current_stream_url = "https://e1-eu8.angelcam.com/cameras/108466/streams/hls/playlist.m3u8?token=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9%2EeyJpYXQiOjE3Nzc0NTQwNTgsIm5iZiI6MTc3NzQ1MzkzOCwiZXhwIjoxNzc3NDYxMjU4LCJkaWQiOiIxMDg0NjYifQ%2EBMkTdIkV30p7JSJ2WupGKLrAtnN45TWcnkVtdRqtC6E"
stream_changed = False

current_session_id = "default_startup_session"
current_camera_name = "Default Cam"

# 🔥 NEW: Simple set to track unique vehicles
seen_track_ids = set()

def log_to_database(vehicle_type):
    try:
        data = {
            "vehicle_type": vehicle_type, 
            "session_id": current_session_id,
            "camera_name": current_camera_name
        }
        supabase.table("traffic_logs").insert(data).execute()
        print(f"✅ LOGGED: [{current_camera_name}] {vehicle_type}")
    except Exception as e:
        print(f"❌ DB ERROR: {e}")

# ==========================================
# 3. THE MATH & HARDWARE ENGINE
# ==========================================
original_session = ort.InferenceSession
def patched_session(path_or_bytes, sess_options=None, providers=None, provider_options=None):
    smart_providers = ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
    available = ort.get_available_providers()
    active_providers = [p for p in smart_providers if p in available]
    print(f"Hardware Engine Selected: {active_providers[0]}")
    return original_session(path_or_bytes, sess_options, active_providers, provider_options)

ort.InferenceSession = patched_session

import ultralytics
ultralytics.utils.checks.check_requirements = lambda *args, **kwargs: None

print("Loading Original 1.6k Custom AI ONNX model...")
model = YOLO('best.onnx', task='detect')

custom_names = {0: 'SUV', 1: 'Motorcycle', 2: 'E-trike', 3: 'Jeepney', 4: 'Person', 
                5: 'Sedan', 6: 'Tricycle', 7: 'Truck', 8: 'Tuktuk', 9: 'Van'}

# ==========================================
# 4. THE VIDEO GENERATOR
# ==========================================
def generate_frames():
    global current_stream_url, stream_changed, seen_track_ids
    
    cap = cv2.VideoCapture(current_stream_url, cv2.CAP_FFMPEG)

    while True:
        if stream_changed:
            print(f"🔄 Switching to new stream for {current_camera_name}...")
            cap.release()
            cap = cv2.VideoCapture(current_stream_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            stream_changed = False

        success, frame = cap.read()
        if not success:
            print("❌ ERROR: Cannot grab frame! Is the camera blocked?")
            cv2.waitKey(1000) 
            continue

        results = model.track(frame, conf=0.50, persist=True, tracker="bytetrack.yaml", verbose=False)
        
        if len(results[0].boxes) > 0:
            results[0].names = custom_names
            
        annotated_frame = results[0].plot()

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            classes = results[0].boxes.cls.int().cpu().tolist()

            for box, track_id, cls_id in zip(boxes, track_ids, classes):
                x1, y1, x2, y2 = box
                current_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                vehicle_type = custom_names.get(cls_id, "Unknown")

                cv2.circle(annotated_frame, current_center, 4, (0, 255, 0), -1)

                # 🔥 NEW: If we haven't seen this track_id yet, log it!
                if track_id not in seen_track_ids:
                    seen_track_ids.add(track_id)
                    # Push to DB in background
                    threading.Thread(target=log_to_database, args=(vehicle_type,)).start()
                
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ==========================================
# 5. API ENDPOINTS & STREAM SNIPER
# ==========================================
@app.route('/')
def index():
    return redirect('/video_feed')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def extract_stream_url(webpage_url):
    if ".m3u8" in webpage_url:
        return webpage_url
    try:
        ydl_opts = {'quiet': True, 'format': 'best'}
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(webpage_url, download=False)
            found_url = info_dict.get('url')
            if found_url:
                return found_url
    except Exception:
        pass
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(webpage_url, headers=headers, timeout=10)
        matches = re.findall(r'(https?://[^\s"\'<>]+m3u8[^\s"\'<>]*)', response.text)
        if matches:
            return matches[0].replace('\\/', '/')
    except Exception:
        pass
    return None

@app.route('/update_stream', methods=['POST'])
def update_stream():
    global current_stream_url, stream_changed, current_session_id, current_camera_name, seen_track_ids
    
    data = request.json
    user_url = data.get('url')
    
    if not user_url:
        return jsonify({"status": "error", "message": "No URL provided"}), 400

    raw_stream_url = extract_stream_url(user_url)

    if raw_stream_url:
        current_stream_url = raw_stream_url
        current_session_id = data.get('session_id', 'unknown_session')
        current_camera_name = data.get('camera_name', 'Custom Stream')
        
        # 🔥 Clear the tracker memory for the new camera!
        seen_track_ids.clear()
        stream_changed = True
        
        return jsonify({"status": "success", "message": "Stream updated!"})
    else:
        return jsonify({"status": "error", "message": "Could not find a video token on that webpage."}), 400

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 NEURASENSE AI ENGINE IS RUNNING!")
    print("Listening on http://localhost:5000")
    print("="*50 + "\n")
    app.run(host='0.0.0.0', port=5000, threaded=True)