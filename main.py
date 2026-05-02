import os
import sys
import certifi 
import time
import threading 
import webbrowser
import tkinter as tk
from tkinter import scrolledtext
import queue
import multiprocessing
import numpy as np # 🔥 NEW: Needed for blank frame generation

# 🔥 THE SSL CERTIFICATE FIX
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

# 🔥 ULTRALYTICS SUBPROCESS FIX
os.environ['YOLO_UPDATE_CHECK'] = 'false'
os.environ['YOLO_OFFLINE'] = 'true'
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"

if getattr(sys, 'frozen', False):
    plugin_path = os.path.join(sys._MEIPASS, "cv2")
    os.environ["OPENCV_VIDEOIO_PLUGIN_PATH"] = plugin_path

import cv2
import onnxruntime as ort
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
# Explicitly allow all origins and methods to prevent CORS blocks
CORS(app, resources={r"/*": {"origins": "*"}}) 

SUPABASE_URL = "https://pxfunakqsxeyaruxhdpg.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InB4ZnVuYWtxc3hleWFydXhoZHBnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3Nzc0NDkyMTksImV4cCI6MjA5MzAyNTIxOX0.saSkcN5Uh3tDrO3ZUZV7yqJKyDt-3pHUwFqlJlofL-Q"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ==========================================
# 2. ENGINE STATE VARIABLES 
# ==========================================
current_stream_url = "https://e1-eu8.angelcam.com/cameras/108466/streams/hls/playlist.m3u8"
stream_changed = False
current_session_id = "default_startup_session"
current_camera_name = "Default Cam"

# --- AI CONFIGURATION SETTINGS ---
ENGINE_CONF = 0.45       # 45% Confidence
ENGINE_IOU = 0.70        # 70% Overlap threshold
ENGINE_IMGSZ = 640       # 640p processing resolution
FRAME_SKIP = 1           # Process every frame by default

track_history = {} 
SPEED_MULTIPLIER = 1   
total_session_logs = 0

global_jpeg_bytes = None
engine_running = True
db_queue = queue.Queue()

# --- THREAD-SAFE GUI UPDATERS ---
def update_gui_status(message):
    if 'app_window' in globals():
        app_window.status_var.set(message)

def log_event(message):
    if 'app_window' in globals():
        app_window.log_area.insert(tk.END, message + "\n")
        app_window.log_area.see(tk.END)

def database_worker():
    global total_session_logs
    while engine_running:
        try:
            data = db_queue.get(timeout=1)
            supabase.table("traffic_logs").insert(data).execute()
            
            total_session_logs += 1
            status_msg = f"⚡ LIVE: {total_session_logs} detections | Latest: [{data['camera_name']}] {data['vehicle_type']} ({data['confidence_score']}%)"
            update_gui_status(status_msg)
            
            db_queue.task_done()
        except queue.Empty:
            continue 
        except Exception as e:
            log_event(f"❌ DB ERROR: {e}")

def log_to_database(vehicle_type, estimated_speed, confidence):
    data = {
        "vehicle_type": vehicle_type, 
        "session_id": current_session_id,
        "camera_name": current_camera_name,
        "estimated_speed": estimated_speed,
        "confidence_score": confidence 
    }
    db_queue.put(data)

# ==========================================
# 3. THE MATH & HARDWARE ENGINE
# ==========================================
original_session = ort.InferenceSession
def patched_session(path_or_bytes, sess_options=None, providers=None, provider_options=None):
    smart_providers = ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
    available = ort.get_available_providers()
    active_providers = [p for p in smart_providers if p in available]
    log_event(f"⚙️ Hardware Engine Selected: {active_providers[0]}")
    return original_session(path_or_bytes, sess_options, active_providers, provider_options)

ort.InferenceSession = patched_session

import ultralytics
ultralytics.utils.checks.check_requirements = lambda *args, **kwargs: None

custom_names = {0: 'SUV', 1: 'Motorcycle', 2: 'E-trike', 3: 'Jeepney', 4: 'Person', 
                5: 'Sedan', 6: 'Tricycle', 7: 'Truck', 8: 'Tuktuk', 9: 'Van'}

# ==========================================
# 4. 🔥 THE BACKGROUND AI WORKER THREAD
# ==========================================
def ai_engine_worker():
    global current_stream_url, stream_changed, track_history, global_jpeg_bytes
    global ENGINE_CONF, ENGINE_IOU, ENGINE_IMGSZ, FRAME_SKIP # Bring in globals
    
    log_event("⏳ Loading AI Model... Please wait.")
    model = YOLO('best.onnx', task='detect')
    log_event("✅ Model Loaded Successfully!")
    
    cap = None
    frame_counter = 0 

    while engine_running:
        # 🔥 FIXED: Wrapped the engine inside a try/except to prevent total backend crashes!
        try:
            if stream_changed or cap is None:
                if cap: cap.release()
                cap = cv2.VideoCapture(current_stream_url, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
                stream_changed = False
                track_history.clear()
                log_event(f"📡 Tunneled into video stream: {current_camera_name}")
                
            success, frame = cap.read()
            if not success:
                time.sleep(0.5) 
                continue

            frame_counter += 1
            current_timestamp = time.time()
            
            if frame_counter % FRAME_SKIP != 0:
                ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ret: global_jpeg_bytes = buffer.tobytes()
                continue

            results = model.track(
                frame, 
                conf=ENGINE_CONF,        
                iou=ENGINE_IOU,          
                imgsz=ENGINE_IMGSZ,      
                persist=True, 
                tracker="bytetrack.yaml", 
                verbose=False
            )
            
            if len(results[0].boxes) > 0:
                results[0].names = custom_names
                
            annotated_frame = results[0].plot()

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                classes = results[0].boxes.cls.int().cpu().tolist()
                confidences = results[0].boxes.conf.cpu().tolist()

                for box, track_id, cls_id, conf in zip(boxes, track_ids, classes, confidences):
                    x1, y1, x2, y2 = box
                    current_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    vehicle_type = custom_names.get(cls_id, "Unknown")
                    confidence_pct = round(conf * 100, 1)

                    if track_id not in track_history:
                        track_history[track_id] = {
                            "coords": [],
                            "votes": {},       
                            "max_conf": 0,     
                            "logged": False    
                        }
                    
                    t_data = track_history[track_id]
                    
                    t_data["coords"].append((current_center[0], current_center[1], current_timestamp))
                    t_data["votes"][vehicle_type] = t_data["votes"].get(vehicle_type, 0) + 1
                    if confidence_pct > t_data["max_conf"]:
                        t_data["max_conf"] = confidence_pct

                    if len(t_data["coords"]) >= 15 and not t_data["logged"]:
                        final_class = max(t_data["votes"], key=t_data["votes"].get)
                        
                        p1_x, p1_y, t1 = t_data["coords"][0]
                        p2_x, p2_y, t2 = t_data["coords"][-1]
                        
                        time_elapsed = t2 - t1
                        if time_elapsed > 0.05: 
                            pixel_dist = ((p2_x - p1_x)**2 + (p2_y - p1_y)**2)**0.5
                            pixels_per_second = pixel_dist / time_elapsed
                            estimated_speed = round(pixels_per_second * SPEED_MULTIPLIER, 1) 

                            if estimated_speed > 120.0: estimated_speed = 120.0
                            if estimated_speed < 3.0: estimated_speed = 3.0

                            log_to_database(final_class, estimated_speed, t_data["max_conf"])
                            t_data["logged"] = True
                            log_event(f"📝 Logged {final_class} (ID:{track_id}) with {t_data['max_conf']}% confidence")

            ret, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ret:
                global_jpeg_bytes = buffer.tobytes()
                
        except Exception as e:
            log_event(f"⚠️ ENGINE RECOVERED FROM ERROR: {e}")
            time.sleep(2)

# ==========================================
# 5. API ENDPOINTS & HTTP STREAMING
# ==========================================
# 🔥 FIXED: We now yield a blank image if the global stream crashes so the browser doesn't sever the HTTP connection (ERR_CONNECTION_RESET)
blank_frame = cv2.imencode('.jpg', np.zeros((360, 640, 3), dtype=np.uint8))[1].tobytes()

def generate_network_stream():
    global global_jpeg_bytes
    while True:
        frame_to_yield = global_jpeg_bytes if global_jpeg_bytes is not None else blank_frame
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_to_yield + b'\r\n')
        time.sleep(0.03) 

@app.route('/')
def index():
    return redirect('/video_feed')

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok"}), 200

@app.route('/video_feed')
def video_feed():
    return Response(generate_network_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

def extract_stream_url(webpage_url):
    if ".m3u8" in webpage_url: 
        return webpage_url
    try:
        res = requests.get(webpage_url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
        matches = re.findall(r'(https?://[^\s"\'<>]+m3u8[^\s"\'<>]*)', res.text)
        if matches: 
            return matches[0].replace('\\/', '/')
    except Exception: 
        pass
    return None

@app.route('/update_stream', methods=['POST'])
def update_stream():
    global current_stream_url, stream_changed, current_session_id, current_camera_name
    data = request.json
    user_url = data.get('url')
    if not user_url:
        return jsonify({"status": "error", "message": "No URL provided"}), 400

    raw_stream_url = extract_stream_url(user_url)
    if raw_stream_url:
        # 🔥 PROACTIVE VALIDATION: Ping the m3u8 link right now to ensure it is alive before throwing it into the OpenCV engine!
        try:
            test_res = requests.get(raw_stream_url, timeout=5)
            if test_res.status_code != 200:
                return jsonify({"status": "error", "message": f"The stream is dead (HTTP {test_res.status_code}). Please provide an active URL."}), 400
        except requests.exceptions.RequestException:
            return jsonify({"status": "error", "message": "Could not connect to the stream. The link might be expired or invalid."}), 400

        # If it passes, set it globally
        current_stream_url = raw_stream_url
        current_session_id = data.get('session_id', 'unknown_session')
        current_camera_name = data.get('camera_name', 'Custom Stream')
        stream_changed = True
        return jsonify({"status": "success", "message": "Stream updated!"})
    else:
        return jsonify({"status": "error", "message": "Invalid Stream URL"}), 400

@app.route('/settings', methods=['GET', 'POST'])
def handle_settings():
    global ENGINE_CONF, ENGINE_IOU, ENGINE_IMGSZ, FRAME_SKIP
    
    if request.method == 'GET':
        return jsonify({
            "confidence": int(ENGINE_CONF * 100),
            "iou": int(ENGINE_IOU * 100),
            "resolution": ENGINE_IMGSZ,
            "frame_skip": FRAME_SKIP
        })
        
    if request.method == 'POST':
        data = request.json
        if 'confidence' in data: ENGINE_CONF = data['confidence'] / 100.0
        if 'iou' in data: ENGINE_IOU = data['iou'] / 100.0
        if 'resolution' in data: ENGINE_IMGSZ = int(data['resolution'])
        if 'frame_skip' in data: FRAME_SKIP = int(data['frame_skip'])
        
        log_event(f"⚙️ Settings Updated: Conf={ENGINE_CONF}, IoU={ENGINE_IOU}, Res={ENGINE_IMGSZ}, Skip={FRAME_SKIP}")
        return jsonify({"status": "success", "message": "Engine settings updated in real-time!"})

def run_flask():
    try:
        log_event("🌐 Starting Web API on http://0.0.0.0:5000...")
        # Bind to 0.0.0.0 so React (running on localhost) can definitely reach it
        app.run(host='0.0.0.0', port=5000, threaded=True, use_reloader=False)
    except Exception as e:
        log_event(f"❌ FLASK SERVER CRASHED: {e}")
        print(f"Flask Crash Error: {e}")

# ==========================================
# 6. 🔥 THE DESKTOP GUI (TKINTER)
# ==========================================
class NeuraSenseApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NeuraSense AI Engine")
        self.geometry("650x450")
        self.configure(bg="#1C252B") 
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self.shutdown_engine)

        main_frame = tk.Frame(self, bg="#1C252B", padx=20, pady=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        lbl_title = tk.Label(main_frame, text="🚀 NEURASENSE AI ENGINE", font=("Segoe UI", 16, "bold"), bg="#1C252B", fg="#FFFFFF")
        lbl_title.pack(anchor="w", pady=(0, 5))
        
        lbl_sub = tk.Label(main_frame, text="Backend active on http://0.0.0.0:5000", font=("Segoe UI", 10), bg="#1C252B", fg="#06B6D4")
        lbl_sub.pack(anchor="w", pady=(0, 15))

        self.log_area = scrolledtext.ScrolledText(main_frame, height=10, bg="#141B20", fg="#63676D", font=("Consolas", 10), bd=0, padx=10, pady=10)
        self.log_area.pack(fill=tk.BOTH, expand=True, pady=(0, 15))

        self.status_var = tk.StringVar()
        self.status_var.set("⚡ LIVE: Initializing AI...")
        lbl_status = tk.Label(main_frame, textvariable=self.status_var, font=("Segoe UI", 11, "bold"), bg="#1C252B", fg="#10B981")
        lbl_status.pack(anchor="w", pady=(0, 20))

        btn_frame = tk.Frame(main_frame, bg="#1C252B")
        btn_frame.pack(fill=tk.X)

        btn_dash = tk.Button(btn_frame, text="Open Web Dashboard", font=("Segoe UI", 10, "bold"), bg="#06B6D4", fg="white", relief="flat", padx=15, pady=8, cursor="hand2", command=self.open_dashboard)
        btn_dash.pack(side=tk.LEFT)

        btn_exit = tk.Button(btn_frame, text="Shutdown Engine", font=("Segoe UI", 10, "bold"), bg="#EF4444", fg="white", relief="flat", padx=15, pady=8, cursor="hand2", command=self.shutdown_engine)
        btn_exit.pack(side=tk.RIGHT)

    def open_dashboard(self):
        webbrowser.open("http://localhost:5173") 

    def shutdown_engine(self):
        global engine_running
        engine_running = False
        self.destroy()
        os._exit(0) 

if __name__ == '__main__':
    multiprocessing.freeze_support()
    
    if len(sys.argv) > 1 and not sys.argv[1].startswith('--multiprocessing'):
        sys.exit(0)
    
    threading.Thread(target=run_flask, daemon=True).start()
    threading.Thread(target=ai_engine_worker, daemon=True).start()
    threading.Thread(target=database_worker, daemon=True).start()
    
    app_window = NeuraSenseApp()
    app_window.mainloop()