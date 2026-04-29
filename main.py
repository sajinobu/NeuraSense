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
CORS(app) # Required so React can send the new URL to Python

SUPABASE_URL = "https://pxfunakqsxeyaruxhdpg.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InB4ZnVuYWtxc3hleWFydXhoZHBnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3Nzc0NDkyMTksImV4cCI6MjA5MzAyNTIxOX0.saSkcN5Uh3tDrO3ZUZV7yqJKyDt-3pHUwFqlJlofL-Q"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

def log_to_database(vehicle_type, direction):
    try:
        data = {"vehicle_type": vehicle_type, "direction": direction}
        supabase.table("traffic_logs").insert(data).execute()
        print(f"✅ DB LOGGED: {vehicle_type} -> {direction}")
    except Exception as e:
        print(f"❌ DB ERROR: {e}")

# ==========================================
# 2. GLOBAL STREAM VARIABLES (NEW!)
# ==========================================
# We store the URL globally so we can change it on the fly
current_stream_url = "https://e1-eu8.angelcam.com/cameras/108466/streams/hls/playlist.m3u8?token=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9%2EeyJpYXQiOjE3Nzc0NTQwNTgsIm5iZiI6MTc3NzQ1MzkzOCwiZXhwIjoxNzc3NDYxMjU4LCJkaWQiOiIxMDg0NjYifQ%2EBMkTdIkV30p7JSJ2WupGKLrAtnN45TWcnkVtdRqtC6E"
stream_changed = False

# ==========================================
# 3. THE MATH & HARDWARE ENGINE
# ==========================================
def ccw(A, B, C): 
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

def intersect(A, B, C, D): 
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

original_session = ort.InferenceSession
def patched_session(path_or_bytes, sess_options=None, providers=None, provider_options=None):
    smart_providers = ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
    available = ort.get_available_providers()
    active_providers = [p for p in smart_providers if p in available]
    print(f"Hardware Engine Selected: {active_providers[0]}")
    return original_session(path_or_bytes, sess_options, active_providers, provider_options)

ort.InferenceSession = patched_session

print("Loading Original 1.6k Custom AI ONNX model...")
model = YOLO('best.onnx', task='detect')

custom_names = {0: 'SUV', 1: 'Motorcycle', 2: 'E-trike', 3: 'Jeepney', 4: 'Person', 
                5: 'Sedan', 6: 'Tricycle', 7: 'Truck', 8: 'Tuktuk', 9: 'Van'}

# ==========================================
# 4. THE VIDEO GENERATOR
# ==========================================
def generate_frames():
    global current_stream_url, stream_changed
    
    cap = cv2.VideoCapture(current_stream_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    track_history = {} 
    crossed_ids = set() 

    BLUE_LINE_A = (300, 400)     
    BLUE_LINE_B = (835, 442)   
    RED_LINE_A = (835, 442)    
    RED_LINE_B = (1279, 468)  

    while True:
        # If React sends a new URL, we restart the video capture instantly
        if stream_changed:
            print("🔄 Switching to new video stream...")
            cap.release()
            cap = cv2.VideoCapture(current_stream_url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            stream_changed = False
            track_history.clear() # Clear memory for the new video
            crossed_ids.clear()

        success, frame = cap.read()
        if not success:
            continue # Keep trying if the stream buffers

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
                center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                cv2.circle(annotated_frame, center, 4, (0, 255, 0), -1)
                
                vehicle_name = custom_names.get(cls_id, "Unknown")

                if track_id in track_history and track_id not in crossed_ids:
                    prev_center = track_history[track_id]
                    if intersect(BLUE_LINE_A, BLUE_LINE_B, prev_center, center):
                        crossed_ids.add(track_id)
                        threading.Thread(target=log_to_database, args=(vehicle_name, "ingress")).start()
                    elif intersect(RED_LINE_A, RED_LINE_B, prev_center, center):
                        crossed_ids.add(track_id)
                        threading.Thread(target=log_to_database, args=(vehicle_name, "egress")).start()

                track_history[track_id] = center

        cv2.line(annotated_frame, BLUE_LINE_A, BLUE_LINE_B, (255, 0, 0), 5) 
        cv2.line(annotated_frame, RED_LINE_A, RED_LINE_B, (0, 0, 255), 5)   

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
    # 1. If it's already an m3u8 link, just use it directly
    if ".m3u8" in webpage_url:
        return webpage_url
    
    print(f"🔍 Searching {webpage_url} for hidden video tokens...")
    
    # 2. Try the elegant way (yt-dlp) first
    try:
        ydl_opts = {'quiet': True, 'format': 'best'}
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(webpage_url, download=False)
            found_url = info_dict.get('url')
            if found_url:
                print("✅ Token found successfully via yt-dlp!")
                return found_url
    except Exception as e:
        print(f"⚠️ yt-dlp couldn't read it. Switching to Brute Force HTML scan...")

    # 3. Plan B: Brute Force HTML Scan
    try:
        # Pretend to be a normal web browser so the site doesn't block us
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = requests.get(webpage_url, headers=headers, timeout=10)

        # Hunt for any link that contains .m3u8 
        matches = re.findall(r'(https?://[^\s"\'<>]+m3u8[^\s"\'<>]*)', response.text)

        if matches:
            # Clean up the URL just in case the website escaped the slashes
            raw_url = matches[0].replace('\\/', '/')
            print("✅ Token found successfully via HTML Brute Force!")
            return raw_url
            
    except Exception as e:
        print(f"❌ HTML scan failed: {e}")

    print("❌ Could not extract token.")
    return None

# 🔥 UPDATED ENDPOINT
@app.route('/update_stream', methods=['POST'])
def update_stream():
    global current_stream_url, stream_changed
    data = request.json
    user_url = data.get('url')
    
    if not user_url:
        return jsonify({"status": "error", "message": "No URL provided"}), 400

    # Pass the user's input to our sniper function
    raw_stream_url = extract_stream_url(user_url)

    if raw_stream_url:
        current_stream_url = raw_stream_url
        stream_changed = True
        return jsonify({"status": "success", "message": "Stream updated!"})
    else:
        return jsonify({"status": "error", "message": "Could not find a video token on that webpage."}), 400

if __name__ == '__main__':
    print("Starting AI Server on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, threaded=True)