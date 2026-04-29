import cv2
import threading
import onnxruntime as ort
from ultralytics import YOLO
from flask import Flask, Response, redirect
from supabase import create_client, Client

# ==========================================
# 1. SUPABASE & FLASK SETUP
# ==========================================
app = Flask(__name__)

# 🔴 PASTE YOUR SUPABASE URL AND KEY HERE 🔴
SUPABASE_URL = "https://pxfunakqsxeyaruxhdpg.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InB4ZnVuYWtxc3hleWFydXhoZHBnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3Nzc0NDkyMTksImV4cCI6MjA5MzAyNTIxOX0.saSkcN5Uh3tDrO3ZUZV7yqJKyDt-3pHUwFqlJlofL-Q"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# This function runs in the background so the video doesn't lag!
def log_to_database(vehicle_type, direction):
    try:
        data = {"vehicle_type": vehicle_type, "direction": direction}
        supabase.table("traffic_logs").insert(data).execute()
        print(f"✅ DB LOGGED: {vehicle_type} -> {direction}")
    except Exception as e:
        print(f"❌ DB ERROR: {e}")

# ==========================================
# 2. THE MATH & HARDWARE ENGINE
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
# 3. THE VIDEO GENERATOR
# ==========================================
def generate_frames():
    stream_url = "https://e1-eu8.angelcam.com/cameras/108466/streams/hls/playlist.m3u8?token=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9%2EeyJpYXQiOjE3Nzc0NTQwNTgsIm5iZiI6MTc3NzQ1MzkzOCwiZXhwIjoxNzc3NDYxMjU4LCJkaWQiOiIxMDg0NjYifQ%2EBMkTdIkV30p7JSJ2WupGKLrAtnN45TWcnkVtdRqtC6E" 
    cap = cv2.VideoCapture(stream_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    track_history = {} 
    crossed_ids = set() 

    # Your trigger coordinates
    BLUE_LINE_A = (300, 400)     
    BLUE_LINE_B = (835, 442)   
    RED_LINE_A = (835, 442)    
    RED_LINE_B = (1279, 468)  

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Stream buffering or ended.")
            break

        results = model.track(frame, conf=0.50, persist=True, tracker="bytetrack.yaml", verbose=False)
        
        if len(results[0].boxes) > 0:
            results[0].names = custom_names
            
        annotated_frame = results[0].plot()

        if results[0].boxes.id is not None:
            # We must pull the CLASS array now so we know what kind of vehicle it is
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
                    
                    # INGRESS TRIGGER
                    if intersect(BLUE_LINE_A, BLUE_LINE_B, prev_center, center):
                        crossed_ids.add(track_id)
                        # Spin up a background thread to save to Supabase without lagging the video!
                        threading.Thread(target=log_to_database, args=(vehicle_name, "ingress")).start()
                        
                    # EGRESS TRIGGER
                    elif intersect(RED_LINE_A, RED_LINE_B, prev_center, center):
                        crossed_ids.add(track_id)
                        threading.Thread(target=log_to_database, args=(vehicle_name, "egress")).start()

                track_history[track_id] = center

        # Keep the lines visible for calibration
        cv2.line(annotated_frame, BLUE_LINE_A, BLUE_LINE_B, (255, 0, 0), 5) 
        cv2.line(annotated_frame, RED_LINE_A, RED_LINE_B, (0, 0, 255), 5)   

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ==========================================
# 4. API ENDPOINTS
# ==========================================
@app.route('/')
def index():
    return redirect('/video_feed')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("Starting AI Server on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, threaded=True)