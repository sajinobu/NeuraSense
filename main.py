import cv2
import onnxruntime as ort
from ultralytics import YOLO

# ==========================================
# HARDWARE AGNOSTIC FIX (NVIDIA / AMD / CPU)
# Automatically selects the best available GPU
# ==========================================
original_session = ort.InferenceSession

def patched_session(path_or_bytes, sess_options=None, providers=None, provider_options=None):
    # Priority: 1. NVIDIA (CUDA) -> 2. AMD/Intel (DirectML) -> 3. CPU
    smart_providers = ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
    
    # Filter the list to only include providers the teammate actually installed
    available = ort.get_available_providers()
    active_providers = [p for p in smart_providers if p in available]
    
    print(f"Hardware Engine Selected: {active_providers[0]}")
    return original_session(path_or_bytes, sess_options, active_providers, provider_options)

ort.InferenceSession = patched_session
# ==========================================

print("Loading Custom AI Training ONNX model...")
model = YOLO('yolov8n.onnx', task='detect')

# ==========================================
# CUSTOM LABELS DICTIONARY
# ==========================================
custom_names = {
    0: 'SUV', 
    1: 'Motorcycle',   
    2: 'E-Trike', 
    3: 'Jeepney',      
    4: 'Person',      
    5: 'Sedan', 
    6: 'Tricycle',     
    7: 'Truck', 
    8: 'Tuktuk', 
    9: 'Van'
}
# ==========================================

# REMEMBER to paste a fresh Angelcam link if your old token expired!
stream_url = "https://appcasecam.ddns.net/rpi3/cam4/video1_stream.m3u8" 
print(f"Connecting to video stream: {stream_url}")

cap = cv2.VideoCapture(stream_url)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Could not open video stream. The Angelcam token has likely expired!")
else:
    print("Stream opened! Processing frames... Press 'q' in the video window to stop.")

while cap.isOpened():
    success, frame = cap.read()
    if success:
        # 1. Run the AI (it internally uses the old 'bike' names)
        results = model.track(frame, conf=0.5, persist=True, tracker="bytetrack.yaml", verbose=False)
        
        # 2. THE FIX: Overwrite the names in the results right before drawing!
        # results[0].names = custom_names
        
        # 3. Draw the boxes with your clean, capitalized names
        annotated_frame = results[0].plot()
        cv2.imshow("AppCase Live Feed", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        print("Failed to read frame. The stream might be buffering.")
        break

cap.release()
cv2.destroyAllWindows()