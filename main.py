import cv2
import onnxruntime as ort
from ultralytics import YOLO

# ==========================================
# 1. THE MATH: Line Intersection Algorithm
# Returns True if line segment AB crosses line segment CD
# ==========================================
def ccw(A, B, C):
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

def intersect(A, B, C, D):
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

# ==========================================
# HARDWARE AGNOSTIC FIX
# ==========================================
original_session = ort.InferenceSession

def patched_session(path_or_bytes, sess_options=None, providers=None, provider_options=None):
    smart_providers = ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
    available = ort.get_available_providers()
    active_providers = [p for p in smart_providers if p in available]
    print(f"Hardware Engine Selected: {active_providers[0]}")
    return original_session(path_or_bytes, sess_options, active_providers, provider_options)

ort.InferenceSession = patched_session

# Load Model
print("Loading Original 1.6k Custom AI ONNX model...")
model = YOLO('best.onnx', task='detect')

custom_names = {
    0: 'SUV', 1: 'Motorcycle', 2: 'E-trike', 3: 'Jeepney', 4: 'Person', 
    5: 'Sedan', 6: 'Tricycle', 7: 'Truck', 8: 'Tuktuk', 9: 'Van'
}

stream_url = "https://e1-eu8.angelcam.com/cameras/108466/streams/hls/playlist.m3u8?token=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9%2EeyJpYXQiOjE3Nzc0MjE5NzgsIm5iZiI6MTc3NzQyMTg1OCwiZXhwIjoxNzc3NDI5MTc4LCJkaWQiOiIxMDg0NjYifQ%2EfJRr54B0v5hdvOwV5RavtsgSXUdShLyoZba%2DlIpHRYo" 
cap = cv2.VideoCapture(stream_url)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# ==========================================
# 2. THE STATE: Counters & Memory
# ==========================================
track_history = {} # Dictionary to remember where each ID was in the last frame
ingress_count = 0
egress_count = 0
crossed_ids = set() # Remember who already crossed so we don't double-count them

# ==========================================
# CALIBRATION TOOL: Click to get coordinates
# ==========================================
def print_coordinates(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:  # Left mouse click
        print(f"CLICKED PIXEL: ({x}, {y})")

# Define the Tripwire Coordinates (Point A to Point B)
# (x, y) coordinates. Tweak these to fit your stream perfectly.
BLUE_LINE_A = (14, 666)     # Bottom Left
BLUE_LINE_B = (835, 587)   # Middle
RED_LINE_A = (835, 442)    # Middle
RED_LINE_B = (1279, 468)   # Bottom Right

# Create the window first, then attach the click tool
cv2.namedWindow("AppCase Live Feed")
cv2.setMouseCallback("AppCase Live Feed", print_coordinates)

while cap.isOpened():
    success, frame = cap.read()
    if success:
        # Run AI Tracking
        results = model.track(frame, conf=0.50, persist=True, tracker="bytetrack.yaml", verbose=False)
        
        # Draw the clean professional names
        if len(results[0].boxes) > 0:
            results[0].names = custom_names
            
        annotated_frame = results[0].plot()

        # ==========================================
        # 3. THE LOGIC: Checking for Crossings
        # ==========================================
        # Only proceed if the AI actually assigned tracking IDs this frame
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                # Calculate the exact center of the vehicle's bounding box
                x1, y1, x2, y2 = box
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                current_center = (center_x, center_y)

                # Draw a small dot on the center of the vehicle so you can see the math working
                cv2.circle(annotated_frame, current_center, 4, (0, 255, 0), -1)

                if track_id in track_history:
                    prev_center = track_history[track_id]

                    # Only check if this vehicle hasn't been counted yet
                    if track_id not in crossed_ids:
                        # Did it cross the BLUE Ingress line?
                        if intersect(BLUE_LINE_A, BLUE_LINE_B, prev_center, current_center):
                            ingress_count += 1
                            crossed_ids.add(track_id)
                            
                        # Did it cross the RED Egress line?
                        elif intersect(RED_LINE_A, RED_LINE_B, prev_center, current_center):
                            egress_count += 1
                            crossed_ids.add(track_id)

                # Save the current position for the next frame's math
                track_history[track_id] = current_center

        # ==========================================
        # 4. THE UI: Draw the Lines and Counters
        # ==========================================
        # Draw Blue Line (Thickness 5)
        cv2.line(annotated_frame, BLUE_LINE_A, BLUE_LINE_B, (255, 0, 0), 5) 
        # Draw Red Line (Thickness 5)
        cv2.line(annotated_frame, RED_LINE_A, RED_LINE_B, (0, 0, 255), 5)   

        # Draw Counters Background
        cv2.rectangle(annotated_frame, (20, 20), (350, 120), (0, 0, 0), -1)
        
        # Draw Text
        cv2.putText(annotated_frame, f"INGRESS: {ingress_count}", (30, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 100, 100), 3)
        cv2.putText(annotated_frame, f"EGRESS: {egress_count}", (30, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 255), 3)

        cv2.imshow("AppCase Live Feed", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        print("Stream buffering or ended.")
        break

cap.release()
cv2.destroyAllWindows()