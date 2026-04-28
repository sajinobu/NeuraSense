from ultralytics import YOLO

# Load the standard PyTorch model
model = YOLO('yolov8n.pt')

# Export it to ONNX format
print("Exporting model to ONNX...")
model.export(format='onnx')
print("Done! You should now see 'yolov8n.onnx' in your folder.")