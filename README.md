🚀 AppCase Traffic Vision - Developer Setup

1. Clone the Repository
Download the code and open the folder in VS Code.

2. Set up the Virtual Environment
Open your VS Code terminal and run:

    python -m venv venv

Activate it:
    Windows: .\venv\Scripts\activate
    Mac/Linux: source venv/bin/activate

3. Install Base Dependencies

    pip install -r requirements.txt

4. Install Your Specific GPU Driver
Because we all have different hardware, you must install the specific ONNX runtime for your machine:

If you have an AMD or Intel GPU (Windows):
    pip install onnxruntime-directml

If you have an NVIDIA GPU:
    pip install onnxruntime-gpu

If you are on a Mac or just want to use your CPU:
    pip install onnxruntime

5. Add the AI Model
Download best.onnx from our team Google Drive (do not commit this to GitHub) and place it directly into the main project folder.

6. Run the App

    python main.py