from ultralytics import YOLO

# 1. Initialize a fresh YOLO11 Nano model
model = YOLO('yolo11n.pt')

# 2. Execute the Master Training
# This will use your merged 85k images/labels
model.train(
    data='/Users/devincoleman/Downloads/auto_monarch.yaml',
    epochs=100,      # High epochs
    imgsz=640,
    batch=-1,
    device='mps',    # Metal Performance  Apple Silicon GPU) or Third party devices='cpu'
    amp=True,        # Automatic Mixed Precision
    cache=True,      # Keep images in RAM
    workers=200,      # Maximize CPU data loading
    project='Monarch_Final_Project',
    name='Master_Student_V1'
)