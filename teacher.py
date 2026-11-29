import torch
from ultralytics import YOLO

def train_teacher_model():
    # Point to the data.yaml inside the ROBOFLOW folder you just unzipped
    yaml_path = '/Users/devincoleman/Downloads/Monarch Butterfly.v1i.yolov8/data.yaml'

    # Verify MPS (M4 Pro GPU)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Using Device: {device}")

    # Load YOLOv8 Nano
    model = YOLO('yolov8n.pt')

    # Train
    model.train(
        data=yaml_path,
        epochs=50,
        imgsz=640,
        batch=32,
        device=device,
        workers=8,
        project='monarch_teacher',
        name='v1'
    )

if __name__ == '__main__':
    train_teacher_model()