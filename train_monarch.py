import torch
from ultralytics import YOLO
import yaml
import os


def train_model():
   #Define Paths
    dataset_path = '/Users/devincoleman/Downloads/Monarch_Master_Dataset/train'
    yaml_path = '/Users/devincoleman/Downloads/auto_monarch.yaml'

    # Create the YAML file automatically to avoid errors
    data_config = {
        'path': '/Users/devincoleman/Downloads/Monarch_Master_Dataset/train',
        'train': 'images',  # Point this to the folder with JPGs
        'val': 'images',  # Use images here too
        'names': {0: 'monarch'}
    }
    with open(yaml_path, 'w') as f:
        yaml.dump(data_config, f)
    print(f"Created YAML configuration at {yaml_path}")

    # 3. Verify MPS for M4 Pro
    if torch.backends.mps.is_available():
        print("M4 Pro GPU (MPS) active.")
    else:
        print("MPS not found.")
        return

    # 4. Load and Train
    model = YOLO('yolov8n.pt')

    model.train(
        data=yaml_path,  # Passing the string path to the file we just created
        epochs=50,
        imgsz=640,
        batch=32,  # M4 Pro can handle this with 24GB RAM
        device='mps',
        workers=8,
        exist_ok=True
    )


if __name__ == '__main__':
    train_model()