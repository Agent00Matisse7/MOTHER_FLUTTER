from ultralytics import YOLO

# Load the model
model = YOLO('/Users/devincoleman/PycharmProjects/Vivid_dream/monarch_teacher/v12/weights/best.pt')

#Use a generator to prevent memory overflow
'''By adding stream=True,  process images one 
by one instead of loading all 85k results into RAM'''
results = model.predict(
    source='/Users/devincoleman/.cache/kagglehub/datasets/pnkjgpt/butterfly-classification-dataset/versions/4/The trainGame Butteflies/adonis',
    save_txt=True,
    save_conf=False,
    conf=0.5,
    device='mps',
    stream=True,  # CRITICAL
    project='auto_labels',
    name='adonis00',
    exist_ok=True
)

for i, r in enumerate(results):
    if i % 100 == 0:
        print(f"Processed {i}/85000 images...")