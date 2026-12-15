Project Overview
This project uses deep learning and computer vision to classify bird species from images. It applies transfer learning with a pretrained YOLO11 nano classification model using Ultralytics and PyTorch.

The goal is to fine-tune a lightweight neural network on labeled bird images and use the trained model to predict the species of previously unseen birds.
Features
- Image classification using YOLO11n-cls
- Transfer learning from pretrained weights
- Automatic discovery of bird species from dataset folders
- CPU and CUDA GPU support
- Early stopping and best-checkpoint saving
- Evaluation using top-1 and top-5 accuracy
- Prediction of individual images or multiple images
- Visualization of predicted species and confidence scores
Dataset
The project uses the Bird Species Image Classification dataset from Kaggle.

Images are grouped into directories named after the corresponding bird species. These directory names are used as the classification labels.

The notebook uses the parent directory as its dataset root. Extract the dataset and place the project folder alongside the training, validation and test folders:
dataset/
├── train/
│   ├── ALBATROSS/
│   ├── AMERICAN FLAMINGO/
│   └── ...
├── valid/
│   ├── ALBATROSS/
│   ├── AMERICAN FLAMINGO/
│   └── ...
├── test/
│   ├── ALBATROSS/
│   ├── AMERICAN FLAMINGO/
│   └── ...
└── Bird-Species-Classification-YOLO/
    ├── Untitled.ipynb
    ├── best_model.pt
    └── README.md
If your validation directory is named differently, use val or valid. Keep the test split separate from training and validation. The dataset can be downloaded directly from Kaggle and does not need to be committed to the repository.
Technologies
- Python
- PyTorch
- Ultralytics YOLO11
- Matplotlib
- Pillow
- Jupyter Notebook
Installation
Clone the repository into the extracted dataset directory, or adjust the notebook's dataset path:
git clone https://github.com/vardaneremyan89-sudo/Bird-Species-Classification-YOLO.git
cd Bird-Species-Classification-YOLO
pip install ultralytics torch torchvision matplotlib pillow notebook numpy pandas seaborn opencv-python
jupyter notebook
Open the notebook and run the cells in order.
Model Training
The following example fine-tunes a pretrained YOLO11 nano classifier:
from pathlib import Path
import torch
from ultralytics import YOLO

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO("yolo11n-cls.pt")

model.train(
    data=str(Path("..").resolve()),
    epochs=20,
    imgsz=224,
    batch=16,
    device=device,
    workers=0,
    patience=5
)
Example training configuration
Parameter	Value
Architecture	YOLO11n-cls
Task	Multi-class image classification
Input resolution	224 × 224
Epochs	20
Batch size	16
Early stopping patience	5
Device	CPU or CUDA GPU
These are example hyperparameters and may be adjusted depending on hardware and validation performance.
Save the best model
import shutil
from pathlib import Path

checkpoint = Path(model.trainer.save_dir) / "weights" / "best.pt"
shutil.copy2(checkpoint, "best_model.pt")
Inference
A saved checkpoint allows predictions without retraining the model.
from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt

model = YOLO("best_model.pt")

image_path = "bird.jpg"  # replace with a valid image path
result = model.predict(image_path, device="cpu", verbose=False)[0]

species = result.names[result.probs.top1]
confidence = result.probs.top1conf.item()

print(f"Predicted species: {species}")
print(f"Confidence: {confidence:.2%}")

plt.imshow(Image.open(image_path))
plt.title(f"{species} | {confidence:.2%}")
plt.axis("off")
plt.show()
Predict multiple test images
from pathlib import Path
import random

images = list(Path("../test").rglob("*.jpg"))
if not images:
    raise FileNotFoundError("No JPG images found in the test directory.")

image_paths = random.sample(images, min(6, len(images)))

plt.figure(figsize=(15, 8))

for i, path in enumerate(image_paths):
    result = model.predict(str(path), device="cpu", verbose=False)[0]
    species = result.names[result.probs.top1]
    confidence = result.probs.top1conf.item()

    plt.subplot(2, 3, i + 1)
    plt.imshow(Image.open(path).convert("RGB"))
    plt.title(f"Actual: {path.parent.name}\nPredicted: {species}\nConfidence: {confidence:.2%}", fontsize=9)
    plt.axis("off")

plt.tight_layout()
plt.show()
Model Evaluation
Evaluate the checkpoint on the held-out test set:
from pathlib import Path

metrics = model.val(
    data=str(Path("..").resolve()),
    split="test",
    device="cpu",
    workers=0
)

print(f"Top-1 accuracy: {metrics.top1:.2%}")
print(f"Top-5 accuracy: {metrics.top5:.2%}")
- Top-1 accuracy: The proportion of images for which the highest-scoring predicted species is correct.
- Top-5 accuracy: The proportion of images for which the true species is among the five highest-scoring predictions.
Actual performance depends on the dataset, training configuration and checkpoint. No unverified accuracy values are reported here. Confidence scores are model outputs, not guarantees that predictions are correct.
Future Improvements
- Improve generalization with additional data augmentation.
- Analyze misclassified species using a confusion matrix.
- Compare YOLO11 with other image classification architectures.
- Export the model to ONNX for deployment.
- Build a simple interface for uploading and classifying bird images.
Acknowledgments
- Ultralytics — YOLO model and training framework.
- PyTorch — deep learning framework.
- Kaggle dataset — bird images.
Please review the applicable dataset and Ultralytics licensing terms before redistributing data or model weights.

