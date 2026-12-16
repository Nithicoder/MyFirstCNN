import io
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException

app = FastAPI(title="Cats vs Dogs ResNet18 API")

# 1. Load model ONCE at startup (never inside the /predict endpoint)
device = torch.device("cpu")
model = models.resnet18(weights=None)  # No need to download ImageNet weights
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("resnet18_cats_dogs.pth", map_location=device, weights_only=True))
model.to(device)
model.eval()

# 2. Exact same preprocessing used during training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

CLASSES = {0: "Cat", 1: "Dog"}


@app.get("/")
def health_check():
    return {"status": "online", "model": "ResNet18"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(probs, 1)

    return {
        "prediction": CLASSES[pred_idx.item()],
        "confidence": round(confidence.item() * 100, 2)
    }