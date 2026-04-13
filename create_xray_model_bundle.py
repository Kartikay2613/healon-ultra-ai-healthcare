# create_xray_model_bundle.py
# Creates an EfficientNet-B0 model (pretrained backbone) with a 3-class head and saves:
# - models/xray_best.pth
# - models/xray_meta.json
# - models/xray_labels.json
#
# Note: This produces a model initialized from ImageNet pretrained weights, but NOT fine-tuned on X-ray data.
# Replace or fine-tune on a X-ray dataset for real clinical-quality performance.

import os, json
from pathlib import Path
import torch
import torchvision
import torch.nn as nn

OUT_DIR = Path("models")
OUT_DIR.mkdir(exist_ok=True)

print("Loading EfficientNet-B0 pretrained backbone (will download weights if not cached)...")
# Use torchvision's efficientnet_b0 (requires torchvision >= 0.13 / or matching version)
model = torchvision.models.efficientnet_b0(pretrained=True)  # downloads if needed

# Inspect classifier and replace last linear to 3 classes
# In torchvision efficientnet_b0: model.classifier = nn.Sequential(nn.Dropout(...), nn.Linear(in_features, out_features))
in_features = None
try:
    # the second module of classifier is Linear
    in_features = model.classifier[1].in_features
except Exception:
    # fallback: try to locate last linear layer
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            in_features = module.in_features
            break

if in_features is None:
    raise RuntimeError("Could not detect classifier input features automatically. Inspect model.classifier.")

print("Replacing classifier head -> 3 classes")
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(in_features, 3)
)

# Save state_dict (not entire model object)
pth_path = OUT_DIR / "xray_best.pth"
torch.save(model.state_dict(), pth_path)
print("Saved model state_dict to", pth_path)

# Save metadata
meta = {
    "model_arch": "efficientnet_b0",
    "num_classes": 3,
    "classes": ["Normal", "Pneumonia", "Covid-19"],
    "input_size": [224, 224],
    "preprocessing": {
        "resize": [224, 224],
        "grayscale_to_rgb": True,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225]
    },
    "note": "This model uses ImageNet-pretrained EfficientNet-B0 backbone with a new 3-class head. NOT fine-tuned on X-ray data — for demo/placeholder. Fine-tune on X-ray dataset for real accuracy."
}
with open(OUT_DIR / "xray_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("Saved meta:", OUT_DIR / "xray_meta.json")

labels = {0: "Normal", 1: "Pneumonia", 2: "Covid-19"}
with open(OUT_DIR / "xray_labels.json", "w") as f:
    json.dump(labels, f, indent=2)
print("Saved labels:", OUT_DIR / "xray_labels.json")

readme = """xray model bundle
=================
Files:
 - xray_best.pth       : PyTorch state_dict (EfficientNet-B0 backbone + 3-class head)
 - xray_meta.json      : metadata + preprocessing info
 - xray_labels.json    : class id -> label

Important:
 - The saved weights are an ImageNet-pretrained backbone with a fresh 3-class head.
 - This model is NOT fine-tuned on chest x-ray data; treat as demo/placeholder.
 - To obtain real clinical performance, fine-tune on a chest x-ray dataset (e.g., Kaggle "Chest X-Ray Pneumonia", COVID-19 Radiography).
"""
with open(OUT_DIR / "README.txt", "w") as f:
    f.write(readme)

print("Done. Bundle written to folder:", OUT_DIR.resolve())
