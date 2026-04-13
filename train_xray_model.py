import torch
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.models import ResNet18_Weights

import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import numpy as np
import os

# -------------------------------------------------
# DEVICE
# -------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:",device)

# -------------------------------------------------
# TRANSFORMS
# -------------------------------------------------

transform = transforms.Compose([

    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),

])

# -------------------------------------------------
# DATASET
# -------------------------------------------------

train_dataset = torchvision.datasets.ImageFolder(
    "datasetxray/train",
    transform=transform
)

test_dataset = torchvision.datasets.ImageFolder(
    "datasetxray/test",
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16
)

classes = train_dataset.classes

print("Classes:",classes)

# -------------------------------------------------
# MODEL
# -------------------------------------------------

model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

model.fc = nn.Linear(model.fc.in_features,len(classes))

model = model.to(device)

# -------------------------------------------------
# LOSS & OPTIMIZER
# -------------------------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(),lr=0.0001)

# -------------------------------------------------
# TRAINING
# -------------------------------------------------

epochs = 15

best_accuracy = 0

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for images,labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs,labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # ------------------------------
    # VALIDATION
    # ------------------------------

    model.eval()

    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images,labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _,predicted = torch.max(outputs,1)

            total += labels.size(0)

            correct += (predicted==labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100*correct/total

    print(f"Epoch {epoch+1}/{epochs}")

    print("Loss:",running_loss)

    print("Validation Accuracy:",accuracy)

    # ------------------------------
    # SAVE BEST MODEL
    # ------------------------------

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        os.makedirs("models",exist_ok=True)

        torch.save(
            model.state_dict(),
            "models/xray_resnet18.pth"
        )

        print("Best model saved")

# -------------------------------------------------
# CONFUSION MATRIX
# -------------------------------------------------

cm = confusion_matrix(all_labels,all_preds)

print("Confusion Matrix")

print(cm)

print("Training complete")