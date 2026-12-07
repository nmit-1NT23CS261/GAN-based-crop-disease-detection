import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
import json

# ================= DEVICE =================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ================= TRANSFORMS =================

train_transform = transforms.Compose([

    transforms.Resize((128, 128)),

    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),

    transforms.RandomRotation(25),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

test_transform = transforms.Compose([

    transforms.Resize((128, 128)),

    transforms.ToTensor(),

    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

# ================= DATASET =================

train_dataset = datasets.ImageFolder(
    "dataset",
    transform=train_transform
)

test_dataset = datasets.ImageFolder(
    "dataset",
    transform=test_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# ================= CUSTOM CLASS NAMES =================

class_names = {

    0: "Arecanut Bud Borer",

    1: "Arecanut Yellow Leaf Disease",

    2: "Tomato Bacterial Spot",

    3: "Tomato Late Blight",

    4: "Tomato Leaf Mold"
}

print("Classes Loaded Successfully")

# ================= CNN MODEL =================

class CNN(nn.Module):

    def __init__(self, num_classes):

        super(CNN, self).__init__()

        self.conv = nn.Sequential(

            # 128 -> 64
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 64 -> 32
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 32 -> 16
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 16 -> 8
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256 * 8 * 8, 512),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(512, num_classes)
        )

    def forward(self, x):

        x = self.conv(x)

        x = self.fc(x)

        return x

# ================= MODEL =================

model = CNN(
    num_classes=len(class_names)
).to(device)

# ================= LOSS =================

criterion = nn.CrossEntropyLoss()

# ================= OPTIMIZER =================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0002
)

# ================= TRAINING =================

epochs = 50

print("Starting Classifier Training...")

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {running_loss/len(train_loader):.4f}"
    )

# ================= TEST =================

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")

# ================= SAVE MODEL =================

os.makedirs("model", exist_ok=True)

torch.save(
    model.state_dict(),
    "model/saved_model.pt"
)

# ================= SAVE CLASS NAMES =================

with open("model/class_names.json", "w") as f:

    json.dump(class_names, f)

print("Model Saved Successfully!")
print("Class Names Saved Successfully!")
print("Training Complete!")