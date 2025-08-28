import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset_loader import ViolenceDataset
from torchvision import transforms
import torchvision.models.video as video_models
import os
from sklearn.metrics import precision_score, recall_score, f1_score

# =====================
# Device
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =====================
# Training settings
# =====================
epochs = 30
batch_size = 2   # lower batch size (video models are heavy)
learning_rate = 0.0001

# =====================
# Dataset + transforms
# =====================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomCrop((112, 112)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor()
])

train_dataset = ViolenceDataset(r"E:\RWF-2000\RWF-2000\train", transform=transform)
val_dataset   = ViolenceDataset(r"E:\RWF-2000\RWF-2000\val", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# =====================
# Model: r2plus1d_18
# =====================
model = video_models.r2plus1d_18(weights="KINETICS400_V1")
model.fc = nn.Linear(model.fc.in_features, 2)  # 2 classes (Fight / NonFight)
model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)  # reduce LR every 10 epochs

best_val_acc = 0.0  # track best accuracy

# =====================
# Training Loop
# =====================
for epoch in range(1, epochs + 1):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for i, (inputs, labels) in enumerate(train_loader):
        # Reshape input: [batch, frames, C, H, W] -> [batch, C, frames, H, W]
        inputs = inputs.permute(0, 2, 1, 3, 4)  
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total
    print(f"Epoch {epoch}/{epochs}, Loss: {running_loss:.4f}, Train Accuracy: {train_acc:.4f}")

    # =====================
    # Validation
    # =====================
    model.eval()
    val_correct, val_total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.permute(0, 2, 1, 3, 4)  
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_acc = val_correct / val_total
    val_precision = precision_score(all_labels, all_preds, average="macro")
    val_recall = recall_score(all_labels, all_preds, average="macro")
    val_f1 = f1_score(all_labels, all_preds, average="macro")

    print(f"Validation - Acc: {val_acc:.4f}, Precision: {val_precision:.4f}, Recall: {val_recall:.4f}, F1: {val_f1:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        os.makedirs("checkpoints", exist_ok=True)
        checkpoint_path = f"checkpoints/best_model.pth"
        torch.save(model.state_dict(), checkpoint_path)
        print(f"✅ Best model saved at: {checkpoint_path}")

    scheduler.step()
