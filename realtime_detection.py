import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms
import torchvision.models.video as video_models
import os

# ---------------------------
# Load Trained Model
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load R3D-18 model
model = video_models.r3d_18(weights=None)   # no pretrained, we'll load ours
model.fc = nn.Linear(model.fc.in_features, 2)  # Binary classification
model.load_state_dict(torch.load("checkpoints/r3d18_epoch_5.pth", map_location=device))
model = model.to(device)
model.eval()

# ---------------------------
# Preprocessing Pipeline
# ---------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((112, 112)),
    transforms.ToTensor()
])

# Parameters
NUM_FRAMES = 16   # same as training
FRAME_STEP = 2    # sample every 2 frames

# ---------------------------
# Webcam Setup
# ---------------------------
cap = cv2.VideoCapture(0)  # 0 = default webcam

frames_buffer = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frames_buffer.append(rgb_frame)

    # Keep only the latest NUM_FRAMES * FRAME_STEP frames
    if len(frames_buffer) > NUM_FRAMES * FRAME_STEP:
        frames_buffer.pop(0)

    # Run detection only if we have enough frames
    if len(frames_buffer) >= NUM_FRAMES * FRAME_STEP:
        sampled_frames = frames_buffer[::FRAME_STEP][:NUM_FRAMES]

        # Apply transforms
        processed = torch.stack([transform(f) for f in sampled_frames])
        processed = processed.unsqueeze(0)  # add batch dim → [1, T, C, H, W]
        processed = processed.permute(0, 2, 1, 3, 4)  # → [1, C, T, H, W]
        processed = processed.to(device)

        # Inference
        with torch.no_grad():
            outputs = model(processed)
            _, predicted = torch.max(outputs, 1)
            label = "Violence" if predicted.item() == 1 else "Non-Violence"

        # Display result
        color = (0, 0, 255) if label == "Violence" else (0, 255, 0)
        cv2.putText(frame, label, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    # Show webcam
    cv2.imshow("Real-Time Violence Detection", frame)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
