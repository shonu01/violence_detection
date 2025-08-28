import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image   # FIX: Added import

class ViolenceDataset(Dataset):
    def __init__(self, root_dir, num_frames=16, transform=None):
        self.root_dir = root_dir
        self.num_frames = num_frames
        self.transform = transform
        self.samples = []

        # Collect all video paths and labels
        for label, cls in enumerate(["NonFight", "Fight"]):
            cls_folder = os.path.join(root_dir, cls)
            if not os.path.exists(cls_folder):
                raise FileNotFoundError(f"Folder not found: {cls_folder}")  # FIX: safety check
            for video in os.listdir(cls_folder):
                self.samples.append((os.path.join(cls_folder, video), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]

        # Read video frames
        frames = self._load_video(video_path)

        if self.transform:
            frames = torch.stack([
                self.transform(Image.fromarray(frame))  # FIX: Convert NumPy → PIL explicitly
                for frame in frames
            ])

        return frames, torch.tensor(label)

    def _load_video(self, path):
        cap = cv2.VideoCapture(path)
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total_frames // self.num_frames)

        for i in range(0, total_frames, step):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            if len(frames) == self.num_frames:
                break

        cap.release()
        return frames


# Example usage
if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor()
    ])

    train_dataset = ViolenceDataset(r"E:\RWF-2000\train", transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

    for frames, labels in train_loader:
        print("Frames shape:", frames.shape)  # [batch, num_frames, 3, H, W]
        print("Labels:", labels)
        break
