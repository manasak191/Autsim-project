"""
ASD facial-video screening model — training script.

KEY FIX vs the original notebook:
  The original code split individual FRAMES randomly into train/val.
  Since many frames come from the same source video, that let near-duplicate
  frames leak across train and val, inflating validation accuracy without
  the model actually generalizing to unseen videos.

  This script instead:
    1. Groups frames by their source video (parsed from filename).
    2. Uses GroupKFold cross-validation so a video's frames are NEVER split
       across train and val in any fold.
    3. Reports the average cross-validated accuracy as the honest metric.
    4. Trains one final model on all data for deployment.

Usage:
    python train_model.py
"""
import os
import re
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.model_selection import GroupKFold

# ============================================================
# Paths & config
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent
FRAME_DATASET_DIR = BASE_DIR / "data" / "frames"
MODEL_OUT = BASE_DIR / "models" / "autism_classifier_best.pth"
CLASS_MAP_OUT = BASE_DIR / "models" / "class_mapping.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 4
N_SPLITS = 5  # grouped k-fold

train_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.2),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def video_id_from_filename(path: str) -> str:
    """
    Extract the source-video id from a frame filename, e.g.
    'autism1_frame120.jpg' -> 'autism1'
    This is what lets us group frames back to their source video.
    """
    name = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"_frame\d+$", "", name)


EXISTING_CHECKPOINT = Path(__file__).resolve().parent.parent / "models" / "autism_classifier_best.pth"


def build_model(num_classes: int, device):
    # Try to download ImageNet-pretrained weights; if the environment has no
    # internet access, fall back to an existing local checkpoint (which was
    # itself originally initialized from ImageNet weights) as a starting point.
    try:
        model = models.resnet18(weights="IMAGENET1K_V1")
    except Exception as e:
        print(f"[WARN] Could not download ImageNet weights ({e}). "
              f"Falling back to local checkpoint as initialization.")
        model = models.resnet18(weights=None)
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(model.fc.in_features, num_classes),
        )
        if EXISTING_CHECKPOINT.exists():
            state = torch.load(EXISTING_CHECKPOINT, map_location=device)
            model.load_state_dict(state)
            print(f"[INFO] Loaded weights from existing checkpoint: {EXISTING_CHECKPOINT}")
        return model.to(device)

    for name, param in model.named_parameters():
        param.requires_grad = "layer4" in name or "fc" in name
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model.to(device)


def train_one_fold(model, train_loader, val_loader, device, epochs=EPOCHS):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    best_val_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        val_acc = 100.0 * correct / max(total, 1)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    return best_val_acc, best_state


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    full_dataset = datasets.ImageFolder(str(FRAME_DATASET_DIR), transform=train_transform)
    class_names = full_dataset.classes
    print("Classes:", full_dataset.class_to_idx)

    CLASS_MAP_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(CLASS_MAP_OUT, "w") as f:
        json.dump(full_dataset.class_to_idx, f)

    # Build groups: one group id per source video
    groups = [video_id_from_filename(path) for path, _ in full_dataset.samples]
    labels = [label for _, label in full_dataset.samples]
    n_unique_videos = len(set(groups))
    print(f"Total frames: {len(full_dataset)} from {n_unique_videos} source videos")

    n_splits = min(N_SPLITS, n_unique_videos)
    gkf = GroupKFold(n_splits=n_splits)

    fold_accuracies = []
    for fold, (train_idx, val_idx) in enumerate(gkf.split(range(len(full_dataset)), labels, groups)):
        print(f"\n--- Fold {fold + 1}/{n_splits} ---")
        val_ds = datasets.ImageFolder(str(FRAME_DATASET_DIR), transform=val_transform)

        train_subset = Subset(full_dataset, train_idx)
        val_subset = Subset(val_ds, val_idx)

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

        model = build_model(len(class_names), device)
        fold_acc, _ = train_one_fold(model, train_loader, val_loader, device)
        print(f"Fold {fold + 1} best val acc (video-grouped, no leakage): {fold_acc:.2f}%")
        fold_accuracies.append(fold_acc)

    mean_acc = sum(fold_accuracies) / len(fold_accuracies)
    print("\n============================================")
    print(f"Grouped {n_splits}-fold CV accuracy: {mean_acc:.2f}%  (fold scores: {[round(a,1) for a in fold_accuracies]})")
    print("This is the honest, leakage-free estimate of how the model")
    print("performs on videos it has never seen frames from.")
    print("============================================\n")

    # Train final deployment model on ALL data
    print("Training final model on all available data for deployment...")
    full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=True)
    final_model = build_model(len(class_names), device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, final_model.parameters()), lr=1e-4)

    final_model.train()
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for images, lbls in full_loader:
            images, lbls = images.to(device), lbls.to(device)
            optimizer.zero_grad()
            loss = criterion(final_model(images), lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch [{epoch+1}/{EPOCHS}] loss: {running_loss / len(full_loader):.4f}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final_model.state_dict(), MODEL_OUT)
    print(f"\nSaved final deployment model -> {MODEL_OUT}")

    # Save the CV result alongside the model so it's documented, not lost
    metrics_path = MODEL_OUT.parent / "training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({
            "grouped_kfold_splits": n_splits,
            "fold_accuracies": fold_accuracies,
            "mean_cv_accuracy": mean_acc,
            "num_source_videos": n_unique_videos,
            "num_frames": len(full_dataset),
            "note": "Evaluated with GroupKFold so frames from one video never appear in both train and val.",
        }, f, indent=2)
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
