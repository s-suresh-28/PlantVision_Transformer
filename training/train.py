import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
from torch.utils.data import DataLoader
import random

from dataset.coco_mapper import CocoMapper
from dataset.dataset import PlantDataset
from models.model import get_model


# 🔥 CONFIG
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 1
LR = 1e-4
PATIENCE = 5


# 🔥 AMP (mixed precision)
scaler = torch.cuda.amp.GradScaler()


# 🔥 COLLATE FUNCTION
def collate_fn(batch):
    return tuple(zip(*batch))


# 🔥 LOAD DATA
def load_data():

    mapper = CocoMapper(
        data_root="data/raw/2017_Drone",
        annotation_root="data/annotations/annotated_data",
        processed_root="data/processed/2017_Drone"
    )

    dataset_list = mapper.build_dataset()

    random.shuffle(dataset_list)

    split = int(0.8 * len(dataset_list))
    train_list = dataset_list[:split]
    val_list = dataset_list[split:]

    train_dataset = PlantDataset(train_list)
    val_dataset = PlantDataset(val_list)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=True
    )

    return train_loader, val_loader


# 🔥 TRAIN ONE EPOCH
def train_one_epoch(model, loader, optimizer):

    model.train()
    total_loss = 0

    for images, targets in loader:

        images = [img.to(DEVICE, non_blocking=True) for img in images]
        targets = [{k: v.to(DEVICE, non_blocking=True) for k, v in t.items()} for t in targets]

        with torch.cuda.amp.autocast():
            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        # 🔥 FREE MEMORY
        torch.cuda.empty_cache()

    return total_loss / len(loader)


# 🔥 VALIDATION
def validate(model, loader):

    model.train()  # keep train mode for loss
    total_loss = 0

    with torch.no_grad():
        for images, targets in loader:

            images = [img.to(DEVICE, non_blocking=True) for img in images]
            targets = [{k: v.to(DEVICE, non_blocking=True) for k, v in t.items()} for t in targets]

            with torch.cuda.amp.autocast():
                loss_dict = model(images, targets)
                loss = sum(loss for loss in loss_dict.values())

            total_loss += loss.item()

    return total_loss / len(loader)


# 🔥 MAIN TRAINING LOOP
def train():

    print(f"Using device: {DEVICE}")

    train_loader, val_loader = load_data()

    model = get_model().to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_val_loss = float("inf")
    patience_counter = 0
    epoch = 0

    while True:

        epoch += 1

        train_loss = train_one_epoch(model, train_loader, optimizer)
        val_loss = validate(model, val_loader)

        print(f"\nEpoch {epoch}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")

        # 🔥 SAVE BEST MODEL
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "checkpoints/best_model.pth")

            print("Best model saved")

        else:
            patience_counter += 1
            print(f"No improvement ({patience_counter}/{PATIENCE})")

        # 🔥 EARLY STOPPING
        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered")
            break


if __name__ == "__main__":
    train()