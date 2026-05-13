import torch
import numpy as np
import tifffile
import cv2

from torch.utils.data import Dataset


class PlantDataset(Dataset):
    def __init__(self, dataset_list):
        self.dataset = dataset_list

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        # 🔹 Load hyperspectral image (126 bands)
        image = tifffile.imread(sample["file_name"])
        image = image.astype(np.float32)

        # Normalize
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)

        H, W, _ = image.shape

        # Convert to (C, H, W)
        image = np.transpose(image, (2, 0, 1))
        image = torch.tensor(image, dtype=torch.float32)

        # 🔹 Process annotations
        boxes = []
        labels = []
        masks = []

        for ann in sample["annotations"]:
            # Bounding box
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])

            # Label
            labels.append(ann["category_id"])

            # Mask from polygon
            mask = np.zeros((H, W), dtype=np.uint8)

            for seg in ann["segmentation"]:
                poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly], 1)

            masks.append(mask)

        # Convert to tensors
        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)
        masks = torch.tensor(np.array(masks), dtype=torch.uint8)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks
        }

        return image, target