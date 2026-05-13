import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

from torchvision.ops import nms

from dataset.coco_mapper import CocoMapper
from dataset.dataset import PlantDataset
from models.model import get_model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 🔥 CLASS COLORS
COLORS = {
    1: "red",       # tomato
    2: "purple",    # eggplant
    3: "green"      # cabbage
}


# 🔥 LOAD MODEL
def load_model():
    model = get_model()
    model.load_state_dict(torch.load("checkpoints/best_model.pth"))
    model.to(DEVICE)
    model.eval()
    return model


# 🔥 LOAD DATASET
def load_dataset():
    mapper = CocoMapper(
        data_root="data/raw/2017_Drone",
        annotation_root="data/annotations/annotated_data",
        processed_root="data/processed/2017_Drone"
    )
    dataset_list = mapper.build_dataset()
    dataset = PlantDataset(dataset_list)

    return dataset, dataset_list


# 🔥 126 → RGB
def hyperspectral_to_rgb(image):
    image = image.numpy()

    r = image[30]
    g = image[60]
    b = image[90]

    rgb = np.stack([r, g, b], axis=-1)
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-5)

    return rgb


# 🔥 USER SELECT IMAGE
def select_image(dataset, dataset_list):

    print("\nAvailable Samples:\n")

    for i in range(len(dataset_list)):
        print(f"{i} → {dataset_list[i]['file_name']}")

    idx = int(input("\nEnter index of image to visualize: "))

    return dataset[idx]


# 🔥 VISUALIZE
def visualize():

    model = load_model()
    dataset, dataset_list = load_dataset()
    image, target = select_image(dataset, dataset_list)

    with torch.no_grad():
        output = model([image.to(DEVICE)])[0]

    rgb = hyperspectral_to_rgb(image.cpu())

    plt.figure(figsize=(15, 5))

    # 🔹 ORIGINAL
    plt.subplot(1, 3, 1)
    plt.imshow(rgb)
    plt.title("Original")
    plt.axis("off")

    # 🔹 GROUND TRUTH
    plt.subplot(1, 3, 2)
    plt.imshow(rgb)

    gt_masks = target["masks"].numpy()
    for m in gt_masks:
        plt.contour(m, colors="green", linewidths=1)

    plt.title("Ground Truth")
    plt.axis("off")

    # 🔹 PREDICTION
    plt.subplot(1, 3, 3)
    plt.imshow(rgb)

    boxes = output["boxes"]
    scores = output["scores"]
    masks = output["masks"]
    labels = output["labels"]

    print("\nRaw detections:", len(scores))

    # 🔥 APPLY NMS (remove duplicates)
    keep = nms(boxes, scores, iou_threshold=0.3)

    boxes = boxes[keep].cpu().numpy()
    scores = scores[keep].cpu().numpy()
    masks = masks[keep].cpu().numpy()
    labels = labels[keep].cpu().numpy()

    print("After NMS:", len(scores))

    for i in range(len(masks)):

        x1, y1, x2, y2 = boxes[i]
        width = x2 - x1
        height = y2 - y1

        # 🔥 FILTER
        if scores[i] > 0.3 and width > 10 and height > 10:

            mask = masks[i, 0]
            label = labels[i]
            color = COLORS.get(label, "white")

            # 🔥 SMOOTH MASK
            mask = cv2.GaussianBlur(mask, (5, 5), 0)

            # 🔥 THRESHOLD
            mask_bin = (mask > 0.3).astype(np.uint8)

            # 🔥 FILLED MASK
            plt.imshow(
                np.ma.masked_where(mask_bin == 0, mask_bin),
                alpha=0.4
            )

            # 🔥 CONTOUR
            plt.contour(mask_bin, colors=color, linewidths=1)

            # 🔥 DRAW BOUNDING BOX
            plt.gca().add_patch(
                plt.Rectangle(
                    (x1, y1),
                    width,
                    height,
                    fill=False,
                    edgecolor=color,
                    linewidth=2
                )
            )

    plt.title("Prediction (Refined)")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    visualize()