import torch
import numpy as np
from tqdm import tqdm

from dataset.coco_mapper import CocoMapper
from dataset.dataset import PlantDataset
from models.model import get_model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 🔥 LOAD MODEL
def load_model():
    model = get_model()
    model.load_state_dict(torch.load("checkpoints/best_model.pth"))
    model.to(DEVICE)
    model.eval()
    return model


# 🔥 LOAD DATA
def load_dataset():
    mapper = CocoMapper(
        data_root="data/raw/2017_Drone",
        annotation_root="data/annotations/annotated_data",
        processed_root="data/processed/2017_Drone"
    )
    dataset_list = mapper.build_dataset()
    dataset = PlantDataset(dataset_list)
    return dataset


# 🔥 IoU FUNCTION
def compute_iou(mask1, mask2):

    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    if union == 0:
        return 0.0

    return intersection / union


# 🔥 EVALUATION
def evaluate():

    model = load_model()
    dataset = load_dataset()

    iou_scores = []
    total_predictions = 0
    total_gt = 0
    correct_detections = 0

    for image, target in tqdm(dataset):

        image = image.to(DEVICE)

        with torch.no_grad():
            output = model([image])[0]

        pred_masks = output["masks"].cpu().numpy()
        scores = output["scores"].cpu().numpy()

        gt_masks = target["masks"].numpy()

        total_predictions += len(pred_masks)
        total_gt += len(gt_masks)

        # 🔥 Match predictions to GT
        for gt in gt_masks:

            best_iou = 0

            for i in range(len(pred_masks)):

                if scores[i] < 0.3:
                    continue

                pred = pred_masks[i, 0] > 0.5

                iou = compute_iou(gt, pred)

                if iou > best_iou:
                    best_iou = iou

            iou_scores.append(best_iou)

            if best_iou > 0.5:
                correct_detections += 1

    # 🔥 FINAL METRICS
    mean_iou = np.mean(iou_scores)
    precision = correct_detections / total_predictions if total_predictions > 0 else 0
    recall = correct_detections / total_gt if total_gt > 0 else 0

    print("\n===== RESULTS =====")
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")


if __name__ == "__main__":
    evaluate()