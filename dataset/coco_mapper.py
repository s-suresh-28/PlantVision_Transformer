import os
import json


class CocoMapper:
    def __init__(self, data_root, annotation_root, processed_root):
        """
        Args:
            data_root: path to raw 2017_Drone (for structure reference)
            annotation_root: path to annotated_data
            processed_root: path to processed REF data
        """
        self.data_root = data_root
        self.annotation_root = annotation_root
        self.processed_root = processed_root

        self.dataset = []

    def build_dataset(self):
        """
        Loop through all folders and build dataset list
        """
        folders = os.listdir(self.annotation_root)

        for folder in folders:
            json_path = os.path.join(
                self.annotation_root,
                folder,
                "annotations",
                "instances_default.json"
            )

            if not os.path.exists(json_path):
                continue

            print(f"Processing folder: {folder}")
            self.process_single_folder(folder, json_path)

        return self.dataset

    def process_single_folder(self, folder, json_path):
        with open(json_path, "r") as f:
            coco = json.load(f)

        images = coco["images"]
        annotations = coco["annotations"]

        # Group annotations by image_id
        ann_dict = {}
        for ann in annotations:
            img_id = ann["image_id"]
            if img_id not in ann_dict:
                ann_dict[img_id] = []
            ann_dict[img_id].append(ann)

        # Process each image
        for img in images:
            image_id = img["id"]
            pan_filename = img["file_name"]

            # 🔥 Convert PAN → REF
            ref_filename = pan_filename.replace("_PAN.tiff", "_REF.tiff")

            # Build processed path
            ref_path = os.path.join(
                self.processed_root,
                folder,
                ref_filename
            )

            if not os.path.exists(ref_path):
                print(f"Missing REF file: {ref_path}")
                continue

            # Collect annotations
            anns = ann_dict.get(image_id, [])

            self.dataset.append({
                "image_id": image_id,
                "file_name": ref_path,
                "annotations": anns
            })