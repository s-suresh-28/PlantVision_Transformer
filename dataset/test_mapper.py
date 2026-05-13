import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from dataset.coco_mapper import CocoMapper

data_root = "data/raw/2017_Drone"
annotation_root = "data/annotations/annotated_data"
processed_root = "data/processed/2017_Drone"

mapper = CocoMapper(data_root, annotation_root, processed_root)

dataset = mapper.build_dataset()

print("Total samples:", len(dataset))

# Print one sample
sample = dataset[0]

print("\nSample:")
print("Image path:", sample["file_name"])
print("Number of annotations:", len(sample["annotations"]))