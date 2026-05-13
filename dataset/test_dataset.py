from dataset.coco_mapper import CocoMapper
from dataset.dataset import PlantDataset

data_root = "data/raw/2017_Drone"
annotation_root = "data/annotations/annotated_data"
processed_root = "data/processed/2017_Drone"

# Build dataset list
mapper = CocoMapper(data_root, annotation_root, processed_root)
dataset_list = mapper.build_dataset()

# Create PyTorch dataset
dataset = PlantDataset(dataset_list)

# Test one sample
image, target = dataset[0]

print("Image shape:", image.shape)
print("Boxes:", target["boxes"].shape)
print("Labels:", target["labels"].shape)
print("Masks:", target["masks"].shape)