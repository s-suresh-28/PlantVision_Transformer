import os
import tifffile
import numpy as np
from tqdm import tqdm


INPUT_ROOT = "data/raw/2017_Drone"
OUTPUT_ROOT = "data/processed/2017_Drone"


def process_file(input_path, output_path):
    cube = tifffile.imread(input_path)

    # Check shape
    if cube.ndim != 3:
        print(f"Skipping (invalid shape): {input_path}")
        return

    if cube.shape[2] != 138:
        print(f"Skipping (not 138 bands): {input_path}")
        return

    # Remove bands
    cube = cube[:, :, 4:-8]

    # Validate
    if cube.shape[2] != 126:
        print(f"Error in band removal: {input_path}")
        return

    # Save new file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tifffile.imwrite(output_path, cube.astype(np.float32))


def process_dataset():
    for root, dirs, files in os.walk(INPUT_ROOT):
        for file in tqdm(files):
            if file.endswith("_REF.tiff"):
                input_path = os.path.join(root, file)

                # Create corresponding output path
                relative_path = os.path.relpath(root, INPUT_ROOT)
                output_dir = os.path.join(OUTPUT_ROOT, relative_path)

                output_path = os.path.join(output_dir, file)

                process_file(input_path, output_path)


if __name__ == "__main__":
    process_dataset()
    print("Band removal completed for all REF files")