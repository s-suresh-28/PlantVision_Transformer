import tifffile

# 🔹 Change paths accordingly
raw_path = "data/raw/2017_Drone/20m_09_15/I9-15108_REF.tiff"
processed_path = "data/processed/2017_Drone/20m_09_15/I9-15108_REF.tiff"

# Load images
raw_img = tifffile.imread(raw_path)
processed_img = tifffile.imread(processed_path)

print("RAW shape:", raw_img.shape)
print("PROCESSED shape:", processed_img.shape)

# Check band counts
print("RAW bands:", raw_img.shape[2])
print("PROCESSED bands:", processed_img.shape[2])


import matplotlib.pyplot as plt
import numpy as np

def visualize_rgb(cube, bands=(30, 60, 90)):
    """
    Create RGB visualization from selected bands
    """
    rgb = np.stack([
        cube[:, :, bands[0]],
        cube[:, :, bands[1]],
        cube[:, :, bands[2]]
    ], axis=-1)

    # Normalize for display
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min())

    plt.imshow(rgb)
    plt.title(f"RGB Visualization (bands={bands})")
    plt.axis("off")
    plt.show()


# Visualize processed image
visualize_rgb(processed_img)


print("Min value:", processed_img.min())
print("Max value:", processed_img.max())