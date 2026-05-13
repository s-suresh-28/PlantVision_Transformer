Hyperspectral Plant Segmentation using Mask R-CNN with Transformer-based Feature Enhancement

## Overview
This project focuses on plant instance segmentation using hyperspectral drone imagery. The model combines CNN-based feature extraction, a lightweight transformer module for global context learning, and Mask R-CNN for detection and segmentation. The system is designed to handle multi-band hyperspectral data (126 bands) instead of conventional RGB images.

---

## Project Setup

### Step 1: Move data
Move the folder named `data` inside the main project directory.

Project structure should look like:
project_root/
│
├── data/
│ ├── raw/
│ ├── annotations/
│ └── processed/
│
├── checkpoints/
├── dataset/
├── evaluation/
├── inference/
├── models/
├── training/
├── setup
├── README.md
└── requirements.txt


---

## Python Requirements

- Python Version: **3.10 (recommended)**

---

## Environment Setup

### Step 1: Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt


## Project Workflow

- Execution Order

python -m dataset.test_dataset
python -m models.test_model
python -m training.train -> checkpoints/best_model.pth
python -m inference.visualize
python -m evaluation.evaluate