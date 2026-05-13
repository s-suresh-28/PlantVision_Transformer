import torch
from models.model import get_model

model = get_model()
model.eval()

# Dummy hyperspectral input
x = torch.randn(1, 126, 512, 512)

with torch.no_grad():
    outputs = model([x[0]])

print("Model ran successfully")