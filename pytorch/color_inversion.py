import torch

# image is a tensor on the GPU
def solve(image: torch.Tensor, width: int, height: int):
    pixels = image.reshape(-1, 4)
    pixels[:, :3] = 255 - pixels[:, :3]
