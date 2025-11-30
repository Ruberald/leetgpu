import torch

# input, kernel, output are tensors on the GPU
def solve(input: torch.Tensor, kernel: torch.Tensor, output: torch.Tensor, input_size: int, kernel_size: int):
    input = input.view(1, 1, -1)
    kernel = kernel.view(1, 1, -1)
    res = torch.nn.functional.conv1d(input, kernel)
    output.copy_(res.squeeze()) 
