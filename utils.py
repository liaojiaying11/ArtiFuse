from torchvision import transforms
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np



def APV(x, kernel_size=2):
    batch_size, channel, _, _ = x.shape
    x = torch.cat([x, x[:, :, :, -1].unsqueeze(-1)], dim=-1)
    x = torch.cat([x, x[:, :, -1, :].unsqueeze(-2)], dim=-2)
    kernel = torch.ones((channel, 1, kernel_size, kernel_size), device=x.device)
    x_mean_squar = (F.conv2d(x, kernel, stride=1, padding=0, groups=channel) / (kernel_size ** 2)) ** 2
    x_squar_mean = F.conv2d(x ** 2, kernel, stride=1, padding=0, groups=channel) / (kernel_size ** 2)
    x_var = torch.sqrt(x_squar_mean - x_mean_squar + 0.01)
    norm = transforms.Normalize([0.29093543, 0.2965369, 0.2930264], [0.06054206, 0.06395622, 0.06218915])
    return norm(x_var)


class SRMConv2d_simple(nn.Module):
    def __init__(self, inc=3, learnable=False):
        super(SRMConv2d_simple, self).__init__()
        self.truc = nn.Hardtanh(-3, 3)
        kernel = self._build_kernel(inc)
        self.kernel = nn.Parameter(data=kernel, requires_grad=learnable)

    def forward(self, x):
        out = F.conv2d(x, self.kernel, stride=1, padding=2)
        out = self.truc(out)
        return out

    def _build_kernel(self, inc):
        filter1 = [[0, 0, 0, 0, 0],
                   [0, -1, 2, -1, 0],
                   [0, 2, -4, 2, 0],
                   [0, -1, 2, -1, 0],
                   [0, 0, 0, 0, 0]]
        filter2 = [[-1, 2, -2, 2, -1],
                   [2, -6, 8, -6, 2],
                   [-2, 8, -12, 8, -2],
                   [2, -6, 8, -6, 2],
                   [-1, 2, -2, 2, -1]]
        filter3 = [[0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0],
                   [0, 1, -2, 1, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0]]

        filter1 = np.asarray(filter1, dtype=float) / 4.
        filter2 = np.asarray(filter2, dtype=float) / 12.
        filter3 = np.asarray(filter3, dtype=float) / 2.
        filters = [[filter1],
                   [filter2],
                   [filter3]]
        filters = np.array(filters)
        filters = np.repeat(filters, inc, axis=1)
        filters = torch.FloatTensor(filters)
        return filters


def compute(patch):
    diff_horizontal = torch.sum(torch.abs(patch[:, :, :-1] - patch[:, :, 1:]))
    diff_vertical = torch.sum(torch.abs(patch[:, :-1, :] - patch[:, 1:, :]))
    diff_diagonal = torch.sum(torch.abs(patch[:, :-1, :-1] - patch[:, 1:, 1:]))
    diff_diagonal += torch.sum(torch.abs(patch[:, 1:, :-1] - patch[:, :-1, 1:]))
    return diff_horizontal.item() + diff_vertical.item() + diff_diagonal.item()


def patch_img(img, patch_size):
    C, H, W = img.shape
    patches = []
    num_patches_height = H // patch_size
    num_patches_width = W // patch_size
    for i in range(num_patches_height):
        for j in range(num_patches_width):
            top = i * patch_size
            left = j * patch_size
            patch = img[:, top:top + patch_size, left:left + patch_size]
            patches.append(patch)
    patches.sort(key=compute, reverse=False)
    top_patches = patches[:4]
    top_row = torch.cat((top_patches[0], top_patches[1]), dim=2)
    bottom_row = torch.cat((top_patches[2], top_patches[3]), dim=2)
    large_square = torch.cat((top_row, bottom_row), dim=1)
    return large_square


def simple_patch(batch_img, patch_size):
    N, C, H, W = batch_img.shape
    batch_patches = []
    for i in range(N):
        img = batch_img[i]
        patch = patch_img(img, patch_size)
        batch_patches.append(patch)
    batch_patches_tensor = torch.stack(batch_patches, dim=0)
    return batch_patches_tensor