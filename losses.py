# losses.py - Puffin-D损失函数

import torch
import torch.nn as nn
import numpy as np


class FixedPseudoPoissonLoss(nn.Module):
    def __init__(self):
        super(FixedPseudoPoissonLoss, self).__init__()

    def forward(self, pred, target):
        pred = torch.clamp(pred, min=1e-10)
        target = torch.clamp(target, min=1e-10)

        loss = (pred - target * torch.log(pred + 1e-10)).mean()
        return loss


class MSELoss(nn.Module):
    def __init__(self):
        super(MSELoss, self).__init__()

    def forward(self, pred, target):
        return nn.functional.mse_loss(pred, target)


def get_loss_function(name, **kwargs):
    if name == 'poisson':
        return FixedPseudoPoissonLoss()
    elif name == 'mse':
        return MSELoss()
    else:
        raise ValueError(f"未知损失函数: {name}，可选: 'poisson', 'mse'")
