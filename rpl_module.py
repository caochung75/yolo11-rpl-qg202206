from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RPLNet(nn.Module):
    """
    CNN nhẹ:
      Input: (B,3,H,W)
      Output:
        - feat: (B,C,H',W')
        - sal: (B,1,H',W') saliency map (0..1)
    """

    def __init__(self, in_channels=3, feat_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, 2, 1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, 2, 1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, feat_channels, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(feat_channels)

        self.sal_head = nn.Conv2d(feat_channels, 1, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        feat = F.relu(self.bn3(self.conv3(x)))  # (B,C,H',W')
        sal = torch.sigmoid(self.sal_head(feat))  # (B,1,H',W')
        return feat, sal


class RPLPrototype(nn.Module):
    """
    Lưu prototype per class (C, D) để đo khoảng cách đến residual pattern.
    """

    def __init__(self, num_classes: int, feat_dim: int):
        super().__init__()
        self.protos = nn.Parameter(
            torch.randn(num_classes, feat_dim) * 0.01
        )

    def forward(self, feat: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        feat: (M, D) residual features đã chọn (per box)
        labels: (M,) class index
        """
        if feat.shape[0] == 0:
            return feat.new_tensor(0.0)

        class_protos = self.protos[labels]  # (M, D)
        dist = F.mse_loss(feat, class_protos, reduction="mean")
        return dist


def rpl_saliency_loss(saliency: torch.Tensor,
                      gt_mask: torch.Tensor) -> torch.Tensor:
    """
    BCE loss cho saliency.
    saliency: (B,1,H',W')
    gt_mask:  (B,1,H',W')
    """
    if saliency.numel() == 0:
        return saliency.new_tensor(0.0)

    return F.binary_cross_entropy(saliency, gt_mask)


def rpl_prototype_loss(feat: torch.Tensor,
                       labels: torch.Tensor,
                       rpl_proto: RPLPrototype) -> torch.Tensor:
    """
    Wrapper gọi RPLPrototype.
    """
    return rpl_proto(feat, labels)
