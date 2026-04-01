"""
ResNet-18 baseline for comparison against our ViT.

Why a pretrained CNN baseline?
  - ResNets have inductive biases (locality, translation invariance) that
    help enormously on small datasets — this is exactly why they'll likely
    beat a from-scratch ViT here.
  - Making this explicit in the README shows ML maturity: you understand
    *why* the gap exists, not just that it does.
"""
import torch.nn as nn
import torchvision.models as models


def build_resnet_baseline(num_classes: int = 43, pretrained: bool = True) -> nn.Module:
    """
    ResNet-18 pretrained on ImageNet, with the final FC layer replaced.

    Args:
        num_classes: number of output classes (43 for GTSRB)
        pretrained:  load ImageNet weights (strongly recommended)

    Returns:
        nn.Module ready for fine-tuning
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    # Replace the 1000-class ImageNet head with our traffic sign head
    in_features = model.fc.in_features      # 512 for ResNet-18
    model.fc = nn.Linear(in_features, num_classes)

    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
