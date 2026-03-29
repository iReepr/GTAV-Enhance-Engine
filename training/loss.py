"""Loss functions for GAN-based image enhancement training.

Provides an MSE-based GAN loss and a VGG16-based perceptual loss that
preserves structural features during image translation.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class GANLoss(nn.Module):
    """Least-squares GAN loss (LSGAN).

    Uses MSE between predictions and target labels (1 for real, 0 for fake).
    """

    def __init__(self):
        super(GANLoss, self).__init__()
        self.loss = nn.MSELoss()

    def forward(self, prediction, is_real):
        target = torch.ones_like(prediction) if is_real else torch.zeros_like(prediction)
        return self.loss(prediction, target)


class PerceptualLoss(nn.Module):
    """VGG16-based perceptual loss.

    Computes the L1 distance between feature maps extracted at the ReLU3_3
    layer of a pretrained VGG16 network. This encourages the generator to
    preserve high-level structural features rather than pixel-exact values.
    """

    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.slice = nn.Sequential()
        # Extract features up to ReLU3_3 (layer index 16)
        for i in range(16):
            self.slice.add_module(str(i), vgg[i])
        for param in self.parameters():
            param.requires_grad = False
        self.criterion = nn.L1Loss()

    def forward(self, generated_image, original_image):
        generated_features = self.slice(generated_image)
        original_features = self.slice(original_image)
        return self.criterion(generated_features, original_features)