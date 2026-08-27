import torch
import torch.nn as nn
import torchvision.models as models

class SiameseClassifier(nn.Module):
    def __init__(self, num_classes=4, pretrained=True):
        super().__init__()
        backbone = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])  # remove final fc
        feat_dim = 512

        # concat(pre, post, |pre-post|) -> classifier head
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, pre_img, post_img):
        f_pre = self.encoder(pre_img).flatten(1)
        f_post = self.encoder(post_img).flatten(1)
        f_diff = torch.abs(f_pre - f_post)
        combined = torch.cat([f_pre, f_post, f_diff], dim=1)
        return self.classifier(combined)