"""Xception video model and RGB preprocessing compatible with the repair checkpoints."""

import torch
from torch import nn
from torchvision.transforms.functional import resize
import timm


class VideoPreprocessor:
    def __init__(self, num_frames=12, image_size=299, clip_len_sec=4.0):
        self.num_frames = num_frames
        self.image_size = image_size
        self.clip_len_sec = clip_len_sec

    def process_video(self, video):
        # TCHW uint8 input. Repeat short sequences before evenly spaced sampling.
        if video.numel() == 0:
            raise ValueError("No decoded video frames")
        n = self.num_frames
        if len(video) < n:
            video = video.repeat((n + len(video) - 1) // len(video), 1, 1, 1)
        indices = torch.linspace(0, len(video) - 1, n).long()
        frames = resize(video[indices].float() / 255, [self.image_size] * 2, antialias=True)
        mean = frames.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = frames.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        return (frames - mean) / std


class XceptionVideoBaseline(nn.Module):
    def __init__(self, model_name="legacy_xception", pretrained=False,
                 drop_rate=0.2, freeze_backbone=False):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained,
                                          num_classes=0, global_pool="avg")
        if freeze_backbone:
            self.backbone.requires_grad_(False)
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone.num_features, 512), nn.ReLU(inplace=True),
            nn.Dropout(drop_rate), nn.Linear(512, 1)
        )

    def forward(self, video):
        batch, frames = video.shape[:2]
        features = self.backbone(video.flatten(0, 1)).reshape(batch, frames, -1)
        return self.classifier(features.mean(dim=1)).squeeze(-1)
