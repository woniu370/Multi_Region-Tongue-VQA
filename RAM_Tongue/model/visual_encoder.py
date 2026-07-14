import torch
import torch.nn as nn
from transformers import ViTModel


class FrozenVisualEncoder(nn.Module):
    def __init__(self, model_name="/home/qluai/lvhui/models/vit-base-patch16-224"):
        super().__init__()
        self.vit = ViTModel.from_pretrained(model_name, local_files_only=True)
        self.patch_size = 16
        self.image_size = 224
        self.num_patches = (self.image_size // self.patch_size) ** 2  # 196
        self.grid_size = self.image_size // self.patch_size  # 14

        self.vit.eval()
        for param in self.vit.parameters():
            param.requires_grad = False

        # 解冻 patch embedding 投影层
        self.vit.embeddings.patch_embeddings.projection.weight.requires_grad = True
        self.vit.embeddings.patch_embeddings.projection.bias.requires_grad = True

    def forward(self, pixel_values):
        outputs = self.vit(pixel_values=pixel_values)
        patch_features = outputs.last_hidden_state[:, 1:, :]  # (B, 196, 768)
        return patch_features

    def build_region_masks(self, coords):
        """
        coords: (B, 5, 4) normalized [x_center, y_center, w, h]
        Returns: (B, 5, 196) binary masks
        """
        B = coords.size(0)
        device = coords.device
        masks = torch.zeros(B, 5, self.num_patches, device=device)
        coords_px = coords * self.image_size
        x_center, y_center, w, h = coords_px.unbind(dim=-1)

        for b in range(B):
            for i in range(5):
                x1 = int((x_center[b, i] - w[b, i] / 2) / self.patch_size)
                x2 = int((x_center[b, i] + w[b, i] / 2) / self.patch_size)
                y1 = int((y_center[b, i] - h[b, i] / 2) / self.patch_size)
                y2 = int((y_center[b, i] + h[b, i] / 2) / self.patch_size)
                x1 = max(0, x1)
                x2 = min(self.grid_size - 1, x2)
                y1 = max(0, y1)
                y2 = min(self.grid_size - 1, y2)
                for yy in range(y1, y2 + 1):
                    for xx in range(x1, x2 + 1):
                        idx = yy * self.grid_size + xx
                        masks[b, i, idx] = 1
        return masks

    def extract_region_features(self, patch_features, coords):
        """
        coords: (B, 5, 4) normalized [x_center, y_center, w, h]
        Returns: (B, 5, 768) averaged patch features per region
        """
        masks = self.build_region_masks(coords)  # (B, 5, 196)
        # masks: (B, 5, 196), patch_features: (B, 196, 768)
        mask_expanded = masks.unsqueeze(-1).float()  # (B, 5, 196, 1)
        feat_expanded = patch_features.unsqueeze(1)   # (B, 1, 196, 768)
        region_feats = (mask_expanded * feat_expanded).sum(dim=2)  # (B, 5, 768)
        counts = masks.sum(dim=-1, keepdim=True).float().clamp(min=1)  # (B, 5, 1)
        return region_feats / counts
