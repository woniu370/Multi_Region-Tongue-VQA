import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class RegionEncoder(nn.Module):
    """Lightweight CNN for masked region crops."""
    def __init__(self, out_dim=256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(256, out_dim)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.proj(x)


class CnnClsV6Model(nn.Module):
    GLOBAL_KEYS = ["舌质裂纹特征", "舌质齿痕特征", "舌苔剥落特征", "舌苔水滑特征",
                   "舌体胖瘦特征", "舌苔薄厚特征", "舌苔颜色特征", "舌质颜色特征"]
    GLOBAL_NUM_CLASSES = [2, 2, 2, 2, 3, 4, 4, 4]

    REGION_KEYS = ["舌尖颜色特征", "舌尖舌形特征",
                   "舌中舌苔颜色", "舌中舌苔薄厚", "舌中舌形特征",
                   "舌根舌苔颜色", "舌根舌苔厚薄", "舌根舌形特征",
                   "舌右侧颜色特征", "舌右侧舌形特征",
                   "舌左侧颜色特征", "舌左侧舌形特征"]
    REGION_NUM_CLASSES = [4, 4, 4, 4, 3, 4, 4, 3, 4, 3, 4, 3]
    REGION_NODE_MAP = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4]

    CROP_SIZE = 96

    def __init__(self):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.layer0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.fused_dim = 512 + 1024 + 2048

        # Global
        self.global_proj = nn.Sequential(
            nn.Linear(self.fused_dim, 1024), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(1024, 512), nn.GELU(), nn.Dropout(0.1)
        )
        self.global_heads = nn.ModuleList([
            nn.Linear(512, n) for n in self.GLOBAL_NUM_CLASSES
        ])

        # Region path A: masked image crop → RegionEncoder
        self.region_encoder = RegionEncoder(out_dim=256)

        # Region path B: masked feature pooling → projection
        self.mask_pool_proj = nn.Sequential(
            nn.Linear(self.fused_dim, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.1)
        )

        # Region fusion: pathA(256) + pathB(256) + global(512) → classify
        self.region_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(256 + 256 + 512, 512), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.1)
            ) for _ in range(5)
        ])
        self.region_heads = nn.ModuleList([
            nn.Linear(256, n) for n in self.REGION_NUM_CLASSES
        ])

        # Smooth loss adjacency
        tongue_adj = torch.tensor([
            [0, 1, 0, 1, 1], [1, 0, 1, 1, 1], [0, 1, 0, 1, 1],
            [1, 1, 1, 0, 0], [1, 1, 1, 0, 0],
        ], dtype=torch.float32)
        self.register_buffer("tongue_adj", tongue_adj)

    def _masked_image_crop(self, images, masks):
        """Mask image → crop bbox of mask → resize to CROP_SIZE."""
        B = images.size(0)
        H, W = images.shape[2], images.shape[3]
        cs = self.CROP_SIZE
        crops = torch.zeros(B, 5, 3, cs, cs, device=images.device)

        for i in range(5):
            mask_i = masks[:, i]  # (B, H, W)
            masked = images * mask_i.unsqueeze(1)  # (B, 3, H, W) with bg=0

            for b in range(B):
                rows = torch.any(mask_i[b] > 0, dim=1)
                cols = torch.any(mask_i[b] > 0, dim=0)
                if rows.any() and cols.any():
                    rmin, rmax = torch.where(rows)[0][[0, -1]]
                    cmin, cmax = torch.where(cols)[0][[0, -1]]
                    crop = masked[b, :, rmin:rmax + 1, cmin:cmax + 1]
                    if crop.numel() > 0:
                        crop = F.interpolate(
                            crop.unsqueeze(0), size=(cs, cs),
                            mode='bilinear', align_corners=False
                        ).squeeze(0)
                        crops[b, i] = crop
        return crops  # (B, 5, 3, 96, 96)

    def _masked_feature_pool(self, feat_map, mask):
        """Masked average pooling: only pool features within mask region."""
        B, C, fH, fW = feat_map.shape
        mask_resized = F.interpolate(
            mask.unsqueeze(1).float(), size=(fH, fW), mode='nearest'
        ).squeeze(1)  # (B, fH, fW)

        feat_masked = feat_map * mask_resized.unsqueeze(1)  # (B, C, fH, fW)
        mask_sum = mask_resized.reshape(B, -1).sum(dim=1).unsqueeze(1)  # (B, 1)
        pool = feat_masked.reshape(B, C, -1).sum(dim=2) / (mask_sum + 1e-6)  # (B, C)
        return pool

    def _smooth_loss(self, region_feats):
        diff = region_feats.unsqueeze(2) - region_feats.unsqueeze(1)
        return (self.tongue_adj * (diff ** 2).sum(dim=-1)).mean()

    def forward(self, images, masks=None, cls_labels=None):
        """
        Args:
            images: (B, 3, 224, 224)
            masks: (B, 5, 224, 224) uint8/float binary masks, or None
            cls_labels: list of dicts for training
        """
        device = images.device
        B = images.size(0)

        # 1. Backbone
        x0 = self.layer0(images)
        f1 = self.layer1(x0)
        f2 = self.layer2(f1)   # (B, 512, 28, 28)
        f3 = self.layer3(f2)   # (B, 1024, 14, 14)
        f4 = self.layer4(f3)   # (B, 2048, 7, 7)

        # 2. Global features
        g2 = f2.mean(dim=[2, 3])
        g3 = f3.mean(dim=[2, 3])
        g4 = f4.mean(dim=[2, 3])
        F_global = torch.cat([g2, g3, g4], dim=1)  # (B, 3584)

        global_feat = self.global_proj(F_global)  # (B, 512)
        global_logits = [head(global_feat) for head in self.global_heads]

        # 3. Region features
        region_logits = []
        F_regions_proj = []

        if masks is not None:
            if masks.dtype != torch.float32:
                masks = masks.float()
            masks = masks.to(device)

            # Path A: masked image crop → RegionEncoder
            crops = self._masked_image_crop(images, masks)  # (B, 5, 3, 96, 96)
            Bc, R, Cch, cH, cW = crops.shape
            crops_flat = crops.reshape(Bc * R, Cch, cH, cW)
            img_feats_flat = self.region_encoder(crops_flat)  # (B*5, 256)
            img_feats = img_feats_flat.reshape(Bc, R, 256)   # (B, 5, 256)

            # Path B: masked feature pooling on multi-scale features
            pool_feats = []
            for i in range(5):
                mask_i = masks[:, i]  # (B, H, W)
                p2 = self._masked_feature_pool(f2, mask_i)   # (B, 512)
                p3 = self._masked_feature_pool(f3, mask_i)   # (B, 1024)
                p4 = self._masked_feature_pool(f4, mask_i)   # (B, 2048)
                pool_feats.append(torch.cat([p2, p3, p4], dim=1))  # (B, 3584)

            pool_feats_stacked = torch.stack(pool_feats, dim=1)  # (B, 5, 3584)
            pool_feats_flat = pool_feats_stacked.reshape(Bc * R, self.fused_dim)
            pool_proj_flat = self.mask_pool_proj(pool_feats_flat)  # (B*5, 256)
            pool_proj = pool_proj_flat.reshape(Bc, R, 256)  # (B, 5, 256)

            # Fuse and classify
            for i, head in enumerate(self.region_heads):
                node_idx = self.REGION_NODE_MAP[i]
                img_f = img_feats[:, node_idx, :]    # (B, 256)
                pool_f = pool_proj[:, node_idx, :]   # (B, 256)
                combined = torch.cat([img_f, pool_f, global_feat], dim=1)  # (B, 1024)
                feat = self.region_projs[node_idx](combined)  # (B, 256)
                region_logits.append(head(feat))
                if i == 0 or self.REGION_NODE_MAP[i] != self.REGION_NODE_MAP[i - 1]:
                    F_regions_proj.append(feat)

            F_regions = torch.stack(F_regions_proj, dim=1)  # (B, 5, 256)
        else:
            F_regions = torch.zeros(B, 5, 256, device=device)

        # 4. Loss or inference
        if cls_labels is not None:
            cls_loss = torch.tensor(0.0, device=device)
            n_valid = 0
            for i, k in enumerate(self.GLOBAL_KEYS):
                indices = [b for b in range(B) if k in cls_labels[b] and cls_labels[b][k] is not None]
                if indices:
                    targets = torch.tensor([cls_labels[b][k] for b in indices], dtype=torch.long, device=device)
                    cls_loss = cls_loss + F.cross_entropy(global_logits[i][indices], targets)
                    n_valid += len(indices)
            for i, k in enumerate(self.REGION_KEYS):
                indices = [b for b in range(B) if k in cls_labels[b] and cls_labels[b][k] is not None]
                if indices:
                    targets = torch.tensor([cls_labels[b][k] for b in indices], dtype=torch.long, device=device)
                    cls_loss = cls_loss + F.cross_entropy(region_logits[i][indices], targets)
                    n_valid += len(indices)
            if n_valid > 0:
                cls_loss = cls_loss / n_valid

            smooth_loss = self._smooth_loss(F_regions)
            return {'cls_loss': cls_loss, 'smooth_loss': smooth_loss}

        # Inference
        global_preds = {}
        for i, k in enumerate(self.GLOBAL_KEYS):
            global_preds[k] = global_logits[i].argmax(dim=-1).item()
        region_preds = {}
        for i, k in enumerate(self.REGION_KEYS):
            region_preds[k] = region_logits[i].argmax(dim=-1).item()
        return global_preds, region_preds
