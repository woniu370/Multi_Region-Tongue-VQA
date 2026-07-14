import torch
import torch.nn as nn
import math
import warnings
from .text_encoder import RegionTextEncoder

class RegionAwareFusion(nn.Module):
    def __init__(self, d_r=512, d_v=768, d_k=64, clip_model_path=None):
        super().__init__()
        self.d_k = d_k
        self.text_encoder = RegionTextEncoder()

        self.WQ = nn.Linear(d_r, d_k)
        self.WK = nn.Linear(d_v, d_k)
        self.WV = nn.Linear(d_r, d_v)
        self.WQ2 = nn.Linear(d_v, d_k)
        self.WK2 = nn.Linear(d_r, d_k)
        self.WV2 = nn.Linear(d_v, d_r)
        
        self.mhsa = nn.MultiheadAttention(
            embed_dim=d_v,
            num_heads=8,
            batch_first=True,
            dropout=0.05
        )

        self.eps = 1e-6
        self.clip_val = 80.0

    def forward(self, patch_features, region_texts):
        if torch.isnan(patch_features).any() or torch.isinf(patch_features).any():
            warnings.warn("[WARNING] 输入视觉特征出现 NaN/Inf！")
            patch_features = torch.nan_to_num(patch_features, nan=0.0, posinf=1.0, neginf=-1.0)

        if not region_texts or any(s.strip() == "" for s in region_texts):
            raise ValueError("[ERROR] 区域文本不能为空字符串！")

        B, N, d_v = patch_features.shape
        device = patch_features.device
        
        r_flat = self.text_encoder(region_texts)
        r = r_flat.view(B, 5, -1)
        r = torch.nan_to_num(r, nan=0.0, posinf=1.0, neginf=-1.0)

        # Region-to-Patch Attention
        Q = self.WQ(r)
        K = self.WK(patch_features)
        V = self.WV(r)

        S = torch.bmm(Q, K.transpose(1, 2)) / (math.sqrt(self.d_k) + self.eps)
        S = torch.clamp(S, -self.clip_val, self.clip_val)
        # ✅ 修复：Softmax 应在 Key 维度 (196 patches) 上进行，即 dim=-1
        A = torch.softmax(S, dim=-1)

        v_enhanced = patch_features + torch.bmm(A.transpose(1, 2), V)
        v_enhanced = torch.nan_to_num(v_enhanced, nan=0.0, posinf=1.0, neginf=-1.0)

        v_attended, _ = self.mhsa(v_enhanced, v_enhanced, v_enhanced)
        v_attended = torch.nan_to_num(v_attended, nan=0.0, posinf=1.0, neginf=-1.0)

        r_global = v_attended.mean(dim=1, keepdim=True)

        # Patch-to-Region Attention
        Q2 = self.WQ2(patch_features)
        K2 = self.WK2(r)
        V2 = self.WV2(patch_features)

        S2 = torch.bmm(Q2, K2.transpose(1, 2)) / (math.sqrt(self.d_k) + self.eps)
        S2 = torch.clamp(S2, -self.clip_val, self.clip_val)
        attn_weights = torch.softmax(S2, dim=-1)

        r_updated = r + torch.bmm(attn_weights.transpose(1, 2), V2)
        r_updated = torch.nan_to_num(r_updated, nan=0.0, posinf=1.0, neginf=-1.0)

        return r_updated, r_global