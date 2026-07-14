"""
RAM_Tongue: Region-Aware Multimodal Tongue Diagnosis Model (w/o GNN)

Architecture: CNN + Region Fusion + Classification + Qwen LoRA
Qwen input: [node_prefix(6) | cls_prefix(1) | cnn_prefix(1) | question(L)]

Losses: main_loss + symmetry_loss + region_loss + cls_loss
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

from model.visual_encoder import FrozenVisualEncoder
from model.region_aware_fusion import RegionAwareFusion
from model.cnn_cls_v6_model import CnnClsV6Model


class TongueNoGNNModel(nn.Module):
    def __init__(self, qwen_path, clip_path=None, d_r=512, d_v=768,
                 cnn_ckpt_path=None):
        super().__init__()
        # ViT visual encoder (frozen except patch embedding)
        self.visual_encoder = FrozenVisualEncoder()

        # Region Fusion (kept)
        self.fusion = RegionAwareFusion(d_r=d_r, d_v=d_v)

        # No GNN — replace with learnable projections matching GNN's projection layers
        self.global_proj = nn.Linear(d_v, d_r)
        self.node_proj = nn.Sequential(
            nn.Linear(d_r, d_r), nn.ReLU(), nn.Dropout(0.1), nn.Linear(d_r, d_r)
        )

        # Qwen3-4B + LoRA
        self.tokenizer = AutoTokenizer.from_pretrained(qwen_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.qwen = AutoModelForCausalLM.from_pretrained(
            qwen_path,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            device_map="auto",
        )

        lora_config = LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.1, bias="none", task_type="CAUSAL_LM"
        )
        self.qwen = get_peft_model(self.qwen, lora_config)

        self.d_text = self.qwen.config.hidden_size
        self.proj = nn.Linear(d_r, self.d_text)
        self.region_v_proj = nn.Linear(768, d_r)

        # Classification path
        self.fusion_proj = nn.Linear(d_r, self.d_text)
        self.cross_attn = nn.MultiheadAttention(
            self.d_text, num_heads=8, batch_first=True, dropout=0.05
        )
        self.cls_shared = nn.Sequential(
            nn.Linear(self.d_text, 256), nn.GELU(), nn.Dropout(0.1)
        )
        self.global_heads = nn.ModuleList([
            nn.Linear(256, n) for n in [2, 2, 2, 2, 3, 4, 4, 4]
        ])
        self.region_heads = nn.ModuleList([
            nn.Linear(256, n) for n in [4, 4, 4, 4, 3, 4, 4, 3, 4, 3, 4, 3]
        ])
        self.cls_proj = nn.Linear(67, self.d_text)

        # CNN frozen + CNN prefix
        self.cnn_model = CnnClsV6Model()
        if cnn_ckpt_path:
            self.cnn_model.load_state_dict(
                torch.load(cnn_ckpt_path, map_location="cpu"), strict=False
            )
        self.cnn_model.eval()
        for param in self.cnn_model.parameters():
            param.requires_grad = False

        self.cnn_prefix_proj = nn.Sequential(
            nn.Linear(67, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, self.d_text)
        )

    def compute_region_loss(self, H, region_v_proj):
        h_regions = H[:, :5, :].float()
        v_regions = region_v_proj.float()
        h_norm = F.normalize(h_regions, dim=-1)
        v_norm = F.normalize(v_regions, dim=-1)
        cos_sim = (h_norm * v_norm).sum(dim=-1)
        return (1.0 - cos_sim).mean()

    def _run_cnn_branch(self, images, masks):
        with torch.no_grad():
            device = images.device
            B = images.size(0)
            x0 = self.cnn_model.layer0(images)
            f1 = self.cnn_model.layer1(x0)
            f2 = self.cnn_model.layer2(f1)
            f3 = self.cnn_model.layer3(f2)
            f4 = self.cnn_model.layer4(f3)

            g2, g3, g4 = f2.mean(dim=[2, 3]), f3.mean(dim=[2, 3]), f4.mean(dim=[2, 3])
            F_global = torch.cat([g2, g3, g4], dim=1)
            global_feat = self.cnn_model.global_proj(F_global)
            cnn_global_logits = [head(global_feat) for head in self.cnn_model.global_heads]

            cnn_region_logits = []
            if masks is not None:
                cnn_masks = masks.to(device).float()
                crops = self.cnn_model._masked_image_crop(images, cnn_masks)
                Bc, R, Cch, cH, cW = crops.shape
                img_feats = self.cnn_model.region_encoder(
                    crops.reshape(Bc * R, Cch, cH, cW)
                ).reshape(Bc, R, 256)

                pool_feats = []
                for i in range(5):
                    mask_i = cnn_masks[:, i]
                    p2 = self.cnn_model._masked_feature_pool(f2, mask_i)
                    p3 = self.cnn_model._masked_feature_pool(f3, mask_i)
                    p4 = self.cnn_model._masked_feature_pool(f4, mask_i)
                    pool_feats.append(torch.cat([p2, p3, p4], dim=1))

                pool_stacked = torch.stack(pool_feats, dim=1)
                pool_proj = self.cnn_model.mask_pool_proj(
                    pool_stacked.reshape(Bc * R, self.cnn_model.fused_dim)
                ).reshape(Bc, R, 256)

                for i, head in enumerate(self.cnn_model.region_heads):
                    node_idx = self.cnn_model.REGION_NODE_MAP[i]
                    combined = torch.cat([
                        img_feats[:, node_idx, :], pool_proj[:, node_idx, :], global_feat
                    ], dim=1)
                    feat = self.cnn_model.region_projs[node_idx](combined)
                    cnn_region_logits.append(head(feat))

            all_cnn_probs = torch.cat(
                [F.softmax(l, dim=-1) for l in cnn_global_logits + cnn_region_logits], dim=-1
            )
        return all_cnn_probs

    def forward(self, images, region_texts, questions, coords=None,
                masks=None, target_texts=None, return_losses=False,
                cls_labels=None, cls_type=None):
        device = images.device
        images = images.to(device)

        # 1. CNN branch
        all_cnn_probs = self._run_cnn_branch(images, masks)
        cnn_prefix = self.cnn_prefix_proj(all_cnn_probs).unsqueeze(1).to(dtype=torch.float16)

        # 2. Region Fusion (kept)
        v_patches = self.visual_encoder(images)
        flat_region_texts = [text for batch_item in region_texts for text in batch_item]
        fusion_output = self.fusion(v_patches, flat_region_texts)

        if isinstance(fusion_output, (tuple, list)) and len(fusion_output) >= 2:
            r_updated, r_global = fusion_output[0], fusion_output[1]
        else:
            raise RuntimeError("fusion must return at least 2 tensors")

        region_v_proj = None
        if coords is not None:
            coords_tensor = torch.tensor(coords, dtype=torch.float32, device=device)
            region_v_features = self.visual_encoder.extract_region_features(v_patches, coords_tensor)
            region_v_proj = self.region_v_proj(region_v_features)
            r_updated = r_updated + region_v_proj

        # 3. No GNN — direct projection (preserves output shape)
        r_global_proj = self.global_proj(r_global)       # (B, 1, d_r)
        r_updated_proj = self.node_proj(r_updated)        # (B, 5, d_r)
        r_global_proj = self.node_proj(r_global_proj)     # (B, 1, d_r)
        H = torch.cat([r_updated_proj, r_global_proj], dim=1)  # (B, 6, d_r)

        # 4. Question embedding
        question_enc = self.tokenizer(
            questions, return_tensors="pt", padding=True, truncation=True, max_length=64
        ).to(device)
        question_embeds = self.qwen.get_input_embeddings()(
            question_enc.input_ids
        ).to(dtype=torch.float16)

        # 5. Classification path
        fusion_kv = self.fusion_proj(H)
        joint_features, _ = self.cross_attn(question_embeds.float(), fusion_kv, fusion_kv)

        cls_input = joint_features.mean(dim=1)
        shared_feat = self.cls_shared(cls_input)

        global_logits = [head(shared_feat) for head in self.global_heads]
        region_logits = [head(shared_feat) for head in self.region_heads]

        all_probs = torch.cat(
            [F.softmax(l, dim=-1) for l in global_logits + region_logits], dim=-1
        )
        cls_prefix = self.cls_proj(all_probs).unsqueeze(1).to(dtype=torch.float16)

        # 6. Prefix concatenation
        node_prefix = self.proj(H).to(dtype=torch.float16)
        inputs_embeds = torch.cat([node_prefix, cls_prefix, cnn_prefix, question_embeds], dim=1)

        # 7. Classification loss
        cls_loss = torch.tensor(0.0, device=device)
        if cls_labels is not None and cls_type is not None:
            global_keys = ["舌质裂纹特征", "舌质齿痕特征", "舌苔剥落特征", "舌苔水滑特征",
                           "舌体胖瘦特征", "舌苔薄厚特征", "舌苔颜色特征", "舌质颜色特征"]
            region_keys = ["舌尖颜色特征", "舌尖舌形特征",
                           "舌中舌苔颜色", "舌中舌苔薄厚", "舌中舌形特征",
                           "舌根舌苔颜色", "舌根舌苔厚薄", "舌根舌形特征",
                           "舌右侧颜色特征", "舌右侧舌形特征",
                           "舌左侧颜色特征", "舌左侧舌形特征"]
            heads_and_labels = []
            if cls_type == "global":
                heads_and_labels = list(zip(self.global_heads, global_logits, global_keys))
            elif cls_type == "region":
                heads_and_labels = list(zip(self.region_heads, region_logits, region_keys))
            for head, logits, k in heads_and_labels:
                if k in cls_labels:
                    target = torch.tensor(cls_labels[k], dtype=torch.long, device=device)
                    cls_loss = cls_loss + F.cross_entropy(logits, target)

        # 8. Generation or loss
        if target_texts is not None:
            target_enc = self.tokenizer(
                target_texts, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(device)
            target_embeds = self.qwen.get_input_embeddings()(
                target_enc.input_ids
            ).to(dtype=torch.float16)
            full_inputs = torch.cat([inputs_embeds, target_embeds], dim=1)

            labels = torch.cat([
                torch.full((inputs_embeds.size(0), inputs_embeds.size(1)), -100, device=device),
                target_enc.input_ids
            ], dim=1)

            outputs = self.qwen(inputs_embeds=full_inputs, labels=labels)
            main_loss = outputs.loss

            # No smooth_loss (no graph structure)
            symmetry_loss = F.mse_loss(H[:, 3, :], H[:, 4, :])
            region_loss = (self.compute_region_loss(H, region_v_proj)
                           if region_v_proj is not None
                           else torch.tensor(0.0, device=device))

            if return_losses:
                return {
                    'main_loss': main_loss,
                    'smooth_loss': torch.tensor(0.0, device=device),
                    'symmetry_loss': symmetry_loss,
                    'region_loss': region_loss,
                    'cls_loss': cls_loss,
                }
            else:
                return main_loss
        else:
            generated = self.qwen.generate(
                inputs_embeds=inputs_embeds, max_new_tokens=512, min_new_tokens=64,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True, do_sample=False, temperature=0.0,
                num_beams=1, repetition_penalty=1.0
            )
            return self.tokenizer.batch_decode(generated, skip_special_tokens=True)
