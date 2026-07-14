"""
RAM_Tongue training script

Uses TongueNoGNNModel (CNN + Region Fusion + Classification + Qwen LoRA).
"""
import os
import sys
import json
import random
import numpy as np
from pathlib import Path
from datetime import datetime
from time import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import matplotlib
matplotlib.use('Agg')
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Dataset

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = "/home/qluai/lvhui/structured_GAN_QwenV5_backup/code"

sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, DATA_DIR)

from dataset import TongueImageDataset
from tongue_model_no_gnn import TongueNoGNNModel


class MaskedTongueDataset(Dataset):
    def __init__(self, base_dataset, mask_dir):
        self.base = base_dataset
        self.mask_dir = mask_dir

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, region_texts, question, target_text, task_type, coords, cls_labels, cls_type = self.base[idx]
        image_path = self.base.samples[idx]['image_path']
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        mask_path = os.path.join(self.mask_dir, base_name + '.npy')
        if os.path.exists(mask_path):
            masks = torch.from_numpy(np.load(mask_path)).float()
        else:
            masks = torch.zeros(5, 224, 224)
        return img, region_texts, question, target_text, task_type, coords, cls_labels, cls_type, masks


def custom_collate_fn(batch):
    imgs, region_texts, questions, targets, task_types, coords, cls_labels, cls_types, masks = zip(*batch)
    return (torch.stack(imgs), list(region_texts), list(questions), list(targets),
            list(task_types), list(coords), list(cls_labels), list(cls_types), torch.stack(masks))


def get_next_exp_dir(base_dir="exp_no_gnn"):
    Path(base_dir).mkdir(exist_ok=True)
    exps = [d for d in os.listdir(base_dir) if d.startswith("exp") and d[3:].isdigit()]
    next_id = max([int(d[3:]) for d in exps], default=0) + 1
    exp_dir = os.path.join(base_dir, f"exp{next_id}")
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


@torch.no_grad()
def evaluate(model, dataloader, device, lambda_symm, lambda_region, lambda_cls):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    for images, region_texts, questions, target_jsons, task_types, coords, cls_labels, cls_types, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)
        try:
            outputs = model(
                images=images, region_texts=region_texts, questions=questions,
                coords=coords, masks=masks, target_texts=target_jsons,
                return_losses=True, cls_labels=cls_labels, cls_type=cls_types
            )
            # No smooth_loss
            loss = (outputs['main_loss']
                    + lambda_symm * outputs['symmetry_loss']
                    + lambda_region * outputs['region_loss']
                    + lambda_cls * outputs['cls_loss'])
            total_loss += loss.item()
            num_batches += 1
        except Exception:
            continue
    model.train()
    return total_loss / num_batches if num_batches > 0 else None


def save_checkpoint(model, exp_dir, epoch, val_loss):
    ckpt_path = os.path.join(exp_dir, "best.pth")
    torch.save({
        'fusion': model.fusion.state_dict(),
        'global_proj': model.global_proj.state_dict(),
        'node_proj': model.node_proj.state_dict(),
        'region_v_proj': model.region_v_proj.state_dict(),
        'proj': model.proj.state_dict(),
        'qwen_lora': model.qwen.state_dict(),
        'visual_encoder': model.visual_encoder.state_dict(),
        'fusion_proj': model.fusion_proj.state_dict(),
        'cross_attn': model.cross_attn.state_dict(),
        'cls_shared': model.cls_shared.state_dict(),
        'global_heads': model.global_heads.state_dict(),
        'region_heads': model.region_heads.state_dict(),
        'cls_proj': model.cls_proj.state_dict(),
        'cnn_prefix_proj': model.cnn_prefix_proj.state_dict(),
        'epoch': epoch,
        'val_loss': val_loss,
    }, ckpt_path)


def main():
    json_path = os.path.join(DATA_DIR, "train_data_json.json")
    mask_dir = os.path.join(DATA_DIR, "masks_v2")
    cnn_ckpt = os.path.join(DATA_DIR, "exp_cnn_cls_v6/exp2/cls_best.pth")

    batch_size = 4
    num_epochs = 100
    lr = 1e-5
    val_ratio = 0.1
    patience = 10
    device = "cuda" if torch.cuda.is_available() else "cpu"

    exp_dir = get_next_exp_dir()
    log_file = os.path.join(exp_dir, "train_log.txt")
    val_log_file = os.path.join(exp_dir, "val_log.txt")
    print(f"[No GNN] Experiment: {exp_dir}")

    LAMBDA_SYMM = 0.1
    LAMBDA_REGION = 0.1
    LAMBDA_CLS = 1.0

    print("Loading dataset...")
    full_base = TongueImageDataset(json_path, augment=True)
    full_dataset = MaskedTongueDataset(full_base, mask_dir)

    val_size = int(len(full_dataset) * val_ratio)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)
    print(f"Train: {train_size} | Val: {val_size}")

    print("Initializing model (No GNN)...")
    model = TongueNoGNNModel(
        qwen_path=os.path.join(DATA_DIR, "model/Qwen3-4B"),
        clip_path=os.path.join(DATA_DIR, "model/clip-vit-base-patch32"),
        d_r=512,
        cnn_ckpt_path=cnn_ckpt,
    )
    model.to(device)
    model.train()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable / 1e6:.2f}M / Total: {total_p / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    best_val_loss = float('inf')
    best_epoch = -1
    no_improve = 0

    with open(log_file, "w") as f:
        f.write("timestamp,epoch,step,total_loss,main_loss,symm_loss,region_loss,cls_loss\n")
    with open(val_log_file, "w") as f:
        f.write("timestamp,epoch,val_loss\n")

    print(f"Training {num_epochs} epochs (patience={patience})...")
    for epoch in range(num_epochs):
        epoch_start = time()
        total_loss = 0.0
        nb = 0

        for step, (images, region_texts, questions, targets, task_types,
                   coords, cls_labels, cls_types, masks) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.to(device)
            try:
                outputs = model(
                    images=images, region_texts=region_texts, questions=questions,
                    coords=coords, masks=masks, target_texts=targets,
                    return_losses=True, cls_labels=cls_labels, cls_type=cls_types
                )
                # No smooth_loss
                loss = (outputs['main_loss']
                        + LAMBDA_SYMM * outputs['symmetry_loss']
                        + LAMBDA_REGION * outputs['region_loss']
                        + LAMBDA_CLS * outputs['cls_loss'])

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                nb += 1

                if step % 10 == 0:
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with open(log_file, "a") as f:
                        f.write(f"{ts},{epoch+1},{step},{loss.item():.6f},"
                                f"{outputs['main_loss'].item():.6f},"
                                f"{outputs['symmetry_loss'].item():.6f},"
                                f"{outputs['region_loss'].item():.6f},"
                                f"{outputs['cls_loss'].item():.6f}\n")
            except Exception as e:
                print(f"Error step {step}: {e}")
                continue

        if nb == 0:
            continue

        scheduler.step()
        avg_train = total_loss / nb
        epoch_time = time() - epoch_start

        val_loss = evaluate(model, val_loader, device, LAMBDA_SYMM, LAMBDA_REGION, LAMBDA_CLS)
        if val_loss is not None:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(val_log_file, "a") as f:
                f.write(f"{ts},{epoch+1},{val_loss:.6f}\n")
            print(f"Epoch {epoch+1} ({epoch_time:.1f}s) | Train: {avg_train:.4f} | Val: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                no_improve = 0
                save_checkpoint(model, exp_dir, best_epoch, best_val_loss)
                print(f"  -> Saved best (val_loss={best_val_loss:.4f})")
            else:
                no_improve += 1
                print(f"  -> No improve {no_improve} epoch(s) (best={best_val_loss:.4f} @ epoch {best_epoch})")

            if no_improve >= patience:
                print(f"Early stop at epoch {epoch+1}. Best: epoch {best_epoch}, val_loss={best_val_loss:.4f}")
                break

    print(f"Done. Best: epoch {best_epoch}, val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
