"""
RAM_Tongue prediction script

Inference with TongueNoGNNModel on test set.
"""
import os, sys, json, re, warnings, numpy as np, torch
from PIL import Image
from torchvision import transforms
from datetime import datetime

warnings.filterwarnings("ignore")
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = "/home/qluai/lvhui/structured_GAN_QwenV5_backup/code"

sys.path.insert(0, PROJECT_DIR)

test_json_path = os.path.join(DATA_DIR, "test_data_json.json")
mask_dir = os.path.join(DATA_DIR, "masks_v2")
ckpt_path = os.path.join(PROJECT_DIR, "checkpoints", "best.pth")

from tongue_model_no_gnn import TongueNoGNNModel


def load_regions(regions):
    keys = ['tongue_tip', 'tongue_middle', 'tongue_root', 'tongue_right', 'tongue_left']
    return [[regions[k]['x_center'], regions[k]['y_center'],
             regions[k]['width'], regions[k]['height']] for k in keys]


def build_texts(coords):
    zm = {'tongue_tip': 'heart and lung', 'tongue_middle': 'spleen and stomach',
          'tongue_root': 'kidney and bladder', 'tongue_left': 'liver', 'tongue_right': 'gallbladder'}
    keys = ['tongue_tip', 'tongue_middle', 'tongue_root', 'tongue_right', 'tongue_left']
    return [f"The {k} region ({zm[k]}) at ({coords[i][0]:.3f},{coords[i][1]:.3f}), "
            f"w={coords[i][2]:.3f}, h={coords[i][3]:.3f}." for i, k in enumerate(keys)]


def extract_json(text):
    if not isinstance(text, str):
        return None
    text = re.sub(r'```json|```|\n', ' ', text.strip())
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.findall(r'"([^"]+?)"\s*:\s*"([^"]*?)"', text)
    return {k.strip(): v.strip() for k, v in m} if m else None


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    with open(test_json_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    # Load existing results to resume
    checkpoint_path = os.path.join(PROJECT_DIR, "test_no_gnn_checkpoint.json")
    existing_path = os.path.join(PROJECT_DIR, "test_no_gnn_result_20260528_142858.json")
    done_paths = set()
    existing_results = []
    # Prefer checkpoint file (most up-to-date), fallback to original result
    load_path = checkpoint_path if os.path.exists(checkpoint_path) else existing_path
    if os.path.exists(load_path):
        with open(load_path, 'r', encoding='utf-8') as f:
            existing_results = json.load(f)
        for item in existing_results:
            done_paths.add(item.get("path", ""))
        print(f"Loaded {len(done_paths)} existing results from {os.path.basename(load_path)}, will skip them.")

    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print("Loading model (No GNN)...")
    model = TongueNoGNNModel(
        qwen_path=os.path.join(DATA_DIR, "model/Qwen3-4B"),
        clip_path=os.path.join(DATA_DIR, "model/clip-vit-base-patch32"),
        d_r=512,
        cnn_ckpt_path=os.path.join(DATA_DIR, "exp_cnn_cls_v6/exp2/cls_best.pth"),
    )

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.fusion.load_state_dict(ckpt['fusion'], strict=False)
        model.global_proj.load_state_dict(ckpt['global_proj'], strict=False)
        model.node_proj.load_state_dict(ckpt['node_proj'], strict=False)
        model.region_v_proj.load_state_dict(ckpt['region_v_proj'], strict=False)
        model.proj.load_state_dict(ckpt['proj'], strict=False)
        model.qwen.load_state_dict(ckpt['qwen_lora'], strict=False)
        if 'visual_encoder' in ckpt:
            model.visual_encoder.load_state_dict(ckpt['visual_encoder'], strict=False)
        for key in ['fusion_proj', 'cross_attn', 'cls_shared', 'global_heads', 'region_heads', 'cls_proj']:
            if key in ckpt:
                getattr(model, key).load_state_dict(ckpt[key], strict=False)
        if 'cnn_prefix_proj' in ckpt:
            model.cnn_prefix_proj.load_state_dict(ckpt['cnn_prefix_proj'], strict=False)
        print(f"Loaded checkpoint from {ckpt_path}")
    else:
        print(f"WARNING: Checkpoint not found at {ckpt_path}, using random weights")

    model.to(device).eval()
    print("Model loaded.")

    questions = ["请分析全局舌象特征", "请分析五个区域局部舌象特征", "请根据以上舌象特征给出辨证结果"]

    results = list(existing_results)  # start with existing
    todo = [(i, item) for i, item in enumerate(test_data)
            if os.path.exists(item.get("image", "")) and item.get("image", "") not in done_paths]
    print(f"Remaining to process: {len(todo)} images (total target: {len(done_paths) + len(todo)})")

    for count, (idx, item) in enumerate(todo):
        regions = item.get("regions", {})
        coords = load_regions(regions)
        if len(coords) != 5:
            continue

        base_name = os.path.splitext(os.path.basename(item['image']))[0]
        mask_path = os.path.join(mask_dir, base_name + '.npy')
        masks = (torch.from_numpy(np.load(mask_path)).float().unsqueeze(0).to(device)
                 if os.path.exists(mask_path)
                 else torch.zeros(1, 5, 224, 224).to(device))

        try:
            img = Image.open(item['image']).convert("RGB")
            img_t = transform(img).unsqueeze(0).to(device)
            rtexts = [build_texts(coords)]
            coords_t = torch.tensor(coords, dtype=torch.float32, device=device).unsqueeze(0)

            res = {"idx": idx, "path": item['image'], "region_coords": coords, "infer": {}}
            for q in questions:
                try:
                    with torch.no_grad():
                        out = model(images=img_t, region_texts=rtexts, questions=[q],
                                    coords=coords_t, masks=masks, target_texts=None)
                    raw = out[0].strip()
                    res["infer"][q] = {"json": extract_json(raw), "raw": raw}
                except Exception as e:
                    res["infer"][q] = {"error": str(e)}

            results.append(res)
            if (count + 1) % 10 == 0:
                print(f"[{count+1}/{len(todo)}] done, total={len(results)}")
                with open(checkpoint_path, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error idx={idx}: {e}")

    save_path = os.path.join(PROJECT_DIR, f"test_no_gnn_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Done! Total {len(results)} images. Saved to {save_path}")


if __name__ == "__main__":
    main()
