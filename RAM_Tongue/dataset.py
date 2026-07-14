import json
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os

class TongueImageDataset(Dataset):
    GLOBAL_KEYS = ["舌质裂纹特征","舌质齿痕特征","舌苔剥落特征","舌苔水滑特征",
                   "舌体胖瘦特征","舌苔薄厚特征","舌苔颜色特征","舌质颜色特征"]
    REGION_KEYS = ["舌尖颜色特征","舌尖舌形特征",
                   "舌中舌苔颜色","舌中舌苔薄厚","舌中舌形特征",
                   "舌根舌苔颜色","舌根舌苔厚薄","舌根舌形特征",
                   "舌右侧颜色特征","舌右侧舌形特征",
                   "舌左侧颜色特征","舌左侧舌形特征"]

    def __init__(self, json_path, augment=False):
        with open(json_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        self.samples = []
        self.augment = augment
        aug_transform = [transforms.Resize((224, 224))]
        aug_transform.extend([
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.RandomRotation(degrees=5),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.RandomHorizontalFlip(p=0.3),
        ])
        aug_transform.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.aug_transform = transforms.Compose(aug_transform)

        plain_transform = [transforms.Resize((224, 224))]
        plain_transform.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.plain_transform = transforms.Compose(plain_transform)
        
        self.region_keys = ['tongue_tip', 'tongue_middle', 'tongue_root', 'tongue_left', 'tongue_right']
        self.zangfu_map = {
            'tongue_tip': 'heart and lung', 'tongue_middle': 'spleen and stomach',
            'tongue_root': 'kidney and bladder', 'tongue_left': 'liver', 'tongue_right': 'gallbladder'
        }
        # 构建标签映射
        self._build_label_maps(raw_data)

        print(f"Loading data from {json_path}...")
        for item in raw_data:
            image_path = item.get('image', '').strip()
            if not image_path or not os.path.exists(image_path): continue
            regions = item.get('regions', {})
            region_texts = []
            skip_item = False
            for key in self.region_keys:
                if key not in regions: skip_item = True; break
                r = regions[key]
                try:
                    x, y, w, h = float(r['x_center']), float(r['y_center']), float(r['width']), float(r['height'])
                    region_texts.append(f"The {key} region, corresponding to {self.zangfu_map[key]} in TCM, is centered at ({x:.4f}, {y:.4f}) with width {w:.4f} and height {h:.4f}.")
                except (ValueError, TypeError, KeyError): skip_item = True; break
            if skip_item or len(region_texts) != 5: continue

            # 提取该图片所有QA的answer，供分类标签使用
            qa_tasks = item.get('qa_tasks', [])
            if not isinstance(qa_tasks, list): continue
            all_answers = {}
            for qa in qa_tasks:
                q = qa.get('question', '').strip()
                a = qa.get('answer', {})
                if isinstance(a, dict):
                    all_answers[q] = a

            for qa in qa_tasks:
                question = qa.get('question', '').strip()
                answer_dict = qa.get('answer', {})
                if not question or not isinstance(answer_dict, dict): continue
                if question not in ["请分析全局舌象特征", "请分析五个区域局部舌象特征", "请根据以上舌象特征给出辨证结果"]: continue

                clean_answer = {}
                for k, v in answer_dict.items():
                    if isinstance(v, str) and any(x in v for x in ["失败", "不可用", "error"]): v = "该特征不显著"
                    clean_answer[k] = v
                try:
                    json_str = json.dumps(clean_answer, ensure_ascii=False, separators=(',', ':'))
                    json.loads(json_str)
                except: continue

                # 提取分类标签
                cls_labels = {}
                cls_type = None
                global_ans = all_answers.get("请分析全局舌象特征", {})
                region_ans = all_answers.get("请分析五个区域局部舌象特征", {})
                for k in self.GLOBAL_KEYS:
                    v = str(global_ans.get(k, "")).strip()
                    if k in self.label_maps and v in self.label_maps[k]:
                        cls_labels[k] = self.label_maps[k][v]
                for k in self.REGION_KEYS:
                    v = str(region_ans.get(k, "")).strip()
                    if k in self.label_maps and v in self.label_maps[k]:
                        cls_labels[k] = self.label_maps[k][v]
                if question == "请分析全局舌象特征":
                    cls_type = "global"
                elif question == "请分析五个区域局部舌象特征":
                    cls_type = "region"

                self.samples.append({
                    'image_path': image_path, 'region_texts': region_texts,
                    'question': question, 'target_text': json_str,
                    'task_type': 'qa', 'regions_raw': regions,
                    'cls_labels': cls_labels, 'cls_type': cls_type
                })
        print(f"Loaded {len(self.samples)} samples.")

    def _build_label_maps(self, raw_data):
        from collections import Counter
        all_vals = {k: [] for k in self.GLOBAL_KEYS + self.REGION_KEYS}
        for item in raw_data:
            for qa in item.get('qa_tasks', []):
                q = qa.get('question', '')
                a = qa.get('answer', {})
                if not isinstance(a, dict): continue
                keys = self.GLOBAL_KEYS if q == "请分析全局舌象特征" else self.REGION_KEYS if q == "请分析五个区域局部舌象特征" else []
                for k in keys:
                    v = a.get(k)
                    if v is not None: all_vals[k].append(str(v).strip())
        self.label_maps = {}
        self.num_classes = {}
        for k in self.GLOBAL_KEYS + self.REGION_KEYS:
            vals = sorted(set(all_vals[k]))
            self.label_maps[k] = {v: i for i, v in enumerate(vals)}
            self.num_classes[k] = len(vals)

    def __len__(self): return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            pil_img = Image.open(sample['image_path']).convert("RGB")
            if self.augment and random.random() > 0.1:
                img = self.aug_transform(pil_img)
            else:
                img = self.plain_transform(pil_img)
        except:
            img = torch.zeros(3, 224, 224)
        coords = [[float(sample['regions_raw'][k]['x_center']), float(sample['regions_raw'][k]['y_center']),
                   float(sample['regions_raw'][k]['width']), float(sample['regions_raw'][k]['height'])] for k in self.region_keys]
        return img, sample['region_texts'], sample['question'], sample['target_text'], sample['task_type'], coords, sample['cls_labels'], sample['cls_type']