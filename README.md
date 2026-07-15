

<img src="Pictures/title_01.png" alt="title" border="0">

<p float="left"><img src="https://img.shields.io/badge/python-v3.12+-red"> <img src="https://img.shields.io/badge/pytorch-v2.6+-blue">


# Tongue Diagnosis
This paper proposes the **RAM-Tongue** framework, which incorporates a Region-Aware Visual Alignment module and a Multimodal Joint Reasoning module. The former utilizes a frozen Vision Transformer alongside bidirectional cross-attention to achieve explicit anatomical region partitioning, thereby enhancing fine-grained vision-semantic alignment accuracy. The latter effectively extracts multi-scale texture features via an independent CNN branch and integrates them with clinical inquiries within a Large Language Model (LLM). This integration promotes comprehensive joint reasoning, facilitating structured and interpretable question-answering (QA) interactions.

<img src="Pictures/overview_01.png" alt="fig2" width="90%" border="0">

**Fig.1**.  Overview of the proposed tongue diagnosis framework. The framework addresses the lack of fine-grained regional features by enabling detailed regional analysis of tongue images, overcoming the limitations of coarse partitioning. It also tackles the problem of uninterpretable black-box reasoning by incorporating visualizable reasoning processes to enhance clinical trustworthiness, and resolves the scarcity of high-quality QA data through systematic data construction and enhancement, ultimately achieving improved model performance and generalization.

## ✨ Overview
<img src="Pictures/framework_final2_01.png" alt="fig2" width="95%" border="0">

**Fig. 2.**  Overall architecture of the proposed region-aware multimodal framework for intelligent tongue diagnosis. The framework primarily consists of four core components: (1) Visual-Textual Encoder, (2) Region-Aware Fusion Module, (3) CNN Diagnostic Prior Module, and (4) Multi-task Language Decoder.

## 📊 Experiments
<div align="center">
<img src="Pictures/data_process_01.png" alt="fig3" width="95%" border="0">
</div>

**Fig. 3.**   Overview of the proposed tongue diagnosis framework, including tongue segmentation, upright detection and reorientation, and five-region segmentation.

<div align="center">
<img src="Pictures/top_01.png" alt="fig4" width="85%" border="0">
</div>

**Fig.4.**   Comparison between traditional global-label tongue diagnosis and our region-aware, fine-grained diagnostic paradigm. The proposed formulation leverages region priors R_u for anatomical interpretability and fine-grained labels Y_u for localized pathological supervision..

<div align="center">
<img src="Pictures/region_grounding_01.png" alt="fig5" width="80%" border="0">
</div>

**Fig. 5.**   Region-aware attention grounding across representative diagnostic syndromes. 
(a) Input images with anatomical region partitioning aligned with TCM organ mappings. 
(b) Attention maps of the proposed Region Fusion model: activation weights accurately. 
(c) Attention maps of the Global ViT baseline: weights distribute diffusely or focus 
on irrelevant boundary artifacts..

<div align="center">
<img src="Pictures/Region-Structured Text Generation_01.png" alt="fig7" width="100%" border="0">
</div>

**Fig. 6.**   Qualitative comparison of region-aware diagnostic reasoning among General VLM, Tongue VLM, and our proposed method. The General VLM provides only generalized, global diagnostic conclusions without regional specificity. While the Tongue VLM organizes outputs by region, it exhibits factual inaccuracies in its diagnostic descriptions (highlighted in red). In contrast, our model successfully generates structured, region-by-region diagnostic descriptions while maintaining high clinical accuracy, strictly conforming to TCM syndrome differentiation.

<div align="center">
<img src="Pictures/perturb_grouped_bar_01.png" alt="fig8" width="90%" border="0">
</div>

**Fig. 7.**   Model robustness under visual perturbations. RAM-Tongue and Qwen3-VL-FT are evaluated under three perturbation conditions: Gaussian blur (1.5), brightness enhancement (+30%), and random occlusion (15%). Performance is evaluated via BLEU-4, ROUGE-L, classification agreement, and structural integrity.



## 🌟 Data

Data Availability:
To comply with patient privacy regulations and the double-blind review policy, a **de-identified sample subset **of the Multi-Region-Tongue-VQA dataset is currently available for reproducibility purposes at the following anonymous cloud storage link: \url{[在此处填入您的匿名网盘链接]}. The complete dataset will be publicly released upon paper acceptance, or available from the corresponding author upon reasonable request for academic research.

Multi-Region-Tongue-VQA dataset
Link: https://pan.baidu.com/s/1NtxvBbsVeAT_y_yTqPYLuA?pwd=LH12   password: LH12 

| Data Modality                | Key               | Description & Clinical Value                                 | Example Content (Sample_001)                                 |
| :--------------------------- | :---------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| **Visual**                   | `image`           | High-resolution tongue image path                            | `images/sample_001.png`                                      |
| **Regional**                 | `regions`         | Normalized bounding boxes `(x, y, w, h)` for 5 anatomical zones (tip, middle, root, left, right), enabling fine-grained visual supervision | `"tongue_tip": {"x_center": 0.50, "y_center": 0.89, ...}`    |
| **QA Task 1** *(Global)*     | `question answer` | Global feature extraction with structured schema constraints (enum) to prevent LLM hallucination and ensure TCM terminology standardization. | **Q:** 请分析全局舌象特征<br />**A:** 舌体瘦小, 少苔, 苔黄, 质偏红... 整体呈阴虚夹湿热之象。 |
| **QA Task 2** *(Regional)*   | `question answer` | Region-to-organ mapping. Forces the model to reason locally before synthesizing a holistic view. | **Q:** 请分析五个区域局部舌象特征<br />**A:** 舌尖红(心阴不足); 舌中苔黄少苔(胃阴不足)... |
| **QA Task 3** *(Diagnostic)* | `question answer` | Final holistic syndrome differentiation, constitution classification, and actionable health advice. | **证候:** 阴虚火旺证，兼肝郁湿热<br **体质:** 阴虚质<br />**建议:** 滋阴降火，饮食宜银耳、百合... |


## 🌟 Contributions and suggestions are welcome!
