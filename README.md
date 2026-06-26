

<img src="Pictures/title_01.png" alt="title" border="0">

<p float="left"><img src="https://img.shields.io/badge/python-v3.9+-red"> <img src="https://img.shields.io/badge/pytorch-v2.6+-blue">

# Tongue Diagnosis
This paper proposes the **RAM-Tongue** framework, which incorporates a Region-Aware Visual Alignment module and a Multimodal Joint Reasoning module. The former utilizes a frozen Vision Transformer alongside bidirectional cross-attention to achieve explicit anatomical region partitioning, thereby enhancing fine-grained vision-semantic alignment accuracy. The latter effectively extracts multi-scale texture features via an independent CNN branch and integrates them with clinical inquiries within a Large Language Model (LLM). This integration promotes comprehensive joint reasoning, facilitating structured and interpretable question-answering (QA) interactions.

<img src="Pictures/overview_01.png" alt="fig2" border="0">

**Fig.1**.  Overview of the proposed tongue diagnosis framework. The framework addresses the lack of fine-grained regional features by enabling detailed regional analysis of tongue images, overcoming the limitations of coarse partitioning. It also tackles the problem of uninterpretable black-box reasoning by incorporating visualizable reasoning processes to enhance clinical trustworthiness, and resolves the scarcity of high-quality QA data through systematic data construction and enhancement, ultimately achieving improved model performance and generalization.

## ✨ Overview
<img src="Pictures/framework_final2_01.png" alt="fig2" border="0">

**Fig. 2.**  Overall architecture of the proposed region-aware multimodal framework for intelligent tongue diagnosis. The framework primarily consists of four core components: (1) multimodal feature extraction, (2) region-aware feature fusion, (3) CNN-based prior guidance, and (4) LLM-based diagnostic reasoning.

## 📊 Experiments
<div align="center">
<img src="Pictures/data_process_01.png" alt="fig3" width="100%" border="0">
</div>

**Fig. 3.**   Overview of the proposed tongue diagnosis framework, including tongue segmentation, upright detection and reorientation, and five-region segmentation.

<div align="center">
<img src="Pictures/fig_dataset_semantic_hues_01.png" alt="fig4" width="100%" border="0">
</div>

**Fig.4.**   Region-stratified distribution of expert-annotated diagnostic attributes in the structured multimodal tongue diagnosis dataset. Features are grouped by semantic categories (body size, coating thickness, coating color, body color, shape, pathology) and organized across six anatomical zones (Global, Tip, Middle, Root, Left, Right).

<div align="center">
<img src="Pictures/region_grounding_01.png" alt="fig5" width="50%" border="0">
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
<img src="Pictures/perturb_grouped_bar_01.png" alt="fig8" border="0">
</div>
**Fig. 7.**   Model robustness under visual perturbations. RAM-Tongue and Qwen3-VL-FT are evaluated under three perturbation conditions: Gaussian blur (1.5), brightness enhancement (+30%), and random occlusion (15%). Performance is evaluated via BLEU-4, ROUGE-L, classification agreement, and structural integrity.




## 🌟 Contributions and suggestions are welcome!
