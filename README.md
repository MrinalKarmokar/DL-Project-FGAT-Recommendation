# Personal Outfit Intelligence: Hybrid-Hierarchical Fashion Graph Attention Network (FGAT)

An end-to-end multimodal deep learning system for **visual clothing retrieval**, **outfit compatibility scoring**, and **personalized outfit recommendation**, built as our M.Tech. Semester 1 Deep Learning project at **IIITDM Jabalpur**.

Building upon the **Hybrid-Hierarchical Fashion Graph Attention Network (FGAT)** architecture (*Machine Learning with Applications*, 2026), we reproduce the baseline at scale (**50,000 users**, **14,926 outfits**, **28,403 items**) and introduce a **Residual Bidirectional Multi-Head Cross-Attention Fusion (`v2_residual` / `bidir`)** module that aligns `3×3` ResNet-152 spatial visual tokens with Chinese BERT word tokens, paired with an **inductive cold-start GAT update** and an interactive **Streamlit** demo application.

---

## Key Highlights & Novelty

- **Large-Scale Multimodal Graph Modeling:** Heterogeneous 3-level graph attention network across **Users**, **Outfits**, and **Items**, trained on the POG (Personalized Outfit Generation) benchmark (`50,000` users, `14,926` outfits, `28,403` items).
- **Bidirectional Cross-Attention Fusion (`CrossAttentionFusionV2Bidir`):** Replaces static concatenation fusion with residual bidirectional multi-head cross-attention (`Image → Text` and `Text → Image`) between **9 ResNet-152 spatial region tokens** (`2048-d`) and **24 Chinese BERT word tokens** (`768-d`), followed by attention pooling and a learnable residual gate (`res_scale`).
- **6-View Outfit Compatibility Scorer:** Evaluates outfit harmony across 6 latent compatibility views with interpretable per-item attention weights (`A`) and signed compatibility contributions (`A ⊙ C`).
- **Inductive Cold-Start Inference:** Supports live upload of unseen clothing images and titles in the demo app via `SingleNodeGATUpdate` without retraining the graph.
- **Same-Category Hard-Negative Stress Testing:** Evaluated on **7,465** Fill-in-the-Blank (FLTB) pairs, including hard same-category distractors.

---

## Experimental Results

### Main 5-Variant Ablation (Seed 42)

| Model Variant | Best Epoch | HR@10 | Precision@10 | Recall@10 | NDCG@10 | Rec AUC | Compat Acc | Compat AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline FGAT (Concat)** | 13 | 0.7065 | 0.0733 | 0.6969 | 0.4319 | 0.8372 | **0.9598** | 0.8919 |
| FGAT + `I → T` Cross-Attn | 6 | 0.6958 | 0.0721 | 0.6859 | 0.4233 | 0.8316 | 0.9426 | 0.8846 |
| FGAT + `T → I` Cross-Attn | 13 | 0.7099 | 0.0736 | 0.7004 | 0.4360 | 0.8391 | 0.9436 | 0.8653 |
| **FGAT + Bidir Cross-Attn (Ours)** | **17** | **0.7164** | **0.0744** | **0.7071** | **0.4415** | **0.8415** | 0.9535 | **0.8956** |
| FGAT + Bidir + Gated | 9 | 0.7124 | 0.0740 | 0.7030 | 0.4376 | 0.8401 | 0.9497 | 0.8818 |

### Standard vs. Same-Category Hard-Negative FLTB Stress Test (7,465 Pairs)

| Model Variant | Std Compat Acc | Std Compat AUC | Hard Compat Acc | Hard Compat AUC | Hard Mean Margin |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline FGAT (Concat) | **0.9598** | 0.8919 | 0.8429 | 0.7412 | 1.8026 |
| FGAT + `I → T` Cross-Attn | 0.9424 | 0.8846 | **0.8457** | **0.7591** | **2.0608** |
| FGAT + `T → I` Cross-Attn | 0.9437 | 0.8653 | 0.8287 | 0.7269 | 1.8434 |
| **FGAT + Bidir Cross-Attn** | 0.9538 | **0.8956** | 0.8421 | 0.7433 | 1.8447 |
| FGAT + Bidir + Gated | 0.9498 | 0.8818 | 0.8360 | 0.7518 | 1.9763 |

<p align="center">
  <img src="figures/v2_ablation_comparison.png" alt="Ablation Comparison" width="48%"/>
  <img src="figures/cross_attention_heatmaps.png" alt="Cross-Attention Heatmaps" width="48%"/>
</p>

---

## Repository Structure

```text
├── app/
│   └── app.py                          # Interactive Streamlit demo (Retrieval, FLTB, Cross-Attn, Live Upload)
├── notebooks/
│   ├── Baseline_FGAT.ipynb             # Paper-faithful FGAT baseline training & graph analysis
│   └── Novelty_FGAT.ipynb              # Bidirectional Cross-Attention FGAT, ablations & hard-negative eval
├── data/
│   ├── mapped_item_data.csv            # Item metadata (ID, category, title, image URL)
│   ├── mapped_outfit_data.csv          # Outfit compositions
│   ├── train_uo.txt                    # User-outfit training interactions
│   ├── test_uo.txt                     # User-outfit test interactions
│   └── test_fltb.txt                   # Fill-in-the-Blank compatibility test pairs
├── models/
│   ├── fgat_large_baseline.pt          # Trained Baseline FGAT checkpoint (float32)
│   ├── fgat_v2_bidir_seed42_best.pt    # Trained Enhanced Bidirectional FGAT checkpoint (float32)
│   └── *_fp32.npy                      # Exported user, outfit, and item embeddings
├── results/
│   ├── baseline_metrics.json
│   ├── metrics_v2_bidir_seed42.json
│   ├── v2_ablation_comparison_table.csv
│   └── v2_hard_negative_fltb_results.csv
├── figures/                            # Training curves, ablation charts, heatmaps & qualitative wins
├── showcase/
│   └── cross_attn_showcase.json        # Precomputed 3x3 spatial <-> word attention maps
├── images/                             # Cached fashion item thumbnails for offline demo use
├── docs/
│   ├── reference_paper.pdf             # Reference publication (MLWA 2026)
│   └── presentation.pptx               # Project presentation slides
├── requirements.txt
├── run_demo.bat                        # Windows one-click Streamlit launcher
└── LICENSE
```

---

## Interactive Streamlit Demo

The Streamlit application (`app/app.py`) includes:
1. **Personalized Outfit Recommendation:** Compare Baseline vs. Enhanced BIDIR top-K outfit rankings for any user.
2. **Fill-in-the-Blank (FLTB) & Compatibility Diagnostics:** Inspect 6-view attention weights (`A`) and per-view compatibility scores (`A ⊙ C`), plus interactive item swapping.
3. **Bidirectional Cross-Attention Deep-Dive:** Visualize `3×3` spatial region-to-word attention heatmaps and live unseen clothing upload (ResNet-152 + Chinese BERT + inductive GAT).
4. **Ablation & Benchmark Dashboard:** Explore saved ablation tables and presentation figures.

### Quickstart

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd "DL Project"

# 2. Create a virtual environment and install dependencies using uv
uv venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

uv pip install -r requirements.txt

# 3. Launch the Streamlit demo
streamlit run app/app.py
```

On Windows, you can also double-click `run_demo.bat`.

---

## Team & Attribution

**M.Tech. Semester 1 Deep Learning Project — IIITDM Jabalpur**

- **Mrinal Karmokar**
- **Aditya Shekhawat**
- **Saurabh Basediya**
- **Gourav Moondra**

### Reference Paper & Resources

- **Paper:** *Hybrid-Hierarchical Fashion Graph Attention Network for Compatibility-Oriented and Personalized Outfit Recommendation*, *Machine Learning with Applications* (2026). DOI: [10.1016/j.mlwa.2025.100802](https://doi.org/10.1016/j.mlwa.2025.100802)
- **Project Drive Archive:** [Google Drive Folder](https://drive.google.com/drive/folders/1xFdx5xuNXHGsUVG2VIohFTXf9S7G5veq)
