import os
import json
import requests
from io import BytesIO
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import streamlit as st

import torch
import torch.nn as nn
import torch.nn.functional as F

st.set_page_config(
    page_title="Enhanced FGAT — Multimodal Fashion Recommendation Demo",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean CJK font fallback for Windows / macOS / Linux
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
SHOW_DIR = ROOT / "showcase"
IMG_DIR = ROOT / "images"
IMG_DIR.mkdir(exist_ok=True)

REGION_LABELS = ["Top-L", "Top-C", "Top-R", "Mid-L", "Mid-C", "Mid-R", "Bot-L", "Bot-C", "Bot-R"]

# =========================================================
# 1. Exact Full-Precision (float32) PyTorch Model Modules
# =========================================================
class CompatibilityScorer(nn.Module):
    def __init__(self, dim=64, num_views=6, hidden_dim=256):
        super().__init__()
        self.W5 = nn.Linear(dim, hidden_dim)
        self.ln5 = nn.LayerNorm(hidden_dim)
        self.W4 = nn.Linear(hidden_dim, num_views)
        self.W7 = nn.Linear(dim, hidden_dim)
        self.ln7 = nn.LayerNorm(hidden_dim)
        self.W6 = nn.Linear(hidden_dim, num_views)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, outfit_item_embs, return_details=False):
        h5 = self.leaky_relu(self.ln5(self.W5(outfit_item_embs)))
        A = F.softmax(self.W4(h5).transpose(1, 2), dim=-1)   # [B, 6, L]
        h7 = self.leaky_relu(self.ln7(self.W7(outfit_item_embs)))
        C = torch.tanh(self.W6(h7).transpose(1, 2))          # [B, 6, L]
        score = (A * C).sum(dim=-1).sum(dim=-1)
        if return_details:
            return score, A, C
        return score

class MultiHeadCrossAttention(nn.Module):
    def __init__(self, dim=64, num_heads=4, dropout=0.3):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q_seq, kv_seq, kv_mask=None, update_mask=None, return_attn=False):
        N, Lq, D = q_seq.shape
        Lkv = kv_seq.size(1)
        Q = self.W_q(self.ln_q(q_seq)).view(N, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(self.ln_kv(kv_seq)).view(N, Lkv, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(self.ln_kv(kv_seq)).view(N, Lkv, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if kv_mask is not None:
            scores = scores.masked_fill(~kv_mask[:, None, None, :], -1e9)
        attn = F.softmax(scores, dim=-1)
        out = self.W_o(torch.matmul(attn, V).transpose(1, 2).contiguous().view(N, Lq, D))
        if update_mask is not None:
            out = out * update_mask[:, None, None].float()
        res = q_seq + out
        if return_attn:
            return res, attn.mean(dim=1)
        return res

class AttentionPooling(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.scorer = nn.Linear(dim, 1)

    def forward(self, x, mask=None, return_weights=False):
        scores = self.scorer(x).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        w = F.softmax(scores, dim=-1)
        pooled = torch.sum(x * w.unsqueeze(-1), dim=1)
        if return_weights:
            return pooled, w
        return pooled

class CrossAttentionFusionV2Bidir(nn.Module):
    def __init__(self, mm_dim=2816, vis_dim=2048, txt_dim=768, dim=64, num_heads=4):
        super().__init__()
        self.global_proj = nn.Sequential(
            nn.Linear(mm_dim, 256), nn.LeakyReLU(0.2), nn.Dropout(0.2), nn.Linear(256, dim)
        )
        self.vis_proj = nn.Linear(vis_dim, dim, bias=False)
        self.txt_proj = nn.Linear(txt_dim, dim, bias=False)
        self.vis_ln = nn.LayerNorm(dim)
        self.txt_ln = nn.LayerNorm(dim)
        self.vis_pos_emb = nn.Parameter(torch.zeros(1, 9, dim))
        self.fusion_drop = nn.Dropout(0.3)
        self.i2t_attn = MultiHeadCrossAttention(dim, num_heads, 0.3)
        self.t2i_attn = MultiHeadCrossAttention(dim, num_heads, 0.3)
        self.vis_pool = AttentionPooling(dim)
        self.txt_pool = AttentionPooling(dim)
        self.cross_fc = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.LeakyReLU(0.2), nn.Dropout(0.3), nn.Linear(dim, dim)
        )
        self.cross_ln = nn.LayerNorm(dim)
        self.res_scale = nn.Parameter(torch.tensor(0.2))

    def forward_with_attn(self, raw_mm, vis_tok, txt_tok, txt_m, img_m):
        h_global = self.global_proj(raw_mm)
        v = (self.vis_ln(self.vis_proj(vis_tok)) + self.vis_pos_emb) * img_m[:, None, None].float()
        t = self.txt_ln(self.txt_proj(txt_tok)) * txt_m[:, :, None].float()
        v_att, i2t_w = self.i2t_attn(v, t, kv_mask=txt_m, update_mask=img_m, return_attn=True)
        t_att, t2i_w = self.t2i_attn(t, v, kv_mask=None, update_mask=img_m, return_attn=True)
        v_out, vis_pool_w = self.vis_pool(v_att, return_weights=True)
        v_out = v_out * img_m[:, None].float()
        t_out = self.txt_pool(t_att, mask=txt_m)
        h_cross = self.cross_ln(self.cross_fc(torch.cat([v_out, t_out], dim=-1)))
        item_init = F.normalize(h_global + self.res_scale * h_cross, dim=-1)
        return item_init, i2t_w[0].numpy(), t2i_w[0].numpy(), vis_pool_w[0].numpy()

class SingleNodeGATUpdate(nn.Module):
    """Applies exact trained item_attention residual self-loop for inductive cold-start items."""
    def __init__(self, dim=64):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        self.leakyrelu = nn.LeakyReLU(0.2)

    def forward(self, h):
        return h + self.leakyrelu(self.W(h))

# =========================================================
# 2. Cached Resource Loaders (All Full float32)
# =========================================================
@st.cache_resource(show_spinner="Loading full float32 FGAT models and embeddings...")
def load_core_artifacts():
    # Exact float32 node embeddings
    b_item = torch.from_numpy(np.load(MODEL_DIR / "baseline_item_upd_fp32.npy")).float()
    b_out  = torch.from_numpy(np.load(MODEL_DIR / "baseline_outfit_upd_fp32.npy")).float()
    b_usr  = torch.from_numpy(np.load(MODEL_DIR / "baseline_user_upd_fp32.npy")).float()

    n_item = torch.from_numpy(np.load(MODEL_DIR / "bidir_item_upd_fp32.npy")).float()
    n_out  = torch.from_numpy(np.load(MODEL_DIR / "bidir_outfit_upd_fp32.npy")).float()
    n_usr  = torch.from_numpy(np.load(MODEL_DIR / "bidir_user_upd_fp32.npy")).float()
    n_init = torch.from_numpy(np.load(MODEL_DIR / "bidir_item_init_fp32.npy")).float()

    # Exact float32 CompatibilityScorers loaded directly from trained checkpoints
    base_ckpt  = torch.load(MODEL_DIR / "fgat_large_baseline.pt", map_location="cpu")
    bidir_ckpt = torch.load(MODEL_DIR / "fgat_v2_bidir_seed42_best.pt", map_location="cpu")

    base_scorer = CompatibilityScorer(dim=64, num_views=6, hidden_dim=256)
    base_scorer.load_state_dict(
        {k.replace("compatibility_scorer.", ""): v for k, v in base_ckpt.items() if k.startswith("compatibility_scorer.")},
        strict=True,
    )
    base_scorer.eval()

    bidir_scorer = CompatibilityScorer(dim=64, num_views=6, hidden_dim=256)
    bidir_scorer.load_state_dict(
        {k.replace("compatibility_scorer.", ""): v for k, v in bidir_ckpt.items() if k.startswith("compatibility_scorer.")},
        strict=True,
    )
    bidir_scorer.eval()

    # Exact float32 CrossAttentionFusionV2 + inductive GAT W for optional cold-start upload
    bidir_fusion = CrossAttentionFusionV2Bidir()
    bidir_fusion.load_state_dict(
        {k.replace("fusion.", ""): v for k, v in bidir_ckpt.items() if k.startswith("fusion.")},
        strict=True,
    )
    bidir_fusion.eval()

    gat_self = SingleNodeGATUpdate(dim=64)
    gat_self.W.weight.data.copy_(bidir_ckpt["item_attention.W.weight"])
    gat_self.eval()

    return {
        "base_item": b_item, "base_outfit": b_out, "base_user": b_usr, "base_scorer": base_scorer,
        "bidir_item": n_item, "bidir_outfit": n_out, "bidir_user": n_usr, "bidir_scorer": bidir_scorer,
        "bidir_item_init": n_init, "bidir_fusion": bidir_fusion, "gat_self": gat_self,
    }

@st.cache_data(show_spinner="Loading fashion catalog and test splits...")
def load_catalog_and_splits():
    items_df = pd.read_csv(DATA_DIR / "mapped_item_data.csv").sort_values("item_id").reset_index(drop=True)
    outfits_df = pd.read_csv(DATA_DIR / "mapped_outfit_data.csv").sort_values("outfit_id").reset_index(drop=True)

    item_info = {}
    cat_to_items = defaultdict(list)
    for r in items_df.itertuples(index=False):
        iid = int(r.item_id)
        cat = str(r.category)
        item_info[iid] = {
            "category": cat,
            "title": str(r.title) if pd.notna(r.title) else "",
            "url": str(r.image_url) if pd.notna(r.image_url) else "",
        }
        cat_to_items[cat].append(iid)

    outfit_to_items = {
        int(r.outfit_id): [int(x) for x in str(r.items).split(";") if x.strip()]
        for r in outfits_df.itertuples(index=False)
    }

    def read_uo(path):
        d = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    d[int(parts[0])] = [int(x) for x in parts[1:]]
        return d

    train_uo = read_uo(DATA_DIR / "train_uo.txt")
    test_uo = read_uo(DATA_DIR / "test_uo.txt")

    test_fltb = []
    with open(DATA_DIR / "test_fltb.txt", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(";")
            if len(parts) >= 5:
                pos = [int(x) for x in parts[3].split(",") if x.strip()]
                neg = [int(x) for x in parts[4].split(",") if x.strip()]
                if pos and neg:
                    test_fltb.append((pos, neg))

    with open(SHOW_DIR / "cross_attn_showcase.json", "r", encoding="utf-8") as f:
        showcase_attn = json.load(f)

    return items_df, item_info, dict(cat_to_items), outfit_to_items, train_uo, test_uo, test_fltb, showcase_attn

@st.cache_resource(show_spinner="Loading full float32 ResNet-152 & Chinese BERT for live unseen upload...")
def load_live_backbones():
    from torchvision import models, transforms
    from transformers import BertTokenizer, BertModel

    resnet = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1)
    resnet_backbone = nn.Sequential(*list(resnet.children())[:-2]).eval()
    pool_global = nn.AdaptiveAvgPool2d((1, 1))
    pool_spatial = nn.AdaptiveAvgPool2d((3, 3))
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
    bert = BertModel.from_pretrained("bert-base-chinese", output_hidden_states=True).eval()
    return resnet_backbone, pool_global, pool_spatial, tf, tokenizer, bert

# =========================================================
# 3. Helper Functions (Images, Scoring & Plotting)
# =========================================================
def make_placeholder(text):
    im = Image.new("RGB", (224, 224), color=(235, 238, 242))
    draw = ImageDraw.Draw(im)
    draw.rectangle([4, 4, 219, 219], outline=(170, 178, 189), width=2)
    draw.text((28, 102), text, fill=(80, 90, 105))
    return im

def get_item_image(iid, item_info):
    local_p = IMG_DIR / f"{int(iid)}.jpg"
    if local_p.exists():
        try:
            return Image.open(local_p).convert("RGB")
        except Exception:
            pass
    url = item_info.get(int(iid), {}).get("url", "").strip()
    if url.startswith("http"):
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=3)
            if r.status_code == 200 and len(r.content) > 200:
                with open(local_p, "wb") as f:
                    f.write(r.content)
                return Image.open(BytesIO(r.content)).convert("RGB")
        except Exception:
            pass
    return make_placeholder(f"Item {iid}")

@torch.no_grad()
def score_outfit_exact(scorer, item_upd, item_ids, extra_embs=None):
    """Exact max_items=10 zero-padded 6-view compatibility scoring matching training/test protocol."""
    item_pad = torch.cat([item_upd, torch.zeros(1, item_upd.size(1))], dim=0)
    vecs = []
    for x in item_ids[:10]:
        if isinstance(x, str) and extra_embs is not None and x in extra_embs:
            vecs.append(extra_embs[x])
        else:
            vecs.append(item_pad[int(x)])
    while len(vecs) < 10:
        vecs.append(torch.zeros(item_upd.size(1)))
    batch_emb = torch.stack(vecs, dim=0).unsqueeze(0)  # [1, 10, 64]
    score, A, C = scorer(batch_emb, return_details=True)
    n_real = min(len(item_ids), 10)
    return float(score.item()), A[0, :, :n_real].numpy(), (A * C)[0, :, :n_real].numpy()

def render_outfit_strip(item_ids, item_info, highlight_id=None, highlight_color="#16a34a", max_cols=5):
    shown = item_ids[:max_cols]
    cols = st.columns(len(shown))
    for col, iid in zip(cols, shown):
        with col:
            im = get_item_image(iid, item_info)
            st.image(im, width=135)
            title = item_info.get(iid, {}).get("title", "")[:24]
            cat_short = item_info.get(iid, {}).get("category", "")[:8]
            if highlight_id is not None and iid == highlight_id:
                st.markdown(f"<span style='color:{highlight_color};font-weight:700;'>★ Item {iid}</span><br><small>{cat_short} | {title}</small>", unsafe_allow_html=True)
            else:
                st.caption(f"Item {iid} ({cat_short})\n{title}")

def plot_cross_attention_trio(pil_im, title_text, toks, i2t_c, t2i_c, vis_w):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), gridspec_kw={"width_ratios": [1.0, 2.2, 1.8]})

    ax0 = axes[0]
    ax0.imshow(pil_im.resize((224, 224)))
    grid = vis_w.reshape(3, 3)
    ax0.imshow(grid, cmap="jet", alpha=0.42, extent=[0, 224, 224, 0], interpolation="bilinear")
    for gy in range(3):
        for gx in range(3):
            ax0.text(
                (gx + 0.5) * (224 / 3), (gy + 0.5) * (224 / 3),
                f"{REGION_LABELS[gy*3+gx]}\n{grid[gy, gx]:.2f}",
                ha="center", va="center", color="white", fontsize=7.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.45, lw=0),
            )
    ax0.set_xticks([]); ax0.set_yticks([])
    ax0.set_title("3x3 Spatial Attention Overlay", fontsize=10)

    ax1 = axes[1]
    im1 = ax1.imshow(i2t_c, cmap="magma", aspect="auto")
    ax1.set_yticks(range(9)); ax1.set_yticklabels(REGION_LABELS, fontsize=8)
    ax1.set_xticks(range(len(toks))); ax1.set_xticklabels(toks, fontsize=9)
    ax1.set_title("Image -> Text (I->T) Cross-Attention", fontsize=10)
    plt.colorbar(im1, ax=ax1, fraction=0.035, pad=0.02)

    ax2 = axes[2]
    im2 = ax2.imshow(t2i_c, cmap="viridis", aspect="auto")
    ax2.set_yticks(range(len(toks))); ax2.set_yticklabels(toks, fontsize=8.5)
    ax2.set_xticks(range(9)); ax2.set_xticklabels(REGION_LABELS, fontsize=7.5, rotation=45, ha="right")
    ax2.set_title("Text -> Image (T->I) Cross-Attention", fontsize=10)
    plt.colorbar(im2, ax=ax2, fraction=0.035, pad=0.02)

    fig.suptitle(title_text[:72], fontsize=11, y=1.02)
    plt.tight_layout()
    return fig

# =========================================================
# 4. Load Core Data & Sidebar Presentation Controls
# =========================================================
art = load_core_artifacts()
items_df, item_info, cat_to_items, outfit_to_items, train_uo, test_uo, test_fltb, showcase_attn = load_catalog_and_splits()

st.title("Enhanced FGAT: Bidirectional Cross-Attention Fashion Network")
st.caption(
    "Full float32 Inference (Zero Quantization) | 50,000 Users · 14,926 Outfits · 28,403 Items · 60 Categories"
)

with st.sidebar:
    st.header("Presentation Navigation")
    st.markdown("**Main Paper Tasks (Always Active)**")
    st.caption("1. Personalized Outfit Recommendation\n2. Outfit Compatibility & FLTB")

    st.divider()
    st.markdown("**Extra / Novelty Modules (Toggle On Demand)**")
    show_attn_tab   = st.toggle("Novelty: Cross-Attention Inspector", value=False)
    show_upload_tab = st.toggle("Live Unseen Item Upload (CPU)", value=False)
    show_bench_tab  = st.toggle("Ablation & Benchmark Dashboard", value=False)

    st.divider()
    st.markdown("**Precision Verification**")
    st.success(
        f"Embeddings: `{art['bidir_item'].dtype}`\n\n"
        f"Scorer Weights: `{art['bidir_scorer'].W5.weight.dtype}`\n\n"
        f"Res Scale: `{art['bidir_fusion'].res_scale.item():.4f}`"
    )

# Build dynamic navigation tabs (2 core tabs by default + any toggled extras)
tab_labels = [
    "Task 1: Outfit Recommendation",
    "Task 2: Compatibility & FLTB",
]
if show_attn_tab:
    tab_labels.append("Novelty: Cross-Attention")
if show_upload_tab:
    tab_labels.append("Live Unseen Item Upload")
if show_bench_tab:
    tab_labels.append("Ablation & Benchmarks")

tabs = st.tabs(tab_labels)
tab_map = dict(zip(tab_labels, tabs))

# =========================================================
# TASK 1: PERSONALIZED OUTFIT RECOMMENDATION (Paper Section 3)
# =========================================================
with tab_map["Task 1: Outfit Recommendation"]:
    st.subheader("Task 1: Personalized Outfit Recommendation (User → Top-K Outfits)")

    if "rec_user_id" not in st.session_state:
        st.session_state["rec_user_id"] = 31660

    st.markdown("**Quick Showcase Users (Where Enhanced BIDIR Outperforms Baseline):**")
    sc_cols = st.columns(5)
    showcase_users = [
        (31660, "User 31660 (#35 → #1)"),
        (26100, "User 26100 (#42 → #3)"),
        (31435, "User 31435 (#38 → #3)"),
        (26860, "User 26860 (#37 → #2)"),
        (25,    "User 25 (Paper Sample)"),
    ]
    for col, (uid_val, btn_lbl) in zip(sc_cols, showcase_users):
        if col.button(btn_lbl, key=f"btn_u_{uid_val}"):
            st.session_state["rec_user_id"] = uid_val

    c1, c2, c3 = st.columns([1.2, 1.0, 2.0])
    user_id = c1.number_input("Select User ID (0 – 49,999)", min_value=0, max_value=49999,
                              value=int(st.session_state["rec_user_id"]), step=1)
    top_k = c2.slider("Top-K Outfits", min_value=3, max_value=10, value=5)
    eval_mode = c3.radio(
        "Candidate Ranking Mode",
        ["Test Eval Pool (Ground Truth + 50 Negatives — Paper Protocol)", "Full Catalog Retrieval (All 14,926 Outfits)"],
        horizontal=True,
    )

    hist_outfits = train_uo.get(user_id, [])
    gt_outfits = test_uo.get(user_id, [])

    with st.expander(f"View User {user_id}'s Historical Liked Outfits ({len(hist_outfits)} in training set)", expanded=False):
        for h_oid in hist_outfits[:3]:
            st.markdown(f"**History Outfit {h_oid}**")
            render_outfit_strip(outfit_to_items.get(h_oid, []), item_info, max_cols=5)

    with torch.no_grad():
        if eval_mode.startswith("Test Eval Pool") and gt_outfits:
            # Replicate exact per-user 50-negative test pool deterministically for this user
            rng_u = torch.Generator().manual_seed(42 + int(user_id))
            neg_oids = torch.randint(0, art["bidir_outfit"].size(0), (50,), generator=rng_u)
            cand_oids = torch.cat([torch.tensor(gt_outfits, dtype=torch.long), neg_oids])
            P = len(gt_outfits)

            b_sc = (art["base_user"][user_id].unsqueeze(0) * art["base_outfit"][cand_oids]).sum(dim=-1)
            n_sc = (art["bidir_user"][user_id].unsqueeze(0) * art["bidir_outfit"][cand_oids]).sum(dim=-1)

            b_ord = torch.argsort(b_sc, descending=True)
            n_ord = torch.argsort(n_sc, descending=True)

            b_best_rk = int((b_ord < P).nonzero(as_tuple=True)[0][0].item()) + 1
            n_best_rk = int((n_ord < P).nonzero(as_tuple=True)[0][0].item()) + 1

            m1, m2, m3 = st.columns(3)
            m1.metric("Ground-Truth Test Outfits", f"{gt_outfits}")
            m2.metric("Baseline Best Rank", f"#{b_best_rk}", delta="HIT@10" if b_best_rk <= 10 else "MISS@10",
                      delta_color="normal" if b_best_rk <= 10 else "inverse")
            m3.metric("Enhanced BIDIR Best Rank", f"#{n_best_rk}",
                      delta=f"{b_best_rk - n_best_rk:+d} ranks vs Baseline")

            b_top = [(int(cand_oids[i]), float(b_sc[i]), int(i) < P) for i in b_ord[:top_k]]
            n_top = [(int(cand_oids[i]), float(n_sc[i]), int(i) < P) for i in n_ord[:top_k]]
        else:
            b_all = (art["base_user"][user_id].unsqueeze(0) * art["base_outfit"]).sum(dim=-1)
            n_all = (art["bidir_user"][user_id].unsqueeze(0) * art["bidir_outfit"]).sum(dim=-1)
            for h_oid in hist_outfits:
                b_all[h_oid] = -1e9
                n_all[h_oid] = -1e9
            b_vals, b_idx = torch.topk(b_all, top_k)
            n_vals, n_idx = torch.topk(n_all, top_k)
            gt_set = set(gt_outfits)
            b_top = [(int(o), float(s), int(o) in gt_set) for o, s in zip(b_idx, b_vals)]
            n_top = [(int(o), float(s), int(o) in gt_set) for o, s in zip(n_idx, n_vals)]

    col_base, col_bidir = st.columns(2)
    with col_base:
        st.markdown("### Baseline FGAT (Concatenation)")
        for rank_i, (oid, sc, is_gt) in enumerate(b_top, 1):
            badge = " — **GROUND TRUTH HIT**" if is_gt else ""
            st.markdown(f"**#{rank_i} · Outfit {oid}** | Score: `{sc:.4f}`{badge}")
            render_outfit_strip(outfit_to_items.get(oid, []), item_info, max_cols=4)

    with col_bidir:
        st.markdown("### Enhanced FGAT (Bidirectional Cross-Attention)")
        for rank_i, (oid, sc, is_gt) in enumerate(n_top, 1):
            badge = " — **GROUND TRUTH HIT**" if is_gt else ""
            st.markdown(f"**#{rank_i} · Outfit {oid}** | Score: `{sc:.4f}`{badge}")
            render_outfit_strip(outfit_to_items.get(oid, []), item_info, max_cols=4)

# =========================================================
# TASK 2: OUTFIT COMPATIBILITY & FILL-IN-THE-BLANK (FLTB)
# =========================================================
with tab_map["Task 2: Compatibility & FLTB"]:
    st.subheader("Task 2: 6-View Outfit Compatibility & Fill-in-the-Blank (FLTB)")
    compat_mode = st.radio(
        "Select Compatibility Demonstration Mode",
        ["A. Test FLTB Benchmark Cases (Positive vs. Swapped Outfit)", "B. Interactive Custom Outfit Builder (Live Item Swap)"],
        horizontal=True,
    )

    if compat_mode.startswith("A."):
        if "fltb_idx" not in st.session_state:
            st.session_state["fltb_idx"] = 47

        st.markdown("**Quick Showcase FLTB Cases (Baseline Failed → Enhanced BIDIR Succeeded):**")
        f_cols = st.columns(5)
        for col, f_id in zip(f_cols, [47, 817, 1451, 223, 1236]):
            if col.button(f"Test Case #{f_id}", key=f"btn_fltb_{f_id}"):
                st.session_state["fltb_idx"] = f_id

        fltb_idx = st.number_input("Test FLTB Sample Index (0 – 1,492)", min_value=0,
                                   max_value=len(test_fltb) - 1, value=int(st.session_state["fltb_idx"]), step=1)
        pos_items, neg_items = test_fltb[fltb_idx]
        swapped_pos = next((x for x in pos_items if x not in neg_items), pos_items[0])
        swapped_neg = next((x for x in neg_items if x not in pos_items), neg_items[0])

        bp, b_att_p, b_con_p = score_outfit_exact(art["base_scorer"], art["base_item"], pos_items)
        bn, _, _             = score_outfit_exact(art["base_scorer"], art["base_item"], neg_items)
        np_s, n_att_p, n_con_p = score_outfit_exact(art["bidir_scorer"], art["bidir_item"], pos_items)
        nn_s, _, _             = score_outfit_exact(art["bidir_scorer"], art["bidir_item"], neg_items)

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Baseline: Positive vs. Negative", f"{bp:+.3f} vs {bn:+.3f}",
                   delta=f"Margin {bp-bn:+.3f} ({'PASS' if bp > bn else 'FAIL'})",
                   delta_color="normal" if bp > bn else "inverse")
        mc2.metric("BIDIR: Positive vs. Negative", f"{np_s:+.3f} vs {nn_s:+.3f}",
                   delta=f"Margin {np_s-nn_s:+.3f} ({'PASS' if np_s > nn_s else 'FAIL'})",
                   delta_color="normal" if np_s > nn_s else "inverse")
        mc3.metric("True Item (★)", f"Item {swapped_pos}", delta=f"Cat {item_info[swapped_pos]['category'][:8]}")
        mc4.metric("Swapped Distractor (★)", f"Item {swapped_neg}", delta=f"Cat {item_info[swapped_neg]['category'][:8]}", delta_color="off")

        st.markdown("#### Ground-Truth Compatible Outfit (True Item Highlighted in Green)")
        render_outfit_strip(pos_items, item_info, highlight_id=swapped_pos, highlight_color="#16a34a", max_cols=6)

        st.markdown("#### Corrupted / Swapped Negative Outfit (Distractor Highlighted in Red)")
        render_outfit_strip(neg_items, item_info, highlight_id=swapped_neg, highlight_color="#dc2626", max_cols=6)

        with st.expander("Inspect 6-View Compatibility Attention Weights (Paper Eq. 11–13)", expanded=False):
            fig_v, ax_v = plt.subplots(1, 2, figsize=(11, 3.6))
            item_lbls = [f"I:{i}" for i in pos_items[:10]]
            view_lbls = [f"View {v}" for v in range(1, 7)]
            im_a = ax_v[0].imshow(n_att_p, cmap="Blues", aspect="auto")
            ax_v[0].set_yticks(range(6)); ax_v[0].set_yticklabels(view_lbls)
            ax_v[0].set_xticks(range(len(item_lbls))); ax_v[0].set_xticklabels(item_lbls)
            ax_v[0].set_title("BIDIR: 6-View Item Attention Weights (A)")
            plt.colorbar(im_a, ax=ax_v[0], fraction=0.04)

            im_c = ax_v[1].imshow(n_con_p, cmap="RdYlGn", aspect="auto", vmin=-0.5, vmax=0.5)
            ax_v[1].set_yticks(range(6)); ax_v[1].set_yticklabels(view_lbls)
            ax_v[1].set_xticks(range(len(item_lbls))); ax_v[1].set_xticklabels(item_lbls)
            ax_v[1].set_title("BIDIR: Per-View Compatibility Contribution (A ⊙ C)")
            plt.colorbar(im_c, ax=ax_v[1], fraction=0.04)
            plt.tight_layout()
            st.pyplot(fig_v)
            plt.close(fig_v)

    else:
        st.markdown("Start from any existing outfit, then **swap any garment slot** with a same-category or cross-category item to see live 6-view compatibility scores.")
        seed_oid = st.number_input("Seed Outfit ID (0 – 14,925)", min_value=0, max_value=len(outfit_to_items) - 1, value=6072, step=1)
        base_outfit_items = list(outfit_to_items.get(int(seed_oid), [0, 1, 2]))

        slot_idx = st.selectbox(
            "Choose Garment Slot to Swap",
            options=list(range(len(base_outfit_items))),
            format_func=lambda idx: f"Slot {idx+1}: Item {base_outfit_items[idx]} — {item_info[base_outfit_items[idx]]['title'][:36]}",
        )
        orig_item = base_outfit_items[slot_idx]
        orig_cat = item_info[orig_item]["category"]

        swap_scope = st.radio("Candidate Pool for Replacement", ["Same Category (Hard Compatibility Test)", "Any Category in Catalog"], horizontal=True)
        if swap_scope.startswith("Same"):
            cand_pool = [i for i in cat_to_items.get(orig_cat, []) if i != orig_item][:100]
        else:
            cand_pool = [i for i in range(0, min(500, len(item_info))) if i not in base_outfit_items]

        replacement_item = st.selectbox(
            "Select Replacement Garment",
            options=cand_pool,
            format_func=lambda iid: f"Item {iid} (Cat {item_info[iid]['category'][:8]}) — {item_info[iid]['title'][:42]}",
        )

        modified_items = list(base_outfit_items)
        modified_items[slot_idx] = int(replacement_item)

        b_orig, _, _ = score_outfit_exact(art["base_scorer"], art["base_item"], base_outfit_items)
        b_mod,  _, _ = score_outfit_exact(art["base_scorer"], art["base_item"], modified_items)
        n_orig, _, _ = score_outfit_exact(art["bidir_scorer"], art["bidir_item"], base_outfit_items)
        n_mod,  _, _ = score_outfit_exact(art["bidir_scorer"], art["bidir_item"], modified_items)

        k1, k2 = st.columns(2)
        k1.metric("Baseline Compatibility (Original → Swapped)", f"{b_orig:+.3f} → {b_mod:+.3f}", delta=f"{b_mod - b_orig:+.3f}")
        k2.metric("Enhanced BIDIR Compatibility (Original → Swapped)", f"{n_orig:+.3f} → {n_mod:+.3f}", delta=f"{n_mod - n_orig:+.3f}")

        st.markdown("**Original Outfit**")
        render_outfit_strip(base_outfit_items, item_info, highlight_id=orig_item, highlight_color="#16a34a", max_cols=6)
        st.markdown("**Modified Outfit (After Live Swap)**")
        render_outfit_strip(modified_items, item_info, highlight_id=int(replacement_item), highlight_color="#2563eb", max_cols=6)

# =========================================================
# OPTIONAL TOGGLE 1: NOVELTY CROSS-ATTENTION INSPECTOR
# =========================================================
if show_attn_tab:
    with tab_map["Novelty: Cross-Attention"]:
        st.subheader("Novelty Deep-Dive: Bidirectional Cross-Attention Alignment (v2 BIDIR)")
        sel_idx = st.selectbox(
            "Select Showcase Garment (Precomputed Exact 4-Head Weights)",
            options=list(range(len(showcase_attn))),
            format_func=lambda i: f"Item {showcase_attn[i]['item_id']} (Cat {showcase_attn[i]['category'][:8]}) — {showcase_attn[i]['title'][:40]}",
        )
        rec = showcase_attn[sel_idx]
        im = get_item_image(rec["item_id"], item_info)
        i2t_arr = np.array(rec["i2t"], dtype=np.float32)
        t2i_arr = np.array(rec["t2i"], dtype=np.float32)
        vis_arr = np.array(rec["vis_pool"], dtype=np.float32)

        fig = plot_cross_attention_trio(im, f"Item {rec['item_id']}: {rec['title']}", rec["tokens"], i2t_arr, t2i_arr, vis_arr)
        st.pyplot(fig)
        plt.close(fig)

        top_reg = REGION_LABELS[int(np.argmax(vis_arr))]
        mean_tok_attn = i2t_arr.mean(axis=0)
        top_t_idx = np.argsort(mean_tok_attn)[::-1][:5]
        top_toks_str = ", ".join([f"`{rec['tokens'][j]}` ({mean_tok_attn[j]:.3f})" for j in top_t_idx])
        st.info(f"**Highest-Weighted Spatial Region:** `{top_reg}` ({vis_arr.max():.3f})  |  **Top Attended Title Tokens (I→T):** {top_toks_str}")

# =========================================================
# OPTIONAL TOGGLE 2: LIVE UNSEEN ITEM UPLOAD (COLD-START CPU)
# =========================================================
if show_upload_tab:
    with tab_map["Live Unseen Item Upload"]:
        st.subheader("Live Cold-Start Inference on Any Unseen Garment (Full float32 CPU)")
        st.caption("Runs ResNet-152 (3x3 spatial tokens) + Chinese BERT (24 tokens) + your trained float32 CrossAttentionFusionV2 live on your laptop (~2–4s/image).")

        u_col1, u_col2 = st.columns([1.2, 1.5])
        uploaded_file = u_col1.file_uploader("Upload a garment image (.jpg / .png)", type=["jpg", "jpeg", "png"])
        custom_title = u_col2.text_input("Enter product title (Chinese recommended for bert-base-chinese; English also works)",
                                         value="2026新款女夏季法式碎花真丝修身显瘦连衣裙")
        test_oid = u_col2.number_input("Test compatibility inside existing Outfit ID", min_value=0,
                                       max_value=len(outfit_to_items) - 1, value=6072, step=1)

        if uploaded_file is not None and st.button("Run Full float32 Cross-Attention Inference", type="primary"):
            pil_up = Image.open(uploaded_file).convert("RGB")
            with st.spinner("Extracting ResNet-152 spatial tokens, BERT word tokens & running Bidirectional Cross-Attention..."):
                resnet_bb, p_glob, p_spat, tf, tok_bert, bert_mod = load_live_backbones()
                with torch.no_grad():
                    x_img = tf(pil_up).unsqueeze(0)
                    fmap = resnet_bb(x_img)                                           # [1, 2048, 7, 7]
                    v_glob = F.normalize(p_glob(fmap).flatten(1), p=2, dim=-1)        # [1, 2048]
                    v_tok  = F.normalize(p_spat(fmap).flatten(2).transpose(1, 2), p=2, dim=-1)  # [1, 9, 2048]

                    enc = tok_bert(custom_title, return_tensors="pt", padding="max_length", truncation=True, max_length=24)
                    hs = bert_mod(**enc).hidden_states
                    tok_avg = 0.5 * (hs[-1] + hs[-2])                                 # [1, 24, 768]
                    attn_m = enc["attention_mask"].bool()
                    t_tok = F.normalize(tok_avg, p=2, dim=-1) * attn_m.unsqueeze(-1).float()
                    t_glob = F.normalize(
                        (tok_avg * attn_m.unsqueeze(-1).float()).sum(dim=1) / attn_m.sum(dim=1, keepdim=True).clamp(min=1),
                        p=2, dim=-1,
                    )

                    raw_mm = torch.cat([v_glob, t_glob], dim=-1)
                    img_m = torch.tensor([True])
                    item_init_new, i2t_m, t2i_m, vis_w = art["bidir_fusion"].forward_with_attn(
                        raw_mm, v_tok, t_tok, attn_m, img_m
                    )
                    # Inductive GAT update for compatibility scoring
                    item_upd_new = art["gat_self"](item_init_new)[0]

                    # Nearest catalog neighbors in fusion space
                    sims = torch.matmul(art["bidir_item_init"], item_init_new[0])
                    top5_vals, top5_ids = torch.topk(sims, 5)

            # Plot live cross-attention heatmaps
            raw_toks = tok_bert.convert_ids_to_tokens(enc["input_ids"][0].tolist())
            act_len = int(attn_m[0].sum().item())
            c_idx = [j for j in range(act_len) if raw_toks[j] not in {"[CLS]", "[SEP]", "[PAD]"}]
            c_toks = [raw_toks[j].replace("##", "") for j in c_idx]
            i2t_c = i2t_m[:, c_idx]
            i2t_c = i2t_c / (i2t_c.sum(axis=1, keepdims=True) + 1e-12)
            t2i_c = t2i_m[c_idx, :]
            t2i_c = t2i_c / (t2i_c.sum(axis=1, keepdims=True) + 1e-12)

            fig_u = plot_cross_attention_trio(pil_up, f"Uploaded Item: {custom_title}", c_toks, i2t_c, t2i_c, vis_w)
            st.pyplot(fig_u)
            plt.close(fig_u)

            st.markdown("#### Nearest Catalog Items in Cross-Attention Embedding Space")
            nn_cols = st.columns(5)
            for col, iid_n, sim_v in zip(nn_cols, top5_ids.tolist(), top5_vals.tolist()):
                with col:
                    st.image(get_item_image(iid_n, item_info), width=130)
                    st.caption(f"Item {iid_n} | CosSim `{sim_v:.3f}`\n{item_info[iid_n]['title'][:24]}")

            # Score uploaded garment inside target outfit (replacing slot 0)
            target_items = list(outfit_to_items.get(int(test_oid), [0, 1, 2]))
            sc_orig, _, _ = score_outfit_exact(art["bidir_scorer"], art["bidir_item"], target_items)
            sc_with_new, _, _ = score_outfit_exact(
                art["bidir_scorer"], art["bidir_item"], ["UPLOADED"] + target_items[1:],
                extra_embs={"UPLOADED": item_upd_new},
            )
            st.metric(
                f"Live Outfit Compatibility (Outfit {test_oid} Slot 1 Replaced With Uploaded Item)",
                f"{sc_orig:+.3f} → {sc_with_new:+.3f}",
                delta=f"{sc_with_new - sc_orig:+.3f}",
            )

# =========================================================
# OPTIONAL TOGGLE 3: ABLATION & BENCHMARK DASHBOARD
# =========================================================
if show_bench_tab:
    with tab_map["Ablation & Benchmarks"]:
        st.subheader("Full Experimental Validation & Ablation Benchmarks")

        ab_csv = RES_DIR / "v2_ablation_comparison_table.csv"
        if ab_csv.exists():
            st.markdown("#### 1. Main 5-Variant Ablation Table (Seed 42)")
            st.dataframe(pd.read_csv(ab_csv), hide_index=True)

        hn_csv = RES_DIR / "v2_hard_negative_fltb_results.csv"
        if hn_csv.exists():
            st.markdown("#### 2. Standard vs. Same-Category Hard-Negative FLTB Stress Test (7,465 Pairs)")
            st.dataframe(pd.read_csv(hn_csv), hide_index=True)

        st.markdown("#### 3. Saved Presentation Charts")
        for fig_fn, cap in [
            ("v2_ablation_comparison.png", "5-Variant Ablation Bar Chart"),
            ("v2_ablation_curves.png", "Validation Loss & Compat AUC Curves"),
            ("v2_hard_negative_comparison.png", "Standard vs. Hard-Negative FLTB Comparison"),
            ("qualitative_fltb_wins.png", "Qualitative FLTB Win Cases (BIDIR vs. Baseline)"),
            ("cross_attention_heatmaps.png", "Bidirectional Cross-Attention Heatmaps"),
        ]:
            fp = FIG_DIR / fig_fn
            if fp.exists():
                st.image(str(fp), caption=cap)
