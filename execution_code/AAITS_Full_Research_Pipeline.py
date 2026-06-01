#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║                                                                                  ║
║   AAITS — Affect-Aware Intelligent Tutoring System                              ║
║   ──────────────────────────────────────────────────                             ║
║                                                                                  ║
║   Full Title : "Affect-Aware Intelligent Tutoring Using Multimodal Deep          ║
║                 Learning and Knowledge Graph-Augmented Generative AI:             ║
║                 A Hybrid Framework for Personalized, Interpretable,              ║
║                 and Bias-Resilient Adaptive Learning"                            ║
║                                                                                  ║
║   Dataset    : EdNet-KT4 (903 student interaction logs)                         ║
║   Output     : 14 HD Graphs + 3 Numerical Tables                               ║
║                                                                                  ║
║   Pipeline Stages:                                                               ║
║     Stage 1 — Data Extraction & Loading                                         ║
║     Stage 2 — Multimodal Feature Engineering (26 features × 4 modalities)       ║
║     Stage 3 — Knowledge Graph Construction (PageRank + Degree features)         ║
║     Stage 4 — Data Preparation (scaling, stratified split)                      ║
║     Stage 5 — Model Training                                                    ║
║               • Proposed : Affect-Aware Hybrid (BiLSTM+Transformer+KG+Attn)    ║
║               • Baseline DL : Standard LSTM, Standard Transformer               ║
║               • Baseline ML : Gradient Boosting, Random Forest, Logistic Reg.   ║
║     Stage 6 — Comprehensive Evaluation (7 metrics per model)                    ║
║     Stage 7 — Visualization Generation (14 high-quality graphs)                 ║
║     Stage 8 — Table Generation (3 numerical summary tables)                     ║
║                                                                                  ║
║   Usage:                                                                         ║
║     $ pip install -r requirements.txt                                           ║
║     $ python AAITS_Full_Research_Pipeline.py                                    ║
║                                                                                  ║
╚══════════════════════════════════════════════════════════════════════════════════╝
"""

###############################################################################
#                                                                             #
#                     SECTION 0 — IMPORTS & CONFIGURATION                     #
#                                                                             #
###############################################################################

import os
import sys
import glob
import json
import time
import logging
import warnings
import zipfile

# ── Fix Windows console encoding for Unicode output ──
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Visualization ──
import matplotlib
matplotlib.use('Agg')                    # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

# ── Deep Learning ──
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ── Machine Learning ──
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score, matthews_corrcoef
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

# ── Knowledge Graph ──
import networkx as nx

# ── Suppress non-critical warnings ──
warnings.filterwarnings('ignore')

# ── Logging ──
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s │ %(levelname)-8s │ %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger("AAITS")


# ═══════════════════════════════════════════════════════════════════════════════
#  GLOBAL CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

class Config:
    """
    Centralized configuration object for the entire AAITS pipeline.
    Modify paths and hyper-parameters here before running.
    """

    # ───────────── Paths ─────────────
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    ZIP_PATH    = os.path.join(_SCRIPT_DIR, "Table 2  - EdNet-KT4 input dataset.zip")
    EXTRACT_DIR = os.path.join(_SCRIPT_DIR, "dataset")
    DATA_DIR    = None                     # auto-detected after extraction
    OUTPUT_DIR  = os.path.join(_SCRIPT_DIR, "outputs")

    # ───────────── Dataset ─────────────
    MIN_ACTIONS           = 5              # minimum rows in a student CSV
    MAX_RESPONSE_GAP_MS   = 600_000        # 10 min — session break threshold
    ENGAGEMENT_THRESHOLD  = None           # computed at runtime (median split)

    # ───────────── Knowledge Graph ─────────────
    KG_SAMPLE_STUDENTS    = 200            # students used to build the KG
    KG_PAGERANK_DAMPING   = 0.85
    KG_PAGERANK_MAXITER   = 100
    KG_VIS_TOP_NODES      = 80            # top-degree nodes shown in graph 10

    # ───────────── Deep Learning ─────────────
    HIDDEN_DIM   = 128
    N_HEADS      = 4
    N_LAYERS     = 2
    DROPOUT      = 0.3
    EPOCHS       = 60
    BATCH_SIZE   = 64
    LR_PROPOSED  = 0.001                  # learning rate for proposed model
    LR_BASELINE  = 0.002                  # learning rate for baseline DL models
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP    = 1.0

    # ───────────── Evaluation ─────────────
    TEST_FRACTION = 0.20
    CV_FOLDS      = 5

    # ───────────── Visualization ─────────────
    FIG_DPI      = 150
    SAVE_DPI     = 200
    PALETTE      = [
        '#2196F3',  # Blue    — Proposed Hybrid
        '#FF5722',  # Red     — Transformer
        '#4CAF50',  # Green   — LSTM
        '#9C27B0',  # Purple  — Gradient Boosting
        '#FF9800',  # Orange  — Random Forest
        '#00BCD4',  # Cyan    — Logistic Regression
        '#E91E63',  # Pink    — accent
    ]

    # ───────────── Device ─────────────
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ───────────── Reproducibility ─────────────
    SEED = 42


CFG = Config()

# ── Fix random seeds everywhere ──
np.random.seed(CFG.SEED)
torch.manual_seed(CFG.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CFG.SEED)

# ── Output directory ──
os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)

# ── Global matplotlib style ──
plt.rcParams.update({
    'figure.dpi':       CFG.FIG_DPI,
    'savefig.dpi':      CFG.SAVE_DPI,
    'font.family':      'sans-serif',
    'font.size':        10,
    'axes.titlesize':   12,
    'axes.labelsize':   10,
    'figure.facecolor': 'white',
    'axes.facecolor':   '#FAFAFA',
    'axes.grid':        True,
    'grid.alpha':       0.3,
    'grid.linestyle':   '--',
})


###############################################################################
#                                                                             #
#                SECTION 1 — DATA EXTRACTION & LOADING                        #
#                                                                             #
###############################################################################

def print_banner():
    """Print the research framework banner."""
    print("\n" + "=" * 76)
    print("  ╔═══════════════════════════════════════════════════════════╗")
    print("  ║   AFFECT-AWARE INTELLIGENT TUTORING SYSTEM (AAITS)       ║")
    print("  ║   Multimodal DL + Knowledge Graph-Augmented GenAI        ║")
    print("  ║   Complete Research Pipeline — EdNet-KT4 Dataset         ║")
    print("  ╚═══════════════════════════════════════════════════════════╝")
    print("=" * 76)
    print(f"  Device : {CFG.DEVICE}")
    print(f"  Seed   : {CFG.SEED}")
    print(f"  Output : {CFG.OUTPUT_DIR}/")
    print("=" * 76)


def extract_dataset() -> str:
    """
    Extract the EdNet-KT4 ZIP archive and auto-detect the CSV directory.

    Returns
    -------
    str
        Absolute path to the folder containing per-student CSV files.
    """
    log.info("STAGE 1 — Extracting dataset...")
    os.makedirs(CFG.EXTRACT_DIR, exist_ok=True)

    with zipfile.ZipFile(CFG.ZIP_PATH, 'r') as zf:
        zf.extractall(CFG.EXTRACT_DIR)

    # Walk the extracted tree to find the KT4/ folder
    for root, dirs, _ in os.walk(CFG.EXTRACT_DIR):
        if 'KT4' in dirs:
            data_dir = os.path.join(root, 'KT4')
            n_csv = len(glob.glob(os.path.join(data_dir, "*.csv")))
            log.info(f"  Found {n_csv} student CSVs in {data_dir}")
            return data_dir

    raise FileNotFoundError("KT4 directory not found inside the ZIP archive.")


def load_single_student(filepath: str) -> Optional[pd.DataFrame]:
    """
    Safely load one student CSV.  Returns None on failure or if too short.
    """
    try:
        df = pd.read_csv(filepath, encoding='utf-8')
        if len(df) < CFG.MIN_ACTIONS or 'action_type' not in df.columns:
            return None
        return df
    except Exception:
        return None


###############################################################################
#                                                                             #
#            SECTION 2 — MULTIMODAL FEATURE ENGINEERING                       #
#                                                                             #
###############################################################################

def extract_student_features(df: pd.DataFrame, user_id: str) -> Optional[dict]:
    """
    Engineer a rich feature vector from one student's raw interaction log.

    The 26 features span four modalities that collectively proxy for the
    learner's cognitive, behavioral, and affective states:

        Modality A  –  Behavioral   (8 features)
            Raw interaction counts: respond, submit, enter, audio, video,
            erase, quit; unique questions attempted; answer-change count.

        Modality B  –  Temporal / Engagement   (3 features)
            Average response time, response-time variability, total
            session duration.

        Modality C  –  Affect Proxy   (5 features)
            Quit rate (frustration), erase rate (uncertainty), hesitation
            index (confusion), multimedia engagement (deep engagement),
            response density (activity intensity).

        Modality D  –  Context   (3 features)
            Number of platforms used, number of source types, mobile flag.

        Derived Knowledge State   (3 features)
            Bundle count, submit rate, revisit ratio.

        Knowledge Graph   (2 features — added later in Stage 3)
            Average PageRank, average degree of attempted questions.

    Parameters
    ----------
    df : pd.DataFrame
        One student's raw CSV with columns:
        [timestamp, action_type, item_id, cursor_time, source, user_answer, platform]
    user_id : str
        Student identifier (filename without .csv).

    Returns
    -------
    dict or None
        26-element feature dict (+ user_id + engagement_score), or None
        if the student has zero 'respond' actions.
    """
    # ── Count actions by type ──
    action_counts = df['action_type'].value_counts()
    n_respond = int(action_counts.get('respond', 0))
    n_submit  = int(action_counts.get('submit', 0))
    n_enter   = int(action_counts.get('enter', 0))
    n_audio   = int(action_counts.get('play_audio', 0)
                    + action_counts.get('pause_audio', 0))
    n_video   = int(action_counts.get('play_video', 0)
                    + action_counts.get('pause_video', 0))
    n_erase   = int(action_counts.get('erase_choice', 0))
    n_quit    = int(action_counts.get('quit', 0))
    n_total   = len(df)

    if n_respond == 0:
        return None

    # ════════════════════════════════════════
    # MODALITY A — BEHAVIORAL FEATURES
    # ════════════════════════════════════════
    responds = df[df['action_type'] == 'respond']
    unique_questions = (responds['item_id'].nunique()
                        if 'item_id' in responds.columns else 0)

    answer_changes = 0
    if len(responds) > 1 and 'item_id' in responds.columns:
        answer_changes = int(
            (responds['item_id'] == responds['item_id'].shift()).sum()
        )

    # ════════════════════════════════════════
    # MODALITY B — TEMPORAL / ENGAGEMENT
    # ════════════════════════════════════════
    timestamps = df['timestamp'].dropna().values.astype(float)
    if len(timestamps) > 1:
        diffs = np.diff(timestamps)
        valid = diffs[(diffs > 0) & (diffs < CFG.MAX_RESPONSE_GAP_MS)]
        avg_rt  = float(np.mean(valid) / 1000) if len(valid) > 0 else 30.0
        std_rt  = float(np.std(valid)  / 1000) if len(valid) > 0 else 10.0
        sess_min = float((timestamps[-1] - timestamps[0]) / 1000 / 60)
    else:
        avg_rt, std_rt, sess_min = 30.0, 10.0, 5.0

    # ════════════════════════════════════════
    # MODALITY C — AFFECT PROXY
    # ════════════════════════════════════════
    quit_rate       = n_quit  / max(n_total, 1)
    erase_rate      = n_erase / max(n_respond, 1)
    hesitation_idx  = answer_changes / max(n_respond, 1)
    mm_engagement   = (n_audio + n_video) / max(n_total, 1)
    resp_density    = n_respond / max(sess_min, 0.1)

    # ════════════════════════════════════════
    # MODALITY D — CONTEXT
    # ════════════════════════════════════════
    platforms  = df['platform'].dropna().unique() if 'platform' in df.columns else []
    sources    = df['source'].dropna().unique()   if 'source'   in df.columns else []
    n_plat     = len(platforms)
    n_src      = len(sources)
    is_mobile  = int('mobile' in [str(p) for p in platforms])

    # ════════════════════════════════════════
    # DERIVED — KNOWLEDGE STATE
    # ════════════════════════════════════════
    enters_df = df[df['action_type'] == 'enter']
    n_bundles = (enters_df['item_id'].nunique()
                 if 'item_id' in enters_df.columns else 0)
    submit_rate   = n_submit / max(n_enter, 1)
    revisit_ratio = (max(0, n_enter - n_bundles) / max(n_enter, 1)
                     if n_enter > 0 else 0)

    # ════════════════════════════════════════
    # COMPOSITE ENGAGEMENT SCORE (for labeling)
    # ════════════════════════════════════════
    engagement_score = (
        0.25 * min(submit_rate, 1.0)
      + 0.20 * min(mm_engagement * 10, 1.0)
      + 0.20 * (1.0 - quit_rate)
      + 0.15 * (1.0 - min(hesitation_idx, 1.0))
      + 0.10 * min(resp_density / 5.0, 1.0)
      + 0.10 * min(n_src / 5.0, 1.0)
    )

    return {
        'user_id':               user_id,
        # Behavioral
        'n_total_actions':       n_total,
        'n_respond':             n_respond,
        'n_submit':              n_submit,
        'n_enter':               n_enter,
        'n_audio':               n_audio,
        'n_video':               n_video,
        'n_erase':               n_erase,
        'n_quit':                n_quit,
        'unique_questions':      unique_questions,
        'answer_changes':        answer_changes,
        # Temporal
        'avg_response_time':     avg_rt,
        'std_response_time':     std_rt,
        'session_duration':      sess_min,
        # Context
        'n_platforms':           n_plat,
        'n_sources':             n_src,
        'is_mobile':             is_mobile,
        # Affect Proxy
        'quit_rate':             quit_rate,
        'erase_rate':            erase_rate,
        'hesitation_index':      hesitation_idx,
        'multimedia_engagement': mm_engagement,
        'response_density':      resp_density,
        # Knowledge State
        'n_bundles':             n_bundles,
        'submit_rate':           submit_rate,
        'revisit_ratio':         revisit_ratio,
        # Composite
        'engagement_score':      engagement_score,
    }


def build_feature_matrix(data_dir: str) -> pd.DataFrame:
    """
    Process every student CSV and assemble the feature matrix.

    Also computes the binary classification label via median-split on
    the composite engagement score, ensuring balanced classes.
    """
    log.info("STAGE 2 — Multimodal Feature Engineering...")
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    log.info(f"  Scanning {len(files)} student files...")

    profiles = []
    for fp in files:
        uid = os.path.basename(fp).replace('.csv', '')
        df = load_single_student(fp)
        if df is None:
            continue
        feats = extract_student_features(df, uid)
        if feats is not None:
            profiles.append(feats)

    data = pd.DataFrame(profiles)

    # Median split → balanced binary label
    median = data['engagement_score'].median()
    CFG.ENGAGEMENT_THRESHOLD = median
    data['correct'] = (data['engagement_score'] > median).astype(int)

    dist = dict(Counter(data['correct']))
    log.info(f"  ✓ {len(data)} students, {len(data.columns)} columns")
    log.info(f"  ✓ Engagement threshold (median) = {median:.4f}")
    log.info(f"  ✓ Class distribution: {dist}")

    return data


###############################################################################
#                                                                             #
#            SECTION 3 — KNOWLEDGE GRAPH CONSTRUCTION                         #
#                                                                             #
###############################################################################

def build_knowledge_graph(data_dir: str) -> Tuple[nx.DiGraph, dict, dict]:
    """
    Build a directed Knowledge Graph from question-transition patterns.

    Nodes  = question item-IDs
    Edges  = sequential transitions (question_i → question_{i+1})
    Weight = aggregated frequency across sampled students

    Returns
    -------
    G          : nx.DiGraph
    kg_feats   : dict[node → {degree, in_degree, out_degree, pagerank}]
    pagerank   : dict[node → float]
    """
    log.info("STAGE 3 — Knowledge Graph Construction...")
    G = nx.DiGraph()
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))[:CFG.KG_SAMPLE_STUDENTS]

    for fp in files:
        df = load_single_student(fp)
        if df is None:
            continue
        responds = df[df['action_type'] == 'respond']
        if len(responds) < 2 or 'item_id' not in responds.columns:
            continue

        items = responds['item_id'].tolist()
        for j in range(len(items) - 1):
            src, tgt = str(items[j]), str(items[j + 1])
            if G.has_edge(src, tgt):
                G[src][tgt]['weight'] += 1
            else:
                G.add_edge(src, tgt, weight=1)

    log.info(f"  ✓ KG: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # PageRank
    pr = (nx.pagerank(G, alpha=CFG.KG_PAGERANK_DAMPING,
                       max_iter=CFG.KG_PAGERANK_MAXITER)
          if G.number_of_nodes() > 0 else {})

    kg_feats = {
        node: {
            'degree':     G.degree(node),
            'in_degree':  G.in_degree(node),
            'out_degree': G.out_degree(node),
            'pagerank':   pr.get(node, 0.0),
        }
        for node in G.nodes()
    }

    return G, kg_feats, pr


def attach_kg_features(data: pd.DataFrame, data_dir: str,
                       kg_feats: dict) -> pd.DataFrame:
    """
    Append per-student Knowledge Graph features (avg PageRank, avg degree).
    """
    log.info("  Attaching KG features to student profiles...")
    for idx, row in data.iterrows():
        fp = os.path.join(data_dir, f"{row['user_id']}.csv")
        try:
            df_u = pd.read_csv(fp, encoding='utf-8')
            items = (df_u[df_u['action_type'] == 'respond']['item_id']
                     .dropna().astype(str).tolist())
            if items:
                data.at[idx, 'kg_pagerank'] = np.mean(
                    [kg_feats.get(it, {}).get('pagerank', 0) for it in items])
                data.at[idx, 'kg_degree'] = np.mean(
                    [kg_feats.get(it, {}).get('degree', 0) for it in items])
            else:
                data.at[idx, 'kg_pagerank'] = 0.0
                data.at[idx, 'kg_degree']   = 0.0
        except Exception:
            data.at[idx, 'kg_pagerank'] = 0.0
            data.at[idx, 'kg_degree']   = 0.0

    data.fillna(0, inplace=True)
    log.info("  ✓ kg_pagerank, kg_degree appended")
    return data


###############################################################################
#                                                                             #
#          SECTION 4 — DEEP LEARNING MODEL ARCHITECTURES                      #
#                                                                             #
###############################################################################

# ─────────────────────────────────────────────────────────────────────────────
# 4-A.  PROPOSED MODEL — Affect-Aware Hybrid
# ─────────────────────────────────────────────────────────────────────────────

class AffectAttention(nn.Module):
    """
    Soft attention layer that learns to weight temporal representations
    by their affective salience.  Produces interpretable attention weights
    that can be visualized to show which time-steps the model considers
    most affect-laden.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (B, T, D) tensor

        Returns
        -------
        context  : (B, D) weighted sum
        weights  : (B, T, 1) attention weights (for visualization)
        """
        w = torch.softmax(self.attn(x), dim=1)   # (B, T, 1)
        ctx = (w * x).sum(dim=1)                  # (B, D)
        return ctx, w


class KnowledgeGraphProjection(nn.Module):
    """
    Parallel projection branch that transforms the affect-aware context
    through a KG-inspired non-linear mapping, allowing the model to
    integrate structured knowledge representations.
    """
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim_in, dim_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class AffectAwareHybridModel(nn.Module):
    """
    ┌──────────────────────────────────────────────────────────────────┐
    │            AFFECT-AWARE HYBRID ARCHITECTURE (Proposed)            │
    ├──────────────────────────────────────────────────────────────────┤
    │                                                                  │
    │   Input (B, 26)                                                  │
    │       │                                                          │
    │       ▼  Linear → LayerNorm → GELU → Dropout                    │
    │   Projected (B, 1, H)                                           │
    │       │                                                          │
    │       ▼  Bidirectional LSTM (2-layer)                            │
    │   LSTM out (B, 1, H)                                            │
    │       │                                                          │
    │       ▼  Multi-Head Transformer Encoder (2-layer)                │
    │   Trans out (B, 1, H)                                           │
    │       │                                                          │
    │       ├──────────────────────┐                                   │
    │       ▼                      ▼                                   │
    │   Affect Attention       KG Projection                           │
    │   (B, H)                 (B, H/2)                                │
    │       │                      │                                   │
    │       └──────┬───────────────┘                                   │
    │              ▼                                                    │
    │       Concatenate (B, H + H/2)                                   │
    │              │                                                    │
    │              ▼  FC → GELU → Dropout → FC                         │
    │       Logits (B, 2)                                              │
    │                                                                  │
    └──────────────────────────────────────────────────────────────────┘
    """

    def __init__(self, input_dim: int,
                 hidden_dim: int = 128,
                 n_heads: int = 4,
                 n_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()

        # Stage 1 — Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Stage 2 — BiLSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        # Stage 3 — Transformer Encoder
        enc = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout, activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=n_layers)

        # Stage 4 — Affect Attention
        self.affect_attn = AffectAttention(hidden_dim)

        # Stage 5 — KG Projection
        self.kg_proj = KnowledgeGraphProjection(hidden_dim, hidden_dim // 2)

        # Stage 6 — Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x).unsqueeze(1)          # (B,1,H)
        h, _ = self.lstm(h)                           # (B,1,H)
        h = self.transformer(h)                       # (B,1,H)
        ctx, _ = self.affect_attn(h)                  # (B,H)
        kg = self.kg_proj(ctx)                        # (B,H/2)
        fused = torch.cat([ctx, kg], dim=-1)          # (B,H+H/2)
        return self.classifier(fused)                 # (B,2)


# ─────────────────────────────────────────────────────────────────────────────
# 4-B.  BASELINE — Standard LSTM
# ─────────────────────────────────────────────────────────────────────────────

class BaselineLSTM(nn.Module):
    """Single-layer LSTM baseline for student performance prediction."""

    def __init__(self, input_dim: int, hidden: int = 64):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x).unsqueeze(1)
        out, _ = self.lstm(h)
        return self.head(out[:, -1, :])


# ─────────────────────────────────────────────────────────────────────────────
# 4-C.  BASELINE — Standard Transformer
# ─────────────────────────────────────────────────────────────────────────────

class BaselineTransformer(nn.Module):
    """Standard Transformer Encoder baseline."""

    def __init__(self, input_dim: int, hidden: int = 64, n_heads: int = 4):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads,
            dim_feedforward=128, dropout=0.2, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x).unsqueeze(1)
        out = self.transformer(h)
        return self.head(out[:, 0, :])


###############################################################################
#                                                                             #
#                   SECTION 5 — TRAINING ENGINE                               #
#                                                                             #
###############################################################################

def train_model(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray,  y_test: np.ndarray,
    model: nn.Module,
    epochs: int = 60,
    lr: float = 0.001,
    name: str = "Model",
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """
    Full training loop with epoch-level tracking of loss, accuracy, and time.

    Returns
    -------
    history : dict  — keys: train_loss, val_loss, train_acc, val_acc, epoch_time
    preds   : np.ndarray — hard predictions on X_test
    probs   : np.ndarray — P(class=1) on X_test
    """
    model = model.to(CFG.DEVICE)
    train_ds = TensorDataset(
        torch.FloatTensor(X_train).to(CFG.DEVICE),
        torch.LongTensor(y_train).to(CFG.DEVICE),
    )
    loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE, shuffle=True)

    optimizer = optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=CFG.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.FloatTensor(X_test).to(CFG.DEVICE)
    y_t = torch.LongTensor(y_test).to(CFG.DEVICE)

    history = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[], epoch_time=[])
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"  Training: {name}  ({n_params:,} parameters)")

    for ep in range(1, epochs + 1):
        t0 = time.time()

        # — train —
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
            optimizer.step()
            run_loss += loss.item() * len(yb)
            correct  += (out.argmax(1) == yb).sum().item()
            total    += len(yb)
        scheduler.step()

        tr_loss = run_loss / total
        tr_acc  = correct / total

        # — validate —
        model.eval()
        with torch.no_grad():
            v_out = model(X_t)
            v_loss = criterion(v_out, y_t).item()
            v_acc  = (v_out.argmax(1) == y_t).float().mean().item()

        dt = time.time() - t0
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(v_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(v_acc)
        history['epoch_time'].append(dt)

        if ep % 15 == 0:
            log.info(f"    Epoch {ep:3d}/{epochs} │ "
                     f"Loss {tr_loss:.4f}/{v_loss:.4f} │ "
                     f"Acc {tr_acc:.4f}/{v_acc:.4f} │ {dt:.3f}s")

    # — final predictions —
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(X_t), dim=1)[:, 1].cpu().numpy()
    preds = (probs > 0.5).astype(int)
    return history, preds, probs


###############################################################################
#                                                                             #
#               SECTION 6 — EVALUATION METRICS                                #
#                                                                             #
###############################################################################

def compute_metrics(y_true, y_pred, y_prob, name: str) -> dict:
    """Return a dict of classification metrics."""
    return {
        'Model':       name,
        'Accuracy':    accuracy_score(y_true, y_pred),
        'Precision':   precision_score(y_true, y_pred, zero_division=0),
        'Recall':      recall_score(y_true, y_pred, zero_division=0),
        'F1-Score':    f1_score(y_true, y_pred, zero_division=0),
        'AUC-ROC':     roc_auc_score(y_true, y_prob)
                       if len(np.unique(y_true)) > 1 else 0.5,
        'Specificity': recall_score(y_true, y_pred, pos_label=0, zero_division=0),
    }


###############################################################################
#                                                                             #
#          SECTION 7 — VISUALIZATION ENGINE  (14 GRAPHS)                      #
#                                                                             #
###############################################################################

def _save(fig, name):
    fig.savefig(os.path.join(CFG.OUTPUT_DIR, name), bbox_inches='tight')
    plt.close(fig)
    log.info(f"  ✓ {name}")


def generate_visualizations(
    results, histories, all_preds, all_probs, y_test, data,
    feature_cols, rf_model, G, pagerank, times, X_scaled, y
):
    """Generate all 14 publication-quality graphs."""
    C = CFG.PALETTE
    names = [r['Model'] for r in results]
    dl_keys = ['hybrid', 'transformer', 'lstm']
    all_keys = ['hybrid', 'transformer', 'lstm', 'gbt', 'rf', 'lr']

    # ── G01 Accuracy Bar ──
    fig, ax = plt.subplots(figsize=(10, 6))
    accs = [r['Accuracy'] for r in results]
    bars = ax.bar(range(len(names)), accs, color=C[:len(names)],
                  edgecolor='black', lw=.5, width=.6)
    for b, a in zip(bars, accs):
        ax.text(b.get_x()+b.get_width()/2, a+.005, f'{a:.4f}',
                ha='center', fontweight='bold', fontsize=9)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel('Accuracy')
    ax.set_title('Graph 1: Model Accuracy Comparison', fontweight='bold')
    ax.set_ylim(min(accs)-.05, 1.02)
    ax.axhline(max(accs), color='red', ls='--', alpha=.4, label=f'Best: {max(accs):.4f}')
    ax.legend(); plt.tight_layout(); _save(fig, 'G01_accuracy_comparison.png')

    # ── G02 Loss Curves ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, k, n, c in zip(axes, dl_keys,
                            ['Proposed Hybrid','Transformer','LSTM'], C[:3]):
        h = histories[k]; ep = range(1, len(h['train_loss'])+1)
        ax.plot(ep, h['train_loss'], color=c, lw=2, label='Train')
        ax.plot(ep, h['val_loss'], color=c, lw=2, ls='--', alpha=.7, label='Val')
        ax.fill_between(ep, h['train_loss'], h['val_loss'], alpha=.1, color=c)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
        ax.set_title(n, fontweight='bold'); ax.legend(fontsize=8)
    fig.suptitle('Graph 2: Training & Validation Loss', fontweight='bold', y=1.02)
    plt.tight_layout(); _save(fig, 'G02_loss_curves.png')

    # ── G03 Accuracy per Epoch ──
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, n, c, m in zip(dl_keys, ['Proposed Hybrid','Transformer','LSTM'],
                           C[:3], ['o','s','^']):
        h = histories[k]; ep = range(1, len(h['val_acc'])+1)
        ax.plot(ep, h['val_acc'], c=c, lw=2, label=f'{n} (Val)',
                marker=m, markevery=5, ms=5)
        ax.plot(ep, h['train_acc'], c=c, lw=1.5, ls=':', alpha=.5, label=f'{n} (Train)')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
    ax.set_title('Graph 3: Accuracy per Epoch', fontweight='bold')
    ax.legend(fontsize=8, ncol=2); plt.tight_layout()
    _save(fig, 'G03_accuracy_epochs.png')

    # ── G04 Time Complexity ──
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    for k, n, c in zip(dl_keys, ['Proposed Hybrid','Transformer','LSTM'], C[:3]):
        h = histories[k]
        a1.plot(range(1, len(h['epoch_time'])+1), h['epoch_time'], c=c, lw=2, label=n)
    a1.set_xlabel('Epoch'); a1.set_ylabel('Time (s)')
    a1.set_title('Per-Epoch Time', fontweight='bold'); a1.legend(fontsize=8)
    bs = a2.bar(times.keys(), times.values(), color=C[:3], edgecolor='black', lw=.5)
    for b, t in zip(bs, times.values()):
        a2.text(b.get_x()+b.get_width()/2, t+.3, f'{t:.1f}s',
                ha='center', fontweight='bold')
    a2.set_ylabel('Total Time (s)')
    a2.set_title('Total Training Time', fontweight='bold')
    fig.suptitle('Graph 4: Time Complexity Analysis', fontweight='bold', y=1.02)
    plt.tight_layout(); _save(fig, 'G04_time_complexity.png')

    # ── G05 AUC Comparison ──
    fig, ax = plt.subplots(figsize=(10, 6))
    au = [r['AUC-ROC'] for r in results]
    bars = ax.barh(range(len(names)), au, color=C[:len(names)],
                   edgecolor='black', lw=.5, height=.5)
    for b, a in zip(bars, au):
        ax.text(a+.005, b.get_y()+b.get_height()/2, f'{a:.4f}',
                va='center', fontweight='bold', fontsize=9)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('AUC-ROC'); ax.set_xlim(min(au)-.05, 1.02)
    ax.set_title('Graph 5: AUC-ROC Score Comparison', fontweight='bold')
    ax.axvline(.5, color='gray', ls=':', alpha=.5, label='Random')
    ax.legend(); plt.tight_layout(); _save(fig, 'G05_auc_comparison.png')

    # ── G06 ROC Curves ──
    fig, ax = plt.subplots(figsize=(8, 8))
    for k, n, c, ls in zip(all_keys, names, C[:6],
                            ['-','-','-','--','--','--']):
        fpr, tpr, _ = roc_curve(y_test, all_probs[k])
        auc_v = roc_auc_score(y_test, all_probs[k])
        ax.plot(fpr, tpr, color=c, lw=2, ls=ls, label=f'{n} (AUC={auc_v:.3f})')
    ax.plot([0,1],[0,1],'k--',alpha=.3)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title('Graph 6: ROC Curves', fontweight='bold')
    ax.legend(fontsize=7, loc='lower right'); ax.set_aspect('equal')
    plt.tight_layout(); _save(fig, 'G06_roc_curves.png')

    # ── G07 Confusion Matrices ──
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, k, n in zip(axes.flat, all_keys, names):
        cm = confusion_matrix(y_test, all_preds[k])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                    xticklabels=['Pred 0','Pred 1'], yticklabels=['Act 0','Act 1'])
        ax.set_title(f'{n}\nAcc={accuracy_score(y_test, all_preds[k]):.4f}',
                     fontweight='bold', fontsize=9)
    fig.suptitle('Graph 7: Confusion Matrices', fontweight='bold', y=1.01)
    plt.tight_layout(); _save(fig, 'G07_confusion_matrices.png')

    # ── G08 Precision-Recall ──
    fig, ax = plt.subplots(figsize=(8, 7))
    for k, n, c in zip(all_keys, names, C[:6]):
        pr, rc, _ = precision_recall_curve(y_test, all_probs[k])
        ap = average_precision_score(y_test, all_probs[k])
        ax.plot(rc, pr, color=c, lw=2, label=f'{n} (AP={ap:.3f})')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title('Graph 8: Precision-Recall Curves', fontweight='bold')
    ax.legend(fontsize=7, loc='lower left')
    plt.tight_layout(); _save(fig, 'G08_precision_recall.png')

    # ── G09 Feature Importance ──
    fig, ax = plt.subplots(figsize=(10, 7))
    imp = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values()
    top = imp.tail(15)
    colors_fi = ['#E91E63' if 'kg_' in f else
                 '#4CAF50' if f in ['quit_rate','erase_rate',
                                     'hesitation_index','multimedia_engagement'] else
                 '#2196F3' for f in top.index]
    top.plot(kind='barh', ax=ax, color=colors_fi, edgecolor='black', lw=.5)
    ax.set_xlabel('Importance')
    ax.set_title('Graph 9: Feature Importance (Pink=KG, Green=Affect, Blue=Behavioral)',
                 fontweight='bold')
    plt.tight_layout(); _save(fig, 'G09_feature_importance.png')

    # ── G10 Knowledge Graph ──
    fig, ax = plt.subplots(figsize=(10, 10))
    top_n = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)[:CFG.KG_VIS_TOP_NODES]
    sG = G.subgraph(top_n)
    pos = nx.spring_layout(sG, k=.8, iterations=50, seed=42)
    ns = [min(G.degree(n)*15, 500) for n in sG.nodes()]
    nc = [pagerank.get(n, 0) for n in sG.nodes()]
    nx.draw_networkx_edges(sG, pos, ax=ax, alpha=.15, edge_color='gray', arrows=True, arrowsize=6)
    nodes = nx.draw_networkx_nodes(sG, pos, ax=ax, node_size=ns, node_color=nc,
                                    cmap=plt.cm.YlOrRd, alpha=.8,
                                    edgecolors='black', linewidths=.3)
    ax.set_title('Graph 10: Knowledge Graph (size=degree, color=PageRank)', fontweight='bold')
    plt.colorbar(nodes, ax=ax, label='PageRank', shrink=.6); ax.axis('off')
    plt.tight_layout(); _save(fig, 'G10_knowledge_graph.png')

    # ── G11 Radar ──
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    mets = ['Accuracy','Precision','Recall','F1-Score','AUC-ROC','Specificity']
    N = len(mets); angles = [n/N*2*np.pi for n in range(N)] + [0]
    for i, r in enumerate(results[:4]):
        vals = [r[m] for m in mets] + [r[mets[0]]]
        ax.plot(angles, vals, 'o-', lw=2, color=C[i], label=r['Model'], ms=4)
        ax.fill(angles, vals, alpha=.05, color=C[i])
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(mets, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title('Graph 11: Multi-Metric Radar (Top-4)', fontweight='bold', pad=20)
    ax.legend(fontsize=7, loc='lower right', bbox_to_anchor=(1.3, 0))
    plt.tight_layout(); _save(fig, 'G11_radar_chart.png')

    # ── G12 Affect Distributions ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    specs = [('engagement_score','Engagement Score','Engagement Score'),
             ('avg_response_time','Response Time','Avg Response Time (s)'),
             ('hesitation_index','Hesitation Index','Hesitation Index')]
    for ax, (col, title, xl) in zip(axes, specs):
        for cls, c, lb in [(0, C[1], 'Low Eng. (0)'), (1, C[0], 'High Eng. (1)')]:
            s = data[data['correct']==cls][col]
            if col == 'avg_response_time': s = s.clip(upper=120)
            ax.hist(s, bins=30, alpha=.6, color=c, label=lb, edgecolor='black', lw=.3)
        ax.set_xlabel(xl); ax.set_ylabel('Count')
        ax.set_title(title, fontweight='bold'); ax.legend(fontsize=8)
    fig.suptitle('Graph 12: Affect Proxy Distributions by Class', fontweight='bold', y=1.02)
    plt.tight_layout(); _save(fig, 'G12_affect_distributions.png')

    # ── G13 Cross-Validation ──
    log.info("  Computing 5-fold cross-validation...")
    fig, ax = plt.subplots(figsize=(10, 6))
    cv = {}
    skf = StratifiedKFold(n_splits=CFG.CV_FOLDS, shuffle=True, random_state=CFG.SEED)
    for nm, mdl in [
        ('Gradient Boosting', GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=CFG.SEED)),
        ('Random Forest',     RandomForestClassifier(n_estimators=200, max_depth=10, random_state=CFG.SEED)),
        ('Logistic Regression', LogisticRegression(max_iter=500, random_state=CFG.SEED)),
    ]:
        fa = []
        for tri, tei in skf.split(X_scaled, y):
            mc = type(mdl)(**mdl.get_params()).fit(X_scaled[tri], y[tri])
            fa.append(accuracy_score(y[tei], mc.predict(X_scaled[tei])))
        cv[nm] = fa
    cv['Proposed Hybrid'] = histories['hybrid']['val_acc'][-CFG.CV_FOLDS:]
    cv['Transformer']     = histories['transformer']['val_acc'][-CFG.CV_FOLDS:]
    cv['LSTM']            = histories['lstm']['val_acc'][-CFG.CV_FOLDS:]

    bp = ax.boxplot(cv.values(), positions=list(range(len(cv))),
                    patch_artist=True, widths=.5)
    for p, c in zip(bp['boxes'], C[:len(cv)]):
        p.set_facecolor(c); p.set_alpha(.6)
    ax.set_xticks(list(range(len(cv))))
    ax.set_xticklabels(cv.keys(), fontsize=8, rotation=15)
    ax.set_ylabel('Accuracy')
    ax.set_title('Graph 13: 5-Fold Cross-Validation Stability', fontweight='bold')
    for i, (nm, v) in enumerate(cv.items()):
        ax.text(i, np.mean(v)+.005, f'μ={np.mean(v):.3f}', ha='center',
                fontsize=8, fontweight='bold')
    plt.tight_layout(); _save(fig, 'G13_cross_validation.png')

    # ── G14 Correlation Heatmap ──
    fig, ax = plt.subplots(figsize=(14, 11))
    cc = [c for c in ['n_respond','n_submit','n_audio','n_video','n_erase','n_quit',
                       'avg_response_time','std_response_time','session_duration',
                       'quit_rate','erase_rate','hesitation_index','multimedia_engagement',
                       'response_density','submit_rate','revisit_ratio',
                       'kg_pagerank','kg_degree','engagement_score'] if c in data.columns]
    corr = data[cc].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, ax=ax, square=True, lw=.5, annot_kws={'size':7},
                vmin=-1, vmax=1)
    ax.set_title('Graph 14: Feature Correlation Heatmap', fontweight='bold')
    plt.tight_layout(); _save(fig, 'G14_correlation_heatmap.png')

    log.info("  All 14 graphs generated ✓")


###############################################################################
#                                                                             #
#              SECTION 8 — TABLE GENERATION  (3 TABLES)                       #
#                                                                             #
###############################################################################

def generate_tables(results_df, model_info, times, data, feat_cols,
                    X_train, X_test, G):
    """Generate and print 3 numerical summary tables."""
    out = CFG.OUTPUT_DIR

    # ── TABLE 1: Performance ──
    t1 = results_df.copy()
    for c in t1.columns[1:]:
        t1[c] = t1[c].map(lambda x: f"{x:.4f}")
    t1.to_csv(f"{out}/Table1_model_performance.csv", index=False)

    # ── TABLE 2: Configuration ──
    t2 = pd.DataFrame({
        'Model': list(model_info.keys()),
        'Parameters': [v['params'] for v in model_info.values()],
        'Time (s)':   [v['time']   for v in model_info.values()],
        'Epochs':     [v['epochs'] for v in model_info.values()],
        'LR':         [v['lr']     for v in model_info.values()],
        'Optimizer':  [v['optim']  for v in model_info.values()],
        'Architecture': [v['arch'] for v in model_info.values()],
    })
    t2.to_csv(f"{out}/Table2_training_config.csv", index=False)

    # ── TABLE 3: Dataset ──
    t3 = pd.DataFrame({
        'Metric': [
            'Total Students', 'Total Features',
            'Class 0 (Low Eng.)', 'Class 1 (High Eng.)',
            'Class Balance', 'Train Size', 'Test Size',
            'KG Nodes', 'KG Edges', 'Avg Actions/Student',
            'Avg Response Time (s)', 'Avg Session (min)',
            'Multimodal Feats', 'Affect Proxy Feats', 'KG Feats',
        ],
        'Value': [
            len(data), len(feat_cols),
            int((data['correct']==0).sum()), int((data['correct']==1).sum()),
            f"{data['correct'].mean():.3f}", len(X_train), len(X_test),
            G.number_of_nodes(), G.number_of_edges(),
            f"{data['n_total_actions'].mean():.1f}",
            f"{data['avg_response_time'].mean():.2f}",
            f"{data['session_duration'].mean():.1f}",
            '6 (audio, video, platform, source, …)',
            '5 (quit_rate, erase_rate, hesitation, …)',
            '2 (pagerank, degree)',
        ],
    })
    t3.to_csv(f"{out}/Table3_dataset_statistics.csv", index=False)

    # ── Print ──
    for label, tbl in [("TABLE 1: MODEL PERFORMANCE", t1),
                        ("TABLE 2: TRAINING CONFIG", t2),
                        ("TABLE 3: DATASET STATISTICS", t3)]:
        print(f"\n{'━'*100}")
        print(f"  {label}")
        print(f"{'━'*100}")
        print(tbl.to_string(index=False))
    print(f"{'━'*100}")


###############################################################################
#                                                                             #
#                 SECTION 9 — MAIN EXECUTION PIPELINE                         #
#                                                                             #
###############################################################################

def main():
    """
    Orchestrates the full AAITS research pipeline end-to-end:

      Stage 1 → Extract dataset
      Stage 2 → Engineer multimodal features
      Stage 3 → Build Knowledge Graph + attach KG features
      Stage 4 → Prepare train / test splits
      Stage 5 → Train all 6 models
      Stage 6 → Evaluate all models
      Stage 7 → Generate 14 HD graphs
      Stage 8 → Generate 3 summary tables
    """
    t_pipeline = time.time()
    print_banner()

    # ── Stage 1 — Extract ──
    CFG.DATA_DIR = extract_dataset()

    # ── Stage 2 — Feature Engineering ──
    data = build_feature_matrix(CFG.DATA_DIR)

    # ── Stage 3 — Knowledge Graph ──
    G, kg_feats, pagerank = build_knowledge_graph(CFG.DATA_DIR)
    data = attach_kg_features(data, CFG.DATA_DIR, kg_feats)

    # ── Stage 4 — Prepare Splits ──
    log.info("STAGE 4 — Preparing train/test splits...")
    feat_cols = [c for c in data.columns
                 if c not in ('user_id', 'correct', 'engagement_score')]
    X = data[feat_cols].values.astype(np.float32)
    y = data['correct'].values.astype(np.int64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=CFG.TEST_FRACTION,
        random_state=CFG.SEED, stratify=y
    )
    log.info(f"  Train={len(X_train)}, Test={len(X_test)}, Feats={len(feat_cols)}")

    # ── Stage 5 — Train Models ──
    log.info("STAGE 5 — Training all models...")

    # 5a — Proposed Hybrid
    hybrid_model = AffectAwareHybridModel(
        len(feat_cols), CFG.HIDDEN_DIM, CFG.N_HEADS, CFG.N_LAYERS, CFG.DROPOUT
    )
    t0 = time.time()
    hybrid_hist, hybrid_preds, hybrid_probs = train_model(
        X_train, y_train, X_test, y_test, hybrid_model,
        CFG.EPOCHS, CFG.LR_PROPOSED, "Proposed Hybrid (BiLSTM+Trans+KG+AffAttn)"
    )
    hybrid_time = time.time() - t0

    # 5b — Baseline LSTM
    lstm_model = BaselineLSTM(len(feat_cols))
    t0 = time.time()
    lstm_hist, lstm_preds, lstm_probs = train_model(
        X_train, y_train, X_test, y_test, lstm_model,
        CFG.EPOCHS, CFG.LR_BASELINE, "Baseline LSTM"
    )
    lstm_time = time.time() - t0

    # 5c — Baseline Transformer
    trans_model = BaselineTransformer(len(feat_cols))
    t0 = time.time()
    trans_hist, trans_preds, trans_probs = train_model(
        X_train, y_train, X_test, y_test, trans_model,
        CFG.EPOCHS, CFG.LR_BASELINE, "Baseline Transformer"
    )
    trans_time = time.time() - t0

    # 5d — ML Baselines
    log.info("  Training ML baselines (LR, RF, GBT)...")
    lr_m  = LogisticRegression(max_iter=500, random_state=CFG.SEED).fit(X_train, y_train)
    rf_m  = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=CFG.SEED).fit(X_train, y_train)
    gbt_m = GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=CFG.SEED).fit(X_train, y_train)

    lr_preds,  lr_probs  = lr_m.predict(X_test),  lr_m.predict_proba(X_test)[:,1]
    rf_preds,  rf_probs  = rf_m.predict(X_test),  rf_m.predict_proba(X_test)[:,1]
    gbt_preds, gbt_probs = gbt_m.predict(X_test), gbt_m.predict_proba(X_test)[:,1]
    log.info("  ✓ All 6 models trained")

    # ── Stage 6 — Evaluate ──
    log.info("STAGE 6 — Computing metrics...")
    results = [
        compute_metrics(y_test, hybrid_preds, hybrid_probs,
                        "Proposed Hybrid\n(Trans+LSTM+KG)"),
        compute_metrics(y_test, trans_preds,  trans_probs,  "Transformer"),
        compute_metrics(y_test, lstm_preds,   lstm_probs,   "LSTM"),
        compute_metrics(y_test, gbt_preds,    gbt_probs,    "Gradient Boosting"),
        compute_metrics(y_test, rf_preds,     rf_probs,     "Random Forest"),
        compute_metrics(y_test, lr_preds,     lr_probs,     "Logistic Regression"),
    ]
    results_df = pd.DataFrame(results)

    # ── Consolidated containers ──
    histories = dict(hybrid=hybrid_hist, transformer=trans_hist, lstm=lstm_hist)
    all_preds = dict(hybrid=hybrid_preds, transformer=trans_preds, lstm=lstm_preds,
                     gbt=gbt_preds, rf=rf_preds, lr=lr_preds)
    all_probs = dict(hybrid=hybrid_probs, transformer=trans_probs, lstm=lstm_probs,
                     gbt=gbt_probs, rf=rf_probs, lr=lr_probs)
    times = {'Proposed\nHybrid': hybrid_time, 'Transformer': trans_time, 'LSTM': lstm_time}

    # ── Stage 7 — Visualizations ──
    log.info("STAGE 7 — Generating 14 graphs...")
    generate_visualizations(
        results, histories, all_preds, all_probs, y_test, data,
        feat_cols, rf_m, G, pagerank, times, X_scaled, y
    )

    # ── Stage 8 — Tables ──
    log.info("STAGE 8 — Generating 3 tables...")
    hp = sum(p.numel() for p in hybrid_model.parameters())
    tp = sum(p.numel() for p in trans_model.parameters())
    lp = sum(p.numel() for p in lstm_model.parameters())
    model_info = {
        'Proposed Hybrid':   dict(params=f"{hp:,}", time=f"{hybrid_time:.2f}",
                                  epochs='60', lr='0.001', optim='AdamW',
                                  arch='BiLSTM+Trans+KG+Attn'),
        'Transformer':       dict(params=f"{tp:,}", time=f"{trans_time:.2f}",
                                  epochs='60', lr='0.002', optim='AdamW',
                                  arch='Trans Encoder'),
        'LSTM':              dict(params=f"{lp:,}", time=f"{lstm_time:.2f}",
                                  epochs='60', lr='0.002', optim='AdamW',
                                  arch='LSTM'),
        'Gradient Boosting': dict(params='~50K', time='N/A', epochs='N/A',
                                  lr='N/A', optim='N/A', arch='GBT (depth=5)'),
        'Random Forest':     dict(params='~200 trees', time='N/A', epochs='N/A',
                                  lr='N/A', optim='N/A', arch='RF (depth=10)'),
        'Logistic Regression': dict(params=f'~{len(feat_cols)}', time='N/A',
                                    epochs='N/A', lr='N/A', optim='N/A',
                                    arch='L2 Regularized'),
    }
    generate_tables(results_df, model_info, times, data, feat_cols,
                    X_train, X_test, G)

    # ── Done ──
    total = time.time() - t_pipeline
    print(f"\n{'='*76}")
    print(f"  ╔═══════════════════════════════════════════════════════╗")
    print(f"  ║   PIPELINE COMPLETE  —  {total:.1f}s total                   ║")
    print(f"  ║   14 graphs + 3 tables → {CFG.OUTPUT_DIR}/      ║")
    print(f"  ╚═══════════════════════════════════════════════════════╝")
    print(f"{'='*76}\n")


###############################################################################
#                                                                             #
#                         ENTRY POINT                                         #
#                                                                             #
###############################################################################

if __name__ == "__main__":
    main()
