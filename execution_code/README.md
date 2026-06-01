# Affect-Aware Intelligent Tutoring System (AAITS)

## Multimodal Deep Learning & Knowledge Graph-Augmented GenAI Framework

### Paper Title
> *"Affect-Aware Intelligent Tutoring Using Multimodal Deep Learning and
> Knowledge Graph-Augmented Generative AI: A Hybrid Framework for
> Personalized, Interpretable, and Bias-Resilient Adaptive Learning"*

---

### Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the EdNet-KT4 ZIP dataset at the path configured in Config class
#    Default: ./data/Table_2__-_EdNet-KT4_input_dataset.zip

# 3. Run the full pipeline
python AAITS_Full_Research_Pipeline.py
```

### Outputs Generated
- **14 High-Quality Graphs** (G01–G14) saved as PNG
- **3 Summary Tables** (Table1–Table3) saved as CSV
- All results printed to console

### Framework Architecture

```
EdNet-KT4 Dataset (903 students)
        │
        ▼
┌───────────────────────────────────────────┐
│  Phase 1: Multimodal Feature Engineering  │
│  ├── Behavioral (respond, submit, quit)   │
│  ├── Temporal (response time, duration)   │
│  ├── Affect Proxy (hesitation, erase)     │
│  └── Context (platform, source diversity) │
└────────────────┬──────────────────────────┘
                 │
        ┌────────┴────────┐
        ▼                 ▼
┌───────────────┐  ┌──────────────────┐
│ Knowledge     │  │ Feature Matrix   │
│ Graph (KG)    │  │ (26 features)    │
│ 8535 nodes    │  │ 883 students     │
│ 24264 edges   │  │                  │
└───────┬───────┘  └────────┬─────────┘
        │  PageRank/Degree  │
        └────────┬──────────┘
                 ▼
┌───────────────────────────────────────────┐
│  Phase 2: Model Training & Evaluation     │
│  ├── Proposed: BiLSTM+Trans+KG+AffAttn   │
│  ├── Baseline DL: LSTM, Transformer       │
│  └── Baseline ML: GBT, RF, LR            │
└────────────────┬──────────────────────────┘
                 ▼
┌───────────────────────────────────────────┐
│  Phase 3: Comprehensive Evaluation        │
│  ├── 14 Graphs (ROC, CM, Loss, etc.)     │
│  └── 3 Tables (Performance, Config, Data) │
└───────────────────────────────────────────┘
```

### Dataset
**EdNet-KT4** — 903 student interaction logs from a large-scale Korean
educational platform. Each CSV contains timestamped actions including
respond, submit, enter, play_audio, play_video, erase_choice, and quit.

### License
Research and educational use.
