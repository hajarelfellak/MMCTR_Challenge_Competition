# MMCTR Challenge Competition

## Sequential Recommendation and Click-Through Rate Prediction

**Author:** Hajar El Fellak

This project presents a two-stage deep learning approach for the MicroLens MMCTR recommendation challenge.

The proposed solution combines sequential contrastive pre-training, target-aware attention and ensemble learning to improve CTR prediction.

## 1. Project Architecture

The proposed architecture consists of two main tasks.

### Task 1 – Sequential Contrastive Pre-training

Learning enhanced item representations from user interaction sequences.

- Original item embeddings (128D).
- Learnable item ID embeddings.
- Recency-weighted user encoder.
- Contrastive learning with InfoNCE loss.
- In-batch negative sampling.

### Task 2 – DIN-based CTR Prediction

Predicting the probability of interaction between a user and a target item.

- Fusion of original and learned embeddings.
- Combined embedding dimension: 256D.
- Target-aware attention mechanism.
- User interest representation.
- Likes and views auxiliary features.
- Multi-layer perceptron (MLP).
- Binary Cross-Entropy loss.

### Ensemble Learning

Three models trained with different random seeds:

- Seed 42
- Seed 43
- Seed 44

Final predictions are generated using rank-based averaging.

## 2. Experimental Results

| Model | Validation AUC |
|---|---:|
| Seed 42 | 0.80390 |
| Seed 43 | 0.80430 |
| Seed 44 | 0.80444 |
| **Ensemble** | **0.80628** |

**Final Validation AUC: 0.80628**

## 3. Dataset

The project uses the MicroLens MMCTR competition dataset.

Main files:
- train.parquet
- valid.parquet
- test_unlabeled.parquet
- item_info.parquet

The dataset is not included in this repository.

## 4. Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- PyArrow
- Deep Learning
- Contrastive Learning
- Attention Mechanisms

## 5. Training Configuration

| Parameter | Value |
|---|---:|
| Sequence length | 64 |
| Batch size | 4096 |
| Pre-training epochs | 10 |
| CTR training epochs | 14 |
| Original embedding dimension | 128 |
| Final embedding dimension | 256 |
| Number of seeds | 3 |

## 6. Author

**Hajar El Fellak**

Master's Student – Machine Learning Avancé et Intelligence Multimédia (MLAIM)

Interests: Machine Learning, Deep Learning, Data Science and Recommender Systems.

## Résultats — EXP12 Ensemble

- **Métrique :** Validation AUC (`valid AUC`)
- **Dataset split :** Train `6,155,540` | Valid `340,220` | Test `343,025`
- **Pré-entraînement (Task 1) :** 10 époques sur `6,155,540` séquences (`loss` finale : `4.4978`), embeddings finaux de forme `(91718, 256)` sur `cuda`.
- **Soumission générée :** `/kaggle/working/exp12/prediction.zip` (`EXP12_seul`, `valid AUC` : `0.80589`)

| Modèle / Seed | Meilleur Valid AUC |
| :--- | :---: |
| Task 2 — Seed `42` | `0.80345` |
| Task 2 — Seed `43` | `0.80385` |
| Task 2 — Seed `44` | `0.80372` |
| **EXP12 Ensemble** | **`0.80589`** |
