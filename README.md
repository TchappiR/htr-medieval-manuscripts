# htr-medieval-manuscripts-2026

**Traitement automatique de manuscrits anciens** — Computer Vision & HTR  
Master Data/IA — Module « Vision par ordinateur » — HETIC 2026  
Projet développé dans le cadre du module MD5.

---

## Présentation

Ce dépôt contient le pipeline complet de traitement HTR (Handwritten Text Recognition)
pour la transcription automatique de manuscrits médiévaux en vieux/moyen français (XIe–XVIIe s.).

**Pipeline :**
1. Constitution et nettoyage du corpus (CREMMA Médiéval, CATMuS, HTR-United)
2. Prétraitement des images (deskewing, CLAHE, binarisation Sauvola)
3. Segmentation de page (Kraken BLLA, polygones PAGE XML)
4. Fine-tuning TrOCR avec LoRA
5. Évaluation (CER, WER, bootstrap IC) et export JSON

---

## Organisation de l'équipe

| Membre | Rôle |
|--------|------|
| À renseigner | Responsable technique (merge requests, revue de code) |
| À renseigner | Responsable documentation (article, README) |
| À renseigner | Responsable expérimentation (journal, métriques) |
| À renseigner | Responsable données (licences, data contract) |

---

## Reproduire les résultats

### Prérequis

- Python 3.10+
- GPU recommandé (CUDA 11.8+) pour le fine-tuning TrOCR
- ~20 Go d'espace disque (corpus + modèles)

### Installation

```bash
git clone https://github.com/votre-org/htr-medieval-manuscripts-2026
cd htr-medieval-manuscripts-2026
python -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

### Étape 1 — Télécharger le corpus

```bash
python -m src.utils.corpus \
  --sources catmus-medieval cremma-medieval \
  --output data/corpus_split
```

Le SHA-256 du test set est enregistré dans `data/split/test_sha256.txt`.

### Étape 2 — Prétraitement

```bash
python -m src.preprocessing.preprocesseur \
  --input data/corpus_split/train \
  --output data/preprocessed/train
```

### Étape 3 — Segmentation

```bash
python -m src.segmentation.segmenteur \
  --input data/preprocessed \
  --output segmentations/
```

### Étape 4 — Fine-tuning TrOCR

```bash
python -m src.htr.entraineur \
  --train data/corpus_split/train \
  --val data/corpus_split/val \
  --lora_r 8 \
  --epochs 30 \
  --output checkpoints/trocr_lora
```

### Étape 5 — Évaluation (test scellé, une seule fois)

```bash
python -m src.evaluation.evaluateur \
  --modele checkpoints/trocr_lora/meilleur_modele \
  --test data/corpus_split/test \
  --output dataset_nlp/corpus.json
```

### Lancer les tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Structure du dépôt

```
htr-medieval-manuscripts-2026/
├── src/
│   ├── preprocessing/     # Deskewing, CLAHE, Sauvola
│   ├── segmentation/      # Kraken BLLA, export PAGE XML
│   ├── htr/               # Fine-tuning TrOCR + LoRA
│   ├── evaluation/        # CER, WER, bootstrap, data contract
│   └── utils/             # Seeds, SHA-256, corpus, logging
├── tests/                 # Suite pytest
├── experiments/
│   └── journal.jsonl      # Historique de toutes les expériences
├── dataset_nlp/           # JSON data contract (sortie pour Volet 2)
├── segmentations/         # Fichiers PAGE XML par page
├── configs/               # Fichiers YAML de configuration
├── CONVENTIONS_TRANSCRIPTION.md
├── DATA_SOURCES.md
├── MODEL_CARD.md
└── requirements.txt
```

---

## Résultats

| Métrique | Valeur | Seuil validation | Seuil excellence |
|----------|--------|-----------------|-----------------|
| CER global | — | < 15 % | < 8 % |
| WER global | — | < 25 % | < 15 % |
| IoU segmentation | — | > 0.75 | > 0.85 |
| Taux needs_review | — | < 30 % | < 20 % |

*À compléter après évaluation sur le test scellé.*

---

## Licence

Code : MIT  
Données : voir `DATA_SOURCES.md` — toutes les sources sont sous licence CC-BY ou domaine public.
