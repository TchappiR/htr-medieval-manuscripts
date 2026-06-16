# Sources des données

Toutes les sources utilisées pour l'entraînement sont sous licence libre.

## Corpus d'entraînement

| Source | Identifiant HuggingFace | Licence | Description |
|--------|------------------------|---------|-------------|
| CATMuS Medieval | `CATMuS/medieval` | CC-BY-4.0 | 200 manuscrits VIIIe–XVIIe, 160k lignes, 5M caractères |
| CREMMA Médiéval | `HTR-United/cremma-medieval` | CC-BY-4.0 | 15 manuscrits XIIIe–XVe, vieux français |
| GalliCorpora | `HTR-United/gallicorpora` | CC-BY-4.0 | Manuscrits BnF Gallica |

## Modèles pré-entraînés

| Modèle | Source | Licence | Usage |
|--------|--------|---------|-------|
| TrOCR-base-handwritten | `microsoft/trocr-base-handwritten` | MIT | Base fine-tuning |
| Kraken BLLA | HTR-United | Apache-2.0 | Segmentation lignes |
| SAM (Meta) | `facebook/sam-vit-base` | Apache-2.0 | Segmentation layout (optionnel) |

## Attribution

Toutes les images provenant de Gallica (BnF) sont dans le domaine public
ou sous licence ouverte conformément à la politique de la BnF.

Les transcriptions CREMMA ont été produites par le consortium CREMMA
(Université Paris-Sorbonne, EPHE, CNRS) avec eScriptorium/Kraken.

CATMuS a été produit par une collaboration entre CREMMA, GalliCorpora,
HTRomance et DEEDS (2023–2024).
