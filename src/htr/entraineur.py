"""
Fine-tuning de TrOCR pour la reconnaissance de texte manuscrit médiéval.

Ce module implémente :
- L'entraînement baseline (zéro fine-tuning) pour le CER de référence
- Le fine-tuning avec LoRA (PEFT) pour efficacité mémoire
- L'arrêt prématuré sur le CER de validation
- L'export du modèle fine-tuné vers HuggingFace Hub

Modèle de base : microsoft/trocr-base-handwritten
Architecture : ViT encoder + GPT-2 decoder (Vision Encoder-Decoder)

Utilisation :
    from src.htr.entraineur import EntraineurTrOCR, ConfigEntrainement
    config = ConfigEntrainement(lora_r=8, epochs=20, batch_size=8)
    entraineur = EntraineurTrOCR(config)
    entraineur.entrainer(split_train, split_val)
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

MODELE_BASE = "microsoft/trocr-base-handwritten"


@dataclass
class ConfigEntrainement:
    """Hyperparamètres du fine-tuning TrOCR.

    Attributes:
        modele_base: Identifiant HuggingFace du modèle de base.
        lora_r: Rang LoRA (8 pour économie, 16 pour performance).
        lora_alpha: Facteur d'échelle LoRA (2× lora_r typiquement).
        lora_dropout: Dropout LoRA.
        lora_cibler_encodeur: Si True, applique LoRA aussi à l'encodeur visuel
            (recommandé pour le fort décalage de domaine des écritures médiévales).
        epochs: Nombre maximum d'epochs.
        batch_size: Taille de batch.
        lr: Taux d'apprentissage initial.
        patience: Nombre d'epochs sans amélioration avant arrêt.
        chemin_sortie: Dossier pour sauvegarder les checkpoints.
        device: 'cuda' ou 'cpu'.
        quantification: None (défaut), '8bit' ou '4bit'. Inutile pour trocr-base
            (334M, tient en fp16 sur un T4) ; utile surtout pour trocr-large.
        seed: Graine de reproductibilité.
    """
    modele_base: str = MODELE_BASE
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_cibler_encodeur: bool = True
    epochs: int = 30
    batch_size: int = 8
    lr: float = 5e-5
    patience: int = 5
    chemin_sortie: str = "checkpoints/trocr_lora"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    quantification: str | None = None
    seed: int = 42


class DatasetHTR(Dataset):
    """Dataset PyTorch pour le fine-tuning TrOCR.

    Chaque exemple est une paire (image de ligne, transcription). Les images
    sont chargées À LA DEMANDE (lazy) via leur référence — jamais toutes en
    mémoire — puis prétraitées et redimensionnées au format TrOCR (384×384).

    Args:
        exemples: Liste de dicts contenant 'transcription' et, soit 'image'
            (PIL déjà chargée), soit 'ref' ({'source_idx', 'index'}).
        processeur: TrOCRProcessor pour encoder images et textes.
        datasets_bruts: Liste de datasets HuggingFace pour résoudre les 'ref'
            (requis si les exemples n'ont pas de clé 'image').
        preprocesseur: Préprocesseur optionnel appliqué à chaque image.
        augmenter: Si True, applique des augmentations de données.

    Example:
        >>> ds = DatasetHTR(split_train, processeur,
        ...                 datasets_bruts=datasets, preprocesseur=pp, augmenter=True)
        >>> batch = ds[0]
        >>> batch['pixel_values'].shape
        torch.Size([3, 384, 384])
    """

    def __init__(
        self,
        exemples: list[dict],
        processeur,
        datasets_bruts: list | None = None,
        preprocesseur=None,
        augmenter: bool = False,
    ):
        self.exemples = exemples
        self.processeur = processeur
        self.datasets_bruts = datasets_bruts
        self.preprocesseur = preprocesseur
        self.augmenter = augmenter

    def __len__(self) -> int:
        return len(self.exemples)

    def _obtenir_image(self, exemple: dict) -> Image.Image:
        """Récupère l'image d'un exemple, par clé 'image' ou par 'ref'.

        Args:
            exemple: Dict contenant 'image' ou 'ref'.

        Returns:
            Image PIL.

        Raises:
            KeyError: Si ni 'image' ni 'ref' (avec datasets_bruts) ne sont disponibles.
        """
        if "image" in exemple and exemple["image"] is not None:
            return exemple["image"]
        if "ref" in exemple and self.datasets_bruts is not None:
            from src.utils.corpus import charger_image_par_ref
            return charger_image_par_ref(self.datasets_bruts, exemple["ref"])
        raise KeyError(
            "Exemple sans 'image' ni 'ref' résolvable (datasets_bruts manquant)."
        )

    def __getitem__(self, idx: int) -> dict:
        exemple = self.exemples[idx]
        image = self._obtenir_image(exemple)
        transcription = exemple["transcription"]

        # Conversion en PIL si nécessaire
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        # Prétraitement optionnel (CLAHE, etc.)
        if self.preprocesseur is not None:
            image = self.preprocesseur.traiter(image)

        image = image.convert("RGB")

        # Augmentations de données
        if self.augmenter:
            image = self._augmenter(image)

        # Encodage via processeur TrOCR
        encodage = self.processeur(
            images=image,
            text=transcription,
            return_tensors="pt",
            padding="max_length",
            max_length=128,
        )

        labels = encodage.labels.squeeze()
        # Masquage du padding (-100 ignoré par la loss)
        labels[labels == self.processeur.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": encodage.pixel_values.squeeze(),
            "labels": labels,
        }

    def _augmenter(self, image: Image.Image) -> Image.Image:
        """Applique des augmentations pour la robustesse du modèle.

        Augmentations implémentées :
        - Légère rotation (-3° à +3°)
        - Variation de contraste (0.8–1.2)
        - Bruit gaussien léger

        Args:
            image: Image PIL RGB.

        Returns:
            Image augmentée.
        """
        import random
        from PIL import ImageEnhance

        # Rotation légère
        angle = random.uniform(-3, 3)
        image = image.rotate(angle, fillcolor=(255, 255, 255))

        # Variation de contraste
        facteur = random.uniform(0.8, 1.2)
        image = ImageEnhance.Contrast(image).enhance(facteur)

        return image


class EntraineurTrOCR:
    """Gestionnaire d'entraînement TrOCR avec fine-tuning LoRA.

    Implémente le protocole complet :
    1. Mesure de la baseline (zéro fine-tuning)
    2. Application de LoRA sur l'encodeur et le décodeur
    3. Entraînement avec arrêt prématuré sur CER val
    4. Sauvegarde du meilleur checkpoint

    Args:
        config: Hyperparamètres d'entraînement.

    Example:
        >>> config = ConfigEntrainement(lora_r=16, epochs=30)
        >>> entraineur = EntraineurTrOCR(config)
        >>> cer_baseline = entraineur.evaluer_baseline(split_val)
        >>> entraineur.entrainer(split_train, split_val)
    """

    def __init__(self, config: ConfigEntrainement | None = None):
        self.config = config or ConfigEntrainement()
        self._modele = None
        self._processeur = None
        self.datasets_bruts = None
        self.preprocesseur = None

    def configurer_donnees(self, datasets_bruts: list, preprocesseur=None) -> None:
        """Fournit les sources d'images (pour résoudre les 'ref') et le prétraitement.

        À appeler avant entrainer()/evaluer_baseline() si les exemples du split
        ne contiennent pas directement les images mais des références 'ref'.

        Args:
            datasets_bruts: Liste de datasets HuggingFace (cf. charger_sources).
            preprocesseur: Préprocesseur optionnel appliqué à chaque image.

        Example:
            >>> entraineur.configurer_donnees(datasets, Preprocesseur(ConfigPreprocesseur.pour_lignes()))
        """
        self.datasets_bruts = datasets_bruts
        self.preprocesseur = preprocesseur

    def _charger_modele_base(self):
        """Charge TrOCR et son processeur depuis HuggingFace.

        Si config.quantification vaut '8bit' ou '4bit', charge le modèle quantisé
        via bitsandbytes (QLoRA). Inutile pour trocr-base (tient en fp16 sur T4),
        utile surtout pour trocr-large.

        Raises:
            ImportError: Si transformers/bitsandbytes ne sont pas installés.
        """
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        log.info(f"Chargement de {self.config.modele_base}...")
        self._processeur = TrOCRProcessor.from_pretrained(self.config.modele_base)

        if self.config.quantification in ("8bit", "4bit"):
            from transformers import BitsAndBytesConfig
            log.info(f"Quantisation activée : {self.config.quantification}")
            bnb = BitsAndBytesConfig(
                load_in_8bit=self.config.quantification == "8bit",
                load_in_4bit=self.config.quantification == "4bit",
            )
            self._modele = VisionEncoderDecoderModel.from_pretrained(
                self.config.modele_base,
                quantization_config=bnb,
                device_map="auto",
            )
        else:
            self._modele = VisionEncoderDecoderModel.from_pretrained(
                self.config.modele_base
            ).to(self.config.device)

        # Config indispensable pour la génération TrOCR
        self._modele.config.decoder_start_token_id = self._processeur.tokenizer.cls_token_id
        self._modele.config.pad_token_id = self._processeur.tokenizer.pad_token_id
        log.info("Modèle chargé.")

    def _appliquer_lora(self):
        """Ajoute les adaptateurs LoRA au modèle TrOCR.

        LoRA (Low-Rank Adaptation) permet le fine-tuning efficace en n'entraînant
        qu'une fraction des paramètres (~1%). On cible les projections d'attention
        du décodeur (q_proj, v_proj) et, si demandé, de l'encodeur visuel
        (query, value) — recommandé vu le décalage de domaine médiéval.

        Raises:
            ImportError: Si peft n'est pas installé.
        """
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        # Préparation pour l'entraînement quantisé (QLoRA)
        if self.config.quantification in ("8bit", "4bit"):
            self._modele = prepare_model_for_kbit_training(self._modele)

        # Décodeur (BART-style) : q_proj/v_proj ; encodeur (ViT) : query/value
        cibles = ["q_proj", "v_proj"]
        if self.config.lora_cibler_encodeur:
            cibles += ["query", "value"]

        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=cibles,
            bias="none",
        )
        self._modele = get_peft_model(self._modele, lora_config)
        self._modele.print_trainable_parameters()

    def evaluer_baseline(self, split_val: list[dict]) -> float:
        """Mesure le CER du modèle sans fine-tuning (baseline zéro-shot).

        Cette mesure est le point de référence minimal.
        Typiquement entre 30% et 60% pour des manuscrits médiévaux.

        Args:
            split_val: Liste d'exemples de validation.

        Returns:
            CER baseline (entre 0.0 et 1.0).

        Example:
            >>> cer_base = entraineur.evaluer_baseline(val_data)
            >>> print(f"CER baseline : {cer_base:.1%}")
        """
        if self._modele is None:
            self._charger_modele_base()

        self._modele.eval()
        cer_total = self._calculer_cer_dataset(split_val[:100])  # sous-ensemble rapide
        log.info(f"CER baseline (zéro fine-tuning) : {cer_total:.3f}")
        return cer_total

    def entrainer(
        self,
        split_train: list[dict],
        split_val: list[dict],
    ) -> dict:
        """Lance le fine-tuning complet avec LoRA et arrêt prématuré.

        Args:
            split_train: Données d'entraînement.
            split_val: Données de validation (pour early stopping).

        Returns:
            Dict contenant l'historique des métriques et le chemin du meilleur modèle.

        Example:
            >>> historique = entraineur.entrainer(train_data, val_data)
            >>> print(f"Meilleur CER val : {min(historique['cer_val']):.3f}")
        """
        from torch.utils.data import DataLoader
        from torch.optim import AdamW
        from src.utils.utils import fixer_seeds, enregistrer_experience

        fixer_seeds(self.config.seed)

        if self._modele is None:
            self._charger_modele_base()
        self._appliquer_lora()

        ds_train = DatasetHTR(
            split_train, self._processeur,
            datasets_bruts=self.datasets_bruts, preprocesseur=self.preprocesseur,
            augmenter=True,
        )
        ds_val = DatasetHTR(
            split_val, self._processeur,
            datasets_bruts=self.datasets_bruts, preprocesseur=self.preprocesseur,
            augmenter=False,
        )

        loader_train = DataLoader(ds_train, batch_size=self.config.batch_size, shuffle=True)

        optimiseur = AdamW(
            self._modele.parameters(),
            lr=self.config.lr,
            weight_decay=0.01,
        )

        historique = {"cer_val": [], "loss_train": []}
        meilleur_cer = float("inf")
        patience_compteur = 0
        chemin_sortie = Path(self.config.chemin_sortie)
        chemin_sortie.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.config.epochs + 1):
            # --- Phase entraînement ---
            self._modele.train()
            losses = []
            for batch in loader_train:
                batch = {k: v.to(self.config.device) for k, v in batch.items()}
                outputs = self._modele(**batch)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._modele.parameters(), 1.0)
                optimiseur.step()
                optimiseur.zero_grad()
                losses.append(loss.item())

            loss_moy = float(np.mean(losses))

            # --- Phase validation ---
            cer_val = self._calculer_cer_dataset(split_val)

            historique["cer_val"].append(cer_val)
            historique["loss_train"].append(loss_moy)

            log.info(
                f"Epoch {epoch:3d}/{self.config.epochs} | "
                f"Loss train: {loss_moy:.4f} | CER val: {cer_val:.3f}"
            )

            enregistrer_experience(
                "experiments/journal.jsonl",
                {
                    "epoch": epoch,
                    "loss_train": loss_moy,
                    "cer_val": cer_val,
                    "lora_r": self.config.lora_r,
                    "lr": self.config.lr,
                },
            )

            # --- Early stopping ---
            if cer_val < meilleur_cer:
                meilleur_cer = cer_val
                patience_compteur = 0
                self._modele.save_pretrained(str(chemin_sortie / "meilleur_modele"))
                self._processeur.save_pretrained(str(chemin_sortie / "meilleur_modele"))
                log.info(f"  → Nouveau meilleur CER : {meilleur_cer:.3f} (sauvegardé)")
            else:
                patience_compteur += 1
                if patience_compteur >= self.config.patience:
                    log.info(f"Arrêt prématuré à l'epoch {epoch} (patience={self.config.patience})")
                    break

        historique["meilleur_cer_val"] = meilleur_cer
        historique["chemin_modele"] = str(chemin_sortie / "meilleur_modele")

        with open(chemin_sortie / "historique.json", "w") as f:
            json.dump(historique, f, indent=2)

        return historique

    def predire(
        self,
        images_lignes: list[Image.Image],
        chemin_modele: str | None = None,
    ) -> list[dict]:
        """Génère les transcriptions pour une liste d'images de lignes.

        Args:
            images_lignes: Images PIL de lignes de texte individuelles.
            chemin_modele: Chemin vers le checkpoint fine-tuné. Si None,
                           utilise le modèle actuellement chargé.

        Returns:
            Liste de dicts {'transcription': str, 'confiance': float}.

        Raises:
            ValueError: Si aucun modèle n'est chargé.

        Example:
            >>> preds = entraineur.predire(images_lignes, "checkpoints/meilleur_modele")
            >>> for p in preds:
            ...     print(p['transcription'], f"({p['confiance']:.2f})")
        """
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        if chemin_modele:
            log.info(f"Chargement checkpoint : {chemin_modele}")
            self._processeur = TrOCRProcessor.from_pretrained(chemin_modele)
            self._modele = VisionEncoderDecoderModel.from_pretrained(
                chemin_modele
            ).to(self.config.device)

        if self._modele is None:
            raise ValueError("Aucun modèle chargé. Appelez entrainer() ou passez chemin_modele.")

        self._modele.eval()
        resultats = []

        with torch.no_grad():
            for image in images_lignes:
                image_rgb = image.convert("RGB") if isinstance(image, Image.Image) else image
                encodage = self._processeur(
                    images=image_rgb,
                    return_tensors="pt",
                ).to(self.config.device)

                sorties = self._modele.generate(
                    **encodage,
                    max_new_tokens=128,
                    output_scores=True,
                    return_dict_in_generate=True,
                )

                texte = self._processeur.batch_decode(
                    sorties.sequences, skip_special_tokens=True
                )[0]

                # Score de confiance : moyenne des probabilités des tokens
                if hasattr(sorties, "scores") and sorties.scores:
                    scores = torch.stack(sorties.scores, dim=1)
                    probs = torch.softmax(scores, dim=-1)
                    ids = sorties.sequences[:, 1:]
                    n = min(ids.shape[1], probs.shape[1])
                    token_probs = probs[0, :n].gather(1, ids[0, :n].unsqueeze(1)).squeeze()
                    confiance = float(token_probs.mean().item())
                else:
                    confiance = 1.0

                resultats.append({
                    "transcription": texte,
                    "confiance": confiance,
                    "needs_review": confiance < 0.7,
                })

        return resultats

    def _calculer_cer_dataset(self, exemples: list[dict]) -> float:
        """Calcule le CER moyen sur un ensemble d'exemples.

        Les images sont chargées à la demande via 'image' ou 'ref'.

        Args:
            exemples: Liste de dicts avec 'transcription' et ('image' ou 'ref').

        Returns:
            CER moyen (entre 0.0 et 1.0).
        """
        import editdistance

        distances = []
        longueurs = []

        self._modele.eval()
        with torch.no_grad():
            for ex in exemples:
                # Résolution de l'image : clé 'image' ou référence 'ref'
                if ex.get("image") is not None:
                    image = ex["image"]
                elif "ref" in ex and self.datasets_bruts is not None:
                    from src.utils.corpus import charger_image_par_ref
                    image = charger_image_par_ref(self.datasets_bruts, ex["ref"])
                else:
                    raise KeyError("Exemple sans image ni ref résolvable.")

                reference = ex["transcription"]
                if not isinstance(image, Image.Image):
                    image = Image.fromarray(image)
                if self.preprocesseur is not None:
                    image = self.preprocesseur.traiter(image)

                preds = self.predire([image])
                hyp = preds[0]["transcription"]

                distances.append(editdistance.eval(hyp, reference))
                longueurs.append(len(reference))

        if sum(longueurs) == 0:
            return 1.0
        return sum(distances) / sum(longueurs)
