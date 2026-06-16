"""
Utilitaires globaux : seeds, logging, hachage SHA-256.

Toutes les sources d'aléatoire doivent être fixées via fixer_seeds()
en début de chaque script pour garantir la reproductibilité.
"""

import hashlib
import json
import logging
import os
import random
from pathlib import Path

import numpy as np


def fixer_seeds(seed: int = 42) -> None:
    """Fixe toutes les sources d'aléatoire du projet.

    Args:
        seed: Graine à utiliser pour tous les générateurs. Défaut : 42.

    Example:
        >>> fixer_seeds(42)
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    logging.getLogger(__name__).info(f"Seeds fixées à {seed}")


def sha256_fichier(chemin: str | Path) -> str:
    """Calcule le hachage SHA-256 d'un fichier.

    Args:
        chemin: Chemin vers le fichier à hacher.

    Returns:
        Chaîne hexadécimale du hachage SHA-256.

    Raises:
        FileNotFoundError: Si le fichier n'existe pas.

    Example:
        >>> sha256_fichier("data/test_set.json")
        'a3f2...'
    """
    chemin = Path(chemin)
    if not chemin.exists():
        raise FileNotFoundError(f"Fichier introuvable : {chemin}")
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(8192), b""):
            h.update(bloc)
    return h.hexdigest()


def configurer_logging(niveau: str = "INFO") -> logging.Logger:
    """Configure et retourne le logger du projet.

    Args:
        niveau: Niveau de log ('DEBUG', 'INFO', 'WARNING', 'ERROR').

    Returns:
        Logger configuré avec format horodaté.

    Example:
        >>> log = configurer_logging("DEBUG")
        >>> log.info("Pipeline démarré")
    """
    logging.basicConfig(
        level=getattr(logging, niveau.upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("htr")


def enregistrer_experience(
    chemin_journal: str | Path,
    donnees: dict,
) -> None:
    """Ajoute une entrée au journal d'expériences JSONL.

    Args:
        chemin_journal: Chemin vers le fichier experiments/journal.jsonl.
        donnees: Dictionnaire contenant hyperparamètres, métriques, etc.

    Example:
        >>> enregistrer_experience(
        ...     "experiments/journal.jsonl",
        ...     {"modele": "trocr", "cer_val": 0.12, "epochs": 10}
        ... )
    """
    chemin_journal = Path(chemin_journal)
    chemin_journal.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin_journal, "a", encoding="utf-8") as f:
        f.write(json.dumps(donnees, ensure_ascii=False) + "\n")
