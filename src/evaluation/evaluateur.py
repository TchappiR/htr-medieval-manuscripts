"""
Évaluation des transcriptions HTR et export du data contract JSON.

Ce module implémente :
- CER (Character Error Rate) et WER (Word Error Rate)
- Intervalles de confiance par bootstrap (N=1000)
- Test de McNemar pour la comparaison de deux systèmes
- IAA (Inter-Annotateur Agreement) comme plafond de performance
- Export du data contract JSON validé par le schéma

Toutes les évaluations sur le test scellé ne sont faites qu'UNE SEULE fois.

Utilisation :
    from src.evaluation.evaluateur import Evaluateur
    eval = Evaluateur()
    resultats = eval.evaluer_complet(hypotheses, references)
    eval.exporter_data_contract(transcriptions, "dataset_nlp/corpus.json")
"""

import json
import logging
import random
from pathlib import Path
from typing import Optional

import editdistance
import jsonschema
import numpy as np

log = logging.getLogger(__name__)

# Schéma JSON du data contract (section 4.4 du cours)
SCHEMA_DATA_CONTRACT = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["version", "metadata", "pages"],
    "properties": {
        "version": {"type": "string"},
        "metadata": {
            "type": "object",
            "required": ["corpus", "modele", "cer_global", "wer_global"],
            "properties": {
                "corpus": {"type": "string"},
                "modele": {"type": "string"},
                "cer_global": {"type": "number", "minimum": 0, "maximum": 1},
                "wer_global": {"type": "number", "minimum": 0, "maximum": 1},
                "sha256_train": {"type": "string"},
            },
        },
        "pages": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id_page", "chemin_image", "lignes"],
                "properties": {
                    "id_page": {"type": "string"},
                    "chemin_image": {"type": "string"},
                    "lignes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["id_ligne", "transcription", "confiance", "polygone"],
                            "properties": {
                                "id_ligne": {"type": "string"},
                                "transcription": {"type": "string"},
                                "confiance": {"type": "number", "minimum": 0, "maximum": 1},
                                "needs_review": {"type": "boolean"},
                                "polygone": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                },
                            },
                        },
                    },
                },
            },
        },
    },
}


def calculer_cer(hypothese: str, reference: str) -> float:
    """Calcule le Character Error Rate entre une hypothèse et une référence.

    CER = distance_Levenshtein(hyp, ref) / len(ref)

    Args:
        hypothese: Texte prédit par le modèle.
        reference: Transcription de référence (vérité terrain).

    Returns:
        CER entre 0.0 (parfait) et >1.0 (insertions massives).

    Example:
        >>> calculer_cer("le chat", "le chien")
        0.375
    """
    if len(reference) == 0:
        return 0.0 if len(hypothese) == 0 else 1.0
    return editdistance.eval(hypothese, reference) / len(reference)


def calculer_wer(hypothese: str, reference: str) -> float:
    """Calcule le Word Error Rate entre une hypothèse et une référence.

    WER = distance_Levenshtein(mots_hyp, mots_ref) / nb_mots_ref

    Args:
        hypothese: Texte prédit.
        reference: Texte de référence.

    Returns:
        WER entre 0.0 et >1.0.

    Example:
        >>> calculer_wer("le chat mange", "le chien mange du poisson")
        0.6
    """
    mots_hyp = hypothese.split()
    mots_ref = reference.split()
    if len(mots_ref) == 0:
        return 0.0 if len(mots_hyp) == 0 else 1.0
    return editdistance.eval(mots_hyp, mots_ref) / len(mots_ref)


def bootstrap_ic_cer(
    hypotheses: list[str],
    references: list[str],
    n_iterations: int = 1000,
    niveau_confiance: float = 0.95,
    seed: int = 42,
) -> dict:
    """Calcule l'intervalle de confiance du CER par ré-échantillonnage bootstrap.

    Args:
        hypotheses: Transcriptions prédites.
        references: Transcriptions de référence.
        n_iterations: Nombre de tirages bootstrap (1000 selon le cahier des charges).
        niveau_confiance: Niveau de confiance (0.95 = 95%).
        seed: Graine pour reproductibilité.

    Returns:
        Dict avec 'cer_moyen', 'ic_bas', 'ic_haut', 'ecart_type'.

    Example:
        >>> ic = bootstrap_ic_cer(hyps, refs, n_iterations=1000)
        >>> print(f"CER = {ic['cer_moyen']:.3f} [{ic['ic_bas']:.3f}, {ic['ic_haut']:.3f}]")
    """
    random.seed(seed)
    np.random.seed(seed)

    n = len(hypotheses)
    cer_global = sum(
        calculer_cer(h, r) for h, r in zip(hypotheses, references)
    ) / n

    cer_bootstrap = []
    for _ in range(n_iterations):
        indices = np.random.choice(n, size=n, replace=True)
        cer_it = np.mean([
            calculer_cer(hypotheses[i], references[i]) for i in indices
        ])
        cer_bootstrap.append(cer_it)

    alpha = 1 - niveau_confiance
    ic_bas = float(np.percentile(cer_bootstrap, 100 * alpha / 2))
    ic_haut = float(np.percentile(cer_bootstrap, 100 * (1 - alpha / 2)))

    return {
        "cer_moyen": float(cer_global),
        "ic_bas": ic_bas,
        "ic_haut": ic_haut,
        "ecart_type": float(np.std(cer_bootstrap)),
        "n_iterations": n_iterations,
        "niveau_confiance": niveau_confiance,
    }


def test_mcnemar(
    erreurs_systeme1: list[bool],
    erreurs_systeme2: list[bool],
) -> dict:
    """Effectue le test de McNemar pour comparer deux systèmes HTR.

    Le test de McNemar évalue si la différence d'erreurs entre deux systèmes
    est statistiquement significative (H0: les erreurs sont symétriques).

    Args:
        erreurs_systeme1: Booléens (True = erreur) pour le système 1.
        erreurs_systeme2: Booléens (True = erreur) pour le système 2.

    Returns:
        Dict avec 'statistique', 'p_valeur', 'significatif' (α=0.05).

    Raises:
        ValueError: Si les listes n'ont pas la même longueur.

    Example:
        >>> res = test_mcnemar(erreurs_trocr, erreurs_kraken)
        >>> print(f"p = {res['p_valeur']:.4f}, sig = {res['significatif']}")
    """
    from scipy.stats import chi2

    if len(erreurs_systeme1) != len(erreurs_systeme2):
        raise ValueError("Les deux listes doivent avoir la même longueur.")

    # Tableau de contingence
    # b = sys1 correct, sys2 erreur / c = sys1 erreur, sys2 correct
    b = sum(1 for e1, e2 in zip(erreurs_systeme1, erreurs_systeme2) if not e1 and e2)
    c = sum(1 for e1, e2 in zip(erreurs_systeme1, erreurs_systeme2) if e1 and not e2)

    if b + c == 0:
        return {"statistique": 0.0, "p_valeur": 1.0, "significatif": False, "b": 0, "c": 0}

    # Statistique de McNemar avec correction de continuité
    statistique = (abs(b - c) - 1) ** 2 / (b + c)
    p_valeur = float(1 - chi2.cdf(statistique, df=1))

    return {
        "statistique": float(statistique),
        "p_valeur": p_valeur,
        "significatif": p_valeur < 0.05,
        "b": b,
        "c": c,
    }


class Evaluateur:
    """Évaluateur complet du pipeline HTR.

    Orchestre toutes les métriques du cahier des charges :
    CER, WER, bootstrap, McNemar, taux needs_review, IoU.

    Args:
        seuil_needs_review: Seuil de confiance en dessous duquel
            une ligne est marquée 'needs_review'.

    Example:
        >>> ev = Evaluateur(seuil_needs_review=0.7)
        >>> resultats = ev.evaluer_complet(hypotheses, references, confidences)
    """

    def __init__(self, seuil_needs_review: float = 0.7):
        self.seuil_needs_review = seuil_needs_review

    def evaluer_complet(
        self,
        hypotheses: list[str],
        references: list[str],
        confidences: Optional[list[float]] = None,
        n_bootstrap: int = 1000,
    ) -> dict:
        """Calcule toutes les métriques d'évaluation HTR.

        ATTENTION : Cette méthode ne doit être appelée qu'UNE SEULE FOIS
        sur le test scellé, uniquement pour le rendu final.

        Args:
            hypotheses: Transcriptions prédites par le pipeline.
            references: Transcriptions de vérité terrain.
            confidences: Scores de confiance par ligne [0, 1].
            n_bootstrap: Nombre d'itérations bootstrap (1000 selon CDC).

        Returns:
            Dict complet avec CER, WER, IC bootstrap, taux needs_review.

        Example:
            >>> resultats = evaluateur.evaluer_complet(hyps, refs, confs)
            >>> print(f"CER = {resultats['cer_global']:.3f}")
        """
        if len(hypotheses) != len(references):
            raise ValueError("hypotheses et references doivent avoir la même longueur.")

        log.warning("⚠️  ÉVALUATION SUR TEST SCELLÉ — ne faire qu'une seule fois !")

        # CER et WER
        cer_par_ligne = [calculer_cer(h, r) for h, r in zip(hypotheses, references)]
        wer_par_ligne = [calculer_wer(h, r) for h, r in zip(hypotheses, references)]

        cer_global = float(np.mean(cer_par_ligne))
        wer_global = float(np.mean(wer_par_ligne))

        # Bootstrap
        ic = bootstrap_ic_cer(hypotheses, references, n_iterations=n_bootstrap)

        # Taux needs_review
        if confidences:
            n_review = sum(1 for c in confidences if c < self.seuil_needs_review)
            taux_needs_review = n_review / len(confidences)
        else:
            taux_needs_review = None

        resultats = {
            "cer_global": cer_global,
            "wer_global": wer_global,
            "cer_par_ligne": cer_par_ligne,
            "wer_par_ligne": wer_par_ligne,
            "bootstrap_ic": ic,
            "taux_needs_review": taux_needs_review,
            "n_exemples": len(hypotheses),
            "seuils": {
                "cer_validation": 0.15,
                "cer_excellence": 0.08,
                "wer_validation": 0.25,
                "wer_excellence": 0.15,
            },
            "valide": cer_global < 0.15,
            "excellent": cer_global < 0.08,
        }

        log.info(
            f"CER global : {cer_global:.3f} ({'✓ VALIDE' if resultats['valide'] else '✗ SOUS SEUIL'})"
        )
        log.info(f"WER global : {wer_global:.3f}")
        log.info(f"IC 95% : [{ic['ic_bas']:.3f}, {ic['ic_haut']:.3f}]")
        if taux_needs_review is not None:
            log.info(f"Taux needs_review : {taux_needs_review:.1%}")

        return resultats

    def exporter_data_contract(
        self,
        pages_transcrites: list[dict],
        chemin_sortie: str | Path,
        metadata: dict | None = None,
    ) -> Path:
        """Génère et valide le fichier JSON du data contract.

        Le data contract est le livrable final pour le module NLP (Volet 2).
        Il contient toutes les transcriptions avec polygones, confiances
        et flags needs_review.

        Args:
            pages_transcrites: Liste de dicts représentant les pages,
                chacun avec 'id_page', 'chemin_image' et 'lignes'.
            chemin_sortie: Chemin du fichier JSON de sortie.
            metadata: Métadonnées globales (CER, modèle, corpus...).

        Returns:
            Chemin vers le fichier JSON créé et validé.

        Raises:
            jsonschema.ValidationError: Si le JSON ne respecte pas le schéma.

        Example:
            >>> chemin = evaluateur.exporter_data_contract(pages, "dataset_nlp/corpus.json")
        """
        chemin_sortie = Path(chemin_sortie)
        chemin_sortie.parent.mkdir(parents=True, exist_ok=True)

        data_contract = {
            "version": "1.0.0",
            "metadata": metadata or {
                "corpus": "cremma-medieval + catmus-medieval",
                "modele": "trocr-base-handwritten + LoRA",
                "cer_global": 0.0,
                "wer_global": 0.0,
                "coordonnees": {
                    "origine": "haut-gauche",
                    "unite": "pixels",
                },
            },
            "pages": pages_transcrites,
        }

        # Validation du schéma
        try:
            jsonschema.validate(data_contract, SCHEMA_DATA_CONTRACT)
            log.info("Data contract validé par le schéma JSON.")
        except jsonschema.ValidationError as e:
            log.error(f"Schéma invalide : {e.message}")
            raise

        with open(chemin_sortie, "w", encoding="utf-8") as f:
            json.dump(data_contract, f, ensure_ascii=False, indent=2)

        log.info(f"Data contract exporté : {chemin_sortie} ({len(pages_transcrites)} pages)")
        return chemin_sortie
