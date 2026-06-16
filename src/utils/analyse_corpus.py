"""
Analyse de la distribution du corpus HTR.

Produit les statistiques nécessaires à la section « biais de représentation »
de l'article scientifique :
- Distribution par siècle
- Distribution par type d'écriture / source
- Longueur moyenne des lignes
- Estimation du taux d'abréviations
- Diversité des caractères

Les résultats sont exportés en JSON et en graphiques PNG.

Utilisation :
    from src.utils.analyse_corpus import AnalyseurCorpus
    an = AnalyseurCorpus()
    rapport = an.analyser(corpus)
    an.generer_graphiques(rapport, "experiments/figures/")
"""

import json
import logging
import re
from collections import Counter
from pathlib import Path

log = logging.getLogger(__name__)

# Caractères typiques d'abréviations médiévales (signes abréviatifs Unicode)
SIGNES_ABREVIATION = set("ꝑꝓꝯꝰꝱꝫ̃̄̅⁊ꝝ")


class AnalyseurCorpus:
    """Analyse statistique d'un corpus HTR pour détecter les déséquilibres.

    Example:
        >>> an = AnalyseurCorpus()
        >>> rapport = an.analyser(corpus)
        >>> print(rapport["longueur_ligne_moyenne"])
        42.3
    """

    def analyser(self, corpus: list[dict]) -> dict:
        """Calcule toutes les statistiques de distribution du corpus.

        Args:
            corpus: Liste de dicts contenant au minimum 'transcription'
                et 'source'. Peut aussi contenir 'siecle', 'type_ecriture'.

        Returns:
            Dict de statistiques avec distributions et moyennes.

        Example:
            >>> rapport = analyseur.analyser(corpus)
            >>> rapport["n_exemples"]
            45000
        """
        if not corpus:
            return {"n_exemples": 0}

        transcriptions = [ex.get("transcription", "") for ex in corpus]
        longueurs = [len(t) for t in transcriptions]
        longueurs_mots = [len(t.split()) for t in transcriptions]

        # Distribution par source
        dist_source = Counter(ex.get("source", "inconnue") for ex in corpus)

        # Distribution par siècle (si l'info est présente)
        dist_siecle = Counter(
            ex.get("siecle", "non renseigné") for ex in corpus
        )

        # Distribution par type d'écriture
        dist_ecriture = Counter(
            ex.get("type_ecriture", "non renseigné") for ex in corpus
        )

        # Taux d'abréviations : fraction de lignes contenant un signe abréviatif
        n_avec_abrev = sum(
            1 for t in transcriptions
            if any(c in SIGNES_ABREVIATION for c in t)
        )
        taux_abreviation = n_avec_abrev / len(corpus)

        # Diversité des caractères (vocabulaire)
        tous_caracteres = Counter()
        for t in transcriptions:
            tous_caracteres.update(t)

        rapport = {
            "n_exemples": len(corpus),
            "longueur_ligne_moyenne": round(sum(longueurs) / len(longueurs), 2),
            "longueur_ligne_mediane": sorted(longueurs)[len(longueurs) // 2],
            "longueur_ligne_min": min(longueurs),
            "longueur_ligne_max": max(longueurs),
            "longueur_mots_moyenne": round(sum(longueurs_mots) / len(longueurs_mots), 2),
            "distribution_source": dict(dist_source),
            "distribution_siecle": dict(dist_siecle),
            "distribution_ecriture": dict(dist_ecriture),
            "taux_abreviation": round(taux_abreviation, 4),
            "taille_vocabulaire_caracteres": len(tous_caracteres),
            "caracteres_les_plus_frequents": dict(tous_caracteres.most_common(20)),
            "lignes_tres_courtes": sum(1 for lg in longueurs if lg < 5),
        }

        log.info(
            f"Corpus analysé : {rapport['n_exemples']} lignes, "
            f"longueur moyenne {rapport['longueur_ligne_moyenne']} car., "
            f"{len(dist_source)} sources, "
            f"taux abréviation {rapport['taux_abreviation']:.1%}"
        )
        return rapport

    def detecter_desequilibres(self, rapport: dict, seuil: float = 0.5) -> list[str]:
        """Identifie les déséquilibres notables dans le corpus.

        Args:
            rapport: Rapport produit par analyser().
            seuil: Fraction au-delà de laquelle une source est « dominante ».

        Returns:
            Liste de messages d'alerte sur les déséquilibres détectés.

        Example:
            >>> alertes = analyseur.detecter_desequilibres(rapport)
            >>> for a in alertes:
            ...     print(a)
        """
        alertes = []
        n_total = rapport.get("n_exemples", 0)
        if n_total == 0:
            return ["Corpus vide."]

        dist = rapport.get("distribution_source", {})
        for source, n in dist.items():
            part = n / n_total
            if part > seuil:
                alertes.append(
                    f"⚠️  Source '{source}' surreprésentée : {part:.1%} du corpus."
                )

        if rapport.get("lignes_tres_courtes", 0) / n_total > 0.10:
            alertes.append(
                f"⚠️  {rapport['lignes_tres_courtes']} lignes très courtes (<5 car.) — "
                f"à surveiller pour l'évaluation."
            )

        if not alertes:
            alertes.append("✓ Aucun déséquilibre majeur détecté.")
        return alertes

    def exporter_rapport(self, rapport: dict, chemin: str | Path) -> Path:
        """Exporte le rapport d'analyse en JSON.

        Args:
            rapport: Rapport produit par analyser().
            chemin: Chemin du fichier JSON de sortie.

        Returns:
            Chemin du fichier créé.
        """
        chemin = Path(chemin)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(rapport, f, ensure_ascii=False, indent=2)
        log.info(f"Rapport exporté : {chemin}")
        return chemin

    def generer_graphiques(self, rapport: dict, dossier: str | Path) -> list[Path]:
        """Génère les graphiques de distribution (PNG) pour l'article.

        Args:
            rapport: Rapport produit par analyser().
            dossier: Dossier de sortie des images.

        Returns:
            Liste des chemins des graphiques créés.

        Example:
            >>> chemins = analyseur.generer_graphiques(rapport, "experiments/figures")
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        dossier = Path(dossier)
        dossier.mkdir(parents=True, exist_ok=True)
        chemins = []

        # Graphique 1 : distribution par source
        dist = rapport.get("distribution_source", {})
        if dist:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(list(dist.keys()), list(dist.values()), color="#534AB7")
            ax.set_title("Distribution des lignes par source")
            ax.set_ylabel("Nombre de lignes")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            c1 = dossier / "distribution_source.png"
            fig.savefig(c1, dpi=150)
            plt.close(fig)
            chemins.append(c1)

        # Graphique 2 : distribution par siècle
        dist_s = rapport.get("distribution_siecle", {})
        if dist_s and list(dist_s.keys()) != ["non renseigné"]:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(list(dist_s.keys()), list(dist_s.values()), color="#1D9E75")
            ax.set_title("Distribution des lignes par siècle")
            ax.set_ylabel("Nombre de lignes")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            c2 = dossier / "distribution_siecle.png"
            fig.savefig(c2, dpi=150)
            plt.close(fig)
            chemins.append(c2)

        log.info(f"{len(chemins)} graphiques générés dans {dossier}")
        return chemins
