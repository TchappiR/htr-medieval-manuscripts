"""
Script Étape 1 — Constitution et analyse du corpus.

Orchestre le pipeline complet de l'étape 1 :
1. Chargement des sources HuggingFace
2. Nettoyage et normalisation
3. Analyse de distribution (+ détection des biais)
4. Split par manuscrit avec scellement SHA-256 du test set

Utilisation :
    python -m src.etape1_corpus \\
        --sources catmus-medieval cremma-medieval \\
        --output data/corpus_split \\
        --seed 42
"""

import argparse
import json
import logging

from src.utils.utils import configurer_logging
from src.utils.corpus import (
    charger_sources,
    constituer_corpus,
    creer_split_par_manuscrit,
    creer_split_stratifie_par_manuscrit,
    sauvegarder_split,
    verifier_equilibre_split,
)
from src.utils.analyse_corpus import AnalyseurCorpus


def main() -> None:
    """Point d'entrée du script Étape 1."""
    parser = argparse.ArgumentParser(description="Étape 1 — Constitution du corpus HTR")
    parser.add_argument(
        "--sources", nargs="+", default=["catmus-medieval", "cremma-medieval"],
        help="Sources à charger (clés de SOURCES_DISPONIBLES).",
    )
    parser.add_argument("--output", default="data/corpus_split", help="Dossier de sortie.")
    parser.add_argument("--seed", type=int, default=42, help="Graine de reproductibilité.")
    parser.add_argument(
        "--cle-groupe", default="manuscrit",
        help="Clé identifiant le manuscrit pour le split anti-contamination.",
    )
    parser.add_argument(
        "--limite", type=int, default=None,
        help="Limiter le nombre d'exemples (pour tester rapidement). None = tout.",
    )
    parser.add_argument(
        "--strates", nargs="+", default=["siecle", "genre"],
        help="Clés de stratification du split (défaut : siecle genre). "
             "Mettre 'aucune' pour un split groupé non stratifié.",
    )
    args = parser.parse_args()

    log = configurer_logging("INFO")
    log.info(f"=== Étape 1 — sources : {args.sources} ===")

    # 1. Chargement
    datasets_bruts = charger_sources(args.sources)

    # 2. Constitution + normalisation (sans charger les images en RAM)
    corpus = constituer_corpus(datasets_bruts, limite=args.limite)
    if args.limite:
        log.info(f"Mode test : corpus limité à {len(corpus)} exemples.")

    # 3. Analyse de distribution
    analyseur = AnalyseurCorpus()
    rapport = analyseur.analyser(corpus)
    analyseur.exporter_rapport(rapport, f"{args.output}/rapport_corpus.json")
    analyseur.generer_graphiques(rapport, f"{args.output}/figures")

    log.info("--- Déséquilibres détectés ---")
    for alerte in analyseur.detecter_desequilibres(rapport):
        log.info(alerte)

    # 4. Split par manuscrit (stratifié ou non) + scellement
    if args.strates == ["aucune"]:
        split = creer_split_par_manuscrit(
            corpus, seed=args.seed, cle_groupe=args.cle_groupe,
            chemin_sortie=f"{args.output}/split",
        )
    else:
        split = creer_split_stratifie_par_manuscrit(
            corpus, seed=args.seed, cle_groupe=args.cle_groupe,
            cles_strat=tuple(args.strates),
            chemin_sortie=f"{args.output}/split",
        )

    # 5. Sauvegarde des trois ensembles sur disque (réutilisables ensuite)
    log.info("--- Sauvegarde du split (train/val/test) ---")
    sauvegarder_split(split, f"{args.output}/split")

    # 6. Vérification de l'équilibre du split
    equilibre = verifier_equilibre_split(split, cles=tuple(args.strates)
                                         if args.strates != ["aucune"] else ("siecle", "genre"))
    with open(f"{args.output}/equilibre_split.json", "w", encoding="utf-8") as f:
        json.dump(equilibre, f, ensure_ascii=False, indent=2)

    log.info("--- Équilibre du split (proportion train/val/test par strate) ---")
    for cle, valeurs in equilibre.items():
        log.info(f"  Par {cle} :")
        for valeur, props in valeurs.items():
            log.info(
                f"    {valeur:25s} → train {props['train']:.0%} | "
                f"val {props['val']:.0%} | test {props['test']:.0%}"
            )

    log.info("=== Étape 1 terminée ===")


if __name__ == "__main__":
    main()
