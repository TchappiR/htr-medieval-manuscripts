"""
Script Étape 2 — Prétraitement des images de lignes.

Charge un échantillon de lignes depuis le split de l'Étape 1, applique le
préprocesseur (préréglage « lignes ») et sauvegarde une comparaison avant/après
pour inspection visuelle. Permet de régler les paramètres (CLAHE, binarisation)
en voyant concrètement leur effet sur de vraies lignes médiévales.

Les images ne sont JAMAIS toutes chargées en mémoire : elles sont récupérées
une par une à la demande via la référence stockée dans le split.

Utilisation :
    poetry run python -m src.etape2_pretraitement \\
        --sources catmus-medieval \\
        --n 12 \\
        --output data/pretraitement_apercu
"""

import argparse

from src.utils.utils import configurer_logging, fixer_seeds
from src.utils.corpus import charger_sources, charger_split, charger_image_par_ref
from src.preprocessing.preprocesseur import Preprocesseur, ConfigPreprocesseur


def main() -> None:
    """Point d'entrée du script Étape 2."""
    parser = argparse.ArgumentParser(description="Étape 2 — Prétraitement des lignes")
    parser.add_argument(
        "--sources", nargs="+", default=["catmus-medieval"],
        help="Mêmes sources que l'Étape 1 (pour retrouver les images).",
    )
    parser.add_argument(
        "--split-dir", default="data/corpus_split/split",
        help="Dossier contenant train.jsonl / val.jsonl / test.jsonl.",
    )
    parser.add_argument("--n", type=int, default=12, help="Nombre de lignes à prévisualiser.")
    parser.add_argument("--output", default="data/pretraitement_apercu", help="Dossier de sortie.")
    parser.add_argument(
        "--binariser", action="store_true",
        help="Active aussi la binarisation Sauvola (pour comparaison/ablation).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    log = configurer_logging("INFO")
    fixer_seeds(args.seed)
    log.info("=== Étape 2 — prétraitement (aperçu) ===")

    # 1. Recharger le split et les datasets (pour accéder aux images)
    split = charger_split(args.split_dir)
    log.info(f"Split rechargé : train={len(split['train'])}, "
             f"val={len(split['val'])}, test={len(split['test'])}")
    datasets_bruts = charger_sources(args.sources)

    # 2. Échantillonner quelques lignes du train
    echantillon = split["train"][: args.n]

    # 3. Configurer le préprocesseur (préréglage lignes)
    config = ConfigPreprocesseur.pour_lignes()
    if args.binariser:
        config.activer_binarisation = True
        log.info("Binarisation Sauvola ACTIVÉE (mode ablation).")
    pp = Preprocesseur(config)

    # 4. Charger chaque image à la demande, prétraiter, et collecter avant/après
    paires = []
    for i, exemple in enumerate(echantillon):
        try:
            image = charger_image_par_ref(datasets_bruts, exemple["ref"])
            image_traitee = pp.traiter(image)
            paires.append((image, image_traitee, exemple["transcription"]))
            log.info(f"  Ligne {i+1}/{len(echantillon)} traitée : "
                     f"\"{exemple['transcription'][:50]}...\"")
        except Exception as e:
            log.warning(f"  Ligne {i+1} ignorée : {e}")

    # 5. Générer la figure de comparaison avant/après
    chemin_figure = _generer_comparaison(paires, args.output)
    log.info(f"Comparaison sauvegardée : {chemin_figure}")
    log.info("=== Étape 2 (aperçu) terminée ===")
    log.info("Ouvre l'image pour inspecter l'effet du prétraitement.")


def _generer_comparaison(paires: list, dossier: str):
    """Crée une figure avant/après pour inspection visuelle.

    Args:
        paires: Liste de tuples (image_avant, image_apres, transcription).
        dossier: Dossier de sortie.

    Returns:
        Chemin de la figure PNG créée.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)

    n = len(paires)
    fig, axes = plt.subplots(n, 2, figsize=(14, 1.8 * n))
    if n == 1:
        axes = [axes]

    for i, (avant, apres, texte) in enumerate(paires):
        axes[i][0].imshow(avant, cmap="gray")
        axes[i][0].set_title("Avant" if i == 0 else "", fontsize=10)
        axes[i][0].axis("off")
        axes[i][1].imshow(apres, cmap="gray")
        axes[i][1].set_title("Après (CLAHE)" if i == 0 else "", fontsize=10)
        axes[i][1].axis("off")
        # Transcription en légende sous la ligne
        axes[i][0].set_xlabel(texte[:60], fontsize=8)

    plt.tight_layout()
    chemin = dossier / "comparaison_avant_apres.png"
    fig.savefig(chemin, dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Sauvegarder aussi les images individuelles
    for i, (avant, apres, _) in enumerate(paires):
        avant.convert("RGB").save(dossier / f"ligne_{i:02d}_avant.png")
        apres.convert("L").save(dossier / f"ligne_{i:02d}_apres.png")

    return chemin


if __name__ == "__main__":
    main()
