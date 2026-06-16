"""
Constitution et gestion du corpus HTR.

Ce module gère :
- Le chargement des datasets HuggingFace (CATMuS, CREMMA…)
- Le nettoyage et la normalisation des transcriptions
- La création du split train/val/test reproductible
- La vérification des licences

Utilisation typique :
    python -m src.utils.corpus --output data/corpus_split
"""

import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np

from src.utils.utils import fixer_seeds, sha256_fichier

log = logging.getLogger(__name__)

# Sources disponibles sous licence libre (CC-BY / domaine public)
SOURCES_DISPONIBLES = {
    "catmus-medieval": {
        "hf_id": "CATMuS/medieval",
        "licence": "CC-BY-4.0",
        "description": "200 manuscrits VIIIe-XVIIe, 160k lignes",
    },
    "cremma-medieval": {
        "hf_id": "HTR-United/cremma-medieval",
        "licence": "CC-BY-4.0",
        "description": "15 manuscrits XIIIe-XVe, vieux français",
    },
    "gallicorpora": {
        "hf_id": "HTR-United/gallicorpora",
        "licence": "CC-BY-4.0",
        "description": "Manuscrits français BnF",
    },
}

# Proportions du split
RATIO_TRAIN = 0.80
RATIO_VAL = 0.10
RATIO_TEST = 0.10


def charger_sources(
    noms_sources: list[str],
    cache_dir: str | Path = "data/cache",
) -> list:
    """Charge les datasets HuggingFace listés.

    Args:
        noms_sources: Liste de clés présentes dans SOURCES_DISPONIBLES.
        cache_dir: Répertoire de cache local HuggingFace.

    Returns:
        Liste de datasets HuggingFace chargés.

    Raises:
        ValueError: Si une source inconnue est demandée.
        RuntimeError: Si le téléchargement échoue.

    Example:
        >>> ds_list = charger_sources(["catmus-medieval", "cremma-medieval"])
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    datasets_charges = []

    from datasets import DatasetDict, load_dataset

    for nom in noms_sources:
        if nom not in SOURCES_DISPONIBLES:
            raise ValueError(
                f"Source inconnue : '{nom}'. Disponibles : {list(SOURCES_DISPONIBLES)}"
            )
        meta = SOURCES_DISPONIBLES[nom]
        log.info(f"Chargement de {nom} ({meta['hf_id']}) — licence {meta['licence']}")
        try:
            ds = load_dataset(meta["hf_id"], cache_dir=str(cache_dir))
            # On garde uniquement le split 'train' si présent
            if isinstance(ds, DatasetDict):
                ds = ds["train"] if "train" in ds else list(ds.values())[0]
            datasets_charges.append(ds)
            log.info(f"  → {len(ds)} exemples chargés")
        except Exception as e:
            raise RuntimeError(f"Erreur lors du chargement de {nom}: {e}") from e

    return datasets_charges


def normaliser_transcription(texte: str) -> str:
    """Normalise une transcription selon les conventions éditoriales du projet.

    Conventions (voir CONVENTIONS_TRANSCRIPTION.md) :
    - Suppression des espaces multiples
    - Normalisation Unicode NFC
    - Conservation des caractères spéciaux médiévaux (ꝑ, ꝺ, etc.)

    Args:
        texte: Transcription brute.

    Returns:
        Transcription normalisée.

    Example:
        >>> normaliser_transcription("le  roy  de  france")
        'le roy de france'
    """
    import unicodedata
    texte = unicodedata.normalize("NFC", texte)
    # Collapse des espaces multiples
    texte = " ".join(texte.split())
    return texte.strip()


def constituer_corpus(
    datasets_bruts: list,
    colonne_image: str = "im",
    colonne_texte: str = "text",
    colonnes_metadata: dict[str, str] | None = None,
    limite: int | None = None,
    garder_images: bool = False,
) -> list[dict]:
    """Agrège et normalise les exemples de plusieurs datasets.

    Adapté à la structure réelle de CATMuS Medieval : l'image est dans la
    colonne 'im' (et non 'image'), et le corpus fournit des métadonnées
    riches (siècle, type d'écriture, langue, manuscrit) exploitées pour
    l'analyse de distribution et la section « biais » de l'article.

    IMPORTANT — gestion mémoire : pour l'analyse de distribution et le split,
    les images ne sont PAS nécessaires. Par défaut (garder_images=False), la
    colonne image est retirée AVANT l'itération, ce qui évite de décoder des
    dizaines de milliers d'images en RAM (cause classique d'un "killed" / OOM).
    Le corpus stocke alors une référence légère ('ref') permettant de
    retrouver l'image plus tard, au moment du prétraitement, ligne par ligne.

    Args:
        datasets_bruts: Liste de datasets HuggingFace.
        colonne_image: Nom de la colonne contenant l'image PIL ('im' pour CATMuS).
        colonne_texte: Nom de la colonne contenant la transcription ('text').
        colonnes_metadata: Correspondance {clé_sortie: colonne_source} pour
            les métadonnées. Par défaut, mappe les colonnes CATMuS standard.
        limite: Si fourni, arrête l'itération après ce nombre d'exemples
            retenus (utile pour des tests rapides). None = tout le corpus.
        garder_images: Si True, décode et stocke l'image PIL dans chaque entrée
            (coûteux en RAM). À n'activer que sur de petits sous-ensembles.

    Returns:
        Liste de dicts contenant 'transcription', 'source', 'ref',
        'manuscrit', 'siecle', 'type_ecriture', 'langue', 'genre'.
        La clé 'image' n'est présente que si garder_images=True.

    Example:
        >>> corpus = constituer_corpus(ds_list, limite=500)
        >>> corpus[0]["ref"]
        {'source_idx': 0, 'index': 0}
    """
    # Correspondance par défaut adaptée à CATMuS Medieval
    if colonnes_metadata is None:
        colonnes_metadata = {
            "manuscrit": "shelfmark",
            "siecle": "century",
            "type_ecriture": "script_type",
            "langue": "language",
            "genre": "genre",
        }

    corpus = []
    for i, ds in enumerate(datasets_bruts):
        source_nom = f"source_{i}"

        # Retirer la colonne image AVANT d'itérer pour ne pas la décoder en RAM.
        ds_iter = ds
        if not garder_images and hasattr(ds, "column_names") and colonne_image in ds.column_names:
            ds_iter = ds.remove_columns([colonne_image])

        for j, exemple in enumerate(ds_iter):
            if limite is not None and len(corpus) >= limite:
                break

            texte = exemple.get(colonne_texte, "")
            if not texte or not texte.strip():
                continue

            entree = {
                "transcription": normaliser_transcription(texte),
                "source": source_nom,
                "ref": {"source_idx": i, "index": j},
            }
            if garder_images:
                entree["image"] = exemple.get(colonne_image)

            # Capture des métadonnées disponibles
            for cle_sortie, colonne_source in colonnes_metadata.items():
                valeur = exemple.get(colonne_source)
                # Le manuscrit sert de clé de split : on garantit une valeur
                if cle_sortie == "manuscrit" and not valeur:
                    valeur = source_nom
                entree[cle_sortie] = valeur if valeur is not None else "non renseigné"

            corpus.append(entree)

        if limite is not None and len(corpus) >= limite:
            break

    log.info(f"Corpus total après nettoyage : {len(corpus)} exemples")
    return corpus


def charger_image_par_ref(datasets_bruts: list, ref: dict, colonne_image: str = "im"):
    """Récupère l'image PIL d'un exemple à partir de sa référence légère.

    Permet de charger les images à la demande (lazy) au moment du
    prétraitement, sans jamais avoir tout le corpus d'images en RAM.

    Args:
        datasets_bruts: La même liste de datasets que celle passée à
            constituer_corpus().
        ref: Dict {'source_idx': int, 'index': int} stocké dans l'entrée.
        colonne_image: Nom de la colonne image.

    Returns:
        L'image PIL correspondante.

    Example:
        >>> img = charger_image_par_ref(datasets_bruts, corpus[0]["ref"])
    """
    ds = datasets_bruts[ref["source_idx"]]
    return ds[ref["index"]][colonne_image]


def creer_split(
    corpus: list[dict],
    seed: int = 42,
    ratio_train: float = RATIO_TRAIN,
    ratio_val: float = RATIO_VAL,
    chemin_sortie: str | Path = "data/split",
) -> dict[str, list]:
    """Crée le split train/val/test et scelle le test set avec SHA-256.

    Le test set n'est JAMAIS regardé pendant le développement.
    Le hash SHA-256 est enregistré pour garantir la non-contamination.

    Args:
        corpus: Liste d'exemples normalisés.
        seed: Graine pour le mélange aléatoire.
        ratio_train: Part des données d'entraînement.
        ratio_val: Part des données de validation.
        chemin_sortie: Dossier où sauvegarder les métadonnées du split.

    Returns:
        Dict avec clés 'train', 'val', 'test', chacune contenant une liste d'exemples.

    Raises:
        ValueError: Si les ratios ne somment pas à 1.

    Example:
        >>> split = creer_split(corpus, seed=42)
        >>> len(split['train']), len(split['val']), len(split['test'])
        (36000, 4500, 4500)
    """
    if not abs(ratio_train + ratio_val + (1 - ratio_train - ratio_val) - 1.0) < 1e-9:
        pass  # toujours OK par construction
    if ratio_train + ratio_val >= 1.0:
        raise ValueError("ratio_train + ratio_val doit être < 1.0")

    fixer_seeds(seed)
    indices = np.random.permutation(len(corpus)).tolist()

    n_total = len(indices)
    n_train = int(n_total * ratio_train)
    n_val = int(n_total * ratio_val)

    split = {
        "train": [corpus[i] for i in indices[:n_train]],
        "val": [corpus[i] for i in indices[n_train:n_train + n_val]],
        "test": [corpus[i] for i in indices[n_train + n_val:]],
    }

    log.info(
        f"Split créé — train: {len(split['train'])} | "
        f"val: {len(split['val'])} | test: {len(split['test'])}"
    )

    # Scellement du test set
    chemin_sortie = Path(chemin_sortie)
    chemin_sortie.mkdir(parents=True, exist_ok=True)

    meta_test = [
        {"transcription": ex["transcription"], "source": ex["source"]}
        for ex in split["test"]
    ]
    chemin_meta_test = chemin_sortie / "test_metadata.json"
    with open(chemin_meta_test, "w", encoding="utf-8") as f:
        json.dump(meta_test, f, ensure_ascii=False, indent=2)

    hash_test = sha256_fichier(chemin_meta_test)
    with open(chemin_sortie / "test_sha256.txt", "w") as f:
        f.write(hash_test)

    log.info(f"Test set scellé — SHA-256 : {hash_test}")
    return split


def creer_split_par_manuscrit(
    corpus: list[dict],
    seed: int = 42,
    ratio_train: float = RATIO_TRAIN,
    ratio_val: float = RATIO_VAL,
    cle_groupe: str = "manuscrit",
    chemin_sortie: str | Path = "data/split",
) -> dict[str, list]:
    """Crée un split groupé par manuscrit pour éviter la contamination.

    Contrairement à creer_split() qui mélange les lignes individuellement,
    cette fonction garantit que toutes les lignes d'un même manuscrit
    restent dans le même ensemble (train, val OU test). C'est indispensable
    pour une évaluation honnête : sinon le modèle voit des extraits du même
    folio à l'entraînement et au test.

    Args:
        corpus: Liste d'exemples normalisés.
        seed: Graine pour le mélange des manuscrits.
        ratio_train: Part des manuscrits d'entraînement.
        ratio_val: Part des manuscrits de validation.
        cle_groupe: Clé du dict identifiant le manuscrit (ex. 'manuscrit', 'source').
        chemin_sortie: Dossier où sceller le test set.

    Returns:
        Dict avec clés 'train', 'val', 'test'.

    Raises:
        ValueError: Si la clé de groupe est absente des exemples.

    Example:
        >>> split = creer_split_par_manuscrit(corpus, cle_groupe="manuscrit")
    """
    from collections import defaultdict

    if corpus and cle_groupe not in corpus[0]:
        raise ValueError(
            f"Clé '{cle_groupe}' absente des exemples. "
            f"Clés disponibles : {list(corpus[0].keys())}"
        )

    fixer_seeds(seed)

    par_manuscrit: dict[str, list] = defaultdict(list)
    for exemple in corpus:
        par_manuscrit[exemple[cle_groupe]].append(exemple)

    manuscrits = list(par_manuscrit.keys())
    np.random.shuffle(manuscrits)

    n = len(manuscrits)
    i_val = int(n * ratio_train)
    i_test = int(n * (ratio_train + ratio_val))

    split: dict[str, list] = {"train": [], "val": [], "test": []}
    for ms in manuscrits[:i_val]:
        split["train"].extend(par_manuscrit[ms])
    for ms in manuscrits[i_val:i_test]:
        split["val"].extend(par_manuscrit[ms])
    for ms in manuscrits[i_test:]:
        split["test"].extend(par_manuscrit[ms])

    log.info(
        f"Split par manuscrit — {n} manuscrits répartis | "
        f"train: {len(split['train'])} lignes ({i_val} ms) | "
        f"val: {len(split['val'])} lignes ({i_test - i_val} ms) | "
        f"test: {len(split['test'])} lignes ({n - i_test} ms)"
    )

    # Scellement du test set
    chemin_sortie = Path(chemin_sortie)
    chemin_sortie.mkdir(parents=True, exist_ok=True)
    meta_test = [
        {"transcription": ex["transcription"], cle_groupe: ex[cle_groupe]}
        for ex in split["test"]
    ]
    chemin_meta = chemin_sortie / "test_metadata.json"
    with open(chemin_meta, "w", encoding="utf-8") as f:
        json.dump(meta_test, f, ensure_ascii=False, indent=2)
    hash_test = sha256_fichier(chemin_meta)
    with open(chemin_sortie / "test_sha256.txt", "w") as f:
        f.write(hash_test)
    log.info(f"Test set scellé — SHA-256 : {hash_test}")

    return split


def creer_split_stratifie_par_manuscrit(
    corpus: list[dict],
    seed: int = 42,
    ratio_train: float = RATIO_TRAIN,
    ratio_val: float = RATIO_VAL,
    cle_groupe: str = "manuscrit",
    cles_strat: tuple[str, ...] = ("siecle", "genre"),
    chemin_sortie: str | Path = "data/split",
) -> dict[str, list]:
    """Crée un split stratifié ET groupé par manuscrit.

    Concilie deux exigences :
    - Anti-contamination : toutes les lignes d'un manuscrit restent dans le
      même ensemble (train, val OU test).
    - Stratification : chaque ensemble conserve approximativement les mêmes
      proportions de siècles et de genres que le corpus global.

    Méthode : les manuscrits sont regroupés par strate (ex. siècle × genre).
    Au sein de chaque strate, les manuscrits sont répartis entre train/val/test
    proportionnellement à leur nombre de lignes, par remplissage glouton.

    Limite intrinsèque : une strate comptant trop peu de manuscrits ne peut pas
    être répartie proprement (un manuscrit unique ira entièrement dans un seul
    ensemble). Ces strates sont signalées dans les logs.

    Args:
        corpus: Liste d'exemples avec 'transcription', cle_groupe et les
            clés de stratification.
        seed: Graine de reproductibilité.
        ratio_train: Part visée pour l'entraînement (en lignes).
        ratio_val: Part visée pour la validation (en lignes).
        cle_groupe: Clé identifiant le manuscrit (défaut 'manuscrit').
        cles_strat: Clés de stratification combinées (défaut siècle + genre).
        chemin_sortie: Dossier où sceller le test set.

    Returns:
        Dict avec 'train', 'val', 'test'.

    Raises:
        ValueError: Si une clé requise est absente des exemples.

    Example:
        >>> split = creer_split_stratifie_par_manuscrit(
        ...     corpus, cles_strat=("siecle", "genre"))
    """
    from collections import defaultdict

    if not corpus:
        raise ValueError("Corpus vide.")
    for cle in (cle_groupe, *cles_strat):
        if cle not in corpus[0]:
            raise ValueError(
                f"Clé '{cle}' absente des exemples. "
                f"Clés disponibles : {list(corpus[0].keys())}"
            )

    fixer_seeds(seed)

    # 1. Regrouper les lignes par manuscrit
    lignes_par_ms: dict[str, list] = defaultdict(list)
    for ex in corpus:
        lignes_par_ms[ex[cle_groupe]].append(ex)

    # 2. Déterminer la strate de chaque manuscrit (valeurs dominantes)
    def strate_du_manuscrit(lignes: list) -> tuple:
        strate = []
        for cle in cles_strat:
            valeurs = Counter(str(l.get(cle, "non renseigné")) for l in lignes)
            strate.append(valeurs.most_common(1)[0][0])
        return tuple(strate)

    manuscrits_par_strate: dict[tuple, list] = defaultdict(list)
    for ms, lignes in lignes_par_ms.items():
        manuscrits_par_strate[strate_du_manuscrit(lignes)].append(ms)

    # 3. Répartir chaque strate : chaque manuscrit va vers l'ensemble le plus
    #    en déficit (cible - accumulé), avec rééquilibrage global en cas
    #    d'égalité (on privilégie l'ensemble globalement le plus petit).
    split: dict[str, list] = {"train": [], "val": [], "test": []}
    global_acc = {"train": 0, "val": 0, "test": 0}
    strates_desequilibrees = []
    ratio_test = 1.0 - ratio_train - ratio_val

    for strate, manuscrits in manuscrits_par_strate.items():
        np.random.shuffle(manuscrits)
        n_lignes_strate = sum(len(lignes_par_ms[ms]) for ms in manuscrits)
        cibles = {
            "train": ratio_train * n_lignes_strate,
            "val": ratio_val * n_lignes_strate,
            "test": ratio_test * n_lignes_strate,
        }
        acc = {"train": 0, "val": 0, "test": 0}
        ensembles_touches = set()

        for ms in manuscrits:
            n = len(lignes_par_ms[ms])
            # Clé de choix : déficit max d'abord, puis ensemble global le + petit
            cible = max(
                ("train", "val", "test"),
                key=lambda s: (cibles[s] - acc[s], -global_acc[s]),
            )
            split[cible].extend(lignes_par_ms[ms])
            acc[cible] += n
            global_acc[cible] += n
            ensembles_touches.add(cible)

        if len(manuscrits) >= 3 and len(ensembles_touches) < 3:
            strates_desequilibrees.append((strate, len(manuscrits)))

    n_strates = len(manuscrits_par_strate)
    log.info(
        f"Split stratifié sur {cles_strat} — {n_strates} strates | "
        f"train: {len(split['train'])} | val: {len(split['val'])} | "
        f"test: {len(split['test'])} lignes"
    )
    if strates_desequilibrees:
        log.warning(
            f"{len(strates_desequilibrees)} strate(s) trop petite(s) pour un "
            f"équilibre parfait (manuscrits indivisibles) : {strates_desequilibrees}"
        )

    # 4. Scellement du test set
    chemin_sortie = Path(chemin_sortie)
    chemin_sortie.mkdir(parents=True, exist_ok=True)
    meta_test = [
        {"transcription": ex["transcription"], cle_groupe: ex[cle_groupe]}
        for ex in split["test"]
    ]
    chemin_meta = chemin_sortie / "test_metadata.json"
    with open(chemin_meta, "w", encoding="utf-8") as f:
        json.dump(meta_test, f, ensure_ascii=False, indent=2)
    hash_test = sha256_fichier(chemin_meta)
    with open(chemin_sortie / "test_sha256.txt", "w") as f:
        f.write(hash_test)
    log.info(f"Test set scellé — SHA-256 : {hash_test}")

    return split


def sauvegarder_split(
    split: dict[str, list],
    chemin_sortie: str | Path,
    champs: tuple[str, ...] = (
        "transcription", "source", "ref",
        "manuscrit", "siecle", "type_ecriture", "langue", "genre",
    ),
) -> dict[str, Path]:
    """Sauvegarde les trois ensembles du split en fichiers JSONL réutilisables.

    Persiste train/val/test sur disque (une ligne JSON par exemple) avec les
    champs légers — SANS les images, qui restent récupérables à la demande via
    la référence 'ref' et charger_image_par_ref(). C'est ce que les étapes
    suivantes (prétraitement, entraînement) liront.

    Args:
        split: Dict avec 'train', 'val', 'test'.
        chemin_sortie: Dossier où écrire train.jsonl, val.jsonl, test.jsonl.
        champs: Champs à conserver pour chaque exemple (l'image est exclue).

    Returns:
        Dict {nom_ensemble: chemin_fichier} des fichiers écrits.

    Example:
        >>> chemins = sauvegarder_split(split, "data/corpus_split/split")
        >>> chemins["train"]
        PosixPath('data/corpus_split/split/train.jsonl')
    """
    chemin_sortie = Path(chemin_sortie)
    chemin_sortie.mkdir(parents=True, exist_ok=True)
    chemins = {}

    for nom_ensemble, exemples in split.items():
        chemin = chemin_sortie / f"{nom_ensemble}.jsonl"
        with open(chemin, "w", encoding="utf-8") as f:
            for ex in exemples:
                ligne = {c: ex[c] for c in champs if c in ex}
                f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        chemins[nom_ensemble] = chemin
        log.info(f"  {nom_ensemble}.jsonl écrit ({len(exemples)} lignes)")

    return chemins


def charger_split(chemin_sortie: str | Path) -> dict[str, list]:
    """Recharge un split sauvegardé par sauvegarder_split().

    Args:
        chemin_sortie: Dossier contenant train.jsonl, val.jsonl, test.jsonl.

    Returns:
        Dict {nom_ensemble: liste d'exemples}.

    Raises:
        FileNotFoundError: Si un fichier d'ensemble est manquant.

    Example:
        >>> split = charger_split("data/corpus_split/split")
        >>> len(split["train"])
    """
    chemin_sortie = Path(chemin_sortie)
    split = {}
    for nom_ensemble in ("train", "val", "test"):
        chemin = chemin_sortie / f"{nom_ensemble}.jsonl"
        if not chemin.exists():
            raise FileNotFoundError(f"Fichier de split manquant : {chemin}")
        with open(chemin, encoding="utf-8") as f:
            split[nom_ensemble] = [json.loads(ligne) for ligne in f if ligne.strip()]
    return split


def verifier_equilibre_split(
    split: dict[str, list],
    cles: tuple[str, ...] = ("siecle", "genre"),
) -> dict:
    """Vérifie que les proportions des strates sont préservées entre ensembles.

    Args:
        split: Dict avec 'train', 'val', 'test'.
        cles: Clés dont on compare la distribution.

    Returns:
        Dict {cle: {valeur: {train: %, val: %, test: %}}} pour inspection.

    Example:
        >>> equilibre = verifier_equilibre_split(split, cles=("siecle",))
        >>> equilibre["siecle"]["13"]
        {'train': 0.79, 'val': 0.10, 'test': 0.11}
    """
    rapport = {}
    for cle in cles:
        valeurs = set()
        for ensemble in split.values():
            valeurs.update(str(ex.get(cle, "non renseigné")) for ex in ensemble)

        rapport[cle] = {}
        for valeur in sorted(valeurs):
            counts = {}
            for nom_ens, exemples in split.items():
                counts[nom_ens] = sum(
                    1 for ex in exemples if str(ex.get(cle, "non renseigné")) == valeur
                )
            total = sum(counts.values())
            if total > 0:
                rapport[cle][valeur] = {
                    nom: round(c / total, 3) for nom, c in counts.items()
                }
    return rapport
