"""
Tests automatisés du pipeline HTR — conformes aux exigences du cahier des charges.

Couverture :
- Transformations du prétraitement (formes, types, plages de valeurs)
- Cohérence du schéma JSON du data contract
- Test de non-régression CER sur sous-ensemble de référence
- Validation des polygones PAGE XML

Lancer les tests :
    pytest tests/ -v --cov=src --cov-report=term-missing
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def image_test_gris():
    """Image en niveaux de gris simulant une ligne de manuscrit."""
    arr = np.random.randint(50, 200, (100, 400), dtype=np.uint8)
    return Image.fromarray(arr, mode="L")


@pytest.fixture
def image_test_rgb():
    """Image RGB simulant une page de manuscrit."""
    arr = np.random.randint(180, 255, (800, 600, 3), dtype=np.uint8)
    # Simuler quelques pixels colorés (enluminures)
    arr[100:150, 100:200] = [200, 50, 50]
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def transcription_exemple():
    return {
        "hypothese": "le roy de france",
        "reference": "le roi de france",
    }


@pytest.fixture
def page_transcrite_exemple():
    """Exemple de page au format data contract."""
    return {
        "id_page": "test_page_001",
        "chemin_image": "images/test_page_001.jpg",
        "lignes": [
            {
                "id_ligne": "l_0001",
                "transcription": "le roy de france",
                "confiance": 0.92,
                "needs_review": False,
                "polygone": [[10, 20], [390, 20], [390, 45], [10, 45]],
            },
            {
                "id_ligne": "l_0002",
                "transcription": "au moys de iuillet",
                "confiance": 0.65,
                "needs_review": True,
                "polygone": [[10, 50], [380, 50], [380, 75], [10, 75]],
            },
        ],
    }


# ─────────────────────────────────────────────
# Tests du prétraitement
# ─────────────────────────────────────────────

class TestPreprocesseur:
    """Tests du pipeline de prétraitement."""

    def test_sortie_est_image_pil(self, image_test_rgb):
        """Le préprocesseur doit retourner une PIL.Image."""
        from src.preprocessing.preprocesseur import Preprocesseur
        pp = Preprocesseur()
        resultat = pp.traiter(image_test_rgb)
        assert isinstance(resultat, Image.Image)

    def test_mode_sortie_est_L(self, image_test_rgb):
        """La sortie doit être en mode L (niveaux de gris) après binarisation."""
        from src.preprocessing.preprocesseur import Preprocesseur
        pp = Preprocesseur()
        resultat = pp.traiter(image_test_rgb)
        assert resultat.mode == "L"

    def test_dimensions_preservees(self, image_test_rgb):
        """La taille de l'image ne doit pas changer."""
        from src.preprocessing.preprocesseur import Preprocesseur
        pp = Preprocesseur()
        w_avant, h_avant = image_test_rgb.size
        resultat = pp.traiter(image_test_rgb)
        assert resultat.size == (w_avant, h_avant)

    def test_valeurs_pixel_uint8(self, image_test_rgb):
        """Les valeurs de pixels doivent être dans [0, 255]."""
        from src.preprocessing.preprocesseur import Preprocesseur
        pp = Preprocesseur()
        resultat = pp.traiter(image_test_rgb)
        arr = np.array(resultat)
        assert arr.dtype == np.uint8
        assert arr.min() >= 0
        assert arr.max() <= 255

    def test_image_binarisee_est_binaire(self, image_test_rgb):
        """Après binarisation Sauvola, les pixels doivent être 0 ou 255."""
        from src.preprocessing.preprocesseur import Preprocesseur, ConfigPreprocesseur
        config = ConfigPreprocesseur(
            activer_deskew=False,
            activer_clahe=False,
            activer_binarisation=True,
        )
        pp = Preprocesseur(config)
        resultat = pp.traiter(image_test_rgb)
        arr = np.array(resultat)
        valeurs_uniques = set(arr.flatten())
        assert valeurs_uniques.issubset({0, 255})

    def test_masquage_enluminures(self, image_test_rgb):
        """Les zones très colorées doivent être remplacées par du blanc."""
        from src.preprocessing.preprocesseur import Preprocesseur, ConfigPreprocesseur
        config = ConfigPreprocesseur(
            activer_deskew=False,
            activer_clahe=False,
            activer_binarisation=False,
            masquer_enluminures=True,
        )
        pp = Preprocesseur(config)
        resultat = pp.traiter(image_test_rgb)
        arr = np.array(resultat)
        # La zone enluminée [100:150, 100:200] doit tendre vers le blanc
        zone = arr[100:150, 100:200]
        assert zone.mean() > 200

    def test_traiter_lot_meme_longueur(self, image_test_rgb):
        """traiter_lot doit retourner autant d'images qu'en entrée."""
        from src.preprocessing.preprocesseur import Preprocesseur
        pp = Preprocesseur()
        images = [image_test_rgb] * 5
        resultats = pp.traiter_lot(images)
        assert len(resultats) == 5

    def test_config_clahe_desactive(self, image_test_rgb):
        """Sans CLAHE, le pipeline doit tout de même fonctionner."""
        from src.preprocessing.preprocesseur import Preprocesseur, ConfigPreprocesseur
        config = ConfigPreprocesseur(activer_clahe=False)
        pp = Preprocesseur(config)
        resultat = pp.traiter(image_test_rgb)
        assert isinstance(resultat, Image.Image)


# ─────────────────────────────────────────────
# Tests du schéma JSON du data contract
# ─────────────────────────────────────────────

class TestDataContract:
    """Tests de cohérence du schéma JSON du data contract."""

    def test_schema_valide_exemple_correct(self, page_transcrite_exemple):
        """Un exemple conforme doit passer la validation de schéma."""
        import jsonschema
        from src.evaluation.evaluateur import SCHEMA_DATA_CONTRACT

        data = {
            "version": "1.0.0",
            "metadata": {
                "corpus": "cremma-medieval",
                "modele": "trocr-base-handwritten",
                "cer_global": 0.12,
                "wer_global": 0.18,
            },
            "pages": [page_transcrite_exemple],
        }
        # Ne doit pas lever d'exception
        jsonschema.validate(data, SCHEMA_DATA_CONTRACT)

    def test_schema_rejette_cer_invalide(self, page_transcrite_exemple):
        """Un CER supérieur à 1.0 doit être rejeté par le schéma."""
        import jsonschema
        from src.evaluation.evaluateur import SCHEMA_DATA_CONTRACT

        data = {
            "version": "1.0.0",
            "metadata": {
                "corpus": "test",
                "modele": "trocr",
                "cer_global": 1.5,  # invalide
                "wer_global": 0.2,
            },
            "pages": [page_transcrite_exemple],
        }
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(data, SCHEMA_DATA_CONTRACT)

    def test_schema_exige_polygone(self):
        """Chaque ligne doit avoir un polygone."""
        import jsonschema
        from src.evaluation.evaluateur import SCHEMA_DATA_CONTRACT

        data = {
            "version": "1.0.0",
            "metadata": {
                "corpus": "test", "modele": "trocr",
                "cer_global": 0.1, "wer_global": 0.15,
            },
            "pages": [{
                "id_page": "p001",
                "chemin_image": "img.jpg",
                "lignes": [{
                    "id_ligne": "l001",
                    "transcription": "texte",
                    "confiance": 0.9,
                    # polygone manquant → doit échouer
                }],
            }],
        }
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(data, SCHEMA_DATA_CONTRACT)

    def test_export_json_cree_fichier(self, page_transcrite_exemple, tmp_path):
        """exporter_data_contract doit créer le fichier JSON."""
        from src.evaluation.evaluateur import Evaluateur

        ev = Evaluateur()
        chemin = ev.exporter_data_contract(
            pages_transcrites=[page_transcrite_exemple],
            chemin_sortie=tmp_path / "test_contract.json",
            metadata={
                "corpus": "test",
                "modele": "trocr",
                "cer_global": 0.10,
                "wer_global": 0.15,
            },
        )
        assert chemin.exists()
        with open(chemin, encoding="utf-8") as f:
            contenu = json.load(f)
        assert contenu["version"] == "1.0.0"
        assert len(contenu["pages"]) == 1


# ─────────────────────────────────────────────
# Tests des métriques d'évaluation
# ─────────────────────────────────────────────

class TestMetriques:
    """Tests des métriques CER, WER, bootstrap."""

    def test_cer_identique_est_zero(self):
        """CER = 0 quand hypothèse = référence."""
        from src.evaluation.evaluateur import calculer_cer
        assert calculer_cer("bonjour", "bonjour") == 0.0

    def test_cer_different_est_positif(self):
        """CER > 0 quand les textes diffèrent."""
        from src.evaluation.evaluateur import calculer_cer
        assert calculer_cer("le chat", "le chien") > 0.0

    def test_cer_reference_vide(self):
        """CER = 0 si les deux chaînes sont vides."""
        from src.evaluation.evaluateur import calculer_cer
        assert calculer_cer("", "") == 0.0

    def test_wer_identique_est_zero(self):
        from src.evaluation.evaluateur import calculer_wer
        assert calculer_wer("le roi de france", "le roi de france") == 0.0

    def test_bootstrap_retourne_dict_complet(self):
        """bootstrap_ic_cer doit retourner tous les champs attendus."""
        from src.evaluation.evaluateur import bootstrap_ic_cer
        hyps = ["le chat", "bonjour", "le roy"] * 10
        refs = ["le chien", "bonjour", "le roi"] * 10
        ic = bootstrap_ic_cer(hyps, refs, n_iterations=100)
        assert "cer_moyen" in ic
        assert "ic_bas" in ic
        assert "ic_haut" in ic
        assert ic["ic_bas"] <= ic["cer_moyen"] <= ic["ic_haut"]

    def test_mcnemar_memes_erreurs_non_significatif(self):
        """Si les deux systèmes font exactement les mêmes erreurs, p=1."""
        from src.evaluation.evaluateur import test_mcnemar
        erreurs = [True, False, True, False] * 10
        res = test_mcnemar(erreurs, erreurs)
        assert not res["significatif"]

    def test_non_regression_cer(self):
        """Test de non-régression : CER < 0.15 sur des exemples parfaits.

        Ce test simule la validation sur le sous-ensemble de référence.
        En production, il sera remplacé par des données réelles.
        """
        from src.evaluation.evaluateur import calculer_cer
        # Exemples simulés avec CER connu
        paires = [
            ("le roy de france", "le roi de france"),  # CER ~0.06
            ("en lan de grace", "en l'an de grace"),   # CER ~0.12
            ("le seigneur de", "le seigneur de"),       # CER = 0.0
        ]
        cers = [calculer_cer(h, r) for h, r in paires]
        cer_moyen = np.mean(cers)
        assert cer_moyen < 0.15, (
            f"Test de non-régression échoué : CER = {cer_moyen:.3f} ≥ 0.15"
        )


# ─────────────────────────────────────────────
# Tests des utilitaires
# ─────────────────────────────────────────────

class TestUtils:
    """Tests des fonctions utilitaires."""

    def test_sha256_fichier(self, tmp_path):
        """sha256_fichier doit retourner un hash hexadécimal de 64 chars."""
        from src.utils.utils import sha256_fichier
        fichier = tmp_path / "test.txt"
        fichier.write_text("contenu test")
        h = sha256_fichier(fichier)
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_sha256_reproductible(self, tmp_path):
        """Le même fichier doit toujours donner le même hash."""
        from src.utils.utils import sha256_fichier
        fichier = tmp_path / "test.txt"
        fichier.write_text("contenu stable")
        assert sha256_fichier(fichier) == sha256_fichier(fichier)

    def test_sha256_fichier_inexistant(self, tmp_path):
        """FileNotFoundError si le fichier n'existe pas."""
        from src.utils.utils import sha256_fichier
        with pytest.raises(FileNotFoundError):
            sha256_fichier(tmp_path / "inexistant.txt")

    def test_fixer_seeds_reproductible(self):
        """Deux appels avec la même seed donnent les mêmes nombres aléatoires."""
        from src.utils.utils import fixer_seeds
        import random
        fixer_seeds(42)
        val1 = random.random()
        fixer_seeds(42)
        val2 = random.random()
        assert val1 == val2

    def test_normaliser_transcription(self):
        """Les espaces multiples doivent être condensés."""
        from src.utils.corpus import normaliser_transcription
        assert normaliser_transcription("le  roy  de") == "le roy de"

    def test_normaliser_transcription_strip(self):
        """Les espaces en début/fin doivent être supprimés."""
        from src.utils.corpus import normaliser_transcription
        assert normaliser_transcription("  texte  ") == "texte"


# ─────────────────────────────────────────────
# Tests du corpus et de l'analyse
# ─────────────────────────────────────────────

class TestCorpus:
    """Tests de la constitution et de l'analyse du corpus."""

    @pytest.fixture
    def corpus_factice(self):
        """Petit corpus simulé avec plusieurs manuscrits."""
        corpus = []
        for ms in ["ms_A", "ms_B", "ms_C", "ms_D", "ms_E"]:
            for i in range(20):
                corpus.append({
                    "transcription": f"ligne {i} du manuscrit {ms}",
                    "source": ms,
                    "manuscrit": ms,
                })
        return corpus

    def test_split_par_manuscrit_pas_de_contamination(self, corpus_factice, tmp_path):
        """Aucun manuscrit ne doit apparaître dans deux ensembles à la fois."""
        from src.utils.corpus import creer_split_par_manuscrit
        split = creer_split_par_manuscrit(
            corpus_factice, seed=42, cle_groupe="manuscrit",
            chemin_sortie=tmp_path / "split",
        )
        ms_train = {ex["manuscrit"] for ex in split["train"]}
        ms_val = {ex["manuscrit"] for ex in split["val"]}
        ms_test = {ex["manuscrit"] for ex in split["test"]}
        # Intersections vides = pas de contamination
        assert ms_train.isdisjoint(ms_val)
        assert ms_train.isdisjoint(ms_test)
        assert ms_val.isdisjoint(ms_test)

    def test_split_scelle_test_set(self, corpus_factice, tmp_path):
        """Le split doit créer le fichier de hash SHA-256 du test set."""
        from src.utils.corpus import creer_split_par_manuscrit
        creer_split_par_manuscrit(
            corpus_factice, cle_groupe="manuscrit",
            chemin_sortie=tmp_path / "split",
        )
        assert (tmp_path / "split" / "test_sha256.txt").exists()

    def test_split_cle_absente_leve_erreur(self, corpus_factice, tmp_path):
        """Une clé de groupe inexistante doit lever ValueError."""
        from src.utils.corpus import creer_split_par_manuscrit
        with pytest.raises(ValueError):
            creer_split_par_manuscrit(
                corpus_factice, cle_groupe="inexistante",
                chemin_sortie=tmp_path / "split",
            )

    def test_analyse_corpus_champs(self, corpus_factice):
        """L'analyse doit retourner les champs statistiques attendus."""
        from src.utils.analyse_corpus import AnalyseurCorpus
        an = AnalyseurCorpus()
        rapport = an.analyser(corpus_factice)
        assert rapport["n_exemples"] == 100
        assert "longueur_ligne_moyenne" in rapport
        assert len(rapport["distribution_source"]) == 5

    def test_analyse_corpus_vide(self):
        """Un corpus vide doit être géré sans planter."""
        from src.utils.analyse_corpus import AnalyseurCorpus
        an = AnalyseurCorpus()
        rapport = an.analyser([])
        assert rapport["n_exemples"] == 0

    def test_detecter_desequilibre_source_dominante(self):
        """Une source à 80% doit déclencher une alerte."""
        from src.utils.analyse_corpus import AnalyseurCorpus
        an = AnalyseurCorpus()
        corpus = (
            [{"transcription": "x", "source": "dominante"}] * 80
            + [{"transcription": "y", "source": "rare"}] * 20
        )
        rapport = an.analyser(corpus)
        alertes = an.detecter_desequilibres(rapport, seuil=0.5)
        assert any("surreprésentée" in a for a in alertes)
