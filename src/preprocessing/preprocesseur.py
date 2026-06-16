"""
Pipeline de prétraitement des images de manuscrits anciens.

Chaîne de traitement documentaire :
1. Correction d'inclinaison (deskewing)
2. Amélioration du contraste par CLAHE
3. Binarisation adaptative (Sauvola)
4. Détection et masquage des zones enluminées

Chaque étape est paramétrable et peut être activée/désactivée
via un fichier de configuration YAML.

Utilisation :
    from src.preprocessing.preprocesseur import Preprocesseur
    pp = Preprocesseur.depuis_config("configs/preprocessing.yaml")
    image_traitee = pp.traiter(image_pil)
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class ConfigPreprocesseur:
    """Paramètres du pipeline de prétraitement.

    Attributes:
        activer_deskew: Active la correction d'inclinaison.
        activer_clahe: Active l'égalisation CLAHE.
        clahe_clip_limit: Limite de contraste pour CLAHE (2.0–8.0).
        clahe_tile_grid: Taille des tuiles CLAHE (8x8 typique).
        activer_binarisation: Active la binarisation Sauvola.
        sauvola_window: Taille de la fenêtre Sauvola (doit être impair).
        sauvola_k: Paramètre k de Sauvola (0.2 typique).
        masquer_enluminures: Masque les régions trop colorées.
    """
    activer_deskew: bool = True
    activer_clahe: bool = True
    clahe_clip_limit: float = 3.0
    clahe_tile_grid: tuple[int, int] = field(default_factory=lambda: (8, 8))
    activer_binarisation: bool = True
    sauvola_window: int = 25
    sauvola_k: float = 0.2
    masquer_enluminures: bool = True
    saturation_seuil: int = 60  # pixels HSV au-dessus = enluminure

    @classmethod
    def pour_lignes(cls) -> "ConfigPreprocesseur":
        """Préréglage adapté aux images de LIGNES déjà extraites (CATMuS).

        Sur une ligne extraite le long de sa baseline :
        - pas de correction d'inclinaison (la ligne est déjà horizontale, et
          Hough est peu fiable sur un petit fragment) ;
        - CLAHE activé (améliore l'encre pâlie) ;
        - binarisation désactivée par défaut (TrOCR préfère le niveau de gris ;
          à activer en ablation pour mesurer son impact) ;
        - pas de masquage d'enluminures (rare au niveau ligne).

        Returns:
            Configuration adaptée aux lignes.

        Example:
            >>> pp = Preprocesseur(ConfigPreprocesseur.pour_lignes())
        """
        return cls(
            activer_deskew=False,
            activer_clahe=True,
            activer_binarisation=False,
            masquer_enluminures=False,
        )

    @classmethod
    def pour_pages(cls) -> "ConfigPreprocesseur":
        """Préréglage adapté aux PAGES entières (démo pipeline de bout en bout).

        Active toute la chaîne (deskew, CLAHE, binarisation, enluminures),
        utile pour le traitement d'un scan brut avant segmentation Kraken.

        Returns:
            Configuration complète pour pages entières.
        """
        return cls(
            activer_deskew=True,
            activer_clahe=True,
            activer_binarisation=True,
            masquer_enluminures=True,
        )


class Preprocesseur:
    """Pipeline de prétraitement d'images de manuscrits anciens.

    Applique la chaîne deskew → CLAHE → Sauvola dans l'ordre,
    avec chaque étape activable indépendamment.

    Args:
        config: Instance de ConfigPreprocesseur.

    Example:
        >>> pp = Preprocesseur(ConfigPreprocesseur(sauvola_window=31))
        >>> img_traitee = pp.traiter(image_pil)
    """

    def __init__(self, config: ConfigPreprocesseur | None = None):
        self.config = config or ConfigPreprocesseur()

    @classmethod
    def depuis_config(cls, chemin_yaml: str | Path) -> "Preprocesseur":
        """Instancie le préprocesseur depuis un fichier YAML.

        Args:
            chemin_yaml: Chemin vers le fichier de configuration.

        Returns:
            Instance configurée de Preprocesseur.

        Raises:
            FileNotFoundError: Si le fichier YAML n'existe pas.
        """
        import yaml
        chemin = Path(chemin_yaml)
        if not chemin.exists():
            raise FileNotFoundError(f"Config introuvable : {chemin}")
        with open(chemin, encoding="utf-8") as f:
            params = yaml.safe_load(f)
        return cls(ConfigPreprocesseur(**params))

    def traiter(self, image: Image.Image) -> Image.Image:
        """Applique le pipeline complet à une image PIL.

        Args:
            image: Image PIL en mode RGB ou L.

        Returns:
            Image PIL prétraitée (mode L pour binarisée, RGB sinon).

        Example:
            >>> from PIL import Image
            >>> img = Image.open("page.jpg")
            >>> img_traitee = preprocesseur.traiter(img)
        """
        img_np = np.array(image.convert("RGB"))

        if self.config.masquer_enluminures:
            img_np = self._masquer_enluminures(img_np)

        gris = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        if self.config.activer_deskew:
            gris = self._corriger_inclinaison(gris)

        if self.config.activer_clahe:
            gris = self._appliquer_clahe(gris)

        if self.config.activer_binarisation:
            gris = self._binariser_sauvola(gris)

        return Image.fromarray(gris, mode="L")

    def traiter_lot(self, images: list[Image.Image]) -> list[Image.Image]:
        """Applique le pipeline à une liste d'images.

        Args:
            images: Liste d'images PIL.

        Returns:
            Liste d'images prétraitées dans le même ordre.

        Example:
            >>> resultats = preprocesseur.traiter_lot(liste_images)
        """
        resultats = []
        for i, img in enumerate(images):
            try:
                resultats.append(self.traiter(img))
            except Exception as e:
                log.warning(f"Échec prétraitement image {i}: {e}. Image originale conservée.")
                resultats.append(img.convert("L"))
        return resultats

    # --- Méthodes privées ---

    def _corriger_inclinaison(self, image_gris: np.ndarray) -> np.ndarray:
        """Corrige l'inclinaison d'une image en niveaux de gris.

        Utilise la transformée de Hough pour détecter l'angle dominant
        des lignes de texte, puis applique une rotation affine.

        Args:
            image_gris: Image en niveaux de gris (uint8).

        Returns:
            Image redressée de même taille.
        """
        # Détection des bords
        bords = cv2.Canny(image_gris, 50, 150, apertureSize=3)
        lignes = cv2.HoughLines(bords, 1, np.pi / 180, threshold=100)

        if lignes is None:
            return image_gris

        # Calcul de l'angle médian
        angles = []
        for ligne in lignes:
            rho, theta = ligne[0]
            angle_deg = np.degrees(theta) - 90
            if -45 < angle_deg < 45:
                angles.append(angle_deg)

        if not angles:
            return image_gris

        angle_median = float(np.median(angles))

        if abs(angle_median) < 0.5:
            return image_gris  # pas de correction nécessaire

        h, w = image_gris.shape
        centre = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(centre, angle_median, 1.0)
        image_corrigee = cv2.warpAffine(
            image_gris, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        log.debug(f"Inclinaison corrigée : {angle_median:.2f}°")
        return image_corrigee

    def _appliquer_clahe(self, image_gris: np.ndarray) -> np.ndarray:
        """Applique CLAHE pour améliorer le contraste local.

        CLAHE (Contrast Limited Adaptive Histogram Equalization) améliore
        la lisibilité des caractères sur parchemin jauni ou encre pâlie.

        Args:
            image_gris: Image en niveaux de gris (uint8).

        Returns:
            Image avec contraste amélioré.
        """
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_tile_grid,
        )
        return clahe.apply(image_gris)

    def _binariser_sauvola(self, image_gris: np.ndarray) -> np.ndarray:
        """Binarise l'image par la méthode de Sauvola.

        La méthode de Sauvola est adaptée aux manuscrits car elle tient
        compte des variations locales d'illumination et de fond.

        Args:
            image_gris: Image en niveaux de gris (uint8).

        Returns:
            Image binarisée (0=noir/texte, 255=blanc/fond).
        """
        from skimage.filters import threshold_sauvola
        seuil = threshold_sauvola(
            image_gris,
            window_size=self.config.sauvola_window,
            k=self.config.sauvola_k,
        )
        binaire = (image_gris > seuil).astype(np.uint8) * 255
        return binaire

    def _masquer_enluminures(self, image_rgb: np.ndarray) -> np.ndarray:
        """Détecte et masque les régions enluminées (très colorées).

        Les zones d'enluminures ont une forte saturation HSV.
        On les remplace par du blanc pour éviter les artefacts HTR.

        Args:
            image_rgb: Image en couleur RGB (uint8).

        Returns:
            Image RGB avec les zones enluminées remplacées par du blanc.
        """
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1]
        masque_enluminure = saturation > self.config.saturation_seuil

        # Dilatation du masque pour couvrir les bordures
        kernel = np.ones((5, 5), np.uint8)
        masque_dilate = cv2.dilate(
            masque_enluminure.astype(np.uint8), kernel, iterations=2
        )

        image_sortie = image_rgb.copy()
        image_sortie[masque_dilate == 1] = [255, 255, 255]

        n_pixels = masque_dilate.sum()
        log.debug(f"Enluminures masquées : {n_pixels} pixels")
        return image_sortie
