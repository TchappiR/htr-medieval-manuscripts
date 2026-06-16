"""
Segmentation de structure de page et extraction des lignes de texte.

Ce module implémente :
- La segmentation layout (zones texte / illustration / marge)
- L'extraction des lignes de base via Kraken BLLA
- L'export des polygones au format PAGE XML

Le format PAGE XML est le standard pour l'encodage de la structure
de page en humanités numériques (compatible eScriptorium, Kraken).

Utilisation :
    from src.segmentation.segmenteur import Segmenteur
    seg = Segmenteur()
    resultat = seg.segmenter(image_pil)
    seg.exporter_page_xml(resultat, "sortie/page_001.xml", image_pil)
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.dom import minidom

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class LigneTexte:
    """Représente une ligne de texte segmentée.

    Attributes:
        id_ligne: Identifiant unique de la ligne.
        polygone: Liste de points (x, y) du polygone de la ligne.
        baseline: Liste de points (x, y) de la ligne de base.
        confiance_segmentation: Score de confiance [0, 1].
        ordre_lecture: Position dans l'ordre de lecture (0-indexé).
    """
    id_ligne: str
    polygone: list[tuple[int, int]]
    baseline: list[tuple[int, int]]
    confiance_segmentation: float = 1.0
    ordre_lecture: int = 0


@dataclass
class ResultatSegmentation:
    """Résultat complet de la segmentation d'une page.

    Attributes:
        id_page: Identifiant de la page source.
        chemin_image: Chemin vers l'image source.
        largeur: Largeur de l'image en pixels.
        hauteur: Hauteur de l'image en pixels.
        lignes: Liste des lignes détectées dans l'ordre de lecture.
        zones_texte: Polygones des régions de texte.
        zones_illustration: Polygones des régions d'illustration.
    """
    id_page: str
    chemin_image: str
    largeur: int
    hauteur: int
    lignes: list[LigneTexte] = field(default_factory=list)
    zones_texte: list[list[tuple[int, int]]] = field(default_factory=list)
    zones_illustration: list[list[tuple[int, int]]] = field(default_factory=list)


class Segmenteur:
    """Segmenteur de pages de manuscrits anciens.

    Utilise Kraken BLLA pour la détection des lignes de base
    et SAM/dhSegment optionnel pour la segmentation layout.

    Args:
        modele_kraken: Chemin ou identifiant HuggingFace du modèle Kraken.
        utiliser_sam: Active SAM pour la segmentation layout globale.
        device: 'cpu' ou 'cuda'.

    Example:
        >>> seg = Segmenteur()
        >>> res = seg.segmenter(image_pil, id_page="ms_001_f001r")
        >>> seg.exporter_page_xml(res, "sortie/ms_001_f001r.xml", image_pil)
    """

    MODELE_KRAKEN_DEFAUT = "HTR-United/cremma-medieval"

    def __init__(
        self,
        modele_kraken: str | None = None,
        utiliser_sam: bool = False,
        device: str = "cpu",
    ):
        self.modele_kraken = modele_kraken or self.MODELE_KRAKEN_DEFAUT
        self.utiliser_sam = utiliser_sam
        self.device = device
        self._modele_charge = False

    def _charger_modele(self) -> None:
        """Charge le modèle Kraken en mémoire (lazy loading).

        Raises:
            ImportError: Si kraken n'est pas installé.
            RuntimeError: Si le modèle ne peut pas être chargé.
        """
        if self._modele_charge:
            return
        try:
            from kraken import blla
            from kraken.lib import models
            log.info(f"Chargement du modèle Kraken : {self.modele_kraken}")
            self._blla = blla
            self._modele_charge = True
        except ImportError as e:
            raise ImportError(
                "Kraken n'est pas installé. Exécutez : pip install kraken"
            ) from e

    def segmenter(
        self,
        image: Image.Image,
        id_page: str = "page_001",
        chemin_image: str = "",
    ) -> ResultatSegmentation:
        """Segmente une image de page et retourne les lignes avec polygones.

        Args:
            image: Image PIL prétraitée (idéalement mode L après binarisation).
            id_page: Identifiant unique de la page.
            chemin_image: Chemin vers l'image source (pour PAGE XML).

        Returns:
            ResultatSegmentation avec toutes les lignes et leurs polygones.

        Raises:
            RuntimeError: Si Kraken échoue sur l'image.

        Example:
            >>> res = segmenteur.segmenter(img, id_page="BNF_ms_001_f001r")
            >>> print(f"{len(res.lignes)} lignes détectées")
        """
        self._charger_modele()

        image_rgb = image.convert("RGB")
        largeur, hauteur = image_rgb.size

        resultat = ResultatSegmentation(
            id_page=id_page,
            chemin_image=chemin_image or id_page,
            largeur=largeur,
            hauteur=hauteur,
        )

        try:
            # Segmentation Kraken BLLA
            seg_kraken = self._blla.segment(image_rgb, device=self.device)
            lignes = self._convertir_lignes_kraken(seg_kraken)
            resultat.lignes = lignes
            log.info(f"Page {id_page} : {len(lignes)} lignes détectées")
        except Exception as e:
            log.error(f"Erreur segmentation Kraken sur {id_page}: {e}")
            raise RuntimeError(f"Segmentation échouée : {e}") from e

        return resultat

    def segmenter_lot(
        self,
        images: list[Image.Image],
        ids_pages: list[str] | None = None,
    ) -> list[ResultatSegmentation]:
        """Segmente un lot d'images.

        Args:
            images: Liste d'images PIL.
            ids_pages: Identifiants optionnels (page_000, page_001... par défaut).

        Returns:
            Liste de ResultatSegmentation dans le même ordre.

        Example:
            >>> resultats = segmenteur.segmenter_lot(images, ids_pages)
        """
        if ids_pages is None:
            ids_pages = [f"page_{i:04d}" for i in range(len(images))]

        resultats = []
        for img, id_page in zip(images, ids_pages):
            try:
                resultats.append(self.segmenter(img, id_page=id_page))
            except RuntimeError as e:
                log.warning(f"Segmentation échouée pour {id_page}: {e}")
                # Retourne un résultat vide plutôt que de planter
                largeur, hauteur = img.size
                resultats.append(ResultatSegmentation(
                    id_page=id_page, chemin_image=id_page,
                    largeur=largeur, hauteur=hauteur,
                ))
        return resultats

    def exporter_page_xml(
        self,
        resultat: ResultatSegmentation,
        chemin_sortie: str | Path,
        image: Image.Image | None = None,
    ) -> Path:
        """Exporte la segmentation au format PAGE XML (standard PRIMA).

        Le format PAGE XML est lisible par eScriptorium, Transkribus
        et tous les outils d'annotation collaborative HTR.

        Args:
            resultat: Résultat de segmentation à exporter.
            chemin_sortie: Chemin du fichier XML de sortie.
            image: Image source optionnelle (pour les métadonnées).

        Returns:
            Chemin vers le fichier PAGE XML créé.

        Example:
            >>> chemin = seg.exporter_page_xml(res, "output/page_001.xml")
        """
        chemin_sortie = Path(chemin_sortie)
        chemin_sortie.parent.mkdir(parents=True, exist_ok=True)

        # Namespace PAGE XML
        ns = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
        ET.register_namespace("", ns)

        # Élément racine
        root = ET.Element(f"{{{ns}}}PcGts")
        root.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")

        # Métadonnées
        metadata = ET.SubElement(root, f"{{{ns}}}Metadata")
        ET.SubElement(metadata, f"{{{ns}}}Creator").text = "HTR Medieval Pipeline"
        ET.SubElement(metadata, f"{{{ns}}}Created").text = datetime.utcnow().isoformat()

        # Page
        page_elem = ET.SubElement(root, f"{{{ns}}}Page")
        page_elem.set("imageFilename", resultat.chemin_image)
        page_elem.set("imageWidth", str(resultat.largeur))
        page_elem.set("imageHeight", str(resultat.hauteur))

        # Région de texte principale
        text_region = ET.SubElement(page_elem, f"{{{ns}}}TextRegion")
        text_region.set("id", f"r_{resultat.id_page}")
        text_region.set("type", "paragraph")

        # Polygone de la région (cadre complet pour l'instant)
        coords_region = ET.SubElement(text_region, f"{{{ns}}}Coords")
        coords_region.set("points", (
            f"0,0 {resultat.largeur},0 "
            f"{resultat.largeur},{resultat.hauteur} 0,{resultat.hauteur}"
        ))

        # Lignes de texte
        for ligne in resultat.lignes:
            text_line = ET.SubElement(text_region, f"{{{ns}}}TextLine")
            text_line.set("id", ligne.id_ligne)

            # Polygone
            coords_ligne = ET.SubElement(text_line, f"{{{ns}}}Coords")
            coords_ligne.set("points", self._points_vers_str(ligne.polygone))

            # Baseline
            baseline_elem = ET.SubElement(text_line, f"{{{ns}}}Baseline")
            baseline_elem.set("points", self._points_vers_str(ligne.baseline))

        # Indentation XML
        xml_str = minidom.parseString(ET.tostring(root, encoding="unicode")).toprettyxml(
            indent="  ", encoding=None
        )
        # Retirer la déclaration XML ajoutée par minidom
        xml_str = "\n".join(xml_str.split("\n")[1:])

        with open(chemin_sortie, "w", encoding="utf-8") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write(xml_str)

        log.info(f"PAGE XML exporté : {chemin_sortie} ({len(resultat.lignes)} lignes)")
        return chemin_sortie

    # --- Méthodes privées ---

    def _convertir_lignes_kraken(self, seg_kraken) -> list[LigneTexte]:
        """Convertit la sortie Kraken en liste de LigneTexte.

        Args:
            seg_kraken: Objet de segmentation retourné par kraken.blla.segment().

        Returns:
            Liste de LigneTexte triée par ordre de lecture.
        """
        lignes = []
        for i, ligne in enumerate(seg_kraken.lines):
            # Kraken retourne des polygones comme liste de (x,y)
            polygone = [(int(p[0]), int(p[1])) for p in ligne.boundary]
            baseline = [(int(p[0]), int(p[1])) for p in ligne.baseline]

            lignes.append(LigneTexte(
                id_ligne=f"l_{i:04d}",
                polygone=polygone,
                baseline=baseline,
                confiance_segmentation=getattr(ligne, "score", 1.0),
                ordre_lecture=i,
            ))
        return lignes

    @staticmethod
    def _points_vers_str(points: list[tuple[int, int]]) -> str:
        """Convertit une liste de points en chaîne PAGE XML.

        Args:
            points: Liste de tuples (x, y).

        Returns:
            Chaîne au format 'x1,y1 x2,y2 ...'

        Example:
            >>> Segmenteur._points_vers_str([(0,0),(100,0),(100,50)])
            '0,0 100,0 100,50'
        """
        return " ".join(f"{x},{y}" for x, y in points)

    @staticmethod
    def calculer_iou(
        polygone_pred: list[tuple[int, int]],
        polygone_ref: list[tuple[int, int]],
        taille_image: tuple[int, int],
    ) -> float:
        """Calcule l'IoU entre deux polygones via masques raster.

        Args:
            polygone_pred: Points du polygone prédit.
            polygone_ref: Points du polygone de référence.
            taille_image: (largeur, hauteur) de l'image en pixels.

        Returns:
            Score IoU entre 0.0 et 1.0.

        Example:
            >>> iou = Segmenteur.calculer_iou(pred, ref, (1000, 1400))
            >>> print(f"IoU = {iou:.3f}")
        """
        import cv2

        w, h = taille_image
        masque_pred = np.zeros((h, w), dtype=np.uint8)
        masque_ref = np.zeros((h, w), dtype=np.uint8)

        if polygone_pred:
            pts_pred = np.array(polygone_pred, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(masque_pred, [pts_pred], 1)

        if polygone_ref:
            pts_ref = np.array(polygone_ref, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(masque_ref, [pts_ref], 1)

        intersection = np.logical_and(masque_pred, masque_ref).sum()
        union = np.logical_or(masque_pred, masque_ref).sum()

        return float(intersection / union) if union > 0 else 0.0
