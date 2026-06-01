"""Point d'entrée principal : calcul et sauvegarde des cartes de saillance.

Usage:
    python makeSMaps.py <image_path> [--output-dir <dir>] [--no-viz]

Exemple:
    python makeSMaps.py ./data/Tour_Eiffel_Wikimedia_Commons.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from pySaliencyMap import pySaliencyMap


def get_smaps(image_path: str):
    """Charge une image et calcule les cartes de saillance.

    Args:
        image_path: Chemin vers l'image BGR à analyser.

    Returns:
        Tuple (img, saliency_map, binarized_map, salient_region).

    Raises:
        FileNotFoundError: Si le fichier image n'existe pas.
        ValueError: Si l'image ne peut pas être décodée.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image introuvable : {path.resolve()}")

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(
            f"Impossible de décoder l'image '{path}'. "
            "Vérifiez que le fichier est un format supporté par OpenCV (jpg, png, bmp…)."
        )

    img_height, img_width = img.shape[:2]
    sm = pySaliencyMap(img_width, img_height)

    saliency_map   = sm.SMGetSM(img)
    binarized_map  = sm.SMGetBinarizedSM(img)
    salient_region = sm.SMGetSalientRegion(img)

    return img, saliency_map, binarized_map, salient_region


def save_smaps(saliency_map, binarized_map, salient_region, output_dir: str = "./data") -> None:
    """Sauvegarde les cartes de saillance dans le répertoire de sortie.

    Args:
        saliency_map: Carte de saillance normalisée [0, 1].
        binarized_map: Carte binarisée (seuillage OTSU).
        salient_region: Région saillante extraite (GrabCut).
        output_dir: Répertoire de destination (créé si absent).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out / "im_saliency_map.png"),     np.array(saliency_map * 255))
    cv2.imwrite(str(out / "im_saliency_bin_map.png"), binarized_map)
    cv2.imwrite(str(out / "im_salient_region.png"),   salient_region)
    print(f"Cartes sauvegardées dans : {out.resolve()}")


def viz_smaps(img, saliency_map, binarized_map, salient_region) -> None:
    """Affiche les 4 cartes dans une fenêtre matplotlib 2×2.

    Args:
        img: Image originale (BGR).
        saliency_map: Carte de saillance normalisée [0, 1].
        binarized_map: Carte binarisée.
        salient_region: Région saillante extraite.
    """
    plt.subplot(2, 2, 1), plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Input image"), plt.axis("off")

    plt.subplot(2, 2, 2), plt.imshow(saliency_map, cmap="gray")
    plt.title("Saliency map"), plt.axis("off")

    plt.subplot(2, 2, 3), plt.imshow(binarized_map, cmap="gray")
    plt.title("Binarized saliency map"), plt.axis("off")

    plt.subplot(2, 2, 4), plt.imshow(cv2.cvtColor(salient_region, cv2.COLOR_BGR2RGB))
    plt.title("Salient region"), plt.axis("off")

    plt.tight_layout()
    plt.show()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Calcule et sauvegarde les cartes de saillance (modèle Itti & Koch)."
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        default="./data/Tour_Eiffel_Wikimedia_Commons.jpg",
        help="Chemin vers l'image d'entrée (défaut: image Tour Eiffel incluse).",
    )
    parser.add_argument(
        "--output-dir",
        default="./data",
        help="Répertoire de sortie pour les cartes générées (défaut: ./data).",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Désactive l'affichage matplotlib (mode headless).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()

    img, saliency_map, binarized_map, salient_region = get_smaps(args.image_path)
    save_smaps(saliency_map, binarized_map, salient_region, output_dir=args.output_dir)

    if not args.no_viz:
        viz_smaps(img, saliency_map, binarized_map, salient_region)
