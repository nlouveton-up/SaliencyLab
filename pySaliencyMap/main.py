#-------------------------------------------------------------------------------
# Name:        main
# Purpose:     Testing the package pySaliencyMap on a static image
#
# Author:      Akisato Kimura <akisato@ieee.org>  (updated)
# Licence:     All rights reserved
#-------------------------------------------------------------------------------
"""Test rapide du package pySaliencyMap sur une image statique.

Usage:
    python pySaliencyMap/main.py <image_path>

Exemple:
    python pySaliencyMap/main.py ./data/Tour_Eiffel_Wikimedia_Commons.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from pySaliencyMap import pySaliencyMap


def main(image_path: str) -> None:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image introuvable : {path.resolve()}")

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Impossible de décoder l'image : {path}")

    img_height, img_width = img.shape[:2]
    sm = pySaliencyMap(img_width, img_height)

    saliency_map   = sm.SMGetSM(img)
    binarized_map  = sm.SMGetBinarizedSM(img)
    salient_region = sm.SMGetSalientRegion(img)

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
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calcule la saillance d'une image.")
    parser.add_argument("image_path", help="Chemin vers l'image d'entrée.")
    args = parser.parse_args()
    main(args.image_path)
