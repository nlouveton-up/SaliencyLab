#-------------------------------------------------------------------------------
# Name:        main_webcam
# Purpose:     Testing the package pySaliencyMap with a webcam (real-time)
#
# Author:      Akisato Kimura <akisato@ieee.org>  (updated)
# Licence:     All rights reserved
#-------------------------------------------------------------------------------
"""Flux webcam en temps réel avec carte de saillance.

L'objet pySaliencyMap est créé une seule fois et réutilisé à chaque frame,
ce qui permet au flux optique de fonctionner correctement (prev_frame conservé).

Appuyez sur 'q' pour quitter.
"""

import sys

import cv2

from pySaliencyMap import pySaliencyMap


def run_webcam(device: int = 0) -> None:
    """Lance la capture webcam et affiche la carte de saillance en temps réel.

    Args:
        device: Index de la caméra OpenCV (0 = caméra par défaut).

    Raises:
        RuntimeError: Si la caméra ne peut pas être ouverte.
    """
    capture = cv2.VideoCapture(device)
    if not capture.isOpened():
        raise RuntimeError(
            f"Impossible d'ouvrir la caméra (device={device}). "
            "Vérifiez qu'une webcam est connectée et non utilisée par une autre application."
        )

    # Lire une première frame pour connaître les dimensions
    retval, frame = capture.read()
    if not retval or frame is None:
        capture.release()
        raise RuntimeError("Impossible de lire la première frame de la caméra.")

    frame_height, frame_width = frame.shape[:2]
    # L'objet est créé UNE SEULE FOIS et réutilisé : prev_frame est conservé
    # entre les frames, ce qui active le calcul du flux optique.
    sm = pySaliencyMap(frame_width, frame_height)

    print(f"Webcam ouverte : {frame_width}×{frame_height}. Appuyez sur 'q' pour quitter.")

    while True:
        retval, frame = capture.read()
        if not retval or frame is None:
            print("Flux interrompu.")
            break

        saliency_map = sm.SMGetSM(frame)

        cv2.imshow("Input image",  cv2.flip(frame,        1))
        cv2.imshow("Saliency map", cv2.flip(saliency_map, 1))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    device = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    run_webcam(device)
