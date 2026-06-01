"""Définitions et configuration pour le modèle de saillance Itti & Koch (1998).

Ce module expose deux interfaces :
1. ``SaliencyConfig`` : dataclass Python (recommandée) — paramétrage explicite,
   validé à l'instanciation, facile à passer en argument.
2. Variables de module (rétro-compatibilité) — conservées pour ne pas casser
   le code existant qui importe ``pySaliencyMapDefs.weight_intensity`` etc.

Usage recommandé (nouveau code) ::

    from pySaliencyMap.pySaliencyMapDefs import SaliencyConfig
    cfg = SaliencyConfig()                   # valeurs par défaut
    cfg = SaliencyConfig(weight_motion=0.0)  # image statique, sans mouvement

Usage de rétro-compatibilité (ancien code) ::

    from pySaliencyMap import pySaliencyMapDefs
    wi = pySaliencyMapDefs.weight_intensity  # fonctionne toujours
"""

#-------------------------------------------------------------------------------
# Author:      Akisato Kimura <akisato@ieee.org>
# Created:     April 24, 2014
# Copyright:   (c) Akisato Kimura 2014-
# Licence:     All rights reserved
#-------------------------------------------------------------------------------

from dataclasses import dataclass, field
from typing import List

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# SaliencyConfig — interface recommandée
# ---------------------------------------------------------------------------

@dataclass
class SaliencyConfig:
    """Paramètres de configuration du modèle de saillance Itti & Koch (1998).

    Tous les paramètres ont des valeurs par défaut correspondant aux réglages
    de l'article original. Passez une instance à ``pySaliencyMap`` pour
    personnaliser le comportement sans modifier les globals du module.

    Attributes:
        weight_intensity:   Poids de la conspicuity map d'intensité (défaut 0.30).
        weight_color:       Poids de la conspicuity map de couleur (défaut 0.30).
        weight_orientation: Poids de la conspicuity map d'orientation (défaut 0.20).
        weight_motion:      Poids de la conspicuity map de mouvement (défaut 0.20).
            Note: les 4 poids doivent sommer à 1.0.

        farne_pyr_scale:    Échelle de la pyramide pour Farneback (défaut 0.5).
        farne_levels:       Niveaux de pyramide pour Farneback (défaut 3).
        farne_winsize:      Taille de fenêtre pour Farneback (défaut 15).
        farne_iterations:   Nombre d'itérations pour Farneback (défaut 3).
        farne_poly_n:       Degré polynomial pour Farneback (défaut 5).
        farne_poly_sigma:   Sigma polynomial pour Farneback (défaut 1.2).
        farne_flags:        Flags OpenCV pour Farneback (défaut 0).

        default_step_local: Taille des blocs pour la détection des maxima locaux
            en pixels (défaut 16).

        bilateral_d:           Diamètre du filtre bilatéral (défaut 7).
        bilateral_sigma_color: Sigma couleur du filtre bilatéral (défaut 3.0).
        bilateral_sigma_space: Sigma espace du filtre bilatéral (défaut 1.55).
    """
    # Poids des features (doivent sommer à 1.0)
    weight_intensity:   float = 0.30
    weight_color:       float = 0.30
    weight_orientation: float = 0.20
    weight_motion:      float = 0.20

    # Paramètres du flux optique Farneback
    farne_pyr_scale:  float = 0.5
    farne_levels:     int   = 3
    farne_winsize:    int   = 15
    farne_iterations: int   = 3
    farne_poly_n:     int   = 5
    farne_poly_sigma: float = 1.2
    farne_flags:      int   = 0

    # Détection des maxima locaux
    default_step_local: int = 16

    # Filtre bilatéral final
    bilateral_d:           int   = 7
    bilateral_sigma_color: float = 3.0
    bilateral_sigma_space: float = 1.55

    def __post_init__(self) -> None:
        """Valide la cohérence des paramètres à l'instanciation.

        Raises:
            ValueError: Si les poids ne somment pas à 1.0 (tolérance 1e-9).
        """
        total = (self.weight_intensity + self.weight_color
                 + self.weight_orientation + self.weight_motion)
        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                f"Les poids des features doivent sommer à 1.0, obtenu {total:.10f}. "
                "Ajustez weight_intensity, weight_color, weight_orientation, weight_motion."
            )


# ---------------------------------------------------------------------------
# Kernels de Gabor (partagés par SaliencyConfig et les globals)
# ---------------------------------------------------------------------------

# Filtre de Gabor 0° (horizontal) — 9×9, précalculé
GaborKernel_0: List[List[float]] = [
    [ 1.85212E-06,  1.28181E-05, -0.000350433, -0.000136537,  0.002010422, -0.000136537, -0.000350433,  1.28181E-05,  1.85212E-06 ],
    [ 2.80209E-05,  0.000193926, -0.005301717, -0.002065674,  0.030415784, -0.002065674, -0.005301717,  0.000193926,  2.80209E-05 ],
    [ 0.000195076,  0.001350077, -0.036909595, -0.014380852,  0.211749204, -0.014380852, -0.036909595,  0.001350077,  0.000195076 ],
    [ 0.000624940,  0.004325061, -0.118242318, -0.046070008,  0.678352526, -0.046070008, -0.118242318,  0.004325061,  0.000624940 ],
    [ 0.000921261,  0.006375831, -0.174308068, -0.067914552,  1.000000000, -0.067914552, -0.174308068,  0.006375831,  0.000921261 ],
    [ 0.000624940,  0.004325061, -0.118242318, -0.046070008,  0.678352526, -0.046070008, -0.118242318,  0.004325061,  0.000624940 ],
    [ 0.000195076,  0.001350077, -0.036909595, -0.014380852,  0.211749204, -0.014380852, -0.036909595,  0.001350077,  0.000195076 ],
    [ 2.80209E-05,  0.000193926, -0.005301717, -0.002065674,  0.030415784, -0.002065674, -0.005301717,  0.000193926,  2.80209E-05 ],
    [ 1.85212E-06,  1.28181E-05, -0.000350433, -0.000136537,  0.002010422, -0.000136537, -0.000350433,  1.28181E-05,  1.85212E-06 ],
]

# Filtre de Gabor 45°
GaborKernel_45: List[List[float]] = [
    [  4.04180E-06,  2.25320E-05, -0.000279806, -0.001028923,  3.79931E-05,  0.000744712,  0.000132863, -9.04408E-06, -1.01551E-06 ],
    [  2.25320E-05,  0.000925120,  0.002373205, -0.013561362, -0.022947700,  0.000389916,  0.003516954,  0.000288732, -9.04408E-06 ],
    [ -0.000279806,  0.002373205,  0.044837725,  0.052928748, -0.139178011, -0.108372072,  0.000847346,  0.003516954,  0.000132863 ],
    [ -0.001028923, -0.013561362,  0.052928748,  0.460162150,  0.249959607, -0.302454279, -0.108372072,  0.000389916,  0.000744712 ],
    [  3.79931E-05, -0.022947700, -0.139178011,  0.249959607,  1.000000000,  0.249959607, -0.139178011, -0.022947700,  3.79931E-05 ],
    [  0.000744712,  0.003899160, -0.108372072, -0.302454279,  0.249959607,  0.460162150,  0.052928748, -0.013561362, -0.001028923 ],
    [  0.000132863,  0.003516954,  0.000847346, -0.108372072, -0.139178011,  0.052928748,  0.044837725,  0.002373205, -0.000279806 ],
    [ -9.04408E-06,  0.000288732,  0.003516954,  0.000389916, -0.022947700, -0.013561362,  0.002373205,  0.000925120,  2.25320E-05 ],
    [ -1.01551E-06, -9.04408E-06,  0.000132863,  0.000744712,  3.79931E-05, -0.001028923, -0.000279806,  2.25320E-05,  4.04180E-06 ],
]

# Filtre de Gabor 90° (vertical)
GaborKernel_90: List[List[float]] = [
    [  1.85212E-06,  2.80209E-05,  0.000195076,  0.000624940,  0.000921261,  0.000624940,  0.000195076,  2.80209E-05,  1.85212E-06 ],
    [  1.28181E-05,  0.000193926,  0.001350077,  0.004325061,  0.006375831,  0.004325061,  0.001350077,  0.000193926,  1.28181E-05 ],
    [ -0.000350433, -0.005301717, -0.036909595, -0.118242318, -0.174308068, -0.118242318, -0.036909595, -0.005301717, -0.000350433 ],
    [ -0.000136537, -0.002065674, -0.014380852, -0.046070008, -0.067914552, -0.046070008, -0.014380852, -0.002065674, -0.000136537 ],
    [  0.002010422,  0.030415784,  0.211749204,  0.678352526,  1.000000000,  0.678352526,  0.211749204,  0.030415784,  0.002010422 ],
    [ -0.000136537, -0.002065674, -0.014380852, -0.046070008, -0.067914552, -0.046070008, -0.014380852, -0.002065674, -0.000136537 ],
    [ -0.000350433, -0.005301717, -0.036909595, -0.118242318, -0.174308068, -0.118242318, -0.036909595, -0.005301717, -0.000350433 ],
    [  1.28181E-05,  0.000193926,  0.001350077,  0.004325061,  0.006375831,  0.004325061,  0.001350077,  0.000193926,  1.28181E-05 ],
    [  1.85212E-06,  2.80209E-05,  0.000195076,  0.000624940,  0.000921261,  0.000624940,  0.000195076,  2.80209E-05,  1.85212E-06 ],
]

# Filtre de Gabor 135°
GaborKernel_135: List[List[float]] = [
    [ -1.01551E-06, -9.04408E-06,  0.000132863,  0.000744712,  3.79931E-05, -0.001028923, -0.000279806,  2.2532E-05,  4.0418E-06  ],
    [ -9.04408E-06,  0.000288732,  0.003516954,  0.000389916, -0.022947700, -0.013561362,  0.002373205,  0.00092512,  2.2532E-05  ],
    [  0.000132863,  0.003516954,  0.000847346, -0.108372072, -0.139178011,  0.052928748,  0.044837725,  0.002373205, -0.000279806 ],
    [  0.000744712,  0.000389916, -0.108372072, -0.302454279,  0.249959607,  0.46016215,   0.052928748, -0.013561362, -0.001028923 ],
    [  3.79931E-05, -0.022947700, -0.139178011,  0.249959607,  1.000000000,  0.249959607, -0.139178011, -0.0229477,   3.79931E-05 ],
    [ -0.001028923, -0.013561362,  0.052928748,  0.460162150,  0.249959607, -0.302454279, -0.108372072,  0.000389916,  0.000744712 ],
    [ -0.000279806,  0.002373205,  0.044837725,  0.052928748, -0.139178011, -0.108372072,  0.000847346,  0.003516954,  0.000132863 ],
    [  2.25320E-05,  0.000925120,  0.002373205, -0.013561362, -0.022947700,  0.000389916,  0.003516954,  0.000288732, -9.04408E-06 ],
    [  4.04180E-06,  2.25320E-05, -0.000279806, -0.001028923,  3.79931E-05,  0.000744712,  0.000132863, -9.04408E-06, -1.01551E-06 ],
]


# ---------------------------------------------------------------------------
# Variables de module — rétro-compatibilité avec l'ancien code
# ---------------------------------------------------------------------------

_default = SaliencyConfig()

# Poids des features
weight_intensity:   float = _default.weight_intensity
weight_color:       float = _default.weight_color
weight_orientation: float = _default.weight_orientation
weight_motion:      float = _default.weight_motion

# Paramètres Farneback
farne_pyr_scale:  float = _default.farne_pyr_scale
farne_levels:     int   = _default.farne_levels
farne_winsize:    int   = _default.farne_winsize
farne_iterations: int   = _default.farne_iterations
farne_poly_n:     int   = _default.farne_poly_n
farne_poly_sigma: float = _default.farne_poly_sigma
farne_flags:      int   = _default.farne_flags

# Maxima locaux
default_step_local: int = _default.default_step_local
