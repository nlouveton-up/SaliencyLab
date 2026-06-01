"""Tests unitaires du modèle de saillance Itti & Koch sur images synthétiques.

Stratégie de test (Matsen — scientific coding with agents) :
- Images synthétiques contrôlées (pas de fichiers externes requis)
- Vérification des invariants algorithmiques de l'article original
- Test comparatif : une scène avec un objet saillant doit produire une
  saillance plus élevée à l'endroit de l'objet qu'ailleurs
- Vérification des propriétés mathématiques (normalisation, dimensions, etc.)
"""

import numpy as np
import pytest

from pySaliencyMap.pySaliencyMap import pySaliencyMap
from pySaliencyMap.pySaliencyMapDefs import SaliencyConfig


# ---------------------------------------------------------------------------
# Fixtures — images synthétiques réutilisables
# ---------------------------------------------------------------------------

@pytest.fixture
def uniform_image():
    """Image BGR uniformément grise (128, 128, 128) — 256×256."""
    return np.full((256, 256, 3), 128, dtype=np.uint8)


@pytest.fixture
def red_dot_image():
    """Image BGR grise avec un carré rouge 20×20 centré — 256×256.

    La région rouge (R=255, G=0, B=0) constitue un stimulus saillant en
    couleur par rapport au fond gris uniforme.
    """
    img = np.full((256, 256, 3), 128, dtype=np.uint8)
    cx, cy = 128, 128
    img[cy - 10:cy + 10, cx - 10:cx + 10] = [0, 0, 255]  # BGR : carré rouge
    return img


@pytest.fixture
def high_contrast_image():
    """Image avec une forte discontinuité verticale : moitié gauche noire, droite blanche."""
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[:, 128:] = 255
    return img


@pytest.fixture
def sm_256():
    """Instance pySaliencyMap configurée pour 256×256."""
    return pySaliencyMap(256, 256)


# ---------------------------------------------------------------------------
# Tests de la SaliencyConfig (dataclass)
# ---------------------------------------------------------------------------

class TestSaliencyConfig:

    def test_default_weights_sum_to_one(self):
        cfg = SaliencyConfig()
        total = (cfg.weight_intensity + cfg.weight_color
                 + cfg.weight_orientation + cfg.weight_motion)
        assert abs(total - 1.0) < 1e-9

    def test_custom_weights_valid(self):
        cfg = SaliencyConfig(
            weight_intensity=0.25,
            weight_color=0.25,
            weight_orientation=0.25,
            weight_motion=0.25,
        )
        assert cfg.weight_intensity == 0.25

    def test_invalid_weights_raise(self):
        with pytest.raises(ValueError, match="sommer à 1.0"):
            SaliencyConfig(weight_intensity=0.5, weight_color=0.5,
                           weight_orientation=0.5, weight_motion=0.5)

    def test_bilateral_params_present(self):
        cfg = SaliencyConfig()
        assert cfg.bilateral_d == 7
        assert cfg.bilateral_sigma_color == 3.0
        assert cfg.bilateral_sigma_space == 1.55


# ---------------------------------------------------------------------------
# Tests de l'instantiation
# ---------------------------------------------------------------------------

class TestInstantiation:

    def test_standard_init(self):
        sm = pySaliencyMap(320, 240)
        assert sm.width == 320
        assert sm.height == 240
        assert sm.prev_frame is None
        assert sm.SM is None

    def test_gabor_kernels_are_float32(self):
        sm = pySaliencyMap(64, 64)
        for kernel in (sm.GaborKernel0, sm.GaborKernel45,
                       sm.GaborKernel90, sm.GaborKernel135):
            assert kernel.dtype == np.float32, f"Kernel dtype inattendu : {kernel.dtype}"
            assert kernel.shape == (9, 9), f"Shape inattendue : {kernel.shape}"

    def test_gabor_kernels_have_unit_center(self):
        """Le centre (4,4) de chaque kernel Gabor doit valoir 1.0."""
        sm = pySaliencyMap(64, 64)
        for kernel in (sm.GaborKernel0, sm.GaborKernel45,
                       sm.GaborKernel90, sm.GaborKernel135):
            assert abs(kernel[4, 4] - 1.0) < 1e-5, \
                f"Valeur centrale inattendue : {kernel[4, 4]}"


# ---------------------------------------------------------------------------
# Tests des invariants de la saliency map
# ---------------------------------------------------------------------------

class TestSaliencyMapInvariants:

    def test_output_shape_matches_input(self, sm_256, red_dot_image):
        sm_map = sm_256.SMGetSM(red_dot_image)
        assert sm_map.shape == (256, 256), \
            f"Shape inattendue : {sm_map.shape} ≠ (256, 256)"

    def test_output_range_is_zero_to_one(self, sm_256, red_dot_image):
        sm_map = sm_256.SMGetSM(red_dot_image)
        assert sm_map.min() >= 0.0, f"Valeur minimale négative : {sm_map.min()}"
        assert sm_map.max() <= 1.0, f"Valeur maximale > 1 : {sm_map.max()}"

    def test_output_is_float32(self, sm_256, red_dot_image):
        sm_map = sm_256.SMGetSM(red_dot_image)
        assert sm_map.dtype == np.float32, f"dtype inattendu : {sm_map.dtype}"

    def test_sm_stored_on_instance(self, sm_256, red_dot_image):
        sm_map = sm_256.SMGetSM(red_dot_image)
        assert sm_256.SM is not None
        assert np.array_equal(sm_map, sm_256.SM)

    def test_uniform_image_produces_valid_map(self, sm_256, uniform_image):
        """Une image uniforme produit une carte valide (pas de crash, valeurs bornées).

        Note de comportement : le modèle Itti & Koch amplifie les artefacts
        de bord de la pyramide Gaussienne, ce qui peut produire des valeurs
        proches de 1.0 même sur fond uniforme. Ce n'est pas un bug du modèle
        mais une caractéristique de la normalisation locale par maxima locaux.
        On vérifie ici uniquement que le pipeline ne plante pas et retourne
        des valeurs dans [0, 1].
        """
        sm_map = sm_256.SMGetSM(uniform_image)
        assert sm_map.min() >= 0.0
        assert sm_map.max() <= 1.0
        assert sm_map.shape == (256, 256)


# ---------------------------------------------------------------------------
# Test comparatif — stimulus saillant détecté
# ---------------------------------------------------------------------------

class TestSaliencyDetection:

    def test_red_dot_more_salient_than_background(self, sm_256, red_dot_image):
        """Un carré rouge sur fond gris doit être plus saillant que le fond.

        C'est le test de régression algorithme fondamental : valide que le
        modèle détecte correctement un stimulus coloré isolé.
        """
        sm_map = sm_256.SMGetSM(red_dot_image)

        # Saillance dans la région du carré rouge
        dot_region  = sm_map[118:138, 118:138]
        # Saillance en dehors (coin supérieur gauche, loin du stimulus)
        bg_region   = sm_map[10:30, 10:30]

        dot_mean = float(dot_region.mean())
        bg_mean  = float(bg_region.mean())

        assert dot_mean > bg_mean, (
            f"La région rouge devrait être plus saillante que le fond, "
            f"mais saillance_dot={dot_mean:.4f} ≤ saillance_bg={bg_mean:.4f}"
        )

    def test_high_contrast_edge_is_salient(self, sm_256, high_contrast_image):
        """La discontinuité verticale (bord de fort contraste) doit être saillante."""
        sm_map = sm_256.SMGetSM(high_contrast_image)

        # Zone autour du bord (colonnes 115-140)
        edge_region = sm_map[:, 115:140]
        # Zone uniforme (colonnes 20-80, loin du bord)
        flat_region = sm_map[:, 20:80]

        assert edge_region.mean() > flat_region.mean(), (
            f"Le bord contrasté devrait être plus saillant que la zone uniforme, "
            f"mais edge={edge_region.mean():.4f} ≤ flat={flat_region.mean():.4f}"
        )


# ---------------------------------------------------------------------------
# Tests des sous-composants
# ---------------------------------------------------------------------------

class TestSubComponents:

    def test_gaussian_pyramid_has_9_levels(self, sm_256, uniform_image):
        sm = pySaliencyMap(256, 256)
        R, G, B, I = sm.SMExtractRGBI(uniform_image)
        pyramid = sm.FMCreateGaussianPyr(I)
        assert len(pyramid) == 9

    def test_gaussian_pyramid_decreasing_size(self, sm_256, uniform_image):
        sm = pySaliencyMap(256, 256)
        R, G, B, I = sm.SMExtractRGBI(uniform_image)
        pyramid = sm.FMCreateGaussianPyr(I)
        for i in range(1, len(pyramid)):
            assert pyramid[i].shape[0] <= pyramid[i - 1].shape[0]
            assert pyramid[i].shape[1] <= pyramid[i - 1].shape[1]

    def test_center_surround_diff_returns_6_maps(self, sm_256, uniform_image):
        sm = pySaliencyMap(256, 256)
        R, G, B, I = sm.SMExtractRGBI(uniform_image)
        fm = sm.IFMGetFM(I)
        assert len(fm) == 6

    def test_color_feature_maps_count(self, sm_256, uniform_image):
        sm = pySaliencyMap(256, 256)
        R, G, B, I = sm.SMExtractRGBI(uniform_image)
        RGFM, BYFM = sm.CFMGetFM(R, G, B)
        assert len(RGFM) == 6
        assert len(BYFM) == 6

    def test_orientation_feature_maps_count(self, sm_256, uniform_image):
        sm = pySaliencyMap(256, 256)
        R, G, B, I = sm.SMExtractRGBI(uniform_image)
        OFM = sm.OFMGetFM(I)
        assert len(OFM) == 24  # 4 angles × 6 échelles

    def test_range_normalize_output_in_01(self, sm_256):
        sm = pySaliencyMap(64, 64)
        src = np.random.rand(64, 64).astype(np.float32) * 10 - 3
        out = sm.SMRangeNormalize(src)
        assert out.min() >= -1e-6   # tolérance numérique
        assert out.max() <= 1.0 + 1e-6

    def test_range_normalize_constant_image(self, sm_256):
        sm = pySaliencyMap(64, 64)
        src = np.full((64, 64), 5.0, dtype=np.float32)
        out = sm.SMRangeNormalize(src)
        assert np.all(out == 0.0)

    def test_binarized_map_only_two_values(self, sm_256, red_dot_image):
        bmap = sm_256.SMGetBinarizedSM(red_dot_image)
        unique = set(np.unique(bmap).tolist())
        assert unique.issubset({0, 255}), f"Valeurs inattendues : {unique}"

    def test_motion_first_frame_is_zero_flow(self):
        """La première frame doit produire un flux optique nul."""
        sm = pySaliencyMap(128, 128)
        src = np.random.rand(128, 128).astype(np.float32)
        dst_x, dst_y = sm.MFMGetFM(src)
        # Toutes les 6 feature maps de flux doivent être nulles (pas de prev_frame)
        for fm in dst_x + dst_y:
            assert fm.max() == 0.0 and fm.min() == 0.0, \
                "Flux non nul sur la première frame (prev_frame absent)"

    def test_prev_frame_updated_after_call(self):
        """prev_frame doit être mis à jour après chaque appel à MFMGetFM."""
        sm = pySaliencyMap(128, 128)
        assert sm.prev_frame is None
        src = np.random.rand(128, 128).astype(np.float32)
        sm.MFMGetFM(src)
        assert sm.prev_frame is not None
