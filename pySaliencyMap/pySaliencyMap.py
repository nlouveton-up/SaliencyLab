"""Implémentation du modèle de saillance visuelle Itti & Koch (1998).

Ce module calcule une carte de saillance visuelle à partir d'une image BGR en
combinant quatre types de features : intensité, couleur, orientation et mouvement.

Référence:
    L. Itti, C. Koch, E. Niebur, "A Model of Saliency-Based Visual Attention for
    Rapid Scene Analysis", IEEE TPAMI, Vol. 20, No. 11, pp. 1254-1259, Nov 1998.
"""

#-------------------------------------------------------------------------------
# Author:      Akisato Kimura <akisato@ieee.org>
# Created:     April 24, 2014
# Copyright:   (c) Akisato Kimura 2014-
# Licence:     All rights reserved
#-------------------------------------------------------------------------------

from typing import List, Optional, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

from pySaliencyMap import pySaliencyMapDefs

# Alias de type pour les images et tableaux flottants OpenCV/NumPy
Image      = NDArray[np.uint8]
FloatImage = NDArray[np.float32]
PyramidLevel = NDArray[np.float32]


class pySaliencyMap:
    """Calcule la carte de saillance visuelle selon le modèle Itti & Koch (1998).

    Le pipeline combine quatre canaux de features — intensité, couleur,
    orientation et mouvement — via des pyramides Gaussiennes et des différences
    centre-pourtour, avant de les fusionner en une carte de saillance unique.

    Attributes:
        width: Largeur de l'image attendue en entrée (pixels).
        height: Hauteur de l'image attendue en entrée (pixels).
        prev_frame: Dernière frame en niveaux de gris uint8, utilisée pour le
            flux optique. ``None`` avant le premier appel à ``SMGetSM``.
        SM: Dernière carte de saillance calculée, normalisée dans [0, 1].
            ``None`` avant le premier appel à ``SMGetSM``.
        GaborKernel0: Filtre de Gabor pour l'orientation 0°  (9×9, float32).
        GaborKernel45: Filtre de Gabor pour l'orientation 45° (9×9, float32).
        GaborKernel90: Filtre de Gabor pour l'orientation 90° (9×9, float32).
        GaborKernel135: Filtre de Gabor pour l'orientation 135° (9×9, float32).
    """

    def __init__(self, width: int, height: int) -> None:
        """Initialise le calculateur de saillance pour une résolution donnée.

        Les filtres Gabor sont convertis en tableaux NumPy float32 ici une
        seule fois pour éviter une conversion répétée à chaque appel.

        Args:
            width: Largeur en pixels des images qui seront traitées.
            height: Hauteur en pixels des images qui seront traitées.
        """
        self.width  = width
        self.height = height
        self.prev_frame: Optional[Image]      = None
        self.SM:         Optional[FloatImage] = None
        # Conversion unique au démarrage : évite le coût de np.array() à chaque frame
        self.GaborKernel0   = np.array(pySaliencyMapDefs.GaborKernel_0,   dtype=np.float32)
        self.GaborKernel45  = np.array(pySaliencyMapDefs.GaborKernel_45,  dtype=np.float32)
        self.GaborKernel90  = np.array(pySaliencyMapDefs.GaborKernel_90,  dtype=np.float32)
        self.GaborKernel135 = np.array(pySaliencyMapDefs.GaborKernel_135, dtype=np.float32)

    # ------------------------------------------------------------------
    # Décomposition de l'image en canaux
    # ------------------------------------------------------------------

    def SMExtractRGBI(
        self, inputImage: Image
    ) -> Tuple[FloatImage, FloatImage, FloatImage, FloatImage]:
        """Décompose une image BGR en canaux R, G, B et Intensité normalisés.

        Les valeurs des pixels sont normalisées dans [0, 1].

        Args:
            inputImage: Image d'entrée au format BGR (uint8).

        Returns:
            Tuple (R, G, B, I) de tableaux float32 normalisés dans [0, 1] :
            - R : canal rouge.
            - G : canal vert.
            - B : canal bleu.
            - I : intensité (luminance en niveaux de gris BGR→GRAY).
        """
        src = np.float32(inputImage) * (1.0 / 255)
        B, G, R = cv2.split(src)
        I = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        return R, G, B, I

    # ------------------------------------------------------------------
    # Feature maps — pyramide et différences centre-pourtour
    # ------------------------------------------------------------------

    def FMCreateGaussianPyr(self, src: FloatImage) -> List[FloatImage]:
        """Construit une pyramide Gaussienne à 9 niveaux.

        Chaque niveau est obtenu par sous-échantillonnage pyrDown (facteur 2).
        L'indice 0 correspond à l'image originale ; l'indice 8 à la résolution
        la plus basse (environ image/256 en surface).

        Args:
            src: Image source float32.

        Returns:
            Liste de 9 tableaux float32 (niveau 0 = original, niveau 8 = plus petit).
        """
        dst: List[FloatImage] = [src]
        for i in range(1, 9):
            dst.append(cv2.pyrDown(dst[i - 1]))
        return dst

    def FMCenterSurroundDiff(
        self, GaussianMaps: List[FloatImage]
    ) -> List[FloatImage]:
        """Calcule les différences centre-pourtour sur une pyramide Gaussienne.

        Pour chaque échelle centre s ∈ {2, 3, 4}, deux pourtours sont considérés :
        s+3 et s+4. Le pourtour est redimensionné à la taille du centre avant
        le calcul de la différence absolue, ce qui donne 6 feature maps.

        Args:
            GaussianMaps: Pyramide Gaussienne (au moins 9 niveaux) issue de
                ``FMCreateGaussianPyr``.

        Returns:
            Liste de 6 feature maps float32 représentant les contrastes
            centre-pourtour aux différentes échelles.
        """
        dst: List[FloatImage] = []
        for s in range(2, 5):
            h, w = GaussianMaps[s].shape[:2]
            size_wh = (w, h)  # OpenCV attend (width, height)
            for delta in (3, 4):
                surround = cv2.resize(GaussianMaps[s + delta], size_wh,
                                      interpolation=cv2.INTER_LINEAR)
                dst.append(cv2.absdiff(GaussianMaps[s], surround))
        return dst

    def FMGaussianPyrCSD(self, src: FloatImage) -> List[FloatImage]:
        """Raccourci : pyramide Gaussienne suivie des différences centre-pourtour.

        Args:
            src: Image source float32.

        Returns:
            Liste de 6 feature maps centre-pourtour (voir ``FMCenterSurroundDiff``).
        """
        return self.FMCenterSurroundDiff(self.FMCreateGaussianPyr(src))

    # ------------------------------------------------------------------
    # Feature maps par modalité sensorielle
    # ------------------------------------------------------------------

    def IFMGetFM(self, I: FloatImage) -> List[FloatImage]:
        """Calcule les 6 feature maps d'intensité.

        Applique directement la pipeline pyramide + centre-pourtour sur le canal
        d'intensité (luminance).

        Args:
            I: Canal d'intensité float32 normalisé dans [0, 1].

        Returns:
            Liste de 6 feature maps d'intensité.
        """
        return self.FMGaussianPyrCSD(I)

    def CFMGetFM(
        self, R: FloatImage, G: FloatImage, B: FloatImage
    ) -> Tuple[List[FloatImage], List[FloatImage]]:
        """Calcule les feature maps de couleur pour les opponences RG et BY.

        Les canaux d'opponence chromatique sont définis selon Itti & Koch :
        - RG = (R − G) / max(R, G, B)  → rouge vs vert
        - BY = (B − min(R, G)) / max(R, G, B)  → bleu vs jaune

        Les valeurs négatives sont ramenées à 0 avant le calcul pyramidal
        (les réponses inhibitrices ne contribuent pas à la saillance).

        Args:
            R: Canal rouge float32 normalisé dans [0, 1].
            G: Canal vert float32 normalisé dans [0, 1].
            B: Canal bleu float32 normalisé dans [0, 1].

        Returns:
            Tuple (RGFM, BYFM) :
            - RGFM : liste de 6 feature maps rouge-vert.
            - BYFM : liste de 6 feature maps bleu-jaune.
        """
        RGBMax = cv2.max(cv2.max(R, G), B)
        RGBMax[RGBMax <= 0] = 0.0001   # évite la division par zéro
        RGMin = cv2.min(R, G)

        RG = (R - G) / RGBMax
        BY = (B - RGMin) / RGBMax
        RG[RG < 0] = 0
        BY[BY < 0] = 0

        return self.FMGaussianPyrCSD(RG), self.FMGaussianPyrCSD(BY)

    def OFMGetFM(self, src: FloatImage) -> List[FloatImage]:
        """Calcule les 24 feature maps d'orientation (4 angles × 6 échelles).

        Applique 4 filtres de Gabor (0°, 45°, 90°, 135°) sur chaque niveau de
        la pyramide Gaussienne d'intensité (niveaux 2 à 8), puis calcule les
        différences centre-pourtour pour chaque orientation.

        Les niveaux 0 et 1 de la pyramide sont ignorés (pas de réponse utile
        aux très hautes résolutions pour ce modèle).

        Args:
            src: Canal d'intensité float32 normalisé dans [0, 1].

        Returns:
            Liste de 24 feature maps ordonnées par orientation :
            6 maps à 0°, 6 à 45°, 6 à 90°, 6 à 135°.
        """
        GaussianI = self.FMCreateGaussianPyr(src)
        # Indices 0 et 1 : placeholders (centre-pourtour requiert s ≥ 2)
        placeholder = [np.empty((1, 1), dtype=np.float32),
                       np.empty((1, 1), dtype=np.float32)]
        GaborOutput0,   GaborOutput45  = list(placeholder), list(placeholder)
        GaborOutput90,  GaborOutput135 = list(placeholder), list(placeholder)

        for j in range(2, 9):
            level = GaussianI[j]
            GaborOutput0.append(  cv2.filter2D(level, cv2.CV_32F, self.GaborKernel0))
            GaborOutput45.append( cv2.filter2D(level, cv2.CV_32F, self.GaborKernel45))
            GaborOutput90.append( cv2.filter2D(level, cv2.CV_32F, self.GaborKernel90))
            GaborOutput135.append(cv2.filter2D(level, cv2.CV_32F, self.GaborKernel135))

        dst: List[FloatImage] = []
        for bank in (GaborOutput0, GaborOutput45, GaborOutput90, GaborOutput135):
            dst.extend(self.FMCenterSurroundDiff(bank))
        return dst

    def MFMGetFM(
        self, src: FloatImage
    ) -> Tuple[List[FloatImage], List[FloatImage]]:
        """Calcule les feature maps de mouvement via le flux optique de Farneback.

        Le flux optique est estimé entre la frame précédente et la frame courante.
        Pour la toute première frame, le flux est supposé nul (pas de mouvement).

        La frame précédente est mise à jour après chaque appel.

        Args:
            src: Canal d'intensité float32 normalisé dans [0, 1].

        Returns:
            Tuple (dst_x, dst_y) :
            - dst_x : liste de 6 feature maps de flux horizontal.
            - dst_y : liste de 6 feature maps de flux vertical.
        """
        I8U = np.uint8(255 * src)

        if self.prev_frame is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev=self.prev_frame,
                next=I8U,
                flow=None,
                pyr_scale=pySaliencyMapDefs.farne_pyr_scale,
                levels=pySaliencyMapDefs.farne_levels,
                winsize=pySaliencyMapDefs.farne_winsize,
                iterations=pySaliencyMapDefs.farne_iterations,
                poly_n=pySaliencyMapDefs.farne_poly_n,
                poly_sigma=pySaliencyMapDefs.farne_poly_sigma,
                flags=pySaliencyMapDefs.farne_flags,
            )
            flowx = flow[..., 0]
            flowy = flow[..., 1]
        else:
            flowx = np.zeros(I8U.shape, dtype=np.float32)
            flowy = np.zeros(I8U.shape, dtype=np.float32)

        self.prev_frame = I8U
        return self.FMGaussianPyrCSD(flowx), self.FMGaussianPyrCSD(flowy)

    # ------------------------------------------------------------------
    # Conspicuity maps — normalisation et agrégation
    # ------------------------------------------------------------------

    def SMRangeNormalize(self, src: FloatImage) -> FloatImage:
        """Normalise un tableau dans l'intervalle [0, 1] par min-max.

        Si min == max (image constante), retourne un tableau de zéros.

        Args:
            src: Tableau float32 à normaliser.

        Returns:
            Tableau float32 normalisé dans [0, 1].
        """
        minn, maxx, _, _ = cv2.minMaxLoc(src)
        if maxx != minn:
            return src / (maxx - minn) + minn / (minn - maxx)
        return src - minn

    def SMAvgLocalMax(self, src: FloatImage) -> float:
        """Calcule la moyenne des maxima locaux sur une grille régulière.

        L'image est divisée en blocs de taille ``default_step_local`` × ``default_step_local``
        pixels. Pour chaque bloc, le maximum local est relevé. La fonction retourne
        la moyenne de ces maxima, utilisée comme coefficient de normalisation dans
        le modèle Itti & Koch.

        Args:
            src: Tableau float32 (typiquement déjà normalisé dans [0, 1]).

        Returns:
            Moyenne des maxima locaux (scalaire flottant).
        """
        stepsize = pySaliencyMapDefs.default_step_local
        height, width = src.shape[:2]
        lmaxmean = 0.0
        numlocal = 0
        for y in range(0, height - stepsize, stepsize):
            for x in range(0, width - stepsize, stepsize):
                _, lmax, _, _ = cv2.minMaxLoc(src[y:y + stepsize, x:x + stepsize])
                lmaxmean += lmax
                numlocal += 1
        return lmaxmean / numlocal

    def SMNormalization(self, src: FloatImage) -> FloatImage:
        """Normalisation spécifique au modèle de saillance (Itti & Koch).

        Effectue d'abord une normalisation min-max, puis pondère par
        ``(1 − M̄)²`` où M̄ est la moyenne des maxima locaux. Cette opération
        supprime les cartes avec de nombreux maxima d'amplitude similaire
        (peu discriminantes) au profit des cartes avec un seul maximum dominant.

        Args:
            src: Feature map float32 à normaliser.

        Returns:
            Feature map normalisée et pondérée, float32.
        """
        dst = self.SMRangeNormalize(src)
        lmaxmean = self.SMAvgLocalMax(dst)
        normcoeff = (1.0 - lmaxmean) ** 2
        return dst * normcoeff

    def normalizeFeatureMaps(self, FM: List[FloatImage]) -> List[FloatImage]:
        """Normalise les 6 feature maps d'une modalité et les redimensionne.

        Applique ``SMNormalization`` sur chacune des 6 feature maps, puis les
        redimensionne à la résolution originale (``self.width`` × ``self.height``)
        pour permettre leur somme directe.

        Args:
            FM: Liste d'exactement 6 feature maps (issues de ``FMGaussianPyrCSD``).

        Returns:
            Liste de 6 feature maps normalisées à la résolution originale.
        """
        NFM: List[FloatImage] = []
        for i in range(6):
            normalized = self.SMNormalization(FM[i])
            resized = cv2.resize(normalized, (self.width, self.height),
                                 interpolation=cv2.INTER_LINEAR)
            NFM.append(resized)
        return NFM

    def ICMGetCM(self, IFM: List[FloatImage]) -> FloatImage:
        """Calcule la conspicuity map d'intensité.

        Somme les 6 feature maps d'intensité normalisées.

        Args:
            IFM: Liste de 6 feature maps d'intensité (sortie de ``IFMGetFM``).

        Returns:
            Conspicuity map d'intensité (float32, dimensions originales).
        """
        return sum(self.normalizeFeatureMaps(IFM))

    def CCMGetCM(
        self, CFM_RG: List[FloatImage], CFM_BY: List[FloatImage]
    ) -> FloatImage:
        """Calcule la conspicuity map de couleur.

        Somme les conspicuity maps rouge-vert et bleu-jaune.

        Args:
            CFM_RG: 6 feature maps d'opponence rouge-vert.
            CFM_BY: 6 feature maps d'opponence bleu-jaune.

        Returns:
            Conspicuity map de couleur (float32, dimensions originales).
        """
        return self.ICMGetCM(CFM_RG) + self.ICMGetCM(CFM_BY)

    def OCMGetCM(self, OFM: List[FloatImage]) -> FloatImage:
        """Calcule la conspicuity map d'orientation.

        Pour chacun des 4 angles (0°, 45°, 90°, 135°), agrège les 6 feature maps
        correspondantes, normalise, puis accumule dans une carte unique.

        Args:
            OFM: Liste de 24 feature maps d'orientation (sortie de ``OFMGetFM``).
                Ordonnées par blocs de 6 : 0°, 45°, 90°, 135°.

        Returns:
            Conspicuity map d'orientation (float32, dimensions originales).
        """
        OCM = np.zeros((self.height, self.width), dtype=np.float32)
        for i in range(4):
            nowofm = OFM[i * 6:(i + 1) * 6]   # bloc de 6 maps pour l'angle i*45°
            NOFM = self.ICMGetCM(nowofm)
            OCM += self.SMNormalization(NOFM)
        return OCM

    def MCMGetCM(
        self, MFM_X: List[FloatImage], MFM_Y: List[FloatImage]
    ) -> FloatImage:
        """Calcule la conspicuity map de mouvement.

        Le mouvement est traité comme deux canaux d'opponence (x et y du flux),
        en réutilisant la même logique que la couleur (``CCMGetCM``).

        Args:
            MFM_X: 6 feature maps de flux horizontal.
            MFM_Y: 6 feature maps de flux vertical.

        Returns:
            Conspicuity map de mouvement (float32, dimensions originales).
        """
        return self.CCMGetCM(MFM_X, MFM_Y)

    # ------------------------------------------------------------------
    # Pipeline principal
    # ------------------------------------------------------------------

    def SMGetSM(self, src: Image) -> FloatImage:
        """Calcule la carte de saillance visuelle complète (pipeline Itti & Koch).

        Orchestre l'extraction des feature maps, le calcul des conspicuity maps,
        leur combinaison pondérée, et la normalisation finale par filtre bilatéral.

        Les poids (intensité=0.30, couleur=0.30, orientation=0.20, mouvement=0.20)
        sont lus depuis ``pySaliencyMapDefs``.

        Args:
            src: Image d'entrée BGR uint8 de dimensions (height × width × 3).

        Returns:
            Carte de saillance float32 normalisée dans [0, 1], de même résolution
            que l'image d'entrée. Stockée dans ``self.SM``.
        """
        # Feature maps
        R, G, B, I = self.SMExtractRGBI(src)
        IFM             = self.IFMGetFM(I)
        CFM_RG, CFM_BY  = self.CFMGetFM(R, G, B)
        OFM             = self.OFMGetFM(I)
        MFM_X, MFM_Y    = self.MFMGetFM(I)

        # Conspicuity maps
        ICM = self.ICMGetCM(IFM)
        CCM = self.CCMGetCM(CFM_RG, CFM_BY)
        OCM = self.OCMGetCM(OFM)
        MCM = self.MCMGetCM(MFM_X, MFM_Y)

        # Combinaison pondérée
        wi = pySaliencyMapDefs.weight_intensity
        wc = pySaliencyMapDefs.weight_color
        wo = pySaliencyMapDefs.weight_orientation
        wm = pySaliencyMapDefs.weight_motion
        SMMat = wi * ICM + wc * CCM + wo * OCM + wm * MCM

        # Normalisation et lissage bilatéral
        # Paramètres bilatéraux (kernel=7, σ_color=3, σ_space=1.55) :
        # valeurs empiriques issues des expériences de l'article original.
        normalizedSM = self.SMRangeNormalize(SMMat).astype(np.float32)
        smoothedSM   = cv2.bilateralFilter(normalizedSM, d=7,
                                            sigmaColor=3.0, sigmaSpace=1.55)
        self.SM = cv2.resize(smoothedSM, (self.width, self.height),
                             interpolation=cv2.INTER_NEAREST)
        return self.SM

    def SMGetBinarizedSM(self, src: Image) -> Image:
        """Binarise la carte de saillance par seuillage OTSU.

        Calcule d'abord la carte de saillance si elle n'existe pas encore.
        Applique ensuite le seuillage automatique d'OTSU sur l'image en uint8.

        Args:
            src: Image d'entrée BGR uint8 (utilisée si ``self.SM`` est None).

        Returns:
            Image binaire uint8 (0 ou 255) de même résolution que l'entrée.
        """
        if self.SM is None:
            self.SMGetSM(src)
        SM_I8U = np.uint8(255 * self.SM)
        _, binarized_SM = cv2.threshold(
            SM_I8U, thresh=0, maxval=255,
            type=cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        return binarized_SM

    def SMGetSalientRegion(self, src: Image) -> Image:
        """Extrait la région saillante par GrabCut initialisé sur la carte binarisée.

        Utilise la carte binarisée comme masque initial pour GrabCut :
        les pixels non nuls sont marqués comme avant-plan probable (GC_PR_FGD),
        les autres comme arrière-plan probable (GC_PR_BGD).

        Args:
            src: Image d'entrée BGR uint8.

        Returns:
            Image BGR uint8 où seule la région saillante est visible
            (fond mis à zéro).
        """
        binarized_SM = self.SMGetBinarizedSM(src)
        img = src.copy()
        mask = np.where(binarized_SM != 0,
                        cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        bgdmodel = np.zeros((1, 65), dtype=np.float64)
        fgdmodel = np.zeros((1, 65), dtype=np.float64)
        cv2.grabCut(img, mask=mask, rect=(0, 0, 1, 1),
                    bgdModel=bgdmodel, fgdModel=fgdmodel,
                    iterCount=1, mode=cv2.GC_INIT_WITH_MASK)
        mask_out = np.where(
            (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
        return cv2.bitwise_and(img, img, mask=mask_out)

    def SMGetSalientOverlayBW(self, src: Image, scale: float = 2.5) -> FloatImage:
        """Superpose la carte de saillance sur une version en niveaux de gris.

        Args:
            src: Image d'entrée BGR uint8.
            scale: Facteur de mise à l'échelle de la saillance (défaut 2.5).

        Returns:
            Image flottante en niveaux de gris pondérée par la saillance.
        """
        gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32) / 256
        return gray * self.SM * scale

    def SMGetSalientOverlay(self, src: Image, scale: float = 2.5) -> Image:
        """Superpose la carte de saillance sur l'image couleur originale.

        Args:
            src: Image d'entrée BGR uint8.
            scale: Facteur de mise à l'échelle de la saillance (défaut 2.5).

        Returns:
            Image BGR flottante pondérée canal par canal par la saillance.
        """
        new_bgr = [ch.astype(np.float32) / 256 * self.SM * scale
                   for ch in cv2.split(src)]
        return cv2.merge(new_bgr)
