# CLAUDE.md — SaliencyLab

> Ce fichier est chargé automatiquement par Claude Code à chaque session.
> Il décrit le projet, les conventions, et les commandes standards.

---

## Présentation du projet

**SaliencyLab** implémente le modèle de saillance visuelle d'Itti & Koch (1998).
Il calcule, à partir d'une image BGR, une carte de saillance mettant en évidence
les régions visuellement attractives pour le système visuel humain.

### Pipeline algorithmique

```
Image BGR
  └─> Canaux R, G, B, Intensité (SMExtractRGBI)
        ├─> Feature maps Intensité    (IFMGetFM)  — pyramide Gaussienne + différences centre-pourtour
        ├─> Feature maps Couleur      (CFMGetFM)  — opponences RG et BY
        ├─> Feature maps Orientation  (OFMGetFM)  — filtres Gabor 0°/45°/90°/135°
        └─> Feature maps Mouvement    (MFMGetFM)  — flux optique Farneback
              └─> Conspicuity maps (ICM, CCM, OCM, MCM)
                    └─> Saliency map = 0.30·ICM + 0.30·CCM + 0.20·OCM + 0.20·MCM
                          └─> Filtre bilatéral → carte finale normalisée [0, 1]
```

### Référence

> L. Itti, C. Koch, E. Niebur, *A Model of Saliency-Based Visual Attention for
> Rapid Scene Analysis*, IEEE TPAMI, Vol. 20, No. 11, pp. 1254-1259, Nov 1998.

---

## Structure du projet

```
SaliencyLab/
├── CLAUDE.md                        ← ce fichier
├── Makefile                         ← commandes standards
├── requirements.txt                 ← dépendances Python
├── pySaliencyMap/
│   ├── __init__.py                  ← exports publics du package
│   ├── pySaliencyMap.py             ← classe principale SaliencyMapComputer
│   └── pySaliencyMapDefs.py         ← configuration (Gabor, poids, paramètres)
├── scripts/
│   ├── run_image.py                 ← CLI image statique (argparse)
│   └── run_webcam.py                ← CLI flux webcam
├── tests/
│   └── test_core.py                 ← tests unitaires (images synthétiques)
├── data/
│   └── Tour_Eiffel_Wikimedia_Commons.jpg
└── makeSMaps.py                     ← point d'entrée principal
```

---

## Commandes standards

**TOUJOURS utiliser ces commandes — ne pas improviser des invocations Python directes.**

```bash
# Lancer les tests
make test

# Vérifier le style et les types
make lint

# Lancer sur l'image de démonstration
make run

# Tout vérifier avant un commit
make check
```

---

## Conventions de code

### Style général
- Python 3.8+ obligatoire
- **Type hints sur toutes les fonctions publiques** (vérifiés par mypy)
- **Docstrings sur toutes les méthodes publiques** (format Google style)
- Formatage via `ruff` (PEP 8, longueur de ligne 100)
- Nommage : `snake_case` pour fonctions/variables, `PascalCase` pour classes

### PRINCIPES CRITIQUES — NE JAMAIS VIOLER

> **FAIL FAST** : Le code doit planter immédiatement avec un message explicite
> si les entrées sont invalides. Aucun fallback silencieux.

```python
# BON
if img is None:
    raise ValueError(f"Impossible de lire l'image : {image_path}")

# MAUVAIS — ne jamais faire ça
if img is None:
    img = np.zeros((100, 100, 3))  # fallback silencieux
```

> **PAS DE NOMBRES MAGIQUES** : Toute constante doit être nommée dans `SaliencyConfig`.

> **PAS DE CHEMINS HARDCODÉS** : Utiliser `argparse` ou `pathlib.Path`.

> **DRY** : Éviter la duplication. Si du code se répète, extraire une fonction.

### Paramètres du modèle
Tous dans `pySaliencyMapDefs.py` (ou la future `SaliencyConfig`) :
- Poids des features : intensité=0.30, couleur=0.30, orientation=0.20, mouvement=0.20
- Filtre bilatéral : `(kernel=7, sigma_color=3, sigma_space=1.55)` — valeurs issues de l'article
- Pyramide Gaussienne : 9 niveaux (indices 0 à 8)
- Différences centre-pourtour : échelles s=2,3,4 ; pourtour=s+3 et s+4
- Détection des maxima locaux : step=16 pixels

---

## Antipatterns — signaler si présents dans une PR

- Création d'un nouvel objet `pySaliencyMap` à chaque frame webcam (détruit `prev_frame`)
- Import de `matplotlib` dans un script qui ne l'utilise pas
- `cv2.waitKey()` dans une fonction de calcul (ne doit être que dans les scripts UI)
- Commentaires de code mort laissés en place
- Tests qui utilisent des mocks à la place d'images réelles

---

## Checklist de review de PR

- [ ] Tous les tests passent (`make test`)
- [ ] Lint propre (`make lint`)
- [ ] Nouvelles fonctions publiques documentées (docstring + type hints)
- [ ] Pas de nombres magiques introduits
- [ ] Pas de chemins hardcodés
- [ ] `CLAUDE.md` mis à jour si l'architecture change
