# SDIA2026 — IND-3 : Défauts synthétiques par diffusion pour l'inspection visuelle

**Question de recherche (catalogue IND-3).** Ajouter des défauts générés par diffusion
améliore-t-il la détection de défauts rares, ou ne fait-il que dupliquer les cas déjà
présents dans les données ?

Ce dossier est une **refonte complète** du projet. Il corrige les faiblesses de la
version précédente (voir « Différences avec la v3 » plus bas). Le dossier parent n'est pas modifié.

## Commande unique

```bash
python -m venv .venv
source .venv/bin/activate                      # Windows : .venv/Scripts/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128  # GPU (cu126/cu124 si besoin)
pip install -r requirements.txt
python run_all.py
```

`run_all.py` enchaîne cinq étapes idempotentes (reprise possible avec `--from <étape>`) :

| Étape | Script | Sortie |
|---|---|---|
| data | `scripts/download_mvtec.py` | `data/mvtec/` (SHA-256 vérifiée) |
| generation | `src/generate.py` | `synthetiques/{defaut,temoin}/seed*/<cat>/` + masques + `meta.json` |
| generatif | `src/gen_eval.py` | `results/generative_metrics.csv`, `results/dup_flags/` |
| detection | `src/run_detection.py` | `results/runs.csv`, `results/predictions/`, `results/raw/` |
| analyse | `src/analyze.py` | `results/*.csv`, `figures/*.png`, `article/generated/*.tex` |

Test des métriques : `python tests/test_metrics.py`.

## Protocole (figé avant les résultats : `configs/protocol.yaml`)

- **Données** : MVTec AD (CC BY-NC-SA 4.0, non redistribué), catégories `cable`,
  `transistor`, `screw`, images en 256 × 256. `bottle` est exclue à cause de l'effet
  plafond (AUROC = 1,000 en non supervisé).
- **Défaut rare** : type de défaut **absent** des données étiquetées d'entraînement. Règle
  déterministe : la moitié des types ayant le moins d'images. Splits figés dans
  `configs/splits.json` (graine 0).
- **Défauts réels étiquetés** : K = 3 images par type connu, retirées de l'évaluation.
- **Régimes** (budget identique de 120 images ajoutées pour R2 et R3) :
  - R1 réel : `train/good` + K défauts réels ;
  - R2 réel + augmentation classique : R1 + 120 copies augmentées des défauts réels
    (rotation ±10°, translation, échelle, luminosité/contraste, flou ; **pas de flip**) ;
  - R3 réel + synthétique : R1 + 120 défauts AnoGen (amendement 2 ; SD v1.5 Inpainting dans le protocole initial).
- **Détecteur** : PatchCore (WideResNet50, coreset 10 %) fusionné avec une tête logistique
  supervisée sur les features de patch. Les défauts servent donc réellement **comme
  défauts**. Fusion z(PatchCore) + z(tête), normalisée sur un `train/good` tenu à l'écart.
- **Générateur (amendement 2)** : AnoGen — une image de `train/good` + un masque procédural
  sur l'objet + un embedding appris sur les K=3 défauts réels d'un type **connu** ; **masques
  sauvegardés** (étiquettes pixel), pixels hors masque recollés depuis la source. Les types
  rares ne sont jamais utilisés pour l'entraînement ni la génération, et le test d'évaluation
  n'est jamais utilisé.
- **Graines** : 42, 43, 44. Elles agissent sur la génération, le coreset, l'augmentation et la tête.
- **Métriques** : AUROC image, AUROC pixel, AUPRO (FPR ≤ 0,3) sur les sous-ensembles
  `rare`, `known` et `all` ; gain relatif par rapport à R2 ; KID / FID (indicatif) ;
  couverture (Naeem et al.) ; quasi-duplication (DINOv2, seuil calibré réel→réel, témoin
  positif R2, ratio d1/d2 de Gu et al.).
- **Règle de décision** : un gain est retenu si la moyenne sur 3 graines est > 0, si
  l'IC 95 % bootstrap apparié exclut 0, et si l'écart dépasse l'écart-type inter-graines.
- **Ablations** (3 graines × 3 catégories) : PatchCore seul, tête seule, synthétique seul,
  dose (30/60/120), sans quasi-dupliqués, témoin sans défaut (inconditionnel avec AnoGen).

## Amendement 2 : utilisation d'AnoGen (ECCV 2024)

Le générateur SD v1.5 Inpainting a été remplacé par **AnoGen** (`https://github.com/gaobb/AnoGen`)
parce que le modèle générique ré-imaginait une surface normale au lieu d'un défaut. AnoGen
apprend un embedding visuel par type de défaut **connu** à partir des K=3 vrais défauts du
split figé, puis peint ce défaut dans le masque procédural. Budget, graines, splits, masques
et contrat `image + masque + meta.json` sont inchangés (voir `configs/protocol.yaml`,
amendement 2).

Installation (environnement Python 3.8 séparé, car AnoGen dépend de CompVis LDM / torch 1.x) :

```bash
python scripts/setup_anogen.py          # clone AnoGen, crée .venv (Python 3.8), télécharge model.ckpt (~4 Go)
python src/generate.py --train-embeddings --categories cable --seeds 42 --n 4   # test rapide
python src/generate.py                  # 120 images × 3 catégories × 3 graines
python run_all.py --from generatif      # métriques, détection, analyse
```

Si Python 3.8 n'est pas installé sur le serveur (ex. Python 3.13) :
```bash
conda create -n anogen python=3.8 -y && conda activate anogen   # ou : uv python install 3.8
ANOGEN_PYTHON=$(which python) python scripts/setup_anogen.py --no-venv
```

Variables d'environnement utiles : `ANOGEN_ROOT` (dossier `DIFFUSION`), `ANOGEN_PYTHON`
(interpréteur du venv legacy). `configs/protocol.yaml:generator.embedding_mode` :
`custom` (défaut, embeddings appris sur nos K=3 réels) ou `official` (ceux de
`DIFFUSION/logs/`, **à utiliser avec prudence** : ils ont vu tous les défauts MVTec du type).
Ne pas utiliser le dataset HF `csgaobb/AnoGen-MVTec-VisA` pour R3 : il contient des types rares.

Le témoin (`--kinds defaut temoin`) est désormais un inpainting inconditionnel sur les mêmes
bases et masques, sans embedding de défaut. Par défaut, seule la série `defaut` est générée.

## Résultats principaux (protocole initial, SD v1.5 Inpainting ; types rares, moyenne sur 3 graines)

| Catégorie | R1 réel : AUROC / AUPRO | R2 aug. classique | R3 synthétique | Verdict R3 − R1 (img / PRO) |
|---|---|---|---|---|
| cable | 0.985 / 0.947 | 0.997 / 0.949 | 0.970 / 0.923 | n.s. / perte |
| transistor | 1.000 / 0.987 | 0.999 / 0.989 | 0.998 / 0.982 | n.s. / perte (−0.004) |
| screw | 0.969 / 0.934 | 0.963 / 0.918 | 0.883 / 0.850 | perte / perte |

- **Utilité : non.** Aucun gain de R3, que ce soit face à R1 ou à R2. Le gain relatif par rapport à l'augmentation classique est négatif partout.
- **Duplication : non.** 0 à 3 % de quasi-duplicats parmi les synthétiques, contre 15 à 40 % pour les copies augmentées (témoin positif).
- **Mécanisme.** Le témoin « surface intacte » est indiscernable de R3 : sans fine-tuning, SD v1.5 Inpainting ré-imagine une surface normale, et l'étiqueter comme défaut injecte du bruit d'étiquette.

Détails : `results/*.csv`, `article/article.pdf`.

## Régénérer les livrables

```
cd article && ../tools/tectonic.exe -X compile article.tex   # PDF (tectonic : https://tectonic-typesetting.github.io)
python article/make_docx.py                                  # DOCX (pypandoc_binary)
cd presentation && npm install && node build_deck.js         # PPTX (pptxgenjs)
```

## Matériel utilisé

Ordinateur portable, GPU NVIDIA GeForce RTX 5070 Laptop (8 Go), CUDA 12.8,
PyTorch 2.11, Windows 11. Versions exactes : `requirements.txt`.

## Différences avec la v3 (et pourquoi)

| Problème v3 | Correction |
|---|---|
| Les synthétiques étaient injectés comme **normaux** dans PatchCore (mémoire « une classe ») | Tête supervisée : les synthétiques sont des positifs, leurs masques des étiquettes pixel |
| R2 dégradé par un bruit gaussien σ = 0,1 (baseline non réglée) | R2 = augmentation douce des défauts réels, même budget que R3 |
| Le flip créait de faux `cable_swap` | Aucun flip, ni en R2 ni dans le générateur |
| Le VAE floutait toute l'image | Pixels hors masque recollés |
| Masques non sauvegardés | Masques sauvegardés |
| Une seule génération (graine 42) | Une génération par graine |
| Effet plafond (bottle = 1,0) | `screw` remplace `bottle` ; rare = types non vus |
| Quasi-duplication sur l'image entière, seuil arbitraire | Découpes du défaut, DINOv2, seuil calibré réel→réel, témoin positif |
| Ablations sur 1 catégorie × 1 graine | Toutes les ablations sur 3 × 3 |
| Notebook ne reproduisant pas R3 | Script unique, versions figées |

## Arborescence

```
configs/   protocol.yaml (figé), splits.json
src/       common, generate, detector, metrics, run_detection, gen_eval, analyze
scripts/   download_mvtec.py
tests/     test_metrics.py
results/   CSV bruts et agrégés
figures/   figures de l'article
article/   source LaTeX, PDF, DOCX
presentation/  PPTX
```
