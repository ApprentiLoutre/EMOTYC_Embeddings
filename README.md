# EMOTYC Embedding Hypothesis Test

Ce dépôt teste l'hypothèse suivante :

> Les représentations internes de `EMOTYC_1` sont plus proches de celles de `CamemBERT-base` que les représentations internes de `EMOTYC_2` ne le sont.

La motivation est l'hypothèse de filiation suivante :

1. départ de `CamemBERT-base` ;
2. fine-tuning complet documenté dans <https://arxiv.org/abs/2405.14385>, produisant `EMOTYC_1` ;
3. nouveau fine-tuning ou poursuite d'entraînement, produisant `EMOTYC_2`.

## Format à utiliser

La mesure principale doit utiliser les checkpoints originaux `.safetensors` et `.bin`, pas les exports ONNX.

Raisons :

- l'hypothèse porte sur les représentations apprises par les checkpoints issus du fine-tuning ;
- les modèles Transformers originaux exposent directement `output_hidden_states=True`, ce qui donne les sorties de toutes les couches ;
- un export ONNX de classification n'expose pas toujours proprement toutes les couches cachées ;
- l'export ONNX peut fusionner des opérations ou changer légèrement les chemins numériques, même sans quantification.

Cela ne veut pas dire que les ONNX sont inutilisables. Si les prédictions ONNX et originales sont quasi identiques, la conversion n'a probablement pas affecté fortement la fonction finale du modèle. Mais cela ne prouve pas à lui seul que toutes les représentations intermédiaires sont inchangées. Les ONNX sont donc plutôt un contrôle de parité, tandis que les checkpoints originaux sont la source correcte pour tester cette hypothèse.

## Installation

```bash
cd emotyc-embedding-hypothesis
bash setup.sh
```

Par défaut, `setup.sh` télécharge :

- `camembert-base` depuis Hugging Face ;
- `TextToKids/CamemBERT-base-EmoTextToKids` comme `EMOTYC_1_original` ;
- `GwendalTsang/EMOTYC_2` comme dépôt ONNX de référence ;
- `config.json`, `pytorch_model.bin` et `trainer_state.json` du checkpoint GitLab utilisé pour `EMOTYC_2_original`.

Le script ne télécharge pas `optimizer.pt`, `rng_state.pth`, `scheduler.pt` ni les autres états d'entraînement lourds, car ils ne sont pas nécessaires pour l'inférence représentationnelle.

`setup.sh` construit aussi `data/example_texts.txt` depuis la colonne `TEXT` de `emotexttokids_gold_flat.xlsx` quand le fichier source est disponible. Le chemin source par défaut est :

```text
/workspaces/workspace/Eval-EMOTYC/golds/emotexttokids_gold_flat.xlsx
```

Tu peux le remplacer avec :

```bash
TEXTS_XLSX_SOURCE=/path/to/emotexttokids_gold_flat.xlsx bash setup.sh
```

## Lancer le test

```bash
source .venv/bin/activate
python scripts/test_embedding_hypothesis.py \
  --texts-file data/example_texts.txt \
  --device cuda \
  --batch-size 32 \
  --max-length 256 \
  --pooling mean \
  --layers all \
  --output results/report.json \
  --per-sample-output results/per_sample.csv
```

Le fichier `data/example_texts.txt` contient une phrase par ligne, extraite de la colonne `TEXT` du corpus gold. Le script accepte aussi un autre `.txt` avec un texte par ligne ou un `.jsonl` avec un champ `text`.

## Mémoire sur Tesla T4

Un batch de 990 peut fonctionner pour les logits, mais pas forcément pour toutes les couches cachées. Avec 13 sorties de couches, la mémoire des hidden states croît comme :

```text
13 * batch_size * max_length * 768 * bytes_per_float
```

En `float32`, `batch_size=990` et `max_length=512`, les hidden states d'un seul modèle dépassent 18 GiB. Le script calcule donc les représentations modèle par modèle et applique un pooling immédiatement, mais il faut tout de même choisir un batch plus petit que pour une simple prédiction. Sur T4, commence avec `--batch-size 16`, `32` ou `64`, puis augmente si la VRAM le permet.

## Interprétation

Le script compare deux distances, texte par texte :

- `d_base_emotyc1 = distance(CamemBERT-base, EMOTYC_1)` ;
- `d_base_emotyc2 = distance(CamemBERT-base, EMOTYC_2)`.

L'hypothèse est soutenue si :

```text
mean(d_base_emotyc1) < mean(d_base_emotyc2)
```

Dans le rapport JSON, le champ clé est :

```text
mean_diff_emotyc2_minus_emotyc1
```

Une valeur positive signifie que `EMOTYC_2` est en moyenne plus éloigné de `CamemBERT-base` que `EMOTYC_1`, donc que l'hypothèse est soutenue sur le corpus testé.
