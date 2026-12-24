# K-Nearest Neighbors

Algoritmo **basato sulle istanze**: non impara pesi né regole, per prevedere un caso nuovo cerca i **k esempi più simili** e
li fa votare (classificazione) o ne fa la media (regressione). Arriva dopo [`tree-ensembles`](../tree-ensembles/) e fa da
ponte verso [`clustering-pca`](../clustering-pca/), dove le distanze sono di nuovo il cuore del modello.

Concetti nuovi: distanze (Minkowski, Mahalanobis), ruolo dello **scaling**, bias/varianza in funzione di k, maledizione
della dimensionalità, ricerca dei vicini (forza bruta, KD-tree, ball tree).

## Struttura

```
knn/
├── 01-from-scratch/             # KNN e KD-tree in NumPy + approfondimenti matematici
└── 02-sklearn/
    └── p1-california-housing/   # stima del valore di una casa per comparabili
```

La sezione `03-production` (SageMaker) per ora non c'è: si farà in un secondo momento.

## Ambiente

```bash
uv sync        # crea .venv con le dipendenze di pyproject.toml
uv run jupyter lab
```
