# P1 – Stima del valore di una casa per comparabili

Un'agenzia immobiliare vuole una prima stima del valore **e la giustificazione**: le zone simili da cui viene. È il metodo
dei comparabili, cioè il KNN.

| | |
|---|---|
| Dataset | California Housing (`sklearn.datasets.fetch_california_housing`), censimento 1990 |
| Righe | 20.640 block group (non singole case) |
| Feature | 8 numeriche, comprese latitudine e longitudine |
| Target | valore mediano delle case, troncato a circa 500.000 $ |

## Notebook

1. [`01_eda.ipynb`](notebooks/01_eda.ipynb): code lunghe, target troncato, geografia.
2. [`02_modeling.ipynb`](notebooks/02_modeling.ipynb): baseline, effetto dello scaling, ricerca degli iperparametri, zone
   mai viste, test finale, comparabili, incertezza, costo della previsione, salvataggio in `artifacts/`.

Codice condiviso in `src/`.

## Risultati principali

| modello | MAE in validazione | MAE su zone nuove |
|---|---|---|
| regressione lineare | 52.900 $ | 54.200 $ |
| KNN ottimizzato | 27.600 $ | 48.700 $ |
| gradient boosting (senza tuning) | 31.700 $ | 41.400 $ |

Sul test il KNN ottimizzato ha MAE 26.200 $ e R² 0,86. Il peso dato alla posizione che è migliore con lo split casuale **non**
è il migliore per zone senza dati (vedi il notebook 02).

Attenzione: i prezzi sono del 1990; il caso serve a studiare il metodo.
