"""Preprocessing e modello. Funzioni con un nome (non lambda), così la pipeline si salva con joblib."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

GEO_COLUMNS = ["Latitude", "Longitude"]
LOG_COLUMNS = ["Population", "AveOccup", "AveRooms", "AveBedrms"]


def engineer(X):
    """Logaritmo delle feature con code lunghe e rapporto camere da letto / stanze."""
    X = X.copy()
    X["BedrmRatio"] = X["AveBedrms"] / X["AveRooms"]
    X[LOG_COLUMNS] = np.log(X[LOG_COLUMNS])
    return X


class GeoWeight(TransformerMixin, BaseEstimator):
    """Dopo lo scaling, moltiplica latitudine e longitudine per `weight`: quanto conta la vicinanza fisica."""

    def __init__(self, weight=1.0):
        self.weight = weight

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = X.copy()
        X[GEO_COLUMNS] = X[GEO_COLUMNS] * self.weight
        return X


def make_knn(**knn_params) -> Pipeline:
    """engineer -> standardizzazione -> peso geografico -> KNN."""
    return Pipeline([
        ("engineer", FunctionTransformer(engineer)),
        ("scale", StandardScaler().set_output(transform="pandas")),
        ("geo", GeoWeight()),
        ("knn", KNeighborsRegressor(**knn_params)),
    ])
