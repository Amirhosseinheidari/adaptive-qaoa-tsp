from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class TSPInstance:
    coordinates: np.ndarray
    distance_matrix: np.ndarray
    seed: int | None = None


def euclidean_distance_matrix(coordinates: np.ndarray) -> np.ndarray:
    coords = np.asarray(coordinates, dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def generate_euclidean_tsp(n_cities: int, seed: int | None = None, scale: float = 100.0) -> TSPInstance:
    if n_cities < 4:
        raise ValueError("n_cities must be at least 4")
    rng = np.random.default_rng(seed)
    coordinates = rng.random((n_cities, 2)) * float(scale)
    distance_matrix = euclidean_distance_matrix(coordinates)
    return TSPInstance(coordinates=coordinates, distance_matrix=distance_matrix, seed=seed)
