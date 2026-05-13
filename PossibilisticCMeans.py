import numpy as np


def euclidean_distance(X, C):
    return np.linalg.norm(X[:, np.newaxis] - C, axis=2) ** 2


def initialize_centroids(X, k, random_state=None):
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(X), size=k, replace=False)
    return X[indices].copy()


def update_membership(X, C, gamma, m):
    dist = euclidean_distance(X, C)
    safe_gamma = np.where(gamma > 0, gamma, 1e-10)
    U = 1.0 / (1.0 + (dist / safe_gamma[np.newaxis, :]) ** (1.0 / (m - 1.0)))
    return U


def update_centroids(X, U, m):
    um = U ** m
    denom = np.sum(um, axis=0)
    denom = np.where(denom > 0, denom, 1e-10)
    C = (um.T @ X) / denom[:, np.newaxis]
    return C


def update_gamma(U, dist, m, eta):
    um = U ** m
    numerator = np.sum(um * dist, axis=0)
    denominator = np.sum(um, axis=0)
    denominator = np.where(denominator > 0, denominator, 1e-10)
    gamma = eta * (numerator / denominator)
    gamma = np.where(gamma > 0, gamma, 1e-10)
    return gamma


def pcm(X, k, m=2.0, eta=0.5, max_iter=100, tol=1e-4, random_state=None):
    X = np.asarray(X, dtype=float)

    C = initialize_centroids(X, k, random_state=random_state)
    gamma = np.ones(k)
    prev_C = C.copy()

    for _ in range(max_iter):
        dist = euclidean_distance(X, C)
        U = update_membership(X, C, gamma, m)
        C = update_centroids(X, U, m)
        gamma = update_gamma(U, dist, m, eta)

        if np.linalg.norm(C - prev_C) < tol:
            break

        prev_C = C.copy()

    return C, U