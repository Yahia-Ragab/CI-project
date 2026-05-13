import numpy as np
from tqdm import tqdm

def _distance_matrix(X):
    diff = X[:, None, :] - X[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))

def _build_init(D, k):
    n = D.shape[0]
    medoids = []

    first = int(np.argmin(D.sum(axis=1)))
    medoids.append(first)

    for _ in range(1, k):
        best_gain = -np.inf
        best_medoid = -1

        if len(medoids) == 1:
            current_cost = D[:, medoids[0]]
        else:
            current_cost = D[:, medoids].min(axis=1)

        for h in range(n):
            if h in medoids:
                continue
            gain = np.sum(np.maximum(0.0, current_cost - D[h]))
            if gain > best_gain:
                best_gain = gain
                best_medoid = h

        medoids.append(best_medoid)

    return np.array(medoids, dtype=int)

def _assign(D, medoids):
    costs = D[:, medoids]
    labels = np.argmin(costs, axis=1)
    total = float(costs[np.arange(D.shape[0]), labels].sum())
    return labels, total

def _swap_step(D, medoids):
    n, k = D.shape[0], len(medoids)
    med_set = set(medoids.tolist())

    costs_mat = D[:, medoids]
    labels = np.argmin(costs_mat, axis=1)

    cost_1st = costs_mat[np.arange(n), labels]

    costs_2 = costs_mat.copy()
    costs_2[np.arange(n), labels] = np.inf
    cost_2nd = costs_2.min(axis=1)

    best_delta = 0.0
    best_swap = None

    for j in range(k):
        for h in range(n):
            if h in med_set:
                continue

            d_hi = D[h]
            assigned_to_j = (labels == j)

            new_cost = np.where(
                assigned_to_j,
                np.minimum(d_hi, cost_2nd),
                np.minimum(d_hi, cost_1st),
            )

            delta = float((new_cost - cost_1st).sum())

            if delta < best_delta:
                best_delta = delta
                best_swap = (j, h)

    if best_swap is None:
        return medoids, False, 0.0

    j, h = best_swap
    new_medoids = medoids.copy()
    new_medoids[j] = h

    return new_medoids, True, best_delta

class PAM:

    def __init__(self, n_clusters=4, max_iter=500, random_state=42):
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self.medoids_indices = None
        self.labels = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        D = _distance_matrix(X)

        self.medoids_indices = _build_init(D, self.n_clusters)

        for _ in tqdm(range(self.max_iter), desc="PAM SWAP"):
            self.labels, _ = _assign(D, self.medoids_indices)
            new_medoids, changed, _ = _swap_step(D, self.medoids_indices)
            self.medoids_indices = new_medoids
            if not changed:
                break

        self.labels, self.cost_ = _assign(D, self.medoids_indices)
        return self

    def fit_predict(self, X):
        self.fit(X)
        return self.labels

    def get_medoids(self, X):
        return np.asarray(X)[self.medoids_indices]
