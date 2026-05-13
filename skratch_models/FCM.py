import numpy as np

class FuzzyCMeans:

    def __init__(self, n_clusters=2, m=2, max_iter=100, error=1e-5, random_state=None):
        self.n_clusters = int(n_clusters)
        self.m = float(m)
        self.max_iter = int(max_iter)
        self.error = float(error)
        self.random_state = random_state

    def _initialize_centroids(self, X):
        rng = np.random.default_rng(self.random_state)
        centroids = [X[rng.integers(len(X))]]

        for _ in range(1, self.n_clusters):
            C = np.array(centroids)
            dists = np.min(
                np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2),
                axis=1
            )
            centroids.append(X[int(np.argmax(dists))])

        return np.array(centroids)

    def _update_membership(self, X, centroids):
        dist = np.linalg.norm(
            X[:, None, :] - centroids[None, :, :], axis=2
        )
        dist = np.fmax(dist, 1e-10)

        exp = 2.0 / (self.m - 1.0)

        ratio = (dist[:, :, None] / dist[:, None, :]) ** exp
        U = 1.0 / ratio.sum(axis=2)

        return U

    def _update_centroids(self, X, U):
        um = U ** self.m
        denom = um.sum(axis=0)
        denom = np.where(denom > 0, denom, 1e-10)
        return (um.T @ X) / denom[:, None]

    def _objective(self, X, U, centroids):
        dist_sq = np.linalg.norm(
            X[:, None, :] - centroids[None, :, :], axis=2
        ) ** 2
        return float(np.sum((U ** self.m) * dist_sq))

    def fit(self, X, init_centroids=None):
        X = np.asarray(X, dtype=float)

        if init_centroids is not None:
            self.centroids_ = np.asarray(init_centroids, dtype=float).copy()
        else:
            self.centroids_ = self._initialize_centroids(X)

        self.objective_history_ = []

        for _ in range(self.max_iter):
            U = self._update_membership(X, self.centroids_)
            new_centroids = self._update_centroids(X, U)

            self.objective_history_.append(
                self._objective(X, U, new_centroids)
            )

            if np.linalg.norm(new_centroids - self.centroids_) < self.error:
                break

            self.centroids_ = new_centroids

        self.U_ = U
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        U = self._update_membership(X, self.centroids_)
        return np.argmax(U, axis=1)

    def get_membership_matrix(self):
        return self.U_

    def get_centroids(self):
        return self.centroids_
