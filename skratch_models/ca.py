import numpy as np

def _wcss(X, centroids):
    k = centroids.shape[0]
    n = X.shape[0]
    dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    labels = np.argmin(dists, axis=1)
    return float(np.sum(dists[np.arange(n), labels] ** 2))

def _affinity(cost):
    return 1.0 / (1.0 + cost)

def _clone(antibody, n_clones, sigma, bounds_low, bounds_high, rng):
    d = antibody.shape[0]
    noise = rng.normal(0.0, sigma, size=(n_clones, d))
    return np.clip(antibody + noise, bounds_low, bounds_high)

def _n_clones_for(rank, pop_size, clone_mult):
    return max(1, int(round(clone_mult * (pop_size - rank) / pop_size)))

def _sigma_for(affinity_val, span, mutate_scale):
    return mutate_scale * span * (1.0 - affinity_val)

class ClonalSelection:

    def __init__(
        self,
        pop_size=40,
        select_n=15,
        clone_mult=10,
        mutate_scale=0.15,
        d_random=3,
        max_iter=200,
        random_state=None,
    ):
        self.pop_size = int(pop_size)
        self.select_n = int(select_n)
        self.clone_mult = int(clone_mult)
        self.mutate_scale = float(mutate_scale)
        self.d_random = int(d_random)
        self.max_iter = int(max_iter)
        self.random_state = random_state

    def minimize(self, objective, bounds):
        rng = np.random.default_rng(self.random_state)
        bounds = np.asarray(bounds, dtype=float)
        d = bounds.shape[0]
        low, high = bounds[:, 0], bounds[:, 1]
        span = np.clip(high - low, 1e-12, None)

        pop = rng.uniform(low, high, size=(self.pop_size, d))
        costs = np.array([objective(pop[i]) for i in range(self.pop_size)])

        best_idx = int(np.argmin(costs))
        best_x = pop[best_idx].copy()
        best_f = float(costs[best_idx])
        history = [best_f]

        select_n = min(self.select_n, self.pop_size)

        for _ in range(self.max_iter):

            order = np.argsort(costs)
            selected = order[:select_n]

            all_clones = []
            all_clone_costs = []

            for rank, idx in enumerate(selected):
                aff_val = _affinity(costs[idx])
                sigma = _sigma_for(aff_val, span, self.mutate_scale)
                n_clones = _n_clones_for(rank, select_n, self.clone_mult)

                clones = _clone(pop[idx], n_clones, sigma, low, high, rng)
                c_costs = np.array([objective(c) for c in clones])

                all_clones.append(clones)
                all_clone_costs.append(c_costs)

            all_clones = np.vstack(all_clones)
            all_clone_costs = np.concatenate(all_clone_costs)

            pool = np.vstack([pop, all_clones])
            pool_costs = np.hstack([costs, all_clone_costs])

            keep = np.argsort(pool_costs)[: self.pop_size]
            pop = pool[keep]
            costs = pool_costs[keep]

            if self.d_random > 0:
                worst_idx = np.argsort(costs)[-self.d_random :]
                pop[worst_idx] = rng.uniform(low, high, size=(self.d_random, d))
                costs[worst_idx] = np.array([objective(pop[i]) for i in worst_idx])

            j = int(np.argmin(costs))
            if costs[j] < best_f:
                best_f = float(costs[j])
                best_x = pop[j].copy()

            history.append(best_f)

        return best_x, best_f, history

    def fit_predict(self, X, n_clusters):
        X = np.asarray(X, dtype=float)
        n_features = X.shape[1]
        n_dims = n_clusters * n_features

        def objective(c_flat):
            return _wcss(X, c_flat.reshape(n_clusters, n_features))

        feat_min = X.min(axis=0)
        feat_max = X.max(axis=0)

        bounds = np.column_stack([
            np.tile(feat_min, n_clusters),
            np.tile(feat_max, n_clusters),
        ]).reshape(n_dims, 2)

        best_x, _, self.convergence_ = self.minimize(objective, bounds)
        self.cluster_centers_ = best_x.reshape(n_clusters, n_features)

        dists = np.linalg.norm(
            X[:, None, :] - self.cluster_centers_[None, :, :], axis=2
        )
        self.labels_ = np.argmin(dists, axis=1)
        return self.labels_
