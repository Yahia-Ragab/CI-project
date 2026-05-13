import numpy as np

def _wcss(X, centroids):
    dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    labels = np.argmin(dists, axis=1)
    n = X.shape[0]
    return float(np.sum(dists[np.arange(n), labels] ** 2))

def make_wcss_objective(X, n_clusters):
    X = np.asarray(X, dtype=float)
    k = int(n_clusters)
    n_features = X.shape[1]
    n_dims = k * n_features

    def objective(c_flat):
        return _wcss(X, c_flat.reshape(k, n_features))

    return objective, n_dims

def _hypermutate(antibody, sigma, low, high, rng):
    child = antibody + rng.normal(0.0, sigma, size=antibody.shape[0])
    return np.clip(child, low, high)

def _crossover(parent_a, parent_b, p_cross, rng):
    mask = rng.random(size=parent_a.shape[0]) < p_cross
    return np.where(mask, parent_a, parent_b)

def _clone_batch(parent, n_clones, sigma, low, high, rng):
    return np.array([
        _hypermutate(parent, sigma, low, high, rng)
        for _ in range(n_clones)
    ])

class ImmuneClonalAlgorithm:

    def __init__(
        self,
        pop_size=40,
        clone_factor=5,
        beta=0.5,
        mutation_scale=0.1,
        p_cross=0.5,
        elite=2,
        edit_threshold=0.3,
        max_iter=200,
        random_state=None,
    ):
        self.pop_size = int(pop_size)
        self.clone_factor = int(clone_factor)
        self.beta = float(beta)
        self.mutation_scale = float(mutation_scale)
        self.p_cross = float(p_cross)
        self.elite = int(elite)
        self.edit_threshold = float(edit_threshold)
        self.max_iter = int(max_iter)
        self.random_state = random_state

    def minimize(self, objective, bounds):
        rng = np.random.default_rng(self.random_state)
        bounds = np.asarray(bounds, dtype=float)

        d = bounds.shape[0]
        low, high = bounds[:, 0], bounds[:, 1]
        span = np.clip(high - low, 1e-12, None)

        pop = rng.uniform(low, high, size=(self.pop_size, d))
        costs = np.array([objective(p) for p in pop])

        best_idx = np.argmin(costs)
        best_x = pop[best_idx].copy()
        best_f = float(costs[best_idx])
        history = [best_f]

        for _ in range(self.max_iter):

            aff = 1.0 / (1.0 + costs)
            order = np.argsort(costs)

            elite_idx = order[: self.elite]
            elite_pop = pop[elite_idx].copy()
            elite_costs = costs[elite_idx].copy()

            all_clones = []
            all_clone_costs = []

            aff_sum = aff.sum() + 1e-12

            for rank, idx in enumerate(order):

                n_clones = max(1, int(round(
                    self.beta
                    * self.clone_factor
                    * (aff[idx] / aff_sum)
                    * (self.pop_size - rank)
                )))

                norm_aff = (costs[idx] - costs.min()) / (
                    (costs.max() - costs.min()) + 1e-12
                )

                sigma = self.mutation_scale * span * (0.2 + norm_aff)

                clones = _clone_batch(pop[idx], n_clones, sigma, low, high, rng)

                best_parent = pop[order[0]]
                clones = np.array([
                    _crossover(c, best_parent, self.p_cross, rng)
                    for c in clones
                ])

                c_costs = np.array([objective(c) for c in clones])
                all_clones.append(clones)
                all_clone_costs.append(c_costs)

            all_clones = np.vstack(all_clones)
            all_clone_costs = np.concatenate(all_clone_costs)

            keep_n = self.pop_size - self.elite
            survivors = np.argsort(all_clone_costs)[:keep_n]

            pop = np.vstack([elite_pop, all_clones[survivors]])
            costs = np.hstack([elite_costs, all_clone_costs[survivors]])

            aff_new = 1.0 / (1.0 + costs)
            mean_aff = aff_new.mean()

            edit_mask = aff_new < (self.edit_threshold * mean_aff)
            n_edit = int(edit_mask.sum())

            if n_edit > 0:
                pop[edit_mask] = rng.uniform(low, high, size=(n_edit, d))
                costs[edit_mask] = np.array([
                    objective(pop[i]) for i in np.where(edit_mask)[0]
                ])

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
