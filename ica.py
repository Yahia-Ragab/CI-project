import numpy as np

# -------------------- WCSS OBJECTIVE -------------------- #
def make_wcss_objective(X, n_clusters):
    X = np.asarray(X, dtype=float)
    n_samples, n_features = X.shape
    k = int(n_clusters)
    n_dims = k * n_features

    def objective(c_flat):
        c = c_flat.reshape(k, n_features)
        dists = np.linalg.norm(X[:, None, :] - c[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        min_d = dists[np.arange(n_samples), labels]
        return float(np.sum(min_d ** 2))

    return objective, n_dims


# -------------------- ICA ALGORITHM -------------------- #
class ImmuneClonalAlgorithm:
    def __init__(
        self,
        pop_size=40,
        clone_factor=5,
        beta=0.5,
        mutation_scale=0.1,
        elite=2,
        max_iter=200,
        random_state=None,
    ):
        self.pop_size = int(pop_size)
        self.clone_factor = int(clone_factor)
        self.beta = float(beta)
        self.mutation_scale = float(mutation_scale)
        self.elite = int(elite)
        self.max_iter = int(max_iter)
        self.random_state = random_state

    def minimize(self, objective, bounds):
        rng = np.random.default_rng(self.random_state)

        bounds = np.asarray(bounds, dtype=float)
        d = bounds.shape[0]
        low, high = bounds[:, 0], bounds[:, 1]
        span = np.clip(high - low, 1e-12, None)

        def random_antibody():
            return rng.uniform(low, high, size=d)

        # Initialize population
        pop = np.array([random_antibody() for _ in range(self.pop_size)])
        costs = np.array([objective(p) for p in pop])

        best_idx = np.argmin(costs)
        best_x = pop[best_idx].copy()
        best_f = float(costs[best_idx])

        history = [best_f]

        for _ in range(self.max_iter):

            aff = 1.0 / (1.0 + costs)
            order = np.argsort(costs)

            clones_list = []

            for rank, idx in enumerate(order):

                n_clones = max(
                    1,
                    int(
                        np.round(
                            self.beta
                            * self.clone_factor
                            * (aff[idx] / (aff.sum() + 1e-12))
                            * (self.pop_size - rank)
                        )
                    ),
                )

                for _ in range(n_clones):
                    parent = pop[idx]

                    norm = (costs[idx] - costs.min()) / (costs.ptp() + 1e-12)
                    sigma = self.mutation_scale * span * (0.2 + norm)

                    child = parent + rng.normal(0.0, sigma, size=len(parent))
                    child = np.clip(child, low, high)

                    clones_list.append(child)

            if not clones_list:
                clones_list = [random_antibody()]

            clones = np.array(clones_list)
            clone_costs = np.array([objective(c) for c in clones])

            elite_idx = order[: self.elite]

            pool = np.vstack([pop[elite_idx], clones])
            pool_costs = np.hstack([costs[elite_idx], clone_costs])

            survivors = np.argsort(pool_costs)[: self.pop_size]

            pop = pool[survivors]
            costs = pool_costs[survivors]

            j = np.argmin(costs)
            if costs[j] < best_f:
                best_f = float(costs[j])
                best_x = pop[j].copy()

            history.append(best_f)

        return best_x, best_f, history


# -------------------- SIMPLE PREDICTION WRAPPER (FOR GUI) -------------------- #
# IMPORTANT: this is a placeholder bridge between ICA and your GUI.

# You must replace this with real trained ICA logic (centroids, clustering, etc.)
def predict_single(input_data):
    """
    input_data: pandas DataFrame (1 row)
    returns: list-like prediction for GUI
    """

    # Simple demo behavior:
    # Example rule-based placeholder (replace with real ICA output)
    score = float(np.sum(input_data.values))

    if score > 1000:
        return [1]
    else:
        return [0]