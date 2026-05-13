# Clonal selection (CLONALG-style): pick best antibodies, clone+mutate, re-select population.
import numpy as np


class ClonalSelection:
    def __init__(
        self,
        pop_size=40,
        select_n=15,
        clone_mult=10,
        mutate_scale=0.15,
        max_iter=200,
        random_state=None,
    ):
        self.pop_size = int(pop_size)
        self.select_n = int(select_n)
        self.clone_mult = int(clone_mult)
        self.mutate_scale = float(mutate_scale)
        self.max_iter = int(max_iter)
        self.random_state = random_state

    # Each step: top select_n clone with affinity weights, mutate clones, keep best pop_size.
    def minimize(self, objective, bounds):
        rng = np.random.default_rng(self.random_state)
        bounds = np.asarray(bounds, dtype=float)
        d = bounds.shape[0]
        low, high = bounds[:, 0], bounds[:, 1]
        span = np.clip(high - low, 1e-12, None)

        def rand_pop(n):
            return rng.uniform(low, high, size=(n, d))

        pop = rand_pop(self.pop_size)
        costs = np.array([objective(pop[i]) for i in range(self.pop_size)])
        best_idx = int(np.argmin(costs))
        best_x = pop[best_idx].copy()
        best_f = float(costs[best_idx])
        history = [best_f]

        select_n = min(self.select_n, self.pop_size)

        for _ in range(self.max_iter):
            order = np.argsort(costs)
            selected = order[:select_n]
            aff = 1.0 / (1.0 + costs[selected])
            aff = aff / (aff.sum() + 1e-12)

            clones = []
            for local_i, idx in enumerate(selected):
                n_clone = max(1, int(np.round(self.clone_mult * aff[local_i])))
                parent = pop[idx]
                c_parent = costs[idx]
                c_min = costs.min()
                c_max = costs.max()
                norm = (c_parent - c_min) / (c_max - c_min + 1e-12)
                sigma = self.mutate_scale * span * (0.15 + norm)
                for _ in range(n_clone):
                    child = parent + rng.normal(0.0, sigma, size=d)
                    child = np.clip(child, low, high)
                    clones.append(child)

            clones = np.array(clones)
            if len(clones) == 0:
                clones = rand_pop(self.pop_size)
            clone_costs = np.array([objective(clones[i]) for i in range(len(clones))])

            pool = np.vstack([pop, clones])
            pool_costs = np.hstack([costs, clone_costs])
            keep = np.argsort(pool_costs)[: self.pop_size]
            pop = pool[keep]
            costs = pool_costs[keep]

            j = int(np.argmin(costs))
            if costs[j] < best_f:
                best_f = float(costs[j])
                best_x = pop[j].copy()
            history.append(best_f)

        return best_x, best_f, history
