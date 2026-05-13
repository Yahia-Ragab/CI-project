import numpy as np

def _cluster_mean(X_sub):
    return X_sub.mean(axis=0)

def _sse(X_sub):
    if len(X_sub) == 0:
        return 0.0
    center = _cluster_mean(X_sub)
    return float(np.sum((X_sub - center) ** 2))

def _assign_2means(X_sub, c1, c2):
    d1 = np.linalg.norm(X_sub - c1, axis=1)
    d2 = np.linalg.norm(X_sub - c2, axis=1)
    return d1 <= d2

def _two_means(X_sub, max_iter=100, rng=None):
    n = len(X_sub)
    if n <= 1:
        labels = np.zeros(n, dtype=int)
        c = _cluster_mean(X_sub) if n else np.zeros(X_sub.shape[1])
        return labels, 0.0, c, c

    if rng is None:
        rng = np.random.default_rng()

    first = int(rng.integers(n))
    dists = np.linalg.norm(X_sub - X_sub[first], axis=1)
    second = int(np.argmax(dists))

    c0 = X_sub[first].copy().astype(float)
    c1 = X_sub[second].copy().astype(float)

    labels = np.zeros(n, dtype=int)

    for _ in range(max_iter):
        mask0 = _assign_2means(X_sub, c0, c1)
        new_labels = np.where(mask0, 0, 1)

        if not np.any(new_labels == 0):
            new_labels[rng.integers(n)] = 0
        if not np.any(new_labels == 1):
            new_labels[rng.integers(n)] = 1

        new_c0 = X_sub[new_labels == 0].mean(axis=0)
        new_c1 = X_sub[new_labels == 1].mean(axis=0)

        if np.array_equal(new_labels, labels):
            break

        labels = new_labels
        c0, c1 = new_c0, new_c1

    sse_total = _sse(X_sub[labels == 0]) + _sse(X_sub[labels == 1])
    return labels, sse_total, c0, c1

def bisecting_kmeans(X, final_k=3, max_iter=100, num_trials=5, random_state=42):
    X = np.asarray(X, dtype=float)
    n = len(X)

    clusters = {0: X}
    cluster_assignments = {0: np.arange(n)}
    cluster_labels = np.zeros(n, dtype=int)
    current_k = 1

    while current_k < final_k:
        sse_per_cluster = {i: _sse(clusters[i]) for i in clusters}
        to_split = max(sse_per_cluster, key=sse_per_cluster.get)

        best_sse = np.inf
        best_labels = None

        for trial in range(num_trials):
            trial_seed = None if random_state is None else random_state + trial
            trial_rng = np.random.default_rng(trial_seed)

            labels_2, sse_2, _, _ = _two_means(
                clusters[to_split], max_iter=max_iter, rng=trial_rng
            )

            if sse_2 < best_sse:
                best_sse = sse_2
                best_labels = labels_2

        data_to_split = clusters[to_split]
        indices_to_split = cluster_assignments[to_split]

        new_id1 = max(clusters) + 1
        new_id2 = new_id1 + 1

        mask0 = best_labels == 0
        mask1 = best_labels == 1

        clusters[new_id1] = data_to_split[mask0]
        clusters[new_id2] = data_to_split[mask1]
        cluster_assignments[new_id1] = indices_to_split[mask0]
        cluster_assignments[new_id2] = indices_to_split[mask1]

        del clusters[to_split]
        del cluster_assignments[to_split]

        current_k += 1

    for new_label, cluster_id in enumerate(cluster_assignments):
        cluster_labels[cluster_assignments[cluster_id]] = new_label

    return cluster_labels
