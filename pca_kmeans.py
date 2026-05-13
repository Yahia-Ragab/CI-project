# PCA then K-Means on reduced features (same k as other methods).
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


def pca_kmeans_cluster(X, n_clusters, variance=0.95, random_state=42):
    pca = PCA(n_components=variance, random_state=random_state)
    Z = pca.fit_transform(X)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(Z)
    centers = np.array([X[labels == k].mean(axis=0) for k in range(n_clusters)])
    return labels, centers
