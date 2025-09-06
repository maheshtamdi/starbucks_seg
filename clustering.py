# clustering.py
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def apply_pca(data, n_components=5):
    """Apply PCA for dimensionality reduction."""
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    pca = PCA(n_components=n_components)
    reduced_data = pca.fit_transform(scaled_data)
    print(f"✅ PCA reduced data shape: {reduced_data.shape}")
    return reduced_data

def perform_kmeans(data, n_clusters=5):
    """Perform KMeans clustering."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(data)
    print(f"✅ KMeans clustering completed with {n_clusters} clusters")
    return labels, kmeans
