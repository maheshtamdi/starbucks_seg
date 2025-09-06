# visualization.py
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def plot_tsne(data, labels):
    """Visualize clusters using t-SNE."""
    tsne = TSNE(n_components=2, random_state=42)
    tsne_results = tsne.fit_transform(data)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=labels, cmap="viridis", alpha=0.7)
    plt.colorbar(label="Cluster")
    plt.title("t-SNE Visualization of Customer Segments")
    plt.show()
