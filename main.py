# main.py
from data_preprocessing import load_and_clean_data
from clustering import apply_pca, perform_kmeans
from visualization import plot_tsne

def main():
    # Step 1: Load & clean data
    file_paths = ["data/customers1.csv", "data/customers2.csv", "data/customers3.csv"]
    df = load_and_clean_data(file_paths)

    # Step 2: Apply PCA
    features = df.select_dtypes(include=["float64", "int64"])  # numeric features
    reduced_data = apply_pca(features, n_components=10)

    # Step 3: Perform KMeans
    labels, kmeans = perform_kmeans(reduced_data, n_clusters=5)

    # Step 4: Visualize with t-SNE
    plot_tsne(reduced_data, labels)

if __name__ == "__main__":
    main()
