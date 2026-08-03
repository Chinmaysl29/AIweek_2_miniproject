import os
import sys
import urllib.request

# Add src directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.preprocessing import load_and_clean_titanic_data, load_and_clean_mall_data
from src.titanic_model import train_titanic_models
from src.evaluation import evaluate_models
from src.visualization import plot_accuracy_comparison, plot_confusion_matrices, plot_clusters, plot_elbow_curve, plot_dendrogram, plot_dbscan_clusters
from src.clustering import apply_kmeans, calculate_wcss, apply_hierarchical_clustering, apply_dbscan

def download_datasets():
    """Downloads the datasets if they only contain headers or are missing."""
    titanic_path = "datasets/titanic.csv"
    mall_path = "datasets/Mall_Customers.csv"
    
    # Download Titanic if file is very small (e.g., just the header we created)
    if not os.path.exists(titanic_path) or os.path.getsize(titanic_path) < 100:
        print("Downloading Titanic dataset...")
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv", 
            titanic_path
        )
        
    # Download Mall Customers
    if not os.path.exists(mall_path) or os.path.getsize(mall_path) < 100:
        print("Downloading Mall Customers dataset...")
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/vihar/unsupervised-learning-with-python/master/Mall_Customers.csv", 
            mall_path
        )

def run_titanic_pipeline():
    print("--- Running Titanic Pipeline ---")
    X, y = load_and_clean_titanic_data("datasets/titanic.csv")
    
    print(f"Data loaded successfully. Shape: {X.shape}")
    
    # Train models
    print("Training models...")
    trained_models, scaler, X_test, y_test = train_titanic_models(X, y)
    
    # Evaluate models
    print("Evaluating models...")
    comparison_table, confusion_matrices = evaluate_models(trained_models, X_test, y_test)
    print("\nModel Comparison Table:")
    print(comparison_table)
    
    # Generate Visualizations
    print("\nGenerating visualizations...")
    plot_accuracy_comparison(comparison_table, save_dir="outputs/graphs")
    plot_confusion_matrices(confusion_matrices, save_dir="outputs/graphs")
    
    print("\nTitanic Pipeline Completed. Graphs saved to outputs/graphs/")

def run_clustering_pipeline():
    print("\n--- Running Customer Segmentation Pipeline ---")
    df = load_and_clean_mall_data("datasets/Mall_Customers.csv")
    print(f"Mall Customers Data loaded successfully. Shape: {df.shape}")
    
    print("Applying K-Means...")
    df_kmeans, _ = apply_kmeans(df, n_clusters=5)
    plot_clusters(df_kmeans, save_dir="outputs/graphs")
    
    print("Calculating Elbow Curve...")
    k_values, wcss = calculate_wcss(df, max_k=10)
    plot_elbow_curve(k_values, wcss, save_dir="outputs/graphs")
    
    print("Applying Hierarchical Clustering...")
    df_hc, _ = apply_hierarchical_clustering(df, n_clusters=5)
    plot_dendrogram(df, save_dir="outputs/graphs")
    
    print("Applying DBSCAN...")
    df_dbscan, _ = apply_dbscan(df, eps=12.5, min_samples=4)
    plot_dbscan_clusters(df_dbscan, save_dir="outputs/graphs")
    
    print("Customer Segmentation Pipeline Completed. Graphs saved to outputs/graphs/")

if __name__ == "__main__":
    download_datasets()
    run_titanic_pipeline()
    run_clustering_pipeline()

