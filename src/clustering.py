from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN

def apply_kmeans(df, n_clusters=5):
    """
    Applies K-Means clustering to the dataset and assigns cluster labels.
    Returns the dataframe with a new 'Cluster' column and the trained model.
    """
    # Initialize KMeans
    # Use n_init='auto' to suppress future warnings from scikit-learn
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    
    # Fit and predict cluster labels
    cluster_labels = kmeans.fit_predict(df)
    
    # Create a copy and assign labels
    df_clustered = df.copy()
    df_clustered['Cluster'] = cluster_labels
    
    return df_clustered, kmeans

def calculate_wcss(df, max_k=10):
    """
    Calculates the Within-Cluster Sum of Squares (WCSS/SSE) for K values from 1 to max_k.
    Returns a list of K values and their corresponding WCSS values.
    """
    wcss = []
    k_values = list(range(1, max_k + 1))
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
        kmeans.fit(df)
        # inertia_ is the sum of squared distances of samples to their closest cluster center
        wcss.append(kmeans.inertia_)
        
    return k_values, wcss

def apply_hierarchical_clustering(df, n_clusters=5):
    """
    Applies Agglomerative Hierarchical Clustering to the dataset and assigns cluster labels.
    Returns the dataframe with a new 'Cluster' column and the trained model.
    """
    hc = AgglomerativeClustering(n_clusters=n_clusters, metric='euclidean', linkage='ward')
    cluster_labels = hc.fit_predict(df)
    
    df_clustered = df.copy()
    df_clustered['Cluster'] = cluster_labels
    
    return df_clustered, hc

def apply_dbscan(df, eps=12.5, min_samples=4):
    """
    Applies DBSCAN clustering to the dataset, assigns cluster labels, 
    and identifies noise points.
    Returns the dataframe with a new 'Cluster' column and the trained model.
    """
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    cluster_labels = dbscan.fit_predict(df)
    
    df_clustered = df.copy()
    df_clustered['Cluster'] = cluster_labels
    
    # Identify noise points (DBSCAN assigns -1 to noise)
    n_noise = list(cluster_labels).count(-1)
    print(f"DBSCAN identified {n_noise} noise points (Cluster -1).")
    
    return df_clustered, dbscan
