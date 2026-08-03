import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
import seaborn as sns
import os

def plot_accuracy_comparison(comparison_table, save_dir="outputs/graphs"):
    """
    Generates a bar chart comparing model accuracies and saves it to outputs/graphs/.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    # Handle both cases where Model might be the index or a column
    if 'Model' not in comparison_table.columns:
        df_plot = comparison_table.reset_index()
    else:
        df_plot = comparison_table
        
    # Create the bar plot
    ax = sns.barplot(data=df_plot, x='Model', y='Accuracy', hue='Model', palette='viridis', legend=False)
    
    plt.title('Model Accuracy Comparison', fontsize=14)
    plt.ylabel('Accuracy', fontsize=12)
    plt.xlabel('Model', fontsize=12)
    plt.ylim(0, 1.05)  # Make room for the annotations above the bars
    
    # Add accuracy values on top of the bars
    for index, row in df_plot.iterrows():
        plt.text(index, row['Accuracy'] + 0.01, f"{row['Accuracy']:.3f}", color='black', ha="center")
        
    save_path = os.path.join(save_dir, 'accuracy_comparison.png')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved accuracy comparison plot to {save_path}")

def plot_confusion_matrices(confusion_matrices, save_dir="outputs/graphs"):
    """
    Generates a heatmap for each model's confusion matrix and saves them to outputs/graphs/.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    for name, cm in confusion_matrices.items():
        plt.figure(figsize=(6, 5))
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        
        plt.title(f'Confusion Matrix: {name}', fontsize=14)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        # Create a safe filename (e.g., 'Decision Tree' -> 'decision_tree')
        safe_name = name.replace(" ", "_").lower()
        save_path = os.path.join(save_dir, f'confusion_matrix_{safe_name}.png')
        
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        
        print(f"Saved confusion matrix for {name} to {save_path}")

def plot_clusters(df_clustered, save_dir="outputs/graphs"):
    """
    Generates a scatter plot of the clusters using Annual Income vs Spending Score
    and saves it to outputs/graphs/.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    x_col = 'Annual Income (k$)'
    y_col = 'Spending Score (1-100)'
    
    # Check if expected columns are present to make plotting robust
    if x_col in df_clustered.columns and y_col in df_clustered.columns:
        sns.scatterplot(
            data=df_clustered, 
            x=x_col, 
            y=y_col, 
            hue='Cluster', 
            palette='Set1', 
            s=100,
            alpha=0.8
        )
        
        plt.title('Customer Segments (K-Means)', fontsize=14)
        plt.xlabel('Annual Income (k$)', fontsize=12)
        plt.ylabel('Spending Score (1-100)', fontsize=12)
        
        # Move legend outside the plot
        plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        save_path = os.path.join(save_dir, 'customer_clusters.png')
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        
        print(f"Saved cluster scatter plot to {save_path}")
    else:
        print(f"Warning: Columns {x_col} and/or {y_col} not found in the dataframe for plotting.")

def plot_elbow_curve(k_values, wcss, save_dir="outputs/graphs"):
    """
    Plots the Elbow Curve (SSE vs Number of Clusters) and saves it to outputs/graphs/.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    
    # Plot the curve with points
    plt.plot(k_values, wcss, marker='o', linestyle='-', color='b', linewidth=2, markersize=8)
    
    plt.title('Elbow Method For Optimal K', fontsize=14)
    plt.xlabel('Number of Clusters (K)', fontsize=12)
    plt.ylabel('Sum of Squared Errors (SSE)', fontsize=12)
    
    # Ensure x-axis ticks align with actual K values
    plt.xticks(k_values)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    save_path = os.path.join(save_dir, 'elbow_curve.png')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved Elbow curve plot to {save_path}")

def plot_dendrogram(df, save_dir="outputs/graphs"):
    """
    Plots a dendrogram for hierarchical clustering and saves it to outputs/graphs/.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(12, 7))
    
    # Calculate the linkage matrix using Ward's method
    Z = sch.linkage(df, method='ward')
    
    # Plot the dendrogram
    sch.dendrogram(Z)
    
    plt.title('Hierarchical Clustering Dendrogram', fontsize=14)
    plt.xlabel('Customers (Data Points)', fontsize=12)
    plt.ylabel('Euclidean Distances', fontsize=12)
    
    save_path = os.path.join(save_dir, 'dendrogram.png')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved Dendrogram plot to {save_path}")

def plot_dbscan_clusters(df_clustered, save_dir="outputs/graphs"):
    """
    Generates a scatter plot of DBSCAN clusters, highlighting noise points separately.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    x_col = 'Annual Income (k$)'
    y_col = 'Spending Score (1-100)'
    
    if x_col in df_clustered.columns and y_col in df_clustered.columns:
        # Separate noise and core points
        noise = df_clustered[df_clustered['Cluster'] == -1]
        core = df_clustered[df_clustered['Cluster'] != -1]
        
        # Plot core points
        if not core.empty:
            sns.scatterplot(
                data=core, 
                x=x_col, 
                y=y_col, 
                hue='Cluster', 
                palette='Set1', 
                s=100,
                alpha=0.8,
                legend='full'
            )
            
        # Plot noise points uniquely
        if not noise.empty:
            plt.scatter(
                noise[x_col], 
                noise[y_col], 
                c='black', 
                s=50, 
                label='Noise (-1)', 
                alpha=0.6,
                marker='x'
            )
        
        plt.title('Customer Segments (DBSCAN)', fontsize=14)
        plt.xlabel('Annual Income (k$)', fontsize=12)
        plt.ylabel('Spending Score (1-100)', fontsize=12)
        
        # Move legend outside the plot
        plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        save_path = os.path.join(save_dir, 'dbscan_clusters.png')
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        
        print(f"Saved DBSCAN cluster scatter plot to {save_path}")
    else:
        print(f"Warning: Columns {x_col} and/or {y_col} not found in the dataframe for plotting.")
