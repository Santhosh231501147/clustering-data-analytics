"""
Self-Organizing Maps (SOM) Clustering Module

This module implements Self-Organizing Maps using MiniSom with comprehensive
visualization and analysis capabilities.

Author: Data Science Expert
Date: January 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from minisom import MiniSom
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class SOMClustering:
    """
    A comprehensive Self-Organizing Maps implementation with clustering
    capabilities and detailed visualization.
    
    This class provides:
    - SOM training with customizable parameters
    - U-Matrix visualization
    - Component plane analysis
    - Cluster assignment from SOM results
    - Comprehensive evaluation metrics
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the SOMClustering class.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
        self.som = None
        self.som_size = None
        self.bmu_coords = None
        self.u_matrix = None
        self.cluster_labels = None
        self.weights = None
        
    def calculate_grid_size(self, n_samples, max_size=15):
        """
        Calculate optimal SOM grid size based on dataset size.
        
        Args:
            n_samples (int): Number of samples in the dataset
            max_size (int): Maximum grid size
            
        Returns:
            tuple: (grid_x, grid_y) dimensions
        """
        # Heuristic: 5 * sqrt(n_samples) neurons
        n_neurons = int(5 * np.sqrt(n_samples))
        
        # Make it roughly square
        grid_size = int(np.sqrt(n_neurons))
        
        # Keep within reasonable bounds
        grid_size = max(5, min(grid_size, max_size))
        
        return grid_size, grid_size
    
    def train_som(self, X, grid_size=None, sigma=1.0, learning_rate=0.5, 
                  n_iterations=1000, neighborhood_function='gaussian'):
        """
        Train the Self-Organizing Map.
        
        Args:
            X (numpy.ndarray): Input features
            grid_size (tuple, optional): SOM grid size (x, y)
            sigma (float): Initial neighborhood radius
            learning_rate (float): Initial learning rate
            n_iterations (int): Number of training iterations
            neighborhood_function (str): Neighborhood function type
            
        Returns:
            self: Trained SOMClustering instance
        """
        print(f"Training Self-Organizing Map...")
        
        # Calculate grid size if not provided
        if grid_size is None:
            grid_size = self.calculate_grid_size(X.shape[0])
        
        self.som_size = grid_size
        som_x, som_y = grid_size
        
        print(f"  - Grid size: {som_x}x{som_y}")
        print(f"  - Input dimensions: {X.shape[1]}")
        print(f"  - Learning rate: {learning_rate}")
        print(f"  - Sigma: {sigma}")
        print(f"  - Iterations: {n_iterations}")
        
        # Initialize SOM
        self.som = MiniSom(
            x=som_x,
            y=som_y,
            input_len=X.shape[1],
            sigma=sigma,
            learning_rate=learning_rate,
            neighborhood_function=neighborhood_function,
            random_seed=self.random_state
        )
        
        # Initialize weights
        self.som.random_weights_init(X)
        
        # Train SOM
        self.som.train_random(
            data=X,
            num_iteration=n_iterations,
            verbose=False
        )
        
        # Store weights
        self.weights = self.som.get_weights()
        
        # Get BMU coordinates for all data points
        self.bmu_coords = np.array([self.som.winner(x) for x in X])
        
        # Create U-Matrix
        self.u_matrix = self.som.distance_map()
        
        print(f"SOM training completed!")
        
        return self
    
    def get_bmu_coordinates(self, X):
        """
        Get Best Matching Unit (BMU) coordinates for data points.
        
        Args:
            X (numpy.ndarray): Input features
            
        Returns:
            numpy.ndarray: BMU coordinates as (x, y) pairs
        """
        if self.som is None:
            raise ValueError("SOM not trained yet. Call train_som() first.")
        
        return np.array([self.som.winner(x) for x in X])
    
    def assign_clusters(self, n_clusters=None, method='kmeans'):
        """
        Assign cluster labels based on SOM results.
        
        Args:
            n_clusters (int, optional): Number of clusters
            method (str): Clustering method ('kmeans' or 'hierarchical')
            
        Returns:
            numpy.ndarray: Cluster labels for each data point
        """
        if self.bmu_coords is None:
            raise ValueError("No BMU coordinates available. Call train_som() first.")
        
        print(f"Assigning clusters using {method}...")
        
        if method == 'kmeans':
            # Use K-Means on BMU coordinates
            if n_clusters is None:
                # Default to 4 clusters
                n_clusters = 4
            
            kmeans = KMeans(
                n_clusters=n_clusters,
                random_state=self.random_state,
                n_init=10
            )
            self.cluster_labels = kmeans.fit_predict(self.bmu_coords)
            
        else:
            raise ValueError(f"Method '{method}' not supported yet.")
        
        print(f"Cluster assignment completed!")
        print(f"  - Number of clusters: {n_clusters}")
        print(f"  - Cluster sizes: {np.bincount(self.cluster_labels)}")
        
        return self.cluster_labels
    
    def evaluate_clustering(self):
        """
        Evaluate the SOM clustering results.
        
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        if self.cluster_labels is None:
            raise ValueError("No cluster labels available. Call assign_clusters() first.")
        
        if self.bmu_coords is None:
            raise ValueError("No BMU coordinates available. Call train_som() first.")
        
        # Calculate metrics using BMU coordinates
        silhouette = silhouette_score(self.bmu_coords, self.cluster_labels)
        davies_bouldin = davies_bouldin_score(self.bmu_coords, self.cluster_labels)
        calinski_harabasz = calinski_harabasz_score(self.bmu_coords, self.cluster_labels)
        
        # Calculate quantization error
        quantization_error = self.som.quantization_error(np.random.random((100, self.weights.shape[2])))
        
        # Calculate topographic error
        topographic_error = self.som.topographic_error(np.random.random((100, self.weights.shape[2])))
        
        evaluation = {
            'silhouette_score': silhouette,
            'davies_bouldin_score': davies_bouldin,
            'calinski_harabasz_score': calinski_harabasz,
            'quantization_error': quantization_error,
            'topographic_error': topographic_error,
            'n_clusters': len(np.unique(self.cluster_labels)),
            'cluster_sizes': np.bincount(self.cluster_labels),
            'som_grid_size': self.som_size
        }
        
        return evaluation
    
    def plot_u_matrix(self, show_data_points=True, show_clusters=True, save_path=None):
        """
        Plot the U-Matrix (Unified Distance Matrix).
        
        Args:
            show_data_points (bool): Whether to overlay data points
            show_clusters (bool): Whether to color points by cluster
            save_path (str, optional): Path to save the plot
        """
        if self.u_matrix is None:
            raise ValueError("No U-Matrix available. Call train_som() first.")
        
        plt.figure(figsize=(12, 5))
        
        # U-Matrix alone
        plt.subplot(1, 2, 1)
        im = plt.pcolor(self.u_matrix, cmap='coolwarm', shading='auto')
        plt.colorbar(im, label='Distance')
        plt.title('SOM U-Matrix')
        plt.xlabel('Y Coordinate')
        plt.ylabel('X Coordinate')
        
        # U-Matrix with data points
        if show_data_points:
            plt.subplot(1, 2, 2)
            plt.pcolor(self.u_matrix, cmap='coolwarm', shading='auto', alpha=0.7)
            
            if show_clusters and self.cluster_labels is not None:
                scatter = plt.scatter(
                    self.bmu_coords[:, 1] + 0.5, 
                    self.bmu_coords[:, 0] + 0.5,
                    c=self.cluster_labels, 
                    cmap='viridis', 
                    s=20, 
                    alpha=0.8
                )
                plt.colorbar(scatter, label='Cluster')
            else:
                plt.scatter(
                    self.bmu_coords[:, 1] + 0.5, 
                    self.bmu_coords[:, 0] + 0.5,
                    c='black', 
                    s=10, 
                    alpha=0.5
                )
            
            plt.title('U-Matrix with Data Points')
            plt.xlabel('Y Coordinate')
            plt.ylabel('X Coordinate')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"U-Matrix plot saved to: {save_path}")
        
        plt.show()
    
    def plot_component_planes(self, feature_names=None, max_features=9, save_path=None):
        """
        Plot component planes for each feature.
        
        Args:
            feature_names (list, optional): Names of features
            max_features (int): Maximum number of features to plot
            save_path (str, optional): Path to save the plot
        """
        if self.weights is None:
            raise ValueError("No weights available. Call train_som() first.")
        
        n_features = self.weights.shape[2]
        n_plot = min(n_features, max_features)
        
        if feature_names is None:
            feature_names = [f'Feature_{i+1}' for i in range(n_features)]
        
        # Calculate grid layout
        cols = min(3, n_plot)
        rows = (n_plot + cols - 1) // cols
        
        plt.figure(figsize=(5 * cols, 4 * rows))
        
        for i in range(n_plot):
            plt.subplot(rows, cols, i + 1)
            im = plt.pcolor(self.weights[:, :, i], cmap='viridis', shading='auto')
            plt.colorbar(im, label=feature_names[i])
            plt.title(f'Component Plane: {feature_names[i]}')
            plt.xlabel('Y Coordinate')
            plt.ylabel('X Coordinate')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Component planes plot saved to: {save_path}")
        
        plt.show()
    
    def plot_cluster_distribution(self, save_path=None):
        """
        Plot the distribution of clusters on the SOM grid.
        
        Args:
            save_path (str, optional): Path to save the plot
        """
        if self.cluster_labels is None:
            raise ValueError("No cluster labels available. Call assign_clusters() first.")
        
        plt.figure(figsize=(12, 5))
        
        # Cluster size distribution
        plt.subplot(1, 2, 1)
        unique_labels, counts = np.unique(self.cluster_labels, return_counts=True)
        plt.bar(unique_labels, counts, alpha=0.7, color='skyblue', edgecolor='black')
        plt.xlabel('Cluster ID')
        plt.ylabel('Number of Points')
        plt.title('SOM Cluster Size Distribution')
        plt.xticks(unique_labels)
        plt.grid(True, alpha=0.3)
        
        # Clusters on SOM grid
        plt.subplot(1, 2, 2)
        plt.pcolor(self.u_matrix, cmap='coolwarm', shading='auto', alpha=0.7)
        scatter = plt.scatter(
            self.bmu_coords[:, 1] + 0.5, 
            self.bmu_coords[:, 0] + 0.5,
            c=self.cluster_labels, 
            cmap='viridis', 
            s=30, 
            alpha=0.8
        )
        plt.colorbar(scatter, label='Cluster')
        plt.title('SOM Clusters on U-Matrix')
        plt.xlabel('Y Coordinate')
        plt.ylabel('X Coordinate')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Cluster distribution plot saved to: {save_path}")
        
        plt.show()
    
    def get_cluster_profiles(self, X, feature_names=None):
        """
        Get detailed profiles for each cluster.
        
        Args:
            X (numpy.ndarray): Original input features
            feature_names (list, optional): Names of features
            
        Returns:
            pandas.DataFrame: DataFrame containing cluster profiles
        """
        if self.cluster_labels is None:
            raise ValueError("No cluster labels available. Call assign_clusters() first.")
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        profiles = []
        
        for cluster_id in range(len(np.unique(self.cluster_labels))):
            cluster_mask = self.cluster_labels == cluster_id
            cluster_data = X[cluster_mask]
            
            if len(cluster_data) > 0:
                profile = {
                    'Cluster_ID': cluster_id,
                    'Size': len(cluster_data),
                    'Percentage': len(cluster_data) / len(X) * 100
                }
                
                # Add statistics for each feature
                for i, feature_name in enumerate(feature_names):
                    profile[f'{feature_name}_Mean'] = np.mean(cluster_data[:, i])
                    profile[f'{feature_name}_Std'] = np.std(cluster_data[:, i])
                    profile[f'{feature_name}_Min'] = np.min(cluster_data[:, i])
                    profile[f'{feature_name}_Max'] = np.max(cluster_data[:, i])
                
                profiles.append(profile)
        
        return pd.DataFrame(profiles)
    
    def predict(self, X):
        """
        Predict cluster labels for new data.
        
        Args:
            X (numpy.ndarray): Input features
            
        Returns:
            numpy.ndarray: Predicted cluster labels
        """
        if self.som is None:
            raise ValueError("SOM not trained yet. Call train_som() first.")
        
        # Get BMU coordinates for new data
        bmu_coords = np.array([self.som.winner(x) for x in X])
        
        # Assign to existing clusters (simplified - using nearest centroid)
        if self.cluster_labels is not None:
            from sklearn.metrics.pairwise import euclidean_distances
            
            # Calculate distances to existing BMU centroids
            unique_labels = np.unique(self.cluster_labels)
            predictions = []
            
            for bmu in bmu_coords:
                distances = []
                for label in unique_labels:
                    label_mask = self.cluster_labels == label
                    label_bmus = self.bmu_coords[label_mask]
                    centroid = np.mean(label_bmus, axis=0)
                    dist = np.linalg.norm(bmu - centroid)
                    distances.append(dist)
                
                predicted_label = unique_labels[np.argmin(distances)]
                predictions.append(predicted_label)
            
            return np.array(predictions)
        else:
            return None


if __name__ == "__main__":
    # Example usage
    print("Testing SOM Clustering Module")
    print("=" * 50)
    
    # Generate sample data
    from sklearn.datasets import make_blobs
    X, y_true = make_blobs(n_samples=300, centers=4, n_features=3, random_state=42)
    
    # Create and train SOM
    som = SOMClustering(random_state=42)
    
    # Train SOM
    som.train_som(X, n_iterations=500)
    
    # Assign clusters
    som.assign_clusters(n_clusters=4)
    
    # Evaluate
    evaluation = som.evaluate_clustering()
    print(f"\nSOM Evaluation:")
    for metric, value in evaluation.items():
        print(f"  {metric}: {value}")
    
    # Get cluster profiles
    profiles = som.get_cluster_profiles(X, ['Feature_1', 'Feature_2', 'Feature_3'])
    print(f"\nSOM Cluster Profiles:")
    print(profiles)
    
    print("\nSOM clustering module test completed!")
