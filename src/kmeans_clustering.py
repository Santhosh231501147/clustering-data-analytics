"""
K-Means Clustering Module

This module implements K-Means clustering with optimal cluster determination
and comprehensive evaluation metrics.

Author: Data Science Expert
Date: January 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics.pairwise import euclidean_distances
import warnings
warnings.filterwarnings('ignore')


class KMeansClustering:
    """
    A comprehensive K-Means clustering implementation with optimal cluster
    determination and detailed evaluation metrics.
    
    This class provides:
    - Optimal cluster number determination using multiple methods
    - K-Means clustering with various initialization methods
    - Comprehensive evaluation metrics
    - Cluster analysis and profiling
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the KMeansClustering class.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.kmeans = None
        self.labels = None
        self.centroids = None
        self.inertia = None
        self.optimal_k = None
        self.evaluation_history = {}
        
    def find_optimal_k(self, X, max_k=10, methods=['elbow', 'silhouette', 'davies_bouldin']):
        """
        Find the optimal number of clusters using multiple methods.
        
        Args:
            X (numpy.ndarray): Input features
            max_k (int): Maximum number of clusters to test
            methods (list): Methods to use for optimal k determination
            
        Returns:
            dict: Dictionary containing optimal k values and evaluation history
        """
        print(f"Finding optimal number of clusters (k=2 to {max_k})...")
        
        # Initialize evaluation metrics storage
        k_range = range(2, max_k + 1)
        inertias = []
        silhouette_scores = []
        davies_bouldin_scores = []
        calinski_harabasz_scores = []
        
        # Test different values of k
        for k in k_range:
            print(f"Testing k={k}...", end=" ")
            
            # Fit K-Means
            kmeans = KMeans(
                n_clusters=k, 
                random_state=self.random_state, 
                n_init=10,
                max_iter=300
            )
            labels = kmeans.fit_predict(X)
            
            # Calculate metrics
            inertia = kmeans.inertia_
            sil_score = silhouette_score(X, labels)
            db_score = davies_bouldin_score(X, labels)
            ch_score = calinski_harabasz_score(X, labels)
            
            # Store metrics
            inertias.append(inertia)
            silhouette_scores.append(sil_score)
            davies_bouldin_scores.append(db_score)
            calinski_harabasz_scores.append(ch_score)
            
            print(f"Inertia={inertia:.2f}, Silhouette={sil_score:.3f}")
        
        # Store evaluation history
        self.evaluation_history = {
            'k_range': list(k_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'davies_bouldin_scores': davies_bouldin_scores,
            'calinski_harabasz_scores': calinski_harabasz_scores
        }
        
        # Find optimal k using different methods
        optimal_ks = {}
        
        if 'elbow' in methods:
            # Elbow method (simplified - find point of maximum curvature)
            optimal_ks['elbow'] = self._find_elbow_point(k_range, inertias)
        
        if 'silhouette' in methods:
            # Silhouette method (maximum score)
            optimal_ks['silhouette'] = k_range[np.argmax(silhouette_scores)]
        
        if 'davies_bouldin' in methods:
            # Davies-Bouldin method (minimum score)
            optimal_ks['davies_bouldin'] = k_range[np.argmin(davies_bouldin_scores)]
        
        if 'calinski_harabasz' in methods:
            # Calinski-Harabasz method (maximum score)
            optimal_ks['calinski_harabasz'] = k_range[np.argmax(calinski_harabasz_scores)]
        
        # Print results
        print(f"\nOptimal number of clusters:")
        for method, k in optimal_ks.items():
            if method == 'silhouette':
                score = max(silhouette_scores)
            elif method == 'davies_bouldin':
                score = min(davies_bouldin_scores)
            elif method == 'calinski_harabasz':
                score = max(calinski_harabasz_scores)
            else:
                score = "N/A"
            
            print(f"  - {method.capitalize()}: k={k} (score: {score})")
        
        # Set optimal k (default to silhouette method)
        self.optimal_k = optimal_ks.get('silhouette', optimal_ks['elbow'])
        
        return optimal_ks
    
    def _find_elbow_point(self, k_range, inertias):
        """
        Find the elbow point using the knee point detection method.
        
        Args:
            k_range (range): Range of k values
            inertias (list): List of inertia values
            
        Returns:
            int: Optimal k based on elbow method
        """
        # Calculate the angle between consecutive points
        angles = []
        for i in range(1, len(inertias) - 1):
            # Vector from point i-1 to point i
            v1 = np.array([k_range[i] - k_range[i-1], inertias[i] - inertias[i-1]])
            # Vector from point i to point i+1
            v2 = np.array([k_range[i+1] - k_range[i], inertias[i+1] - inertias[i]])
            
            # Calculate angle between vectors
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            angle = np.arccos(np.clip(cos_angle, -1, 1))
            angles.append(angle)
        
        # Find the point with maximum angle (sharpest turn)
        if angles:
            elbow_idx = np.argmax(angles) + 1  # +1 because angles starts from index 1
            return k_range[elbow_idx]
        else:
            return k_range[len(k_range) // 2]  # Return middle point if no elbow found
    
    def fit(self, X, k=None, init_method='k-means++', n_init=10, max_iter=300):
        """
        Fit K-Means clustering to the data.
        
        Args:
            X (numpy.ndarray): Input features
            k (int, optional): Number of clusters. If None, uses optimal_k
            init_method (str): Initialization method ('k-means++' or 'random')
            n_init (int): Number of random initializations
            max_iter (int): Maximum number of iterations
            
        Returns:
            self: Fitted KMeansClustering instance
        """
        if k is None:
            if self.optimal_k is None:
                raise ValueError("No optimal k determined. Call find_optimal_k() first.")
            k = self.optimal_k
        
        print(f"Fitting K-Means with k={k}...")
        
        # Initialize and fit K-Means
        self.kmeans = KMeans(
            n_clusters=k,
            init=init_method,
            n_init=n_init,
            max_iter=max_iter,
            random_state=self.random_state
        )
        
        self.labels = self.kmeans.fit_predict(X)
        self.centroids = self.kmeans.cluster_centers_
        self.inertia = self.kmeans.inertia_
        
        print(f"K-Means fitting completed!")
        print(f"  - Final inertia: {self.inertia:.2f}")
        print(f"  - Iterations: {self.kmeans.n_iter_}")
        print(f"  - Cluster sizes: {np.bincount(self.labels)}")
        
        return self
    
    def evaluate_clustering(self, X):
        """
        Evaluate the clustering results using multiple metrics.
        
        Args:
            X (numpy.ndarray): Input features
            
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        if self.labels is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        # Calculate evaluation metrics
        silhouette = silhouette_score(X, self.labels)
        davies_bouldin = davies_bouldin_score(X, self.labels)
        calinski_harabasz = calinski_harabasz_score(X, self.labels)
        
        # Calculate within-cluster sum of squares for each cluster
        wcss_per_cluster = []
        for i in range(self.kmeans.n_clusters):
            cluster_points = X[self.labels == i]
            if len(cluster_points) > 0:
                centroid = self.centroids[i]
                wcss = np.sum((cluster_points - centroid) ** 2)
                wcss_per_cluster.append(wcss)
            else:
                wcss_per_cluster.append(0)
        
        # Calculate between-cluster separation
        between_cluster_dist = euclidean_distances(self.centroids)
        np.fill_diagonal(between_cluster_dist, np.inf)  # Ignore diagonal
        min_between_cluster_dist = np.min(between_cluster_dist)
        
        evaluation = {
            'silhouette_score': silhouette,
            'davies_bouldin_score': davies_bouldin,
            'calinski_harabasz_score': calinski_harabasz,
            'inertia': self.inertia,
            'wcss_per_cluster': wcss_per_cluster,
            'min_between_cluster_distance': min_between_cluster_dist,
            'n_clusters': self.kmeans.n_clusters,
            'cluster_sizes': np.bincount(self.labels)
        }
        
        return evaluation
    
    def get_cluster_profiles(self, X, feature_names=None):
        """
        Get detailed profiles for each cluster.
        
        Args:
            X (numpy.ndarray): Input features
            feature_names (list, optional): Names of features
            
        Returns:
            pandas.DataFrame: DataFrame containing cluster profiles
        """
        if self.labels is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        profiles = []
        
        for cluster_id in range(self.kmeans.n_clusters):
            cluster_mask = self.labels == cluster_id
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
    
    def plot_evaluation_metrics(self, save_path=None):
        """
        Plot evaluation metrics for different values of k.
        
        Args:
            save_path (str, optional): Path to save the plot
        """
        if not self.evaluation_history:
            print("No evaluation history available. Call find_optimal_k() first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        k_range = self.evaluation_history['k_range']
        
        # Elbow Method
        axes[0, 0].plot(k_range, self.evaluation_history['inertias'], 'bo-', linewidth=2, markersize=8)
        if self.optimal_k:
            axes[0, 0].axvline(x=self.optimal_k, color='red', linestyle='--', 
                              label=f'Optimal k={self.optimal_k}')
        axes[0, 0].set_xlabel('Number of Clusters (k)')
        axes[0, 0].set_ylabel('Within-Cluster Sum of Squares (Inertia)')
        axes[0, 0].set_title('Elbow Method')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Silhouette Score
        axes[0, 1].plot(k_range, self.evaluation_history['silhouette_scores'], 'go-', linewidth=2, markersize=8)
        axes[0, 1].set_xlabel('Number of Clusters (k)')
        axes[0, 1].set_ylabel('Silhouette Score')
        axes[0, 1].set_title('Silhouette Score Analysis')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Davies-Bouldin Index
        axes[1, 0].plot(k_range, self.evaluation_history['davies_bouldin_scores'], 'mo-', linewidth=2, markersize=8)
        axes[1, 0].set_xlabel('Number of Clusters (k)')
        axes[1, 0].set_ylabel('Davies-Bouldin Index')
        axes[1, 0].set_title('Davies-Bouldin Index Analysis')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Calinski-Harabasz Index
        axes[1, 1].plot(k_range, self.evaluation_history['calinski_harabasz_scores'], 'co-', linewidth=2, markersize=8)
        axes[1, 1].set_xlabel('Number of Clusters (k)')
        axes[1, 1].set_ylabel('Calinski-Harabasz Score')
        axes[1, 1].set_title('Calinski-Harabasz Index Analysis')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Evaluation metrics plot saved to: {save_path}")
        
        plt.show()
    
    def predict(self, X):
        """
        Predict cluster labels for new data.
        
        Args:
            X (numpy.ndarray): Input features
            
        Returns:
            numpy.ndarray: Predicted cluster labels
        """
        if self.kmeans is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        return self.kmeans.predict(X)


if __name__ == "__main__":
    # Example usage
    print("Testing K-Means Clustering Module")
    print("=" * 50)
    
    # Generate sample data
    from sklearn.datasets import make_blobs
    X, y_true = make_blobs(n_samples=300, centers=4, n_features=2, random_state=42)
    
    # Create and fit K-Means
    kmeans = KMeansClustering(random_state=42)
    
    # Find optimal k
    optimal_ks = kmeans.find_optimal_k(X, max_k=8)
    
    # Fit with optimal k
    kmeans.fit(X)
    
    # Evaluate
    evaluation = kmeans.evaluate_clustering(X)
    print(f"\nFinal Evaluation:")
    for metric, value in evaluation.items():
        print(f"  {metric}: {value}")
    
    # Get cluster profiles
    profiles = kmeans.get_cluster_profiles(X, ['Feature_1', 'Feature_2'])
    print(f"\nCluster Profiles:")
    print(profiles)
    
    print("\nK-Means clustering module test completed!")
