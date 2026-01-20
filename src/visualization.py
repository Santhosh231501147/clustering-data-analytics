"""
Visualization Module

This module provides comprehensive visualization capabilities for clustering
analysis results, including comparative plots and detailed analytics.

Author: Data Science Expert
Date: January 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class ClusteringVisualizer:
    """
    A comprehensive visualization class for clustering analysis.
    
    This class provides methods for:
    - Data exploration visualizations
    - Clustering result plots
    - Comparative analysis between algorithms
    - Evaluation metric visualizations
    - Interactive and publication-ready plots
    """
    
    def __init__(self, results_dir='results/plots'):
        """
        Initialize the ClusteringVisualizer.
        
        Args:
            results_dir (str): Directory to save plots
        """
        self.results_dir = results_dir
        self.colors = {
            'kmeans': 'skyblue',
            'som': 'lightcoral',
            'true': 'lightgreen',
            'comparison': ['skyblue', 'lightcoral', 'lightgreen', 'gold']
        }
    
    def plot_data_exploration(self, X, y=None, feature_names=None, save_path=None):
        """
        Create data exploration visualizations.
        
        Args:
            X (numpy.ndarray): Input features
            y (numpy.ndarray, optional): True labels
            feature_names (list, optional): Feature names
            save_path (str, optional): Path to save the plot
        """
        if feature_names is None:
            feature_names = [f'Feature_{i+1}' for i in range(X.shape[1])]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Feature distributions
        axes[0, 0].boxplot(X, labels=feature_names)
        axes[0, 0].set_title('Feature Distributions')
        axes[0, 0].set_xlabel('Features')
        axes[0, 0].set_ylabel('Values')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Correlation heatmap
        df_corr = pd.DataFrame(X, columns=feature_names)
        correlation_matrix = df_corr.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, fmt='.2f', ax=axes[0, 1])
        axes[0, 1].set_title('Feature Correlation Matrix')
        
        # Pair plot (first 2 features)
        if X.shape[1] >= 2:
            if y is not None:
                scatter = axes[1, 0].scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', 
                                           alpha=0.6, s=50)
                plt.colorbar(scatter, ax=axes[1, 0], label='True Cluster')
            else:
                axes[1, 0].scatter(X[:, 0], X[:, 1], alpha=0.6, s=50)
            axes[1, 0].set_xlabel(feature_names[0])
            axes[1, 0].set_ylabel(feature_names[1])
            axes[1, 0].set_title('Data Distribution (First 2 Features)')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Data statistics
        axes[1, 1].axis('off')
        stats_text = f"""Data Statistics:
        
Samples: {X.shape[0]}
Features: {X.shape[1]}
Mean: {np.mean(X, axis=0)}
Std: {np.std(X, axis=0)}
Min: {np.min(X, axis=0)}
Max: {np.max(X, axis=0)}
Missing: {np.sum(np.isnan(X))}"""
        
        axes[1, 1].text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 1].set_title('Data Summary')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Data exploration plot saved to: {save_path}")
        
        plt.show()
    
    def plot_clustering_results(self, X, kmeans_labels=None, som_labels=None, 
                               true_labels=None, feature_names=None, save_path=None):
        """
        Plot clustering results comparison.
        
        Args:
            X (numpy.ndarray): Input features
            kmeans_labels (numpy.ndarray, optional): K-Means cluster labels
            som_labels (numpy.ndarray, optional): SOM cluster labels
            true_labels (numpy.ndarray, optional): True cluster labels
            feature_names (list, optional): Feature names
            save_path (str, optional): Path to save the plot
        """
        if feature_names is None:
            feature_names = [f'Feature_{i+1}' for i in range(X.shape[1])]
        
        n_plots = sum([kmeans_labels is not None, som_labels is not None, true_labels is not None])
        
        if n_plots == 0:
            print("No clustering results to plot!")
            return
        
        fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
        if n_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        
        # K-Means results
        if kmeans_labels is not None:
            scatter = axes[plot_idx].scatter(X[:, 0], X[:, 1], c=kmeans_labels, 
                                            cmap='viridis', alpha=0.6, s=50)
            plt.colorbar(scatter, ax=axes[plot_idx], label='Cluster')
            axes[plot_idx].set_xlabel(feature_names[0])
            axes[plot_idx].set_ylabel(feature_names[1])
            axes[plot_idx].set_title('K-Means Clustering')
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        # SOM results
        if som_labels is not None:
            scatter = axes[plot_idx].scatter(X[:, 0], X[:, 1], c=som_labels, 
                                            cmap='viridis', alpha=0.6, s=50)
            plt.colorbar(scatter, ax=axes[plot_idx], label='Cluster')
            axes[plot_idx].set_xlabel(feature_names[0])
            axes[plot_idx].set_ylabel(feature_names[1])
            axes[plot_idx].set_title('SOM Clustering')
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        # True labels
        if true_labels is not None:
            scatter = axes[plot_idx].scatter(X[:, 0], X[:, 1], c=true_labels, 
                                            cmap='viridis', alpha=0.6, s=50)
            plt.colorbar(scatter, ax=axes[plot_idx], label='True Cluster')
            axes[plot_idx].set_xlabel(feature_names[0])
            axes[plot_idx].set_ylabel(feature_names[1])
            axes[plot_idx].set_title('True Clusters')
            axes[plot_idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Clustering results plot saved to: {save_path}")
        
        plt.show()
    
    def plot_evaluation_comparison(self, kmeans_metrics=None, som_metrics=None, save_path=None):
        """
        Plot evaluation metrics comparison between algorithms.
        
        Args:
            kmeans_metrics (dict, optional): K-Means evaluation metrics
            som_metrics (dict, optional): SOM evaluation metrics
            save_path (str, optional): Path to save the plot
        """
        if kmeans_metrics is None and som_metrics is None:
            print("No metrics to compare!")
            return
        
        # Collect metrics for comparison
        metrics_to_plot = ['silhouette_score', 'davies_bouldin_score', 'calinski_harabasz_score']
        algorithms = []
        values = []
        
        for metric in metrics_to_plot:
            if kmeans_metrics and metric in kmeans_metrics:
                algorithms.append(f'K-Means\n{metric.replace("_", " ").title()}')
                values.append(kmeans_metrics[metric])
            
            if som_metrics and metric in som_metrics:
                algorithms.append(f'SOM\n{metric.replace("_", " ").title()}')
                values.append(som_metrics[metric])
        
        if not algorithms:
            print("No comparable metrics found!")
            return
        
        # Create comparison plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Silhouette Score
        metric_idx = 0
        current_idx = 0
        if kmeans_metrics and 'silhouette_score' in kmeans_metrics:
            axes[metric_idx].bar(['K-Means'], [kmeans_metrics['silhouette_score']], 
                                color=self.colors['kmeans'], alpha=0.7)
            current_idx += 1
        if som_metrics and 'silhouette_score' in som_metrics:
            axes[metric_idx].bar(['SOM'], [som_metrics['silhouette_score']], 
                                color=self.colors['som'], alpha=0.7)
        axes[metric_idx].set_title('Silhouette Score')
        axes[metric_idx].set_ylabel('Score')
        axes[metric_idx].grid(True, alpha=0.3)
        
        # Davies-Bouldin Index
        metric_idx = 1
        if kmeans_metrics and 'davies_bouldin_score' in kmeans_metrics:
            axes[metric_idx].bar(['K-Means'], [kmeans_metrics['davies_bouldin_score']], 
                                color=self.colors['kmeans'], alpha=0.7)
        if som_metrics and 'davies_bouldin_score' in som_metrics:
            axes[metric_idx].bar(['SOM'], [som_metrics['davies_bouldin_score']], 
                                color=self.colors['som'], alpha=0.7)
        axes[metric_idx].set_title('Davies-Bouldin Index')
        axes[metric_idx].set_ylabel('Score')
        axes[metric_idx].grid(True, alpha=0.3)
        
        # Calinski-Harabasz Score
        metric_idx = 2
        if kmeans_metrics and 'calinski_harabasz_score' in kmeans_metrics:
            axes[metric_idx].bar(['K-Means'], [kmeans_metrics['calinski_harabasz_score']], 
                                color=self.colors['kmeans'], alpha=0.7)
        if som_metrics and 'calinski_harabasz_score' in som_metrics:
            axes[metric_idx].bar(['SOM'], [som_metrics['calinski_harabasz_score']], 
                                color=self.colors['som'], alpha=0.7)
        axes[metric_idx].set_title('Calinski-Harabasz Score')
        axes[metric_idx].set_ylabel('Score')
        axes[metric_idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Evaluation comparison plot saved to: {save_path}")
        
        plt.show()
    
    def plot_cluster_distributions(self, kmeans_labels=None, som_labels=None, save_path=None):
        """
        Plot cluster size distributions.
        
        Args:
            kmeans_labels (numpy.ndarray, optional): K-Means cluster labels
            som_labels (numpy.ndarray, optional): SOM cluster labels
            save_path (str, optional): Path to save the plot
        """
        n_plots = sum([kmeans_labels is not None, som_labels is not None])
        
        if n_plots == 0:
            print("No cluster labels to plot!")
            return
        
        fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
        if n_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        
        # K-Means distribution
        if kmeans_labels is not None:
            unique_labels, counts = np.unique(kmeans_labels, return_counts=True)
            axes[plot_idx].bar(unique_labels, counts, alpha=0.7, 
                              color=self.colors['kmeans'], edgecolor='black')
            axes[plot_idx].set_xlabel('Cluster ID')
            axes[plot_idx].set_ylabel('Number of Points')
            axes[plot_idx].set_title('K-Means Cluster Distribution')
            axes[plot_idx].set_xticks(unique_labels)
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        # SOM distribution
        if som_labels is not None:
            unique_labels, counts = np.unique(som_labels, return_counts=True)
            axes[plot_idx].bar(unique_labels, counts, alpha=0.7, 
                              color=self.colors['som'], edgecolor='black')
            axes[plot_idx].set_xlabel('Cluster ID')
            axes[plot_idx].set_ylabel('Number of Points')
            axes[plot_idx].set_title('SOM Cluster Distribution')
            axes[plot_idx].set_xticks(unique_labels)
            axes[plot_idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Cluster distribution plot saved to: {save_path}")
        
        plt.show()
    
    def plot_algorithm_agreement(self, kmeans_labels, som_labels, save_path=None):
        """
        Plot agreement between K-Means and SOM clustering results.
        
        Args:
            kmeans_labels (numpy.ndarray): K-Means cluster labels
            som_labels (numpy.ndarray): SOM cluster labels
            save_path (str, optional): Path to save the plot
        """
        # Calculate agreement percentage
        agreement = np.mean(kmeans_labels == som_labels) * 100
        
        # Create confusion matrix
        conf_matrix = confusion_matrix(kmeans_labels, som_labels)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Agreement bar plot
        axes[0].bar(['Agreement'], [agreement], color='green', alpha=0.7)
        axes[0].set_title('K-Means vs SOM Agreement')
        axes[0].set_ylabel('Percentage (%)')
        axes[0].set_ylim(0, 100)
        axes[0].text(0, agreement + 2, f'{agreement:.1f}%', ha='center', va='bottom', 
                    fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Confusion matrix heatmap
        n_clusters = max(len(np.unique(kmeans_labels)), len(np.unique(som_labels)))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                   xticklabels=[f'SOM_{i}' for i in range(n_clusters)],
                   yticklabels=[f'KM_{i}' for i in range(n_clusters)])
        axes[1].set_title('Confusion Matrix: K-Means vs SOM')
        axes[1].set_xlabel('SOM Cluster')
        axes[1].set_ylabel('K-Means Cluster')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Algorithm agreement plot saved to: {save_path}")
        
        plt.show()
    
    def plot_comprehensive_dashboard(self, X, kmeans_labels=None, som_labels=None, 
                                    true_labels=None, kmeans_metrics=None, som_metrics=None,
                                    feature_names=None, save_path=None):
        """
        Create a comprehensive dashboard with all visualizations.
        
        Args:
            X (numpy.ndarray): Input features
            kmeans_labels (numpy.ndarray, optional): K-Means cluster labels
            som_labels (numpy.ndarray, optional): SOM cluster labels
            true_labels (numpy.ndarray, optional): True cluster labels
            kmeans_metrics (dict, optional): K-Means evaluation metrics
            som_metrics (dict, optional): SOM evaluation metrics
            feature_names (list, optional): Feature names
            save_path (str, optional): Path to save the plot
        """
        if feature_names is None:
            feature_names = [f'Feature_{i+1}' for i in range(X.shape[1])]
        
        fig = plt.figure(figsize=(20, 15))
        
        # Row 1: Algorithm results
        plt.subplot(3, 4, 1)
        if kmeans_labels is not None:
            scatter = plt.scatter(X[:, 0], X[:, 1], c=kmeans_labels, 
                                 cmap='viridis', alpha=0.6, s=30)
            plt.colorbar(scatter, label='Cluster')
        plt.title('K-Means Results')
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 4, 2)
        if som_labels is not None:
            scatter = plt.scatter(X[:, 0], X[:, 1], c=som_labels, 
                                 cmap='viridis', alpha=0.6, s=30)
            plt.colorbar(scatter, label='Cluster')
        plt.title('SOM Results')
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 4, 3)
        if true_labels is not None:
            scatter = plt.scatter(X[:, 0], X[:, 1], c=true_labels, 
                                 cmap='viridis', alpha=0.6, s=30)
            plt.colorbar(scatter, label='True Cluster')
        plt.title('True Labels')
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 4, 4)
        # PCA visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)
        if kmeans_labels is not None:
            scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, 
                                 cmap='viridis', alpha=0.6, s=30)
            plt.colorbar(scatter, label='Cluster')
        plt.title(f'PCA (Explained Variance: {pca.explained_variance_ratio_.sum():.2f})')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.grid(True, alpha=0.3)
        
        # Row 2: Evaluation metrics
        plt.subplot(3, 4, 5)
        if kmeans_metrics and 'silhouette_score' in kmeans_metrics:
            plt.bar(['K-Means'], [kmeans_metrics['silhouette_score']], 
                   color=self.colors['kmeans'], alpha=0.7)
        if som_metrics and 'silhouette_score' in som_metrics:
            plt.bar(['SOM'], [som_metrics['silhouette_score']], 
                   color=self.colors['som'], alpha=0.7)
        plt.title('Silhouette Score')
        plt.ylabel('Score')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 4, 6)
        if kmeans_metrics and 'davies_bouldin_score' in kmeans_metrics:
            plt.bar(['K-Means'], [kmeans_metrics['davies_bouldin_score']], 
                   color=self.colors['kmeans'], alpha=0.7)
        if som_metrics and 'davies_bouldin_score' in som_metrics:
            plt.bar(['SOM'], [som_metrics['davies_bouldin_score']], 
                   color=self.colors['som'], alpha=0.7)
        plt.title('Davies-Bouldin Index')
        plt.ylabel('Score')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 4, 7)
        # Cluster size comparison
        if kmeans_labels is not None and som_labels is not None:
            kmeans_sizes = np.bincount(kmeans_labels)
            som_sizes = np.bincount(som_labels)
            max_clusters = max(len(kmeans_sizes), len(som_sizes))
            
            x_pos = np.arange(max_clusters)
            width = 0.35
            
            plt.bar(x_pos - width/2, kmeans_sizes, width, label='K-Means', 
                   alpha=0.7, color=self.colors['kmeans'])
            plt.bar(x_pos + width/2, som_sizes, width, label='SOM', 
                   alpha=0.7, color=self.colors['som'])
            plt.title('Cluster Size Comparison')
            plt.xlabel('Cluster ID')
            plt.ylabel('Number of Points')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 4, 8)
        # Algorithm agreement
        if kmeans_labels is not None and som_labels is not None:
            agreement = np.mean(kmeans_labels == som_labels) * 100
            plt.bar(['Agreement'], [agreement], color='green', alpha=0.7)
            plt.title('Algorithm Agreement')
            plt.ylabel('Percentage (%)')
            plt.text(0, agreement + 2, f'{agreement:.1f}%', ha='center', va='bottom')
            plt.grid(True, alpha=0.3)
        
        # Row 3: Additional analysis
        plt.subplot(3, 4, 9)
        # Feature importance (variance)
        feature_variance = np.var(X, axis=0)
        plt.bar(range(len(feature_names)), feature_variance, alpha=0.7, color='gold')
        plt.title('Feature Importance (Variance)')
        plt.xlabel('Features')
        plt.ylabel('Variance')
        plt.xticks(range(len(feature_names)), [f'F{i+1}' for i in range(len(feature_names))])
        plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 4, 10)
        # Data distribution histogram
        plt.hist(X[:, 0], bins=20, alpha=0.7, color='purple', edgecolor='black')
        plt.title(f'Distribution: {feature_names[0]}')
        plt.xlabel(feature_names[0])
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 4, 11)
        # Correlation with first feature
        correlations = [np.corrcoef(X[:, 0], X[:, i])[0, 1] for i in range(1, X.shape[1])]
        plt.bar(range(1, len(feature_names)), correlations, alpha=0.7, color='orange')
        plt.title('Correlation with First Feature')
        plt.xlabel('Features')
        plt.ylabel('Correlation')
        plt.xticks(range(1, len(feature_names)), [f'F{i+1}' for i in range(1, len(feature_names))])
        plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 4, 12)
        # Summary statistics
        km_silhouette = f"{kmeans_metrics['silhouette_score']:.3f}" if kmeans_metrics and 'silhouette_score' in kmeans_metrics else 'N/A'
        som_silhouette = f"{som_metrics['silhouette_score']:.3f}" if som_metrics and 'silhouette_score' in som_metrics else 'N/A'
        
        summary_text = f"""Dataset Summary:
        
Samples: {X.shape[0]}
Features: {X.shape[1]}
True Clusters: {len(np.unique(true_labels)) if true_labels is not None else 'Unknown'}

K-Means:
Clusters: {len(np.unique(kmeans_labels)) if kmeans_labels is not None else 'N/A'}
Silhouette: {km_silhouette}

SOM:
Clusters: {len(np.unique(som_labels)) if som_labels is not None else 'N/A'}
Silhouette: {som_silhouette}"""
        
        plt.text(0.1, 0.5, summary_text, fontsize=10, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        plt.axis('off')
        plt.title('Project Summary')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comprehensive dashboard saved to: {save_path}")
        
        plt.show()


if __name__ == "__main__":
    # Example usage
    print("Testing Visualization Module")
    print("=" * 50)
    
    # Generate sample data
    from sklearn.datasets import make_blobs
    X, y_true = make_blobs(n_samples=300, centers=4, n_features=2, random_state=42)
    
    # Create visualizer
    visualizer = ClusteringVisualizer()
    
    # Test data exploration
    visualizer.plot_data_exploration(X, y_true, ['Feature_1', 'Feature_2'])
    
    print("Visualization module test completed!")
