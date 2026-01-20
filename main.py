"""
Main Pipeline - Clustering-Based Data Analytics Project

This is the main entry point for the clustering analytics project.
It orchestrates the complete pipeline from data loading to final visualization.

Author: Data Science Expert
Date: January 2026
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import modules
from data_preprocessing import DataPreprocessor, create_sample_dataset
from kmeans_clustering import KMeansClustering
from som_clustering import SOMClustering
from visualization import ClusteringVisualizer


class ClusteringPipeline:
    """
    Main pipeline class that orchestrates the complete clustering analysis.
    
    This class manages the entire workflow:
    - Data loading and preprocessing
    - K-Means clustering analysis
    - Self-Organizing Maps analysis
    - Comparative visualization
    - Results saving
    """
    
    def __init__(self, config=None):
        """
        Initialize the clustering pipeline.
        
        Args:
            config (dict, optional): Configuration parameters
        """
        self.config = config or self._get_default_config()
        self.preprocessor = DataPreprocessor(random_state=self.config['random_state'])
        self.kmeans = KMeansClustering(random_state=self.config['random_state'])
        self.som = SOMClustering(random_state=self.config['random_state'])
        self.visualizer = ClusteringVisualizer(results_dir=self.config['results_dir'])
        
        # Storage for results
        self.X = None
        self.y_true = None
        self.X_scaled = None
        self.kmeans_labels = None
        self.som_labels = None
        self.kmeans_metrics = None
        self.som_metrics = None
        
        # Create results directory
        os.makedirs(self.config['results_dir'], exist_ok=True)
        os.makedirs(self.config['plots_dir'], exist_ok=True)
    
    def _get_default_config(self):
        """Get default configuration parameters."""
        return {
            'random_state': 42,
            'data_file': 'data/sample_dataset.csv',
            'results_dir': 'results',
            'plots_dir': 'results/plots',
            'n_samples': 500,
            'n_features': 4,
            'n_centers': 4,
            'scaling_method': 'standard',
            'max_k': 10,
            'som_iterations': 1000,
            'generate_data': True,
            'save_plots': True,
            'save_results': True
        }
    
    def load_data(self):
        """
        Load or generate data for the analysis.
        
        Returns:
            bool: True if data loaded successfully
        """
        print("=" * 80)
        print("STEP 1: DATA LOADING")
        print("=" * 80)
        
        if self.config['generate_data']:
            print("Generating synthetic dataset...")
            # Create sample dataset
            create_sample_dataset(self.config['data_file'])
            
            # Load the generated data
            self.X, self.y_true = self.preprocessor.load_data(self.config['data_file'], 'True_Cluster')
        else:
            # Load existing data
            self.X, self.y_true = self.preprocessor.load_data(self.config['data_file'])
        
        if self.X is None:
            print("Failed to load data!")
            return False
        
        # Validate data
        if not self.preprocessor.validate_data(self.X):
            print("Data validation failed!")
            return False
        
        print(f"Data loaded successfully!")
        print(f"Shape: {self.X.shape}")
        
        return True
    
    def preprocess_data(self):
        """
        Preprocess the data for clustering analysis.
        
        Returns:
            bool: True if preprocessing successful
        """
        print("\n" + "=" * 80)
        print("STEP 2: DATA PREPROCESSING")
        print("=" * 80)
        
        try:
            # Scale features
            self.X_scaled = self.preprocessor.scale_features(
                self.X, 
                method=self.config['scaling_method']
            )
            
            # Get data summary
            summary = self.preprocessor.get_data_summary(self.X_scaled, self.y_true)
            print(f"Data preprocessing completed!")
            print(f"Features: {summary['n_features']}")
            print(f"Samples: {summary['n_samples']}")
            if self.y_true is not None:
                print(f"True clusters: {summary['n_clusters']}")
            
            return True
            
        except Exception as e:
            print(f"Preprocessing failed: {e}")
            return False
    
    def run_kmeans_clustering(self):
        """
        Run K-Means clustering analysis.
        
        Returns:
            bool: True if clustering successful
        """
        print("\n" + "=" * 80)
        print("STEP 3: K-MEANS CLUSTERING ANALYSIS")
        print("=" * 80)
        
        try:
            # Find optimal number of clusters
            print("Finding optimal number of clusters...")
            optimal_ks = self.kmeans.find_optimal_k(
                self.X_scaled, 
                max_k=self.config['max_k']
            )
            
            # Fit K-Means with optimal k
            self.kmeans.fit(self.X_scaled)
            self.kmeans_labels = self.kmeans.labels
            
            # Evaluate clustering
            self.kmeans_metrics = self.kmeans.evaluate_clustering(self.X_scaled)
            
            print(f"K-Means clustering completed!")
            print(f"Optimal k: {self.kmeans.optimal_k}")
            print(f"Silhouette Score: {self.kmeans_metrics['silhouette_score']:.3f}")
            print(f"Davies-Bouldin Index: {self.kmeans_metrics['davies_bouldin_score']:.3f}")
            
            # Plot evaluation metrics
            if self.config['save_plots']:
                eval_plot_path = os.path.join(self.config['plots_dir'], 'kmeans_evaluation.png')
                self.kmeans.plot_evaluation_metrics(save_path=eval_plot_path)
            else:
                self.kmeans.plot_evaluation_metrics()
            
            return True
            
        except Exception as e:
            print(f"K-Means clustering failed: {e}")
            return False
    
    def run_som_clustering(self):
        """
        Run Self-Organizing Maps clustering analysis.
        
        Returns:
            bool: True if clustering successful
        """
        print("\n" + "=" * 80)
        print("STEP 4: SELF-ORGANIZING MAPS ANALYSIS")
        print("=" * 80)
        
        try:
            # Train SOM
            print("Training Self-Organizing Map...")
            self.som.train_som(
                self.X_scaled,
                n_iterations=self.config['som_iterations']
            )
            
            # Assign clusters (use same number as K-Means for comparison)
            n_clusters = self.kmeans.optimal_k if self.kmeans.optimal_k else 4
            self.som_labels = self.som.assign_clusters(n_clusters=n_clusters)
            
            # Evaluate clustering
            self.som_metrics = self.som.evaluate_clustering()
            
            print(f"SOM clustering completed!")
            print(f"Grid size: {self.som.som_size}")
            print(f"Silhouette Score: {self.som_metrics['silhouette_score']:.3f}")
            print(f"Davies-Bouldin Index: {self.som_metrics['davies_bouldin_score']:.3f}")
            
            # Plot SOM results
            if self.config['save_plots']:
                u_matrix_path = os.path.join(self.config['plots_dir'], 'som_u_matrix.png')
                self.som.plot_u_matrix(save_path=u_matrix_path)
                
                component_path = os.path.join(self.config['plots_dir'], 'som_component_planes.png')
                self.som.plot_component_planes(save_path=component_path)
                
                cluster_dist_path = os.path.join(self.config['plots_dir'], 'som_cluster_distribution.png')
                self.som.plot_cluster_distribution(save_path=cluster_dist_path)
            else:
                self.som.plot_u_matrix()
                self.som.plot_component_planes()
                self.som.plot_cluster_distribution()
            
            return True
            
        except Exception as e:
            print(f"SOM clustering failed: {e}")
            return False
    
    def create_visualizations(self):
        """
        Create comprehensive visualizations and comparisons.
        
        Returns:
            bool: True if visualizations created successfully
        """
        print("\n" + "=" * 80)
        print("STEP 5: VISUALIZATION AND COMPARISON")
        print("=" * 80)
        
        try:
            feature_names = self.preprocessor.feature_names
            
            # Data exploration
            if self.config['save_plots']:
                explore_path = os.path.join(self.config['plots_dir'], 'data_exploration.png')
                self.visualizer.plot_data_exploration(
                    self.X_scaled, self.y_true, feature_names, save_path=explore_path
                )
            else:
                self.visualizer.plot_data_exploration(self.X_scaled, self.y_true, feature_names)
            
            # Clustering results comparison
            if self.config['save_plots']:
                results_path = os.path.join(self.config['plots_dir'], 'clustering_results.png')
                self.visualizer.plot_clustering_results(
                    self.X_scaled, self.kmeans_labels, self.som_labels, 
                    self.y_true, feature_names, save_path=results_path
                )
            else:
                self.visualizer.plot_clustering_results(
                    self.X_scaled, self.kmeans_labels, self.som_labels, 
                    self.y_true, feature_names
                )
            
            # Evaluation metrics comparison
            if self.config['save_plots']:
                eval_comp_path = os.path.join(self.config['plots_dir'], 'evaluation_comparison.png')
                self.visualizer.plot_evaluation_comparison(
                    self.kmeans_metrics, self.som_metrics, save_path=eval_comp_path
                )
            else:
                self.visualizer.plot_evaluation_comparison(self.kmeans_metrics, self.som_metrics)
            
            # Cluster distributions
            if self.config['save_plots']:
                dist_path = os.path.join(self.config['plots_dir'], 'cluster_distributions.png')
                self.visualizer.plot_cluster_distributions(
                    self.kmeans_labels, self.som_labels, save_path=dist_path
                )
            else:
                self.visualizer.plot_cluster_distributions(self.kmeans_labels, self.som_labels)
            
            # Algorithm agreement
            if self.config['save_plots']:
                agreement_path = os.path.join(self.config['plots_dir'], 'algorithm_agreement.png')
                self.visualizer.plot_algorithm_agreement(
                    self.kmeans_labels, self.som_labels, save_path=agreement_path
                )
            else:
                self.visualizer.plot_algorithm_agreement(self.kmeans_labels, self.som_labels)
            
            # Comprehensive dashboard
            if self.config['save_plots']:
                dashboard_path = os.path.join(self.config['plots_dir'], 'comprehensive_dashboard.png')
                self.visualizer.plot_comprehensive_dashboard(
                    self.X_scaled, self.kmeans_labels, self.som_labels, 
                    self.y_true, self.kmeans_metrics, self.som_metrics, 
                    feature_names, save_path=dashboard_path
                )
            else:
                self.visualizer.plot_comprehensive_dashboard(
                    self.X_scaled, self.kmeans_labels, self.som_labels, 
                    self.y_true, self.kmeans_metrics, self.som_metrics, 
                    feature_names
                )
            
            print("Visualizations created successfully!")
            return True
            
        except Exception as e:
            print(f"Visualization creation failed: {e}")
            return False
    
    def save_results(self):
        """
        Save all results to files.
        
        Returns:
            bool: True if results saved successfully
        """
        print("\n" + "=" * 80)
        print("STEP 6: SAVING RESULTS")
        print("=" * 80)
        
        try:
            # Create results DataFrame
            feature_names = self.preprocessor.feature_names
            results_df = pd.DataFrame(self.X_scaled, columns=feature_names)
            
            if self.y_true is not None:
                results_df['True_Cluster'] = self.y_true
            
            if self.kmeans_labels is not None:
                results_df['KMeans_Cluster'] = self.kmeans_labels
            
            if self.som_labels is not None:
                results_df['SOM_Cluster'] = self.som_labels
            
            # Save main results
            if self.config['save_results']:
                results_path = os.path.join(self.config['results_dir'], 'clustering_results.csv')
                results_df.to_csv(results_path, index=False)
                print(f"Main results saved to: {results_path}")
            
            # Save cluster profiles
            if self.kmeans_labels is not None:
                kmeans_profiles = self.kmeans.get_cluster_profiles(self.X_scaled, feature_names)
                kmeans_path = os.path.join(self.config['results_dir'], 'kmeans_cluster_profiles.csv')
                kmeans_profiles.to_csv(kmeans_path, index=False)
                print(f"K-Means profiles saved to: {kmeans_path}")
            
            if self.som_labels is not None:
                som_profiles = self.som.get_cluster_profiles(self.X_scaled, feature_names)
                som_path = os.path.join(self.config['results_dir'], 'som_cluster_profiles.csv')
                som_profiles.to_csv(som_path, index=False)
                print(f"SOM profiles saved to: {som_path}")
            
            # Save evaluation metrics
            metrics_data = []
            if self.kmeans_metrics:
                km_metrics = {'Algorithm': 'K-Means', **self.kmeans_metrics}
                metrics_data.append(km_metrics)
            
            if self.som_metrics:
                som_metrics = {'Algorithm': 'SOM', **self.som_metrics}
                metrics_data.append(som_metrics)
            
            if metrics_data:
                metrics_df = pd.DataFrame(metrics_data)
                metrics_path = os.path.join(self.config['results_dir'], 'evaluation_metrics.csv')
                metrics_df.to_csv(metrics_path, index=False)
                print(f"Evaluation metrics saved to: {metrics_path}")
            
            # Save configuration
            config_df = pd.DataFrame([self.config])
            config_path = os.path.join(self.config['results_dir'], 'configuration.csv')
            config_df.to_csv(config_path, index=False)
            print(f"Configuration saved to: {config_path}")
            
            print("Results saved successfully!")
            return True
            
        except Exception as e:
            print(f"Results saving failed: {e}")
            return False
    
    def print_summary(self):
        """Print a comprehensive summary of the analysis."""
        print("\n" + "=" * 80)
        print("ANALYSIS SUMMARY")
        print("=" * 80)
        
        print(f"\nDataset Information:")
        print(f"  - Samples: {self.X.shape[0]}")
        print(f"  - Features: {self.X.shape[1]}")
        print(f"  - True clusters: {len(np.unique(self.y_true)) if self.y_true is not None else 'Unknown'}")
        print(f"  - Scaling method: {self.config['scaling_method']}")
        
        print(f"\nK-Means Results:")
        if self.kmeans_metrics:
            print(f"  - Optimal clusters: {self.kmeans_metrics['n_clusters']}")
            print(f"  - Silhouette Score: {self.kmeans_metrics['silhouette_score']:.3f}")
            print(f"  - Davies-Bouldin Index: {self.kmeans_metrics['davies_bouldin_score']:.3f}")
            print(f"  - Inertia: {self.kmeans_metrics['inertia']:.2f}")
        
        print(f"\nSOM Results:")
        if self.som_metrics:
            print(f"  - Grid size: {self.som_metrics['som_grid_size']}")
            print(f"  - Clusters: {self.som_metrics['n_clusters']}")
            print(f"  - Silhouette Score: {self.som_metrics['silhouette_score']:.3f}")
            print(f"  - Davies-Bouldin Index: {self.som_metrics['davies_bouldin_score']:.3f}")
            print(f"  - Quantization Error: {self.som_metrics['quantization_error']:.3f}")
        
        # Algorithm comparison
        if self.kmeans_metrics and self.som_metrics:
            print(f"\nAlgorithm Comparison:")
            km_sil = self.kmeans_metrics['silhouette_score']
            som_sil = self.som_metrics['silhouette_score']
            better_sil = "K-Means" if km_sil > som_sil else "SOM"
            print(f"  - Best Silhouette Score: {better_sil} ({max(km_sil, som_sil):.3f})")
            
            km_db = self.kmeans_metrics['davies_bouldin_score']
            som_db = self.som_metrics['davies_bouldin_score']
            better_db = "K-Means" if km_db < som_db else "SOM"
            print(f"  - Best Davies-Bouldin Index: {better_db} ({min(km_db, som_db):.3f})")
            
            if self.kmeans_labels is not None and self.som_labels is not None:
                agreement = np.mean(self.kmeans_labels == self.som_labels) * 100
                print(f"  - Algorithm Agreement: {agreement:.1f}%")
        
        print(f"\nFiles Generated:")
        print(f"  - Results: {self.config['results_dir']}/")
        print(f"  - Plots: {self.config['plots_dir']}/")
        
        print(f"\nAnalysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    def run_complete_pipeline(self):
        """
        Run the complete clustering analysis pipeline.
        
        Returns:
            bool: True if pipeline completed successfully
        """
        print("Starting Clustering-Based Data Analytics Pipeline")
        print(f"Configuration: {self.config}")
        
        # Run all pipeline steps
        steps = [
            ('Data Loading', self.load_data),
            ('Data Preprocessing', self.preprocess_data),
            ('K-Means Clustering', self.run_kmeans_clustering),
            ('SOM Clustering', self.run_som_clustering),
            ('Visualization', self.create_visualizations),
            ('Save Results', self.save_results)
        ]
        
        for step_name, step_func in steps:
            print(f"\nRunning: {step_name}")
            try:
                if not step_func():
                    print(f"Failed at step: {step_name}")
                    return False
            except Exception as e:
                print(f"Error in step '{step_name}': {e}")
                return False
        
        # Print final summary
        self.print_summary()
        
        print("\n" + "=" * 80)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        
        return True


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Clustering-Based Data Analytics Pipeline')
    
    parser.add_argument('--data-file', type=str, default='data/sample_dataset.csv',
                       help='Path to the data file')
    parser.add_argument('--generate-data', action='store_true',
                       help='Generate synthetic data')
    parser.add_argument('--no-plots', action='store_true',
                       help='Do not save plots')
    parser.add_argument('--no-results', action='store_true',
                       help='Do not save results to files')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--max-k', type=int, default=10,
                       help='Maximum number of clusters to test')
    parser.add_argument('--som-iterations', type=int, default=1000,
                       help='Number of SOM training iterations')
    parser.add_argument('--scaling', type=str, default='standard', choices=['standard', 'minmax'],
                       help='Feature scaling method')
    
    return parser.parse_args()


def main():
    """Main function to run the clustering pipeline."""
    # Parse arguments
    args = parse_arguments()
    
    # Create configuration
    config = {
        'random_state': args.random_state,
        'data_file': args.data_file,
        'generate_data': args.generate_data,
        'save_plots': not args.no_plots,
        'save_results': not args.no_results,
        'max_k': args.max_k,
        'som_iterations': args.som_iterations,
        'scaling_method': args.scaling,
        'results_dir': 'results',
        'plots_dir': 'results/plots'
    }
    
    # Create and run pipeline
    pipeline = ClusteringPipeline(config)
    success = pipeline.run_complete_pipeline()
    
    if success:
        print("\n🎉 Pipeline completed successfully!")
        return 0
    else:
        print("\n❌ Pipeline failed!")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
