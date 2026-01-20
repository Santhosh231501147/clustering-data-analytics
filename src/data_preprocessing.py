"""
Data Preprocessing Module

This module handles data loading, cleaning, and preprocessing tasks
for the clustering analytics project.

Author: Data Science Expert
Date: January 2026
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.datasets import make_blobs
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    A comprehensive data preprocessing class for clustering analysis.
    
    This class provides methods for:
    - Loading or generating synthetic datasets
    - Data cleaning and validation
    - Feature scaling and normalization
    - Exploratory data analysis
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the DataPreprocessor.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
        self.scaler = None
        self.original_data = None
        self.processed_data = None
        self.feature_names = None
        
    def generate_synthetic_data(self, n_samples=500, n_features=4, n_centers=4, 
                              cluster_std=None):
        """
        Generate synthetic clustering dataset using make_blobs.
        
        Args:
            n_samples (int): Number of samples to generate
            n_features (int): Number of features for each sample
            n_centers (int): Number of clusters to generate
            cluster_std (list): Standard deviation for each cluster
            
        Returns:
            tuple: (features, labels) as numpy arrays
        """
        print(f"Generating synthetic dataset:")
        print(f"  - Samples: {n_samples}")
        print(f"  - Features: {n_features}")
        print(f"  - Centers: {n_centers}")
        
        if cluster_std is None:
            cluster_std = [1.0, 1.5, 0.8, 1.2][:n_centers]
        
        # Generate synthetic data
        X, y = make_blobs(
            n_samples=n_samples,
            centers=n_centers,
            n_features=n_features,
            cluster_std=cluster_std,
            random_state=self.random_state
        )
        
        # Create feature names
        self.feature_names = [f'Feature_{i+1}' for i in range(n_features)]
        
        # Store original data
        self.original_data = pd.DataFrame(X, columns=self.feature_names)
        self.original_data['True_Cluster'] = y
        
        print(f"Dataset generated successfully!")
        print(f"Shape: {self.original_data.shape}")
        
        return X, y
    
    def load_data(self, file_path, target_column=None):
        """
        Load data from CSV file.
        
        Args:
            file_path (str): Path to the CSV file
            target_column (str): Name of the target column (if any)
            
        Returns:
            tuple: (features, labels) as numpy arrays
        """
        print(f"Loading data from: {file_path}")
        
        try:
            data = pd.read_csv(file_path)
            print(f"Data loaded successfully!")
            print(f"Shape: {data.shape}")
            
            if target_column and target_column in data.columns:
                X = data.drop(columns=[target_column]).values
                y = data[target_column].values
                self.feature_names = data.drop(columns=[target_column]).columns.tolist()
            else:
                X = data.values
                y = None
                self.feature_names = data.columns.tolist()
            
            self.original_data = data.copy()
            return X, y
            
        except FileNotFoundError:
            print(f"Error: File {file_path} not found!")
            return None, None
        except Exception as e:
            print(f"Error loading data: {e}")
            return None, None
    
    def validate_data(self, X):
        """
        Validate the input data for clustering.
        
        Args:
            X (numpy.ndarray): Input features
            
        Returns:
            bool: True if data is valid, False otherwise
        """
        if X is None:
            print("Error: Data is None!")
            return False
        
        if not isinstance(X, np.ndarray):
            print("Error: Data must be a numpy array!")
            return False
        
        if X.size == 0:
            print("Error: Data is empty!")
            return False
        
        if np.any(np.isnan(X)):
            print("Warning: Data contains NaN values!")
            return False
        
        if np.any(np.isinf(X)):
            print("Warning: Data contains infinite values!")
            return False
        
        print(f"Data validation passed!")
        print(f"  - Shape: {X.shape}")
        print(f"  - Data type: {X.dtype}")
        print(f"  - Range: [{np.min(X):.3f}, {np.max(X):.3f}]")
        
        return True
    
    def scale_features(self, X, method='standard'):
        """
        Scale features using the specified method.
        
        Args:
            X (numpy.ndarray): Input features
            method (str): Scaling method ('standard' or 'minmax')
            
        Returns:
            numpy.ndarray: Scaled features
        """
        print(f"Scaling features using {method} scaling...")
        
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError("Method must be 'standard' or 'minmax'")
        
        # Fit and transform the data
        X_scaled = self.scaler.fit_transform(X)
        
        # Store processed data
        self.processed_data = pd.DataFrame(
            X_scaled, 
            columns=self.feature_names
        )
        
        print(f"Feature scaling completed!")
        print(f"  - Method: {method}")
        print(f"  - Scaled data range: [{np.min(X_scaled):.3f}, {np.max(X_scaled):.3f}]")
        print(f"  - Mean: {np.mean(X_scaled, axis=0)}")
        print(f"  - Std: {np.std(X_scaled, axis=0)}")
        
        return X_scaled
    
    def get_data_summary(self, X, y=None):
        """
        Get comprehensive data summary statistics.
        
        Args:
            X (numpy.ndarray): Input features
            y (numpy.ndarray, optional): Target labels
            
        Returns:
            dict: Dictionary containing summary statistics
        """
        summary = {
            'shape': X.shape,
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'feature_names': self.feature_names,
            'statistics': {
                'mean': np.mean(X, axis=0),
                'std': np.std(X, axis=0),
                'min': np.min(X, axis=0),
                'max': np.max(X, axis=0),
                'median': np.median(X, axis=0)
            }
        }
        
        if y is not None:
            summary['n_clusters'] = len(np.unique(y))
            summary['cluster_sizes'] = np.bincount(y)
        
        return summary
    
    def save_processed_data(self, file_path):
        """
        Save processed data to CSV file.
        
        Args:
            file_path (str): Path to save the CSV file
        """
        if self.processed_data is not None:
            self.processed_data.to_csv(file_path, index=False)
            print(f"Processed data saved to: {file_path}")
        else:
            print("No processed data to save!")
    
    def inverse_transform(self, X_scaled):
        """
        Inverse transform scaled data back to original scale.
        
        Args:
            X_scaled (numpy.ndarray): Scaled features
            
        Returns:
            numpy.ndarray: Features in original scale
        """
        if self.scaler is None:
            print("No scaler fitted yet!")
            return None
        
        return self.scaler.inverse_transform(X_scaled)


def create_sample_dataset(output_path='data/sample_dataset.csv'):
    """
    Create and save a sample dataset for demonstration.
    
    Args:
        output_path (str): Path to save the sample dataset
    """
    preprocessor = DataPreprocessor(random_state=42)
    
    # Generate synthetic data
    X, y = preprocessor.generate_synthetic_data(
        n_samples=500,
        n_features=4,
        n_centers=4
    )
    
    # Save to CSV
    preprocessor.original_data.to_csv(output_path, index=False)
    print(f"Sample dataset saved to: {output_path}")
    
    return preprocessor.original_data


if __name__ == "__main__":
    # Example usage
    print("Testing Data Preprocessing Module")
    print("=" * 50)
    
    # Create preprocessor
    preprocessor = DataPreprocessor(random_state=42)
    
    # Generate synthetic data
    X, y = preprocessor.generate_synthetic_data(
        n_samples=300,
        n_features=4,
        n_centers=3
    )
    
    # Validate data
    if preprocessor.validate_data(X):
        # Scale features
        X_scaled = preprocessor.scale_features(X, method='standard')
        
        # Get summary
        summary = preprocessor.get_data_summary(X_scaled, y)
        print(f"\nData Summary:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
    
    print("\nData preprocessing module test completed!")
