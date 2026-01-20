# Clustering-Based Data Analytics (Python)

A comprehensive Python project demonstrating unsupervised learning techniques using K-Means Clustering and Self-Organizing Maps (SOM) with modular, production-ready code.

## 🚀 Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules
- **K-Means Clustering**: Optimal cluster determination using Elbow Method, Silhouette Score, and Davies-Bouldin Index
- **Self-Organizing Maps**: SOM implementation with U-Matrix visualization and component planes
- **Data Preprocessing**: Feature scaling, validation, and exploratory analysis
- **Comprehensive Visualization**: Publication-ready plots and comparative analysis
- **Pipeline Automation**: Complete analysis pipeline with configurable parameters
- **Reproducible Results**: Fixed random seeds and detailed logging

## 📁 Project Structure

```
clusteranalysis/
├── src/                          # Source code modules
│   ├── data_preprocessing.py     # Data loading and preprocessing
│   ├── kmeans_clustering.py      # K-Means clustering implementation
│   ├── som_clustering.py         # Self-Organizing Maps implementation
│   └── visualization.py          # Visualization and plotting utilities
├── data/                         # Data files
│   └── sample_dataset.csv        # Sample dataset for testing
├── results/                      # Analysis results (generated)
│   └── plots/                    # Generated plots and visualizations
├── main.py                       # Main pipeline orchestrator
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── .gitignore                    # Git ignore file
```

## 🛠️ Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Setup
1. Clone the repository:
```bash
git clone <repository-url>
cd clusteranalysis
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 🎯 Quick Start

### Basic Usage
Run the complete clustering analysis pipeline:
```bash
python main.py
```

This will:
1. Generate/load sample dataset
2. Preprocess and scale features
3. Run K-Means clustering with optimal k determination
4. Train Self-Organizing Maps
5. Generate comprehensive visualizations
6. Save results to `results/` directory

### Advanced Usage
```bash
# Use custom data file
python main.py --data-file path/to/your/data.csv

# Generate synthetic data
python main.py --generate-data

# Custom parameters
python main.py --random-state 123 --max-k 15 --som-iterations 2000

# Skip saving plots
python main.py --no-plots

# Use MinMax scaling instead of StandardScaler
python main.py --scaling minmax
```

## 📊 Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--data-file` | Path to data file | `data/sample_dataset.csv` |
| `--generate-data` | Generate synthetic data | False |
| `--no-plots` | Don't save plots | False |
| `--no-results` | Don't save results to files | False |
| `--random-state` | Random seed for reproducibility | 42 |
| `--max-k` | Maximum number of clusters to test | 10 |
| `--som-iterations` | Number of SOM training iterations | 1000 |
| `--scaling` | Feature scaling method | `standard` |

## 🔬 Algorithms

### K-Means Clustering
- **Optimal k Selection**: Elbow Method, Silhouette Score, Davies-Bouldin Index
- **Initialization**: k-means++ algorithm
- **Evaluation**: Comprehensive metrics including cluster profiles

### Self-Organizing Maps
- **Grid Size**: Automatically calculated based on dataset size
- **Training**: Competitive learning with neighborhood functions
- **Visualization**: U-Matrix, component planes, cluster mapping
- **Evaluation**: Quantization error, topographic error

## 📈 Output Files

The pipeline generates the following files:

### Results (`results/`)
- `clustering_results.csv` - Complete dataset with cluster assignments
- `kmeans_cluster_profiles.csv` - K-Means cluster statistics
- `som_cluster_profiles.csv` - SOM cluster statistics
- `evaluation_metrics.csv` - Algorithm performance comparison
- `configuration.csv` - Run configuration parameters

### Plots (`results/plots/`)
- `data_exploration.png` - Data distribution and correlation analysis
- `kmeans_evaluation.png` - K-Means optimal k determination
- `som_u_matrix.png` - SOM U-Matrix visualization
- `som_component_planes.png` - SOM component planes
- `clustering_results.png` - Algorithm comparison
- `evaluation_comparison.png` - Metrics comparison
- `algorithm_agreement.png` - K-Means vs SOM agreement
- `comprehensive_dashboard.png` - Complete analysis dashboard

## 🧪 Use Cases

This project is suitable for:
- **Academic Research**: Comparative analysis of clustering algorithms
- **Data Science Projects**: Customer segmentation, anomaly detection
- **Machine Learning Courses**: Teaching unsupervised learning concepts
- **Production Systems**: Modular clustering pipeline for real data

## 🔧 Customization

### Using Your Own Data
1. Prepare your CSV file with features (no target column needed)
2. Run: `python main.py --data-file path/to/your/data.csv`
3. The pipeline will automatically detect and process your data

### Modifying Parameters
Edit the configuration in `main.py` or use command-line options:
```python
config = {
    'random_state': 42,
    'n_samples': 500,
    'n_features': 4,
    'n_centers': 4,
    'scaling_method': 'standard',
    'max_k': 10,
    'som_iterations': 1000
}
```

### Extending Functionality
- Add new clustering algorithms in the `src/` directory
- Extend visualization capabilities in `visualization.py`
- Modify evaluation metrics in clustering modules

## 📚 Algorithm Comparison

| Aspect | K-Means | Self-Organizing Maps |
|--------|---------|----------------------|
| **Speed** | Fast (O(n*k*i)) | Slower (O(n*m*i)) |
| **Output** | Cluster assignments | 2D grid mapping + clusters |
| **Visualization** | Simple scatter plots | U-Matrix, component planes |
| **Best For** | Well-separated clusters | Complex structures, topology |
| **Interpretability** | High (centroids) | Medium (weight vectors) |

## 🐛 Troubleshooting

### Common Issues
1. **Memory Error**: Reduce dataset size or SOM grid dimensions
2. **Convergence Issues**: Increase `--som-iterations`
3. **Poor Clustering**: Check feature scaling and data quality
4. **Import Errors**: Ensure all dependencies are installed

### Performance Tips
- Use smaller datasets for initial testing
- Adjust SOM grid size based on available memory
- Consider PCA preprocessing for high-dimensional data

## 📄 License

This project is provided for educational and research purposes. Please cite appropriately if used in academic work.

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review the code comments and documentation
3. Open an issue on GitHub

## 🔗 Dependencies

- **numpy**: Numerical computing
- **pandas**: Data manipulation
- **matplotlib**: Plotting and visualization
- **seaborn**: Statistical visualization
- **scikit-learn**: Machine learning algorithms
- **minisom**: Self-Organizing Maps implementation

---

**Project Created**: January 2026  
**Author**: Data Science Expert  
**Version**: 1.0.0  
**Python Compatibility**: 3.10+
