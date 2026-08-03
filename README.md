# AI Mini Project: Classification & Clustering

## Project Overview
This project demonstrates the application of foundational machine learning algorithms for both supervised and unsupervised learning tasks. The project is split into two main analytical pipelines:
1. **Titanic Survival Prediction**: A classification problem to predict passenger survival based on demographics and ticket information.
2. **Customer Segmentation**: A clustering problem that groups mall customers based on their annual income and spending score to discover distinct purchasing behaviors.

## Features
* **Automated Data Pipelines**: Modular scripts to load, clean, encode, and preprocess raw CSV data.
* **Supervised Learning**: Trains and evaluates multiple classification models (Decision Tree, Random Forest, KNN).
* **Unsupervised Learning**: Implements various clustering algorithms (K-Means, Hierarchical Clustering, DBSCAN) alongside the Elbow Method for optimal K selection.
* **Interactive Dashboard**: A simple, intuitive Streamlit web application to test predictions dynamically and view generated visual insights.
* **Comprehensive Visualizations**: Automatically generates and saves confusion matrices, accuracy comparisons, dendrograms, and cluster scatter plots.

## Technologies Used
* **Language**: Python 3
* **Data Manipulation**: Pandas
* **Machine Learning**: Scikit-Learn, SciPy
* **Data Visualization**: Matplotlib, Seaborn
* **Web Interface**: Streamlit

## Installation Steps
1. **Navigate to the project directory** in your terminal:
   ```bash
   cd "d:\mini project1\Week2_AI_Mini_Project"
   ```
2. **Install the required dependencies**:
   Ensure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

### 1. Generating Models and Visualizations
To run the underlying pipelines which download datasets (if missing), train models, generate clusters, and output graphs to the `outputs/graphs/` folder, run the following in your terminal:
```bash
python app.py
```

### 2. Starting the Interactive Dashboard
To launch the interactive UI where you can predict Titanic survival and browse customer segmentation graphs, run:
```bash
python -m streamlit run streamlit_app.py
```
*(The dashboard will open automatically in your default web browser)*

## Project Structure
```text
Week2_AI_Mini_Project/
│
├── app.py                      # Main script to execute training & generate graphs
├── streamlit_app.py            # Streamlit web application script
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── datasets/                   
│     ├── titanic.csv           # Titanic dataset 
│     └── Mall_Customers.csv    # Mall Customers dataset
├── notebooks/                  # Jupyter notebooks for interactive analysis
│     ├── Titanic.ipynb
│     └── CustomerSegmentation.ipynb
├── src/                        # Core Python modules
│     ├── preprocessing.py      # Data loading and cleaning functions
│     ├── titanic_model.py      # Classification model training (Decision Tree, RF, KNN)
│     ├── clustering.py         # Clustering algorithms (K-Means, Hierarchical, DBSCAN)
│     ├── evaluation.py         # Model evaluation metrics and confusion matrices
│     └── visualization.py      # Graph plotting functions
├── outputs/                    
│     ├── graphs/               # Saved plots (.png)
│     └── reports/              # Markdown reports (e.g., clustering_comparison.md)
└── assets/                     # Miscellaneous assets
```

## Results
* **Titanic Classification**: The Random Forest and Decision Tree models consistently perform well on the classification task. Evaluation metrics including Accuracy, Precision, Recall, and F1 Score are calculated automatically and displayed in the terminal.
* **Customer Segmentation**:
  * **K-Means**: Successfully partitioned customers into 5 distinct segments based on income and spending habits, as verified by the Elbow Method.
  * **Hierarchical Clustering**: The dendrogram effectively captured the nested structure of the customer segments.
  * **DBSCAN**: Isolated distinct dense clusters and effectively identified outlier points (noise) outside typical spending patterns.
