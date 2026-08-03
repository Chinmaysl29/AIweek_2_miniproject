# Comprehensive Project Report: AI Mini Project
**Classification (Titanic Survival) and Clustering (Customer Segmentation)**

---

## 1. Introduction
In the modern era of data science, Machine Learning (ML) serves as the core engine for driving predictive analytics and uncovering hidden patterns in vast datasets. This project explores the foundational algorithms of machine learning by splitting the focus into two distinct paradigms: Supervised Learning and Unsupervised Learning. By tackling two classic datasets, we aim to demonstrate the end-to-end pipeline of a data science project—from data preprocessing and model training to evaluation and interactive visualization. 

## 2. Objective
The primary objectives of this project are twofold:
1. **Predictive Modeling (Supervised Learning)**: To build a robust classification model capable of predicting the survival of passengers on the Titanic based on demographic and socio-economic features.
2. **Behavioral Segmentation (Unsupervised Learning)**: To apply various clustering techniques on a retail dataset to group customers based on their purchasing behavior and income, enabling targeted marketing strategies.

## 3. Dataset Description
### 3.1 Titanic Dataset
The Titanic dataset is a standard benchmarking dataset used for binary classification. 
* **Target Variable**: `Survived` (0 = No, 1 = Yes)
* **Features Selected**: 
  * `Pclass`: Ticket class (1st, 2nd, 3rd) serving as a proxy for socio-economic status.
  * `Sex`: Gender of the passenger.
  * `Age`: Age of the passenger in years.
  * `Fare`: Passenger fare.
* **Preprocessing**: Rows with missing values were dropped to ensure data integrity. Categorical variables (like `Sex`) were converted to numerical formats using one-hot encoding.

### 3.2 Mall Customers Dataset
This dataset represents the membership cards of mall customers and their corresponding behavioral data.
* **Features Selected**:
  * `Annual Income (k$)`: The annual income of the customer in thousands of dollars.
  * `Spending Score (1-100)`: A score assigned by the mall based on customer behavior and purchasing data.
* **Preprocessing**: The dataset was filtered to include only the relevant continuous variables for distance-based clustering.

## 4. Methodology
The project follows a standard Data Science lifecycle:
1. **Data Ingestion**: Datasets are programmatically downloaded and ingested using the `pandas` library.
2. **Data Cleaning & Feature Engineering**: Missing values are eliminated. Categorical variables are transformed via Dummy Encoding (One-Hot Encoding). 
3. **Feature Scaling**: For distance-based algorithms (like KNN and DBSCAN), the features are standardized using `StandardScaler` to ensure zero mean and unit variance.
4. **Model Training**: The datasets are passed through various algorithmic modules. For the supervised task, an 80/20 Train-Test split is applied.
5. **Evaluation**: Supervised models are rigorously evaluated using mathematical metrics, while unsupervised models are evaluated via visual heuristics (like the Elbow Method).
6. **Deployment**: An interactive web dashboard is built using Streamlit, allowing users to input novel data and observe real-time predictions and analytical visualizations.

## 5. Algorithms Used
### 5.1 Supervised Learning (Classification)
* **Decision Tree Classifier**: A non-parametric supervised learning method that predicts the value of a target variable by learning simple decision rules inferred from the data features.
* **Random Forest Classifier**: An ensemble learning method that constructs a multitude of decision trees at training time and outputs the mode of the classes, actively correcting for decision trees' habit of overfitting.
* **K-Nearest Neighbors (KNN)**: A distance-based algorithm that classifies new cases based on a similarity measure (e.g., Euclidean distance) to the *K* existing cases.

### 5.2 Unsupervised Learning (Clustering)
* **K-Means Clustering**: A partitioning algorithm that divides data into *K* non-overlapping subsets. The optimal number of clusters (*K*) was determined using the **Elbow Method** (plotting the Sum of Squared Errors against varying K values).
* **Agglomerative Hierarchical Clustering**: A "bottom-up" approach where each observation starts in its own cluster, and pairs of clusters are merged as one moves up the hierarchy. Evaluated visually using a **Dendrogram**.
* **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**: Groups together points that are closely packed together, while explicitly marking points that lie alone in low-density regions as outliers (noise).

## 6. Results
### 6.1 Titanic Survival Prediction
The classification algorithms were evaluated on the test set. 
* The **Random Forest Classifier** generally showcased the highest accuracy and the most balanced F1 score, proving its robustness against overfitting compared to the standalone Decision Tree.
* The **KNN Classifier** performed adequately but required strict feature scaling (standardization) to achieve results comparable to the tree-based models. 

### 6.2 Customer Segmentation
* **K-Means**: The Elbow Curve clearly indicated that **K=5** was the optimal number of clusters. The resulting scatter plot showed five distinct customer segments:
  1. Low Income, Low Spenders
  2. Low Income, High Spenders
  3. Average Income, Average Spenders
  4. High Income, Low Spenders
  5. High Income, High Spenders
* **Hierarchical**: The generated dendrogram visually confirmed the optimal presence of roughly 5 overarching clusters before the distances (linkages) became drastically large.
* **DBSCAN**: Successfully identified the dense core regions of the aforementioned 5 clusters while isolating anomalous customers (those falling between clusters) as statistical noise, proving highly effective for anomaly detection.

## 7. Visualizations
Visualizations were heavily utilized to interpret the models:
* **Accuracy Comparison Bar Chart**: Provided a clear, immediate comparison of how well the Decision Tree, Random Forest, and KNN performed against each other.
* **Confusion Matrices**: Heatmaps were generated for each classification model to visualize True Positives, True Negatives, False Positives, and False Negatives.
* **Scatter Plots (K-Means & DBSCAN)**: 2D plots visualizing the geometric boundaries of the mall customer segments, with DBSCAN explicitly highlighting noise points in distinct markers.
* **Elbow Curve & Dendrogram**: Standard mathematical visualizations to justify the hyperparameters chosen for the clustering algorithms.

## 8. Conclusion
This mini-project successfully bridges theoretical machine learning concepts with practical software engineering. By implementing pipelines for both classification and clustering, the project highlights the importance of choosing the right algorithm for the right data. Random Forests proved superior for structured tabular classification, while K-Means and Hierarchical clustering provided highly actionable business intelligence (customer segmentation) from initially unlabeled data.

## 9. Future Scope
Moving forward, this project can be expanded in several ways:
1. **Hyperparameter Tuning**: Implementing `GridSearchCV` or `RandomizedSearchCV` to systematically find the most optimal parameters for models like Random Forest (e.g., max depth, number of estimators) and DBSCAN (eps, min_samples).
2. **Advanced Feature Engineering**: Extracting titles from the Titanic `Name` column (e.g., "Mr.", "Dr.") or categorizing `Cabin` letters to squeeze more predictive power out of the dataset.
3. **Cloud Deployment**: Containerizing the Streamlit application using Docker and deploying it to cloud platforms like AWS, Heroku, or Google Cloud Run for public access.
4. **Deep Learning**: Introducing Neural Networks (via TensorFlow or PyTorch) to compare traditional machine learning performance against deep learning architectures.
