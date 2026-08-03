from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

def train_titanic_models(X, y):
    """
    Trains Decision Tree, Random Forest, and KNN classifiers on the processed dataset.
    Returns a dictionary of trained models, the fitted scaler, and test data for evaluation.
    """
    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature scaling (crucial for distance-based algorithms like KNN)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize the classifiers
    models = {
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    trained_models = {}
    
    # Train each model
    for name, model in models.items():
        # Tree-based models can handle unscaled data, but scaling doesn't hurt them.
        # KNN requires scaled data.
        model.fit(X_train_scaled, y_train)
        trained_models[name] = model
        
    return trained_models, scaler, X_test_scaled, y_test
