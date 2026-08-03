import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_models(trained_models, X_test, y_test):
    """
    Evaluates each model using Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.
    Returns a pandas DataFrame comparing the metrics and a dictionary of confusion matrices.
    """
    metrics_list = []
    confusion_matrices = {}
    
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        # Using zero_division=0 to handle cases where a model might predict only one class
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        # Store metrics for comparison table
        metrics_list.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1
        })
        
        # Store confusion matrix
        confusion_matrices[name] = cm
        
    # Create the comparison table
    comparison_table = pd.DataFrame(metrics_list)
    # Set the Model column as index for better formatting when displayed
    comparison_table.set_index('Model', inplace=True)
    
    return comparison_table, confusion_matrices
