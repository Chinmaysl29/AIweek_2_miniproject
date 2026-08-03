import pandas as pd

def load_and_clean_titanic_data(filepath="datasets/titanic.csv"):
    """
    Loads the Titanic dataset using Pandas, selects specific columns (sex, age, class, fare, survived),
    removes missing values, encodes categorical columns, and returns clean features and labels.
    """
    # Load the dataset
    df = pd.read_csv(filepath)
    
    # Map standard column names just in case of case differences
    # The columns in our CSV header are: PassengerId,Survived,Pclass,Name,Sex,Age,SibSp,Parch,Ticket,Fare,Cabin,Embarked
    columns_to_keep = ['Sex', 'Age', 'Pclass', 'Fare', 'Survived']
    
    # Keep only the required columns
    df = df[columns_to_keep].copy()
    
    # Remove missing values
    df = df.dropna()
    
    # Encode categorical columns (Sex)
    # Convert 'Sex' to numeric representation
    if 'Sex' in df.columns:
        df = pd.get_dummies(df, columns=['Sex'], drop_first=True)
        
    # Separate into features (X) and labels (y)
    X = df.drop('Survived', axis=1)
    y = df['Survived']
    return X, y

def load_and_clean_mall_data(filepath="datasets/Mall_Customers.csv"):
    """
    Loads the Mall Customers dataset and selects Age, Annual Income, and Spending Score.
    """
    df = pd.read_csv(filepath)
    
    # Select requested columns
    columns_to_keep = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    
    df_selected = df[columns_to_keep].copy()
    
    return df_selected
