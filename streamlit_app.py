import streamlit as st
import pandas as pd
import os
import sys
from PIL import Image

# Add src directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.preprocessing import load_and_clean_titanic_data
from src.titanic_model import train_titanic_models

st.set_page_config(page_title="AI Mini Project", layout="wide")

# Cache the model training so it only runs once upon app load
@st.cache_resource
def get_trained_models():
    X, y = load_and_clean_titanic_data("datasets/titanic.csv")
    models, scaler, _, _ = train_titanic_models(X, y)
    return models, scaler, X.columns

st.sidebar.title("Navigation")
section = st.sidebar.radio("Go to", ["Titanic Survival Prediction", "Customer Segmentation Visualization"])

if section == "Titanic Survival Prediction":
    st.title("Titanic Survival Prediction")
    st.write("Predict whether a passenger would survive the Titanic disaster based on their details.")
    
    try:
        models, scaler, feature_cols = get_trained_models()
        
        st.subheader("Passenger Information")
        col1, col2 = st.columns(2)
        
        with col1:
            pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
            sex = st.selectbox("Sex", ["Male", "Female"])
        with col2:
            age = st.slider("Age", 0.0, 100.0, 30.0)
            fare = st.slider("Fare", 0.0, 600.0, 32.0)
            
        selected_model = st.selectbox("Select Classification Model", list(models.keys()))
        
        if st.button("Predict Survival", type="primary"):
            # Construct the input dataframe matching the exact columns used during training
            input_dict = {col: 0 for col in feature_cols}
            
            if 'Age' in input_dict: input_dict['Age'] = age
            if 'Pclass' in input_dict: input_dict['Pclass'] = pclass
            if 'Fare' in input_dict: input_dict['Fare'] = fare
            
            # Handling the One-Hot Encoded Sex column (usually outputs 'Sex_male')
            if 'Sex_male' in input_dict: 
                input_dict['Sex_male'] = 1 if sex == 'Male' else 0
                
            input_df = pd.DataFrame([input_dict])
            
            # Since all models in our pipeline were trained on scaled data
            input_scaled = scaler.transform(input_df)
            
            prediction = models[selected_model].predict(input_scaled)[0]
            
            if prediction == 1:
                st.success(f"The {selected_model} predicts this passenger would **SURVIVE**! \U0001f37e")
            else:
                st.error(f"The {selected_model} predicts this passenger would **NOT SURVIVE**. \U00002620\U0000fe0f")
                
    except Exception as e:
        st.error(f"Error loading models: {e}. Please ensure the datasets are downloaded and pipelines have been run.")

elif section == "Customer Segmentation Visualization":
    st.title("Customer Segmentation Visualization")
    st.write("Review the visual results generated from the various clustering algorithms on the Mall Customers dataset.")
    
    graphs_dir = "outputs/graphs"
    
    graphs = {
        "K-Means Clusters": "customer_clusters.png",
        "Elbow Curve Method": "elbow_curve.png",
        "Hierarchical Clustering Dendrogram": "dendrogram.png",
        "DBSCAN Clusters": "dbscan_clusters.png"
    }
    
    for title, filename in graphs.items():
        st.subheader(title)
        filepath = os.path.join(graphs_dir, filename)
        if os.path.exists(filepath):
            image = Image.open(filepath)
            st.image(image, use_container_width=True)
        else:
            st.warning(f"Graph '{filename}' not found. Please run `python app.py` first to generate the visual outputs.")
