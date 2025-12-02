import streamlit as st
import pandas as pd
import joblib

# --- 1. Load the Saved Model ---
try:
    # This loads the "Pipeline" (Preprocessor + Random Forest)
    model = joblib.load('model.pkl')
except FileNotFoundError:
    st.error("Error: 'model.pkl' not found. Please run the training notebook first.")
    st.stop()

# --- 2. App Configuration ---
st.set_page_config(
    page_title="Health Insurance Cost Predictor",
    page_icon="🏥",
    layout="centered"
)

# --- 3. Sidebar: User Inputs ---
st.sidebar.title("Patient Details")
st.sidebar.write("Adjust the values below:")

def user_input_features():
    # Age (18 to 100)
    age = st.sidebar.slider('Age', 18, 100, 30)
    
    # Sex (Male/Female)
    sex = st.sidebar.radio('Sex', ('male', 'female'))
    
    # BMI (Body Mass Index)
    bmi = st.sidebar.slider('BMI', 15.0, 53.0, 25.0)
    
    # Children (0 to 5)
    children = st.sidebar.selectbox('Number of Children', [0, 1, 2, 3, 4, 5])
    
    # Smoker (Yes/No)
    smoker = st.sidebar.selectbox('Smoker', ('yes', 'no'))
    
    # Region
    region = st.sidebar.selectbox('Region', ('southwest', 'southeast', 'northwest', 'northeast'))

    # Store inputs in a DataFrame matching the original CSV structure
    data = {
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'region': region
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# --- 4. Main Page: Display ---
st.title("🏥 Medical Insurance Cost AI")
st.markdown("""
This application uses **Machine Learning** to estimate yearly medical insurance costs 
based on personal health attributes.
""")

st.subheader("Patient Overview")
# Display the user's inputs as a neat table
st.table(input_df)

# --- 5. Prediction Logic ---
if st.button('Predict Insurance Cost', type="primary"):
    
    # The pipeline automatically handles the text conversion (Encoding)
    prediction = model.predict(input_df)
    cost = prediction[0]
    
    # Visual Output
    st.markdown("---")
    st.subheader("Estimated Yearly Cost:")
    st.markdown(f"<h1 style='color: #4CAF50;'>${cost:,.2f}</h1>", unsafe_allow_html=True)
    
    # Contextual Analysis (Adding value for the user)
    if cost > 30000:
        st.warning("⚠️ **High Cost Alert:** This estimate is significantly higher than average. \n\n"
                   "Common factors include smoking status or high BMI.")
    elif cost < 10000:
        st.success("✅ **Low Cost:** This estimate is within the affordable range.")
    else:
        st.info("ℹ️ **Standard Range:** This estimate is typical for the selected age group.")
        
    st.caption("Note: This is an AI-generated estimate, not a financial quote.")