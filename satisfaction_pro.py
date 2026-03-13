import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- PAGE CONFIG ---
st.set_page_config(page_title="Customer Satisfaction Predictor", layout="wide")

# --- LOAD MODEL ---
# Maine model train karke pkl file bana di hai, use yahan load karenge
@st.cache_resource
def load_model():
    # Note: Laptop par chalane ke liye aapko 'satisfaction_model.pkl' ki zaroorat hogi
    with open('satisfaction_model.pkl', 'rb') as f:
        data = pickle.load(f)
    return data

try:
    data = load_model()
    model = data['model']
    le_dict = data['le_dict']
    features = data['features']
    dropdown_options = data['dropdown_options']
except:
    st.error("Error: 'satisfaction_model.pkl' nahi mili. Pehle training script chalayein.")
    st.stop()

# --- UI DESIGN ---
st.title("✈️ Airline Customer Satisfaction Predictor")
st.markdown("Customer ki details fill karein taaki hum unki satisfaction predict kar sakein.")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gender = st.selectbox("Gender", dropdown_options['Gender'])
        cust_type = st.selectbox("Customer Type", dropdown_options['Customer Type'])
        travel_type = st.selectbox("Type of Travel", dropdown_options['Type of Travel'])
        flight_class = st.selectbox("Class", dropdown_options['Class'])

    with col2:
        age = st.number_input("Age", min_value=1, max_value=100, value=30)
        distance = st.number_input("Flight Distance", min_value=1, value=500)
        entertainment = st.slider("Inflight Entertainment (1-5)", 1, 5, 3)
        baggage = st.slider("Baggage Handling (1-5)", 1, 5, 3)

    with col3:
        cleanliness = st.slider("Cleanliness (1-5)", 1, 5, 3)
        dep_delay = st.number_input("Departure Delay (Minutes)", min_value=0, value=0)
        arr_delay = st.number_input("Arrival Delay (Minutes)", min_value=0, value=0)

    submit = st.form_submit_button("Predict Satisfaction", use_container_width=True)

# --- PREDICTION LOGIC ---
if submit:
    # Prepare Input Data
    input_list = []
    for f in features:
        if f == 'Gender': input_list.append(le_dict['Gender'][1].index(gender))
        elif f == 'Customer Type': input_list.append(le_dict['Customer Type'][1].index(cust_type))
        elif f == 'Type of Travel': input_list.append(le_dict['Type of Travel'][1].index(travel_type))
        elif f == 'Class': input_list.append(le_dict['Class'][1].index(flight_class))
        elif f == 'Age': input_list.append(age)
        elif f == 'Flight Distance': input_list.append(distance)
        elif f == 'Inflight entertainment': input_list.append(entertainment)
        elif f == 'Baggage handling': input_list.append(baggage)
        elif f == 'Cleanliness': input_list.append(cleanliness)
        elif f == 'Departure Delay in Minutes': input_list.append(dep_delay)
        elif f == 'Arrival Delay in Minutes': input_list.append(arr_delay)

    # Predict
    prediction = model.predict([input_list])[0]
    
    st.divider()
    if prediction == 1:
        st.success("### Result: 😊 Satisfied")
        st.balloons()
    else:
        st.error("### Result: ☹️ Neutral or Dissatisfied")