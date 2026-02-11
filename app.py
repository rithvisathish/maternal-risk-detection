import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

#Page Configuration
st.set_page_config(
    page_title="Maternal Health Risk Prediction",
    page_icon="",
    layout="wide"
)

#Custom CSS
st.markdown("""
            <style>
            .block-container {padding: 0rem 1rem;}
            .stAlert {padding: 1rem; border-radius: 0.5rem;}
            h1 {color: #1f77b4; padding-bottom: 1rem;}
            </style>
            """, unsafe_allow_html=True)

# Load model and scaler
@st.cache_resource
def load_model_and_scaler():
    try:
        model = joblib.load('maternal_risk_model.pkl')
        scaler = joblib.load("scaler_svm.pkl")   
        return model, scaler 
    except FileNotFoundError:
        return None, None
    
#Header
st.title("Maternal Health Risk Prediction System")
st.markdown("### AI-Powered Risk Assessment Tool")

#Load model
model, scaler = load_model_and_scaler()

if model is None or scaler is None:
    st.error(" **Model files not found!**")
    st.info("""
            Please run the following command first:
            ---
            python diabetes_prediction.py
            ---
            This will train and save model files.
            """)
    st.stop()

#Sidebar Inputs
st.sidebar.title("Patient Information")

st.sidebar.subheader("Demographics")
age = st.sidebar.slider("Age", 10, 70, 30)

st.sidebar.subheader("Medical Measurements")
systolicBP = st.sidebar.slider("Systolic BP (mmHg)", 70, 160, 113)
diastolicBP = st.sidebar.slider("Diastolic BP (mmHg)", 49, 100, 76)
bs = st.sidebar.slider("Blood Glucose (mmol/L)", 6, 19, 8)
bodyTemp = st.sidebar.number_input("Body Temperature (F)", 96.0, 103.0, 98.6, 0.1)
heartRate = st.sidebar.number_input("Heart Rate", 7.0, 95.0, 74.3, 0.1)

#Predict button
st.sidebar.markdown("---")
predict_btn = st.sidebar.button("Predict", type="primary", use_container_width = True)

#Main content
if predict_btn:
    #Prepare Input
    input_data = np.array([[age, systolicBP, diastolicBP, bs, bodyTemp, heartRate]])

    #Standardize
    input_std = scaler.transform(input_data)

    #Risk Labels
    risk_labels = ["Low Risk", "Mid Risk", "High Risk"]

    #Predict
    prediction = model.predict(input_std)[0]

    #Get probability if available
    try:
        probability = model.predict_proba(input_std)[0]
        prob_dict = {}
        for i, label in enumerate(risk_labels):
            prob_dict[label] = probability[i] * 100
    except:
        prob_dict = {risk_labels[prediction]: 100}

    #Display results
    st.markdown("---")
    st.header(" Prediction Results")

    col1, col2 = st.columns([2,1])

    with col1:
        #Prediction box
        if prediction == 0:
            st.success(f"### {risk_labels[prediction]}")
        elif prediction == 1:
            st.warning(f"### {risk_labels[prediction]}")
        else:
            st.error(f"### {risk_labels[prediction]}")

        #Probabilities
        st.subheader("Probability Breakdown")
        for label, prob in prob_dict.items():
            st.metric(label, f"{prob:.1f}%")

    with col2:
        #Gauge Chart

        #Get predicted label and its probability
        predicted_label = risk_labels[prediction]
        predicted_prob = prob_dict[predicted_label]


        fig = go.Figure(go.Indicator(
            mode= "gauge+number",
            value=predicted_prob,
            title={"text": f"{predicted_label} Probability"},
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [None, 100]},
                "bar" : {"color": "darkblue"},
                "steps":[
                    {"range": [0,30], "color": "lightgreen"},
                    {"range": [30,70], "color": "yellow"},
                    {"range": [70,100], "color": "red"}
                ],
                "threshold":{
                    "line": {"color": "red", "width": 4}, 
                    "thickness": 0.75, 
                    "value": predicted_prob
                }
            }
        ))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)

    #Risk Factors
    st.markdown("---")
    st.subheader("Risk Factor Analysis")

    risk_factors = []
    positive_factors = []

    if bs > 11:
        risk_factors.append( "High Blood Glucose Level(>11 mmol/L)")
    elif 6 <= bs <= 8:
        positive_factors.append("Normal Blood Glucose (6-8 mmol/L)")

    if systolicBP > 140:
        risk_factors.append(" High Systolic BP (>140 mmHg)")
    elif 90 <= systolicBP <= 120:
        positive_factors.append( "Normal Systolic BP (90 - 120 mmHg)")

    if diastolicBP > 90:
        risk_factors.append(" High Diastolic BP (>90 mmHg)")
    elif 60<= diastolicBP <= 80:
        positive_factors.append("Normal Diastolic BP (60-80 mmHg)")

    if age > 45:
        risk_factors.append(" Age Factor (>45 years)")
    else: 
        positive_factors.append(" Younger Age (<45 years)")

    if heartRate > 90:
        risk_factors.append(" Elevated Heart Rate (>90 bpm)")
    elif 60<= heartRate <= 80:
        positive_factors.append("Normal Heart Rate (60-80 bpm)")
    
    if bodyTemp > 100:
        risk_factors.append("Fever (>100 F)")
    elif 97<= bodyTemp <= 99:
        positive_factors.append("Normal Body Temperature (97-99 F)")
        
    if risk_factors:
        st.warning("**Identified Risk Factors:**")
        for factor in risk_factors:
            st.markdown(f"-{factor}")
    
    if positive_factors:
        st.success("**Positive Factors:**")
        for factor in positive_factors:
            st.markdown(f"-{factor}")


    #Recommendations
    st.markdown("---")
    st.subheader(" Recommendations")

    if prediction == 2:
        st.error("""
        **Important Actions:**
        - Consult a healthcare professional immediately
        - Monitor blood glucose and blood pressure regularly
        """)
    elif prediction == 1:
        st.warning("""
        **Important Actions:**
        - Schedule a medical consultation for preventive screening
        - Monitor blood glucose and blood pressure more frequently
        """)
    else:
        st.success("""
        **Maintain Healthy Practices:**
        - Regular Health Checkups
        - Exercise regularly
        - Monitor Blood Glucose and Blood Pressure
        """)

    #Disclaimer
    st.markdown("---")
    st.warning("""
    **MEDICAL DISCLAIMER**
               
    This prediction is for educational purposes only. It should NOT replace
    professional medical advice. Always consult qualified healthcare 
    professionals for medical concerns.
    """)

else:
    #Initial page
    st.markdown("---")
    st.info("Enter patient information in the sidebar and click **Predict**")

    col1, col2, col3 = st.columns(3)
    col1.metric("Model Type", "Random Forest")
    col2.metric("Accuracy", "~83%")
    col3.metric("Dataset", "1014 samples")
