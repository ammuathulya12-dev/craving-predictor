import streamlit as st
import pandas as pd
import joblib

# ----------------------------------------
# Page Config
# ----------------------------------------
st.set_page_config(
    page_title="Period Craving Prediction",
    page_icon="🍫",
    layout="centered"
)

# ----------------------------------------
# Custom CSS
# ----------------------------------------
st.markdown("""
    <style>
    .main {
        background: #fde9f1;
        font-family: 'Segoe UI', sans-serif;
    }
    .title {
        font-size: 40px;
        font-weight: 700;
        text-align: center;
        color: #b30059;
        padding-bottom: 10px;
    }
    .subtitle {
        text-align: center;
        font-size: 18px;
        color:#4b4b4b;
        margin-bottom: 30px;
    }
    .card {
        background: white;
        padding: 25px;
        border-radius: 18px;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.07);
        width: 60%;
        margin: auto;
    }
    .footer {
        text-align: center;
        color:#7d7d7d;
        font-size: 14px;
        margin-top: 30px;
    }
    .stButton button {
        background-color: #ff78b4;
        color: white;
        padding: 10px 20px;
        border-radius: 10px;
        border: none;
        font-size: 18px;
        transition: 0.3s;
    }
    .stButton button:hover {
        background-color: #ff4d94;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------------------------
# Load Model
# ----------------------------------------
model = joblib.load("craving_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ----------------------------------------
# Title & Info
# ----------------------------------------
st.markdown("<div class='title'>🍫 Period Craving Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Predict your food craving today based on how you feel 🌸</div>", unsafe_allow_html=True)

# ----------------------------------------
# Card Container
# ----------------------------------------
with st.container():
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        day = st.number_input("Day of Cycle", min_value=1, max_value=30, step=1)
        stress = st.selectbox("Stress Level", ["Low", "Medium", "High"])
        activity = st.selectbox("Activity Level", ["Low", "Medium", "High"])
        water = st.number_input("Water Intake (Liters)", min_value=0.0, max_value=5.0, step=0.1)

    with col2:
        mood = st.selectbox("Mood", ["Normal", "Low", "Irritable"])
        sleep = st.number_input("Sleep Hours", min_value=0.0, max_value=12.0, step=0.1)

        previous_options = [
            "Sugar",
            "Chocolate",
            "Salty",
            "Carbs",
            "cool drinks",
            "no craving",
            "increased appetite",
            "Other"
        ]

        previous_choice = st.selectbox("Previous Day Craving", previous_options)

        if previous_choice == "Other":
            previous = st.text_input("Please specify your craving")
        else:
            previous = previous_choice

    # Prediction button
    if st.button("Predict Today's Craving 🎯"):
        input_data = pd.DataFrame([{
            "DayOfCycle": day,
            "Mood": mood,
            "StressLevel": stress,
            "SleepHours": sleep,
            "ActivityLevel": activity,
            "WaterIntake": water,
            "PreviousCraving": previous
        }])

        pred = model.predict(input_data)[0]
        craving = label_encoder.inverse_transform([pred])[0]

        st.success(f"🥳 Your predicted craving today is: **{craving}**")

    st.markdown("</div>", unsafe_allow_html=True)

# ----------------------------------------
# Footer
# ----------------------------------------
st.markdown("<div class='footer'>💙 Developed using Machine Learning & Streamlit</div>", unsafe_allow_html=True)


