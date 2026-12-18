
import streamlit as st
import pandas as pd
import joblib

# Load trained model and feature information
model = joblib.load("energy_model.pkl")
features = joblib.load("feature_names.pkl")
config = joblib.load("feature_config.pkl")

# Page configuration
st.set_page_config(
    page_title="Building Energy Predictor",
    page_icon="🏢",
    layout="wide"
)

# Application title
st.title("🏢 Building Energy Prediction System")

st.write(
    "Predict the heating and cooling energy requirements "
    "of a building using Machine Learning."
)

st.divider()

st.subheader("Enter Building Characteristics")

# Collect user inputs
user_input = {}

col1, col2 = st.columns(2)


for i, feature in enumerate(features):

    column = col1 if i % 2 == 0 else col2

    with column:
        minimum = config[feature]["min"]
        maximum = config[feature]["max"]
        default = config[feature]["default"]

        if feature in ["X6", "X8"]:
            value = st.select_slider(
                f"{feature} - Select value",
                options=list(range(
                    int(minimum), int(maximum) + 1
                )),
                value=int(default)
            )
        else:
            value = st.slider(
                feature,
                min_value=float(minimum),
                max_value=float(maximum),
                value=float(default)
            )

        user_input[feature] = value


st.divider()

# Prediction button
if st.button("Predict Energy Loads", type="primary"):

    input_df = pd.DataFrame([user_input], columns=features)

    prediction = model.predict(input_df)

    heating_load = prediction[0][0]
    cooling_load = prediction[0][1]

    st.subheader("Prediction Results")

    result1, result2 = st.columns(2)

    with result1:
        st.metric(
            "Heating Load",
            f"{heating_load:.2f}"
        )

    with result2:
        st.metric(
            "Cooling Load",
            f"{cooling_load:.2f}"
        )

    st.success("Prediction completed successfully!")

st.divider()

st.caption(
    "Machine Learning Project | Building Energy Prediction"
)
