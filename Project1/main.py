from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "car_model.joblib"

st.set_page_config(page_title="Used car price predictor", page_icon="🚗", layout="centered")

st.markdown(
    """
    <style>
    div.stButton > button {
        background: #1F4E79; color: #FFFFFF; border: none; border-radius: 8px;
        padding: 0.8rem; font-size: 1.1rem; font-weight: 700;
    }
    div.stButton > button:hover { background: #163A5C; color: #FFFFFF; }
    .price-tag {
        background: #FFD43B; color: #14213D; border: 3px solid #14213D;
        border-radius: 12px; padding: 1.2rem; text-align: center; margin-top: 1rem;
    }
    .price-tag .label { font-size: 1rem; }
    .price-tag .value { font-size: 2.6rem; font-weight: 800; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    saved = joblib.load(MODEL_PATH)
    return saved["model"], saved["scaler"]


def format_inr(amount):
    """Format a number with Indian commas, e.g. 1234567 -> ₹12,34,567."""
    digits = str(int(round(amount)))
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join(groups + [tail])


def predict_price(year, km, engine_cc, owners, fuel, transmission):
    model, scaler = load_model()
    row = pd.DataFrame([{
        "Year": year,
        "Kilometers_Driven": km,
        "Engine_CC": engine_cc,
        "Owner_Count": owners,
        "Fuel_Type_Diesel": int(fuel == "Diesel"),
        "Fuel_Type_Petrol": int(fuel == "Petrol"),
        "Transmission_Manual": int(transmission == "Manual"),
    }])
    numeric = list(scaler.feature_names_in_)
    row[numeric] = scaler.transform(row[numeric])
    return float(model.predict(row[list(model.feature_names_in_)])[0])


st.title("🚗 Used car price predictor")
st.write("Enter the car's details, then press *Predict selling price*.")

if not MODEL_PATH.exists():
    st.error("car_model.joblib not found. Put it in the same folder as app.py.")
    st.stop()

left, right = st.columns(2)
with left:
    year = st.number_input("Manufacturing year", 2005, 2024, 2018, step=1)
    km = st.number_input("Kilometres driven", 5000, 180000, 50000, step=1000)
    engine_cc = st.number_input("Engine capacity (CC)", 800, 2200, 1500, step=100)
with right:
    fuel = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
    owners = st.selectbox("Number of owners", [1, 2, 3])

if st.button("Predict selling price", type="primary", use_container_width=True):
    price = predict_price(year, km, engine_cc, owners, fuel, transmission)
    if price <= 0:
        st.warning("The model can't give a sensible price for this combination. Try different details.")
    else:
        st.markdown(
            f'<div class="price-tag"><div class="label">Estimated selling price</div>'
            f'<div class="value">{format_inr(price)}</div></div>',
            unsafe_allow_html=True,
        )