import os
import joblib
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

FEATURES = ["pclass", "sex", "age", "fare", "family_size"]
MODEL_PATH = "titanic_dt_model.joblib"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raw_df = sns.load_dataset("titanic")
        df = raw_df[["survived", "pclass", "sex", "age", "fare", "sibsp", "parch"]].copy()
        df["age"] = df["age"].fillna(df.groupby(["pclass", "sex"])["age"].transform("median"))
        df["family_size"] = df["sibsp"] + df["parch"] + 1
        df["sex"] = (df["sex"] == "female").astype(int)

        X = df[FEATURES]
        y = df["survived"]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

        clf = DecisionTreeClassifier(max_depth=3, random_state=42)
        clf.fit(X_train, y_train)
        joblib.dump(clf, MODEL_PATH)

    return joblib.load(MODEL_PATH)

st.title("🚢 Titanic Survival Prediction App")
st.write("Adjust passenger details below to estimate survival probability using our trained Decision Tree classifier.")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket Class (1 = Upper, 3 = Lower)", [1, 2, 3], index=2)
    sex = st.radio("Gender", ["female", "male"], horizontal=True)
    family_size = st.slider("Family Size (Including Passenger)", min_value=1, max_value=11, value=1)

with col2:
    age = st.slider("Age (Years)", min_value=1, max_value=80, value=28)
    fare = st.slider("Ticket Fare (USD)", min_value=0, max_value=500, value=32)

if st.button("Predict Survival Chance", type="primary"):
    if age <= 0 or fare < 0:
        st.warning("Please enter valid positive values for age and fare.")
        st.stop()
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("Model file is missing. Please check your setup.")
        st.stop()
    except Exception as e:
        st.error(f"Unexpected error loading model: {e}")
        st.stop()

    sex_encoded = 1 if sex == "female" else 0
    input_df = pd.DataFrame([[pclass, sex_encoded, age, fare, family_size]], columns=FEATURES)
    
    survival_prob = model.predict_proba(input_df)[0][1]
    prediction = "Likely to Survive" if survival_prob >= 0.5 else "Unlikely to Survive"

    st.divider()
    st.metric(label=f"Prediction: {prediction}", value=f"{survival_prob:.1%}")
    st.caption("Disclaimer: This is an educational machine learning demo trained on the historical Titanic dataset and is not predictive advice.")
