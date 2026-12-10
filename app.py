from pathlib import Path
import warnings

import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------------------------
# Page setup
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Prediction | KNN",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes_knn_dataset.csv"
MODEL_PATH = BASE_DIR / "kn_model.joblib"

FEATURES = [
    "age",
    "bmi",
    "glucose",
    "blood_pressure",
    "insulin",
    "cholesterol",
    "family_history",
    "physical_activity_hrs_week",
]
TARGET = "diabetes"
DISPLAY_NAMES = {
    "age": "Age (years)",
    "bmi": "BMI",
    "glucose": "Glucose",
    "blood_pressure": "Blood pressure",
    "insulin": "Insulin",
    "cholesterol": "Cholesterol",
    "family_history": "Family history of diabetes",
    "physical_activity_hrs_week": "Physical activity (hours/week)",
}


# -------------------------------------------------------------------
# Load project assets and recreate the notebook's training scaler.
# The notebook fits StandardScaler on the 80% training split, but the
# uploaded joblib file contains only KNeighborsClassifier. Repeating
# the same split recreates the scaler used by that workflow.
# -------------------------------------------------------------------
@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.name}. Place it beside app.py."
        )
    data = pd.read_csv(DATA_PATH)
    missing = [c for c in FEATURES + [TARGET] if c not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    return data


@st.cache_resource
def load_model_and_scaler():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH.name}. Place it beside app.py."
        )

    data = load_dataset()
    X = data[FEATURES]
    y = data[TARGET]

    # Match knn.ipynb: test_size=0.2, stratify=y, random_state=42.
    X_train, _, _, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    scaler.fit(X_train)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(MODEL_PATH)

    if getattr(model, "n_features_in_", len(FEATURES)) != len(FEATURES):
        raise ValueError("The saved model does not match the expected 8 input features.")

    return model, scaler


# -------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------
with st.sidebar:
    st.title("🩺 Diabetes KNN")
    st.caption("An educational machine-learning demonstration")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["Prediction", "Dataset explorer", "About the model"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Built with Python · Scikit-learn · Streamlit")
    st.caption("Model: K-Nearest Neighbors (KNN)")


# -------------------------------------------------------------------
# Header and asset checks
# -------------------------------------------------------------------
st.title("Diabetes Prediction Dashboard")
st.markdown(
    "Explore a **K-Nearest Neighbors (KNN)** classification model using "
    "the supplied diabetes dataset."
)

try:
    df = load_dataset()
    model, scaler = load_model_and_scaler()
except Exception as exc:
    st.error(f"Unable to start the application: {exc}")
    st.info(
        "Keep `app.py`, `diabetes_knn_dataset.csv`, and `kn_model.joblib` "
        "in the same project folder, then install `requirements.txt`."
    )
    st.stop()

positive_count = int((df[TARGET] == 1).sum())
negative_count = int((df[TARGET] == 0).sum())

if page == "Prediction":
    st.subheader("Enter the input details")
    st.write(
        "Fill in the fields below to view the saved model's classification. "
        "Use values in the units shown."
    )

    with st.form("prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            age = st.number_input("Age (years)", min_value=1, max_value=120, value=35)
            bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=25.0, step=0.1)
        with c2:
            glucose = st.number_input("Glucose", min_value=1, max_value=500, value=100)
            blood_pressure = st.number_input(
                "Blood pressure", min_value=1, max_value=300, value=80
            )
        with c3:
            insulin = st.number_input("Insulin", min_value=0, max_value=1000, value=80)
            cholesterol = st.number_input(
                "Cholesterol", min_value=1, max_value=600, value=190
            )
        with c4:
            family_history = st.selectbox(
                "Family history of diabetes",
                options=[0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
            )
            activity = st.number_input(
                "Physical activity (hours/week)",
                min_value=0.0,
                max_value=40.0,
                value=3.0,
                step=0.5,
            )

        submitted = st.form_submit_button(
            "🔍 Run model prediction", type="primary", use_container_width=True
        )

    if submitted:
        input_df = pd.DataFrame(
            [[age, bmi, glucose, blood_pressure, insulin, cholesterol,
              family_history, activity]],
            columns=FEATURES,
        )
        scaled_input = scaler.transform(input_df[FEATURES])
        prediction = int(model.predict(scaled_input)[0])

        st.markdown("---")
        st.subheader("Model output")
        if prediction == 1:
            st.warning(
                "**The model classified this input as class 1 (diabetes).** "
                "This is a machine-learning output, not a medical diagnosis."
            )
        else:
            st.success(
                "**The model classified this input as class 0 (no diabetes).** "
                "This is not a guarantee of health or a medical diagnosis."
            )

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(scaled_input)[0]
            st.write("Model class probabilities")
            p1, p2 = st.columns(2)
            p1.metric("Class 0", f"{probabilities[0] * 100:.1f}%")
            p2.metric("Class 1", f"{probabilities[1] * 100:.1f}%")
            st.caption(
                "These are model probabilities, not a person's clinical probability "
                "of having diabetes."
            )

        with st.expander("Review submitted values"):
            st.dataframe(input_df.rename(columns=DISPLAY_NAMES), use_container_width=True)

    st.markdown("---")
    st.info(
        "For learning and demonstration only. Do not use this app to diagnose, "
        "screen, treat, or make healthcare decisions. If you have a health concern, "
        "talk with a qualified healthcare professional."
    )

elif page == "Dataset explorer":
    st.subheader("Dataset overview")
    st.write(
        f"The supplied CSV contains **{len(df):,} rows** and "
        f"**{len(FEATURES)} input features**, plus the target column."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Total records", f"{len(df):,}")
    m2.metric("Class 0 records", f"{negative_count:,}")
    m3.metric("Class 1 records", f"{positive_count:,}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Target distribution**")
        target_counts = (
            df[TARGET].value_counts().reindex([0, 1], fill_value=0)
            .rename(index={0: "Class 0", 1: "Class 1"})
        )
        st.bar_chart(target_counts)
    with right:
        st.markdown("**Average feature values**")
        st.bar_chart(df[FEATURES].mean().rename(index=DISPLAY_NAMES))

    with st.expander("View dataset preview"):
        st.dataframe(df.head(20), use_container_width=True)
    with st.expander("View descriptive statistics"):
        st.dataframe(df[FEATURES + [TARGET]].describe().T, use_container_width=True)

    st.download_button(
        "⬇️ Download dataset CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="diabetes_knn_dataset.csv",
        mime="text/csv",
    )

else:
    st.subheader("About this project")
    st.markdown(
        """
        This project demonstrates binary classification with the
        **K-Nearest Neighbors (KNN)** algorithm.

        **Workflow used in the supplied notebook**
        1. Read the diabetes dataset with pandas.
        2. Separate the `diabetes` target from the eight input features.
        3. Split the data into training and test sets using an 80/20 split,
           stratification, and `random_state=42`.
        4. Standardize the input features with `StandardScaler`.
        5. Train `KNeighborsClassifier(n_neighbors=5)`.
        6. Generate predictions on the test set and calculate accuracy.

        **Why scaling matters:** KNN compares distances between rows.
        Standardization prevents features with larger numeric scales from
        dominating the distance calculation.

        **Saved model note:** The provided `kn_model.joblib` contains the
        trained KNN classifier. The notebook does not save its fitted scaler,
        so this app recreates the scaler by repeating the notebook's training
        split and fitting procedure.
        """
    )

    st.markdown("**Input features**")
    feature_table = pd.DataFrame(
        {
            "Dataset column": FEATURES,
            "Displayed name": [DISPLAY_NAMES[f] for f in FEATURES],
        }
    )
    st.dataframe(feature_table, hide_index=True, use_container_width=True)

    st.markdown("**Target column**")
    st.write("`diabetes` — class label used by the supplied dataset (0 or 1).")

    st.warning(
        "This is an educational project, not a clinically validated medical tool. "
        "Dataset labels and model outputs should not be interpreted as medical advice."
    )
