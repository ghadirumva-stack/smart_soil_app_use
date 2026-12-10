from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
    page_title="Smart Soil, Right Crop",
    page_icon="🌱",
    layout="wide"
)

DATA_PATH = Path(__file__).parent / "Data_india.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

st.markdown("""
<style>
.stApp { background-color: #f7f9f4; }
h1, h2, h3 { color: #1e5637; }
div[data-testid="stMetric"] {
    background: white; padding: 14px; border-radius: 10px;
    border: 1px solid #e2e9df;
}
.small-note { color: #66756a; font-size: 0.88rem; }

/* Hide ONLY the GitHub icon in the top-right toolbar */
[data-testid="stToolbar"] a[href*="github.com"],
[data-testid="stActionButtonIcon"] svg[aria-label*="GitHub"],
header a[href*="github.com"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)
# ------------------------------------------------------------
# DATA LOADING AND MODEL TRAINING
# ------------------------------------------------------------
@st.cache_data
def load_data(path_string):
    data = pd.read_csv(path_string)
    required = FEATURES + [TARGET]
    missing_columns = [col for col in required if col not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    return data

@st.cache_resource
def train_model(model_name, path_string):
    data = load_data(path_string)
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight=None
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine": SVC(
            kernel="rbf", C=1.0, probability=True, random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=3000, random_state=42
        )
    }

    # Scaling is fitted only on training data through the pipeline.
    estimator = models[model_name]
    if model_name in ["K-Nearest Neighbors", "Support Vector Machine", "Logistic Regression"]:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", estimator)
        ])
    else:
        model = estimator

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision (macro)": precision_score(y_test, predictions, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_test, predictions, average="macro", zero_division=0),
        "F1-score (macro)": f1_score(y_test, predictions, average="macro", zero_division=0)
    }

    return model, metrics, y_test, predictions, sorted(y.unique())

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
st.sidebar.title("🌱 Smart Soil")
st.sidebar.caption("Right Crop · Machine Learning Project")
page = st.sidebar.radio(
    "Navigate",
    ["Crop recommendation", "Dataset overview", "Model evaluation", "About this project"]
)
model_choice = st.sidebar.selectbox(
    "Choose a machine learning model",
    ["Random Forest", "Decision Tree", "K-Nearest Neighbors",
     "Support Vector Machine", "Logistic Regression"]
)

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
try:
    if not DATA_PATH.exists():
        st.error("Data_india.csv was not found. Place it in the same folder as app.py.")
        st.stop()
    data = load_data(str(DATA_PATH))
    model, metrics, y_test, predictions, crop_names = train_model(
        model_choice, str(DATA_PATH)
    )
except Exception as error:
    st.error(f"Could not load the dataset or train the model: {error}")
    st.stop()

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------
st.title("🌱 Smart Soil, Right Crop")
st.write("A machine-learning interface for exploring crop recommendations from soil nutrients and climate conditions.")
st.info(
    "Research note: This prototype is trained on the supplied Indian dataset. "
    "Its predictions are not yet validated for Rwandan farms."
)

# ------------------------------------------------------------
# PAGE: CROP RECOMMENDATION
# ------------------------------------------------------------
if page == "Crop recommendation":
    st.header("Enter soil and climate conditions")
    st.write("Enter measured values using the same variable definitions and units as the training dataset.")

    with st.form("crop_input_form"):
        col1, col2 = st.columns(2)
        with col1:
            n = st.number_input("Nitrogen (N)", min_value=0.0, max_value=300.0, value=90.0, step=1.0)
            p = st.number_input("Phosphorus (P)", min_value=0.0, max_value=300.0, value=42.0, step=1.0)
            k = st.number_input("Potassium (K)", min_value=0.0, max_value=300.0, value=43.0, step=1.0)
            temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0)
        with col2:
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=70.0)
            ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
            rainfall = st.number_input("Rainfall (dataset units)", min_value=0.0, max_value=1000.0, value=100.0)
        submitted = st.form_submit_button("Recommend a crop", type="primary", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame([{
            "N": n, "P": p, "K": k, "temperature": temperature,
            "humidity": humidity, "ph": ph, "rainfall": rainfall
        }], columns=FEATURES)

        predicted_crop = model.predict(input_data)[0]
        st.success(f"Model prediction: **{str(predicted_crop).replace('_', ' ').title()}**")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = model.classes_ if hasattr(model, "classes_") else model.named_steps["classifier"].classes_
            top_indices = probabilities.argsort()[::-1][:3]
            st.subheader("Top model outputs")
            for idx in top_indices:
                st.write(f"**{classes[idx]}** — {probabilities[idx]:.1%}")
        st.caption(
            "These are model predictions based on patterns in the supplied Indian dataset, "
            "not agronomic guarantees. Confirm local suitability with soil testing and agricultural experts."
        )

# ------------------------------------------------------------
# PAGE: DATASET OVERVIEW
# ------------------------------------------------------------
elif page == "Dataset overview":
    st.header("Dataset overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Observations", f"{len(data):,}")
    c2.metric("Input variables", len(FEATURES))
    c3.metric("Crop classes", data[TARGET].nunique())

    st.subheader("Preview")
    st.dataframe(data.head(10), use_container_width=True)

    st.subheader("Data quality")
    quality = pd.DataFrame({
        "Data type": data.dtypes.astype(str),
        "Missing values": data.isna().sum(),
        "Unique values": data.nunique()
    })
    st.dataframe(quality, use_container_width=True)

    st.subheader("Observations per crop")
    st.bar_chart(data[TARGET].value_counts().sort_values())

    st.subheader("Numerical summary")
    st.dataframe(data[FEATURES].describe().T, use_container_width=True)

# ------------------------------------------------------------
# PAGE: MODEL EVALUATION
# ------------------------------------------------------------
elif page == "Model evaluation":
    st.header(f"Evaluation: {model_choice}")
    st.caption("Evaluation uses a stratified 80/20 train/test split and random_state=42.")
    cols = st.columns(4)
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value:.3f}")

    st.subheader("Confusion matrix")
    cm = confusion_matrix(y_test, predictions, labels=crop_names)
    cm_df = pd.DataFrame(cm, index=crop_names, columns=crop_names)
    st.dataframe(cm_df, use_container_width=True)

    st.warning(
        "Do not select the final project model from a single test split alone. "
        "Compare all candidate algorithms under the same split and use cross-validation "
        "and appropriate tuning before drawing conclusions."
    )

# ------------------------------------------------------------
# PAGE: ABOUT
# ------------------------------------------------------------
else:
    st.header("About the project")
    st.write("""
    **Smart Soil, Right Crop** is a comparative machine-learning project exploring
    crop classification using soil nutrient and climate variables.

    The supplied dataset contains the input features N, P, K, temperature, humidity,
    pH and rainfall, with `label` as the crop target.

    The research context focuses on the potential relevance of data-driven crop
    selection to Rwandan smallholder farmers. Since the current training data is
    from India, independent local validation would be required before operational
    use in Rwanda.
    """)
    st.subheader("Models available in this prototype")
    st.write("- Random Forest\n- Decision Tree\n- K-Nearest Neighbors\n- Support Vector Machine\n- Logistic Regression")
    st.caption("This app is a project prototype, not a substitute for agronomic advice.")
