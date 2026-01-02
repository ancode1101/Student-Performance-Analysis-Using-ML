from __future__ import annotations

import textwrap
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from sqlalchemy import create_engine
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Student Performance Analytics",
    layout="wide",
    page_icon="🎓",
)

PAGES = [
    "📊 Data Visualization",
    "🧭 K-Means Clustering",
    "🎯 Model Performance",
    "🔮 Live Prediction",
]


@st.cache_resource
def get_engine():
    """Create a SQLAlchemy engine using Streamlit secrets."""
    creds = st.secrets["mysql"]
    url = (
        f"mysql+mysqlconnector://{creds['user']}:{creds['password']}"
        f"@{creds['host']}/{creds['database']}"
    )
    return create_engine(url)


@st.cache_data(show_spinner=False)
def load_data_from_db() -> pd.DataFrame:
    """Load data from MySQL database."""
    engine = get_engine()
    query = """
        SELECT
            s.StudentID,
            s.Name,
            s.Gender,
            s.Age,
            s.StudyHours,
            s.Attendance,
            p.MidtermScore,
            p.FinalScore,
            p.PassStatus
        FROM Students s
        JOIN Performance p ON s.StudentID = p.StudentID
    """
    return pd.read_sql(query, engine)


def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    """Load data from uploaded file."""
    if uploaded_file.name.endswith('.xlsx') or uploaded_file.name.endswith('.xls'):
        return pd.read_excel(uploaded_file)
    elif uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file)
    else:
        st.error("Unsupported file format. Please upload a CSV or Excel file.")
        return pd.DataFrame()


def train_models(df: pd.DataFrame) -> Dict[str, Dict]:
    """Fit Logistic Regression and Random Forest models on the dataset."""
    features = ["Attendance", "StudyHours", "MidtermScore"]
    X = df[features]
    y = df["PassStatus"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    log_model = LogisticRegression(max_iter=1000)
    log_model.fit(X_train, y_train)
    log_preds = log_model.predict(X_test)

    rf_model = RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced_subsample"
    )
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)

    return {
        "features": features,
        "logistic": {
            "model": log_model,
            "accuracy": accuracy_score(y_test, log_preds),
            "confusion_matrix": confusion_matrix(y_test, log_preds),
        },
        "random_forest": {
            "model": rf_model,
            "accuracy": accuracy_score(y_test, rf_preds),
            "confusion_matrix": confusion_matrix(y_test, rf_preds),
            "feature_importance": dict(
                zip(features, rf_model.feature_importances_)
            ),
        },
    }


def get_model_artifacts(df: pd.DataFrame) -> Dict:
    if "model_artifacts" not in st.session_state:
        st.session_state.model_artifacts = train_models(df)
    return st.session_state.model_artifacts


def render_data_visualization(df: pd.DataFrame):
    st.subheader("Correlation Heatmap")
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="viridis", ax=ax)
    st.pyplot(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Study Hours vs Final Score")
        fig_scatter = px.scatter(
            df,
            x="StudyHours",
            y="FinalScore",
            color=df["PassStatus"].map({0: "Fail", 1: "Pass"}),
            labels={"color": "Pass Status"},
            trendline="ols",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    with col2:
        st.subheader("Final Score Distribution by Gender")
        fig_box = px.box(
            df,
            x="Gender",
            y="FinalScore",
            color="Gender",
            points="all",
        )
        st.plotly_chart(fig_box, use_container_width=True)


def render_clustering(df: pd.DataFrame):
    st.subheader("Feature Selection")
    numeric_cols = ["StudyHours", "Attendance", "FinalScore", "MidtermScore"]
    selected = st.multiselect(
        "Select exactly three features for clustering:",
        options=numeric_cols,
        default=["StudyHours", "Attendance", "FinalScore"],
    )

    if len(selected) != 3:
        st.warning("Please select exactly three features to unlock clustering.")
        return

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[selected])

    st.subheader("Elbow Method (2 ≤ k ≤ 10)")
    inertias = []
    k_values = range(2, 11)
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init="auto")
        model.fit(scaled)
        inertias.append(model.inertia_)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(k_values), inertias, marker="o")
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Curve")
    st.pyplot(fig)

    chosen_k = st.slider("Select k for K-Means:", min_value=2, max_value=8, value=3)
    kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init="auto")
    clusters = kmeans.fit_predict(scaled)

    clustered_df = df[selected].copy()
    clustered_df["Cluster"] = clusters.astype(str)

    st.subheader(f"3D Cluster Visualization (k = {chosen_k})")
    fig3d = px.scatter_3d(
        clustered_df,
        x=selected[0],
        y=selected[1],
        z=selected[2],
        color="Cluster",
        opacity=0.7,
    )
    st.plotly_chart(fig3d, use_container_width=True)

    st.info(
        "Clusters highlight students with similar learning behaviours. "
        "Compare centroids to identify high-performing vs at-risk groups."
    )


def render_model_performance(df: pd.DataFrame):
    artifacts = get_model_artifacts(df)
    st.subheader("Accuracy & Confusion Matrices")
    col1, col2 = st.columns(2)

    def plot_cm(cm: np.ndarray, title: str):
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)
        return fig

    with col1:
        st.metric("Logistic Regression Accuracy", f"{artifacts['logistic']['accuracy']:.2%}")
        st.pyplot(
            plot_cm(artifacts["logistic"]["confusion_matrix"], "Logistic Regression")
        )
    with col2:
        st.metric("Random Forest Accuracy", f"{artifacts['random_forest']['accuracy']:.2%}")
        st.pyplot(
            plot_cm(
                artifacts["random_forest"]["confusion_matrix"],
                "Random Forest",
            )
        )

    st.subheader("Random Forest Feature Importance")
    importance = artifacts["random_forest"]["feature_importance"]
    imp_df = (
        pd.Series(importance)
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "Feature", 0: "Importance"})
    )
    fig, ax = plt.subplots()
    sns.barplot(data=imp_df, x="Importance", y="Feature", ax=ax, palette="viridis")
    st.pyplot(fig)


def render_live_prediction(df: pd.DataFrame):
    artifacts = get_model_artifacts(df)
    rf_model: RandomForestClassifier = artifacts["random_forest"]["model"]

    st.subheader("Predict a Student Outcome")
    with st.form("prediction_form"):
        attendance = st.slider("Attendance (%)", 0, 100, 80)
        study_hours = st.slider("Study Hours per Day", 0.0, 20.0, 4.0, 0.5)
        midterm = st.slider("Midterm Score (0-100)", 0, 100, 65)
        submitted = st.form_submit_button("Run Prediction")

    if submitted:
        input_features = pd.DataFrame(
            [[attendance, study_hours, midterm]],
            columns=artifacts["features"],
        )
        prediction = rf_model.predict(input_features)[0]
        probability = rf_model.predict_proba(input_features)[0][prediction]

        if prediction == 1:
            st.success(
                f"✅ Likely to Pass (confidence: {probability:.1%})",
                icon="✅",
            )
        else:
            st.error(
                f"⚠️ At Risk of Failing (confidence: {probability:.1%})",
                icon="⚠️",
            )


def main():
    st.title("Student Performance Analysis Dashboard")
    
    # Sidebar for data source selection
    st.sidebar.header("Data Source")
    data_source = st.sidebar.radio(
        "Choose data source:",
        ["📊 Fetch from Database", "📁 Upload External Dataset"],
        key="data_source"
    )
    
    # Initialize session state for data
    if "current_df" not in st.session_state:
        st.session_state.current_df = None
    if "data_source_type" not in st.session_state:
        st.session_state.data_source_type = None
    if "previous_data_source" not in st.session_state:
        st.session_state.previous_data_source = None
    
    df = None
    data_changed = False
    
    if data_source == "📊 Fetch from Database":
        try:
            df = load_data_from_db()
            # Check if data has changed
            if st.session_state.previous_data_source != "database" or \
               st.session_state.current_df is None or \
               len(df) != len(st.session_state.current_df):
                data_changed = True
            st.session_state.current_df = df
            st.session_state.data_source_type = "database"
            st.session_state.previous_data_source = "database"
            st.sidebar.success(f"✅ Loaded {len(df)} records from database")
        except Exception as e:
            st.sidebar.error(f"❌ Error loading from database: {str(e)}")
            df = st.session_state.current_df if st.session_state.current_df is not None else pd.DataFrame()
    
    elif data_source == "📁 Upload External Dataset":
        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            key="file_uploader"
        )
        
        if uploaded_file is not None:
            try:
                df = load_uploaded_data(uploaded_file)
                # Validate required columns
                required_cols = ["StudentID", "Name", "Gender", "Age", "StudyHours", 
                               "Attendance", "MidtermScore", "FinalScore", "PassStatus"]
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    st.sidebar.error(f"❌ Missing columns: {', '.join(missing_cols)}")
                    df = st.session_state.current_df if st.session_state.current_df is not None else pd.DataFrame()
                else:
                    data_changed = True
                    st.session_state.current_df = df
                    st.session_state.data_source_type = "uploaded"
                    st.session_state.previous_data_source = "uploaded"
                    st.sidebar.success(f"✅ Loaded {len(df)} records from file")
            except Exception as e:
                st.sidebar.error(f"❌ Error loading file: {str(e)}")
                df = st.session_state.current_df if st.session_state.current_df is not None else pd.DataFrame()
        else:
            df = st.session_state.current_df if st.session_state.current_df is not None else pd.DataFrame()
            if df is not None and len(df) > 0:
                st.sidebar.info("📋 Using previously loaded data")
    
    # Clear model artifacts if data changed
    if data_changed and "model_artifacts" in st.session_state:
        del st.session_state.model_artifacts
    
    # Use session state data if current load failed
    if df is None or len(df) == 0:
        df = st.session_state.current_df if st.session_state.current_df is not None else pd.DataFrame()
    
    if df is None or len(df) == 0:
        st.warning("⚠️ No data available. Please select a data source from the sidebar.")
        return
    
    # Navigation tabs at the top
    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(PAGES)
    
    with tab1:  # 📊 Data Visualization
        render_data_visualization(df)
    with tab2:  # 🧭 K-Means Clustering
        render_clustering(df)
    with tab3:  # 🎯 Model Performance
        render_model_performance(df)
    with tab4:  # 🔮 Live Prediction
        render_live_prediction(df)


if __name__ == "__main__":
    main()


