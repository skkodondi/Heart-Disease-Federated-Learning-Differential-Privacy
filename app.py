# ============================================================
# HEART DISEASE FEDERATED LEARNING + DIFFERENTIAL PRIVACY
# Research Dashboard
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Heart Disease FL + DP Research Lab",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "heart_disease_uci_combined.csv"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal"
]

CATEGORICAL_FEATURES = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

# ------------------------------------------------------------
# 2. DASHBOARD STYLING
# ------------------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F5F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #14263D;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] .stRadio label {
        font-size: 15px;
        padding-top: 5px;
        padding-bottom: 5px;
    }

    .main-title {
        font-size: 31px;
        font-weight: 800;
        color: #14263D;
        margin-bottom: 2px;
    }

    .sub-title {
        color: #63748A;
        font-size: 15px;
        margin-bottom: 22px;
    }

    .section-title {
        color: #14263D;
        font-size: 22px;
        font-weight: 750;
        margin-top: 12px;
        margin-bottom: 12px;
    }

    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E4EAF2;
        border-radius: 13px;
        padding: 18px 20px;
        min-height: 112px;
        box-shadow: 0 2px 8px rgba(20, 38, 61, 0.04);
    }

    .metric-label {
        font-size: 13px;
        color: #68788C;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 27px;
        color: #14263D;
        font-weight: 800;
    }

    .metric-note {
        color: #8290A1;
        font-size: 12px;
        margin-top: 4px;
    }

    .hero {
        background: linear-gradient(110deg, #14263D, #24527A);
        border-radius: 16px;
        padding: 26px 30px;
        color: white;
        margin-bottom: 24px;
    }

    .hero h2 {
        color: white;
        font-size: 27px;
        margin: 0 0 8px 0;
    }

    .hero p {
        color: #DCE8F5;
        font-size: 14px;
        margin: 0;
    }

    .info-panel {
        background: #FFFFFF;
        border: 1px solid #E4EAF2;
        border-left: 4px solid #2B78A5;
        border-radius: 9px;
        padding: 15px 18px;
        margin: 12px 0;
        color: #35465B;
    }

    .warning-panel {
        background: #FFF8E8;
        border: 1px solid #F1D99A;
        border-radius: 9px;
        padding: 14px 17px;
        color: #70551B;
        margin: 12px 0;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E4EAF2;
        padding: 15px;
        border-radius: 12px;
    }

    div.stButton > button {
        border-radius: 9px;
        font-weight: 700;
        min-height: 42px;
    }

    h1, h2, h3 {
        color: #14263D;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# 3. DATA LOADING
# ------------------------------------------------------------

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    # Standardize column names
    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]

    # Identify or construct the binary target
    if "target" not in df.columns:
        if "num" in df.columns:
            df["target"] = (pd.to_numeric(
                df["num"], errors="coerce"
            ) > 0).astype(int)
        else:
            raise ValueError(
                "No 'target' or 'num' column was found in the dataset."
            )

    else:
        original_target = df["target"]

        numeric_target = pd.to_numeric(
            original_target, errors="coerce"
        )

        if numeric_target.notna().all():
            unique_values = sorted(numeric_target.unique())

            if len(unique_values) == 2:
                df["target"] = (
                    numeric_target == unique_values[-1]
                ).astype(int)
            else:
                df["target"] = (
                    numeric_target > 0
                ).astype(int)
        else:
            normalized = original_target.astype(str).str.lower().str.strip()

            positive_values = {
                "1", "yes", "true", "positive",
                "disease", "present", "heart disease"
            }

            df["target"] = normalized.isin(
                positive_values
            ).astype(int)

    df["target"] = df["target"].astype(int)

    return df


# ------------------------------------------------------------
# 4. DATA PREPARATION
# ------------------------------------------------------------

def get_feature_columns(df):
    available = [
        col for col in FEATURES
        if col in df.columns
    ]

    if not available:
        raise ValueError(
            "None of the expected heart disease feature columns "
            "were found in the dataset."
        )

    return available


def prepare_dataset(df):
    feature_columns = get_feature_columns(df)

    X = df[feature_columns].copy()
    y = df["target"].copy()

    # Remove rows where the target is missing
    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    categorical = [
        c for c in feature_columns
        if c in CATEGORICAL_FEATURES
    ]

    numerical = [
        c for c in feature_columns
        if c not in categorical
    ]

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []

    if numerical:
        transformers.append(
            ("numeric", numerical_pipeline, numerical)
        )

    if categorical:
        transformers.append(
            ("categorical", categorical_pipeline, categorical)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Convert sparse matrices to dense arrays for the FL simulation
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()

    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    X_train_processed = np.asarray(
        X_train_processed, dtype=np.float64
    )

    X_test_processed = np.asarray(
        X_test_processed, dtype=np.float64
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "y_train": np.asarray(y_train, dtype=int),
        "y_test": np.asarray(y_test, dtype=int),
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "categorical": categorical,
        "numerical": numerical,
    }


# ------------------------------------------------------------
# 5. METRIC CALCULATION
# ------------------------------------------------------------

def calculate_metrics(y_true, y_pred, probabilities=None):
    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
    }

    if probabilities is not None and len(np.unique(y_true)) == 2:
        try:
            results["ROC AUC"] = roc_auc_score(
                y_true, probabilities
            )
        except Exception:
            results["ROC AUC"] = np.nan
    else:
        results["ROC AUC"] = np.nan

    return results


# ------------------------------------------------------------
# 6. CENTRALIZED MACHINE LEARNING
# ------------------------------------------------------------

def run_centralized_models(data):
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    feature_columns = data["feature_columns"]
    categorical = data["categorical"]
    numerical = data["numerical"]

    # Each model gets its own preprocessing pipeline
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42,
        ),

        "Support Vector Machine": SVC(
            probability=True,
            random_state=42,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
        ),

        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            max_iter=1000,
            random_state=42,
            early_stopping=True,
        ),
    }

    results = []
    predictions = {}
    fitted_models = {}

    for model_name, estimator in models.items():

        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        transformers = []

        if numerical:
            transformers.append(
                ("numeric", numerical_pipeline, numerical)
            )

        if categorical:
            transformers.append(
                ("categorical", categorical_pipeline, categorical)
            )

        preprocessor = ColumnTransformer(
            transformers=transformers
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        try:
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        except Exception:
            y_prob = None

        metrics = calculate_metrics(
            y_test, y_pred, y_prob
        )

        metrics["Model"] = model_name
        results.append(metrics)

        predictions[model_name] = {
            "predicted": y_pred,
            "probabilities": y_prob,
        }

        fitted_models[model_name] = pipeline

    results_df = pd.DataFrame(results)

    return results_df, predictions, fitted_models


# ------------------------------------------------------------
# 7. FEDERATED LEARNING: FEDAVG
# ------------------------------------------------------------

def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def make_client_partitions(df, train_indices):
    """
    Use an existing source/cohort column where available.
    Otherwise, create four simulated cohorts.

    These cohorts are simulations, not verified independent hospitals.
    """

    cohort_column = None

    for candidate in [
        "source", "cohort", "hospital",
        "dataset", "institution"
    ]:
        if candidate in df.columns:
            cohort_column = candidate
            break

    if cohort_column is not None:
        train_cohorts = (
            df.iloc[train_indices][cohort_column]
            .fillna("Unknown")
            .astype(str)
        )

        groups = []

        for cohort_name in sorted(train_cohorts.unique()):
            local_positions = np.where(
                train_cohorts.to_numpy() == cohort_name
            )[0]

            if len(local_positions) > 0:
                groups.append(
                    (cohort_name, local_positions)
                )

        if len(groups) >= 2:
            return groups, cohort_column

    # Fallback: four simulated cohorts
    positions = np.arange(len(train_indices))
    partitions = np.array_split(positions, 4)

    groups = []

    for i, partition in enumerate(partitions):
        if len(partition) > 0:
            groups.append(
                (f"Simulated Client {i + 1}", partition)
            )

    return groups, "simulated_clients"


def federated_averaging(
    X_train,
    y_train,
    X_test,
    y_test,
    client_groups,
    rounds=100,
    local_epochs=5,
    learning_rate=0.1,
    clip_norm=1.0,
    noise_multiplier=0.0,
):
    """
    Binary logistic-regression FedAvg simulation.

    The optional privacy mechanism clips the client update and adds
    Gaussian noise. It is an experimental mechanism, not a formal
    differential privacy guarantee without calibration/accounting.
    """

    n_features = X_train.shape[1]

    # First coefficient is the intercept
    global_weights = np.zeros(n_features + 1)

    history = []
    client_sizes = []

    for _, indices in client_groups:
        client_sizes.append(len(indices))

    total_samples = sum(client_sizes)

    for round_number in range(1, rounds + 1):

        client_updates = []
        weights_for_average = []

        for client_index, (client_name, indices) in enumerate(
            client_groups
        ):

            X_local = X_train[indices]
            y_local = y_train[indices]

            X_local_bias = np.column_stack(
                [np.ones(len(X_local)), X_local]
            )

            local_weights = global_weights.copy()

            for _ in range(local_epochs):

                predictions = sigmoid(
                    X_local_bias @ local_weights
                )

                gradient = (
                    X_local_bias.T
                    @ (predictions - y_local)
                ) / len(y_local)

                # L2 regularization, excluding intercept
                gradient[1:] += (
                    0.0001 * local_weights[1:]
                )

                local_weights -= (
                    learning_rate * gradient
                )

            update = local_weights - global_weights

            # Clip the client update
            update_norm = np.linalg.norm(update)

            if clip_norm > 0 and update_norm > clip_norm:
                update = update * (
                    clip_norm / (update_norm + 1e-12)
                )

            client_updates.append(update)
            weights_for_average.append(len(indices))

        # Weighted FedAvg aggregation
        aggregated_update = np.zeros_like(global_weights)

        for update, sample_count in zip(
            client_updates, weights_for_average
        ):
            aggregated_update += (
                sample_count / total_samples
            ) * update

        # Experimental Gaussian noise
        if noise_multiplier > 0:
            noise = np.random.normal(
                loc=0.0,
                scale=noise_multiplier * clip_norm,
                size=aggregated_update.shape,
            )

            aggregated_update += noise

        global_weights += aggregated_update

        # Evaluate the global model
        X_test_bias = np.column_stack(
            [np.ones(len(X_test)), X_test]
        )

        probabilities = sigmoid(
            X_test_bias @ global_weights
        )

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        accuracy = accuracy_score(
            y_test, predictions
        )

        history.append({
            "Round": round_number,
            "Accuracy": accuracy,
        })

    final_probabilities = sigmoid(
        np.column_stack(
            [np.ones(len(X_test)), X_test]
        ) @ global_weights
    )

    final_predictions = (
        final_probabilities >= 0.5
    ).astype(int)

    metrics = calculate_metrics(
        y_test,
        final_predictions,
        final_probabilities,
    )

    return (
        metrics,
        pd.DataFrame(history),
        final_predictions,
        final_probabilities,
        global_weights,
    )


# ------------------------------------------------------------
# 8. RUN ALL EXPERIMENTS
# ------------------------------------------------------------

def run_all_experiments(
    df,
    rounds,
    epochs,
    learning_rate,
    clip_norm,
    noise_multiplier,
):
    data = prepare_dataset(df)

    central_results, central_predictions, fitted_models = (
        run_centralized_models(data)
    )

    # The training rows are kept aligned with the processed matrix
    X_train = data["X_train_processed"]
    X_test = data["X_test_processed"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    # Map the original dataframe's training index positions
    train_indices = data["X_train"].index.to_numpy()

    client_groups, cohort_method = make_client_partitions(
        df, train_indices
    )

    fl_metrics, fl_history, fl_predictions, fl_probabilities, weights = (
        federated_averaging(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            client_groups=client_groups,
            rounds=rounds,
            local_epochs=epochs,
            learning_rate=learning_rate,
            clip_norm=clip_norm,
            noise_multiplier=noise_multiplier,
        )
    )

    fl_metrics["Model"] = "Federated Logistic Regression"

    comparison = pd.concat(
        [
            central_results,
            pd.DataFrame([fl_metrics]),
        ],
        ignore_index=True,
    )

    client_summary = pd.DataFrame([
        {
            "Client": name,
            "Training Records": len(indices),
        }
        for name, indices in client_groups
    ])

    return {
        "data": data,
        "central_results": central_results,
        "central_predictions": central_predictions,
        "fitted_models": fitted_models,
        "fl_metrics": fl_metrics,
        "fl_history": fl_history,
        "fl_predictions": fl_predictions,
        "fl_probabilities": fl_probabilities,
        "fl_weights": weights,
        "comparison": comparison,
        "client_summary": client_summary,
        "cohort_method": cohort_method,
    }


# ------------------------------------------------------------
# 9. REUSABLE DISPLAY FUNCTIONS
# ------------------------------------------------------------

def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title, subtitle=None):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )

    if subtitle:
        st.caption(subtitle)


def show_confusion_matrix(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))

    image = ax.imshow(cm, interpolation="nearest")

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["No disease", "Disease"])
    ax.set_yticklabels(["No disease", "Disease"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=13,
            )

    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


def show_roc_curves(results, y_test):
    fig, ax = plt.subplots(figsize=(7, 5))

    for model_name, prediction in results.items():
        probabilities = prediction["probabilities"]

        if probabilities is None:
            continue

        fpr, tpr, _ = roc_curve(
            y_test, probabilities
        )

        auc = roc_auc_score(
            y_test, probabilities
        )

        ax.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC={auc:.3f})",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------
# 10. LOAD DATA AND HANDLE ERRORS
# ------------------------------------------------------------

try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load the dataset: {error}")
    st.info(
        "Confirm that heart_disease_uci_combined.csv is in "
        "the same folder as app.py."
    )
    st.stop()


# ------------------------------------------------------------
# 11. SIDEBAR NAVIGATION AND EXPERIMENT CONTROLS
# ------------------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 20px 0;">
            <div style="font-size: 27px; font-weight: 800;">
                🫀 HEART FL + DP
            </div>
            <div style="font-size: 12px; color: #C5D3E2;">
                RESEARCH AND EXPERIMENT PLATFORM
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Select a research module",
        [
            "Research Overview",
            "Dataset Explorer",
            "Centralized ML",
            "Federated Learning",
            "Differential Privacy",
            "Evaluation & Exports",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")

    st.markdown("### EXPERIMENT SETTINGS")

    rounds = st.slider(
        "Federated communication rounds",
        min_value=10,
        max_value=200,
        value=100,
        step=10,
    )

    epochs = st.slider(
        "Local training epochs",
        min_value=1,
        max_value=10,
        value=5,
    )

    learning_rate = st.select_slider(
        "Learning rate",
        options=[0.01, 0.05, 0.1, 0.2],
        value=0.1,
    )

    clip_norm = st.slider(
        "Gradient/update clipping norm",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1,
    )

    noise_multiplier = st.select_slider(
        "Gaussian noise multiplier",
        options=[0.0, 0.005, 0.01, 0.02, 0.05,
                 0.1, 0.2, 0.5, 1.0],
        value=0.02,
    )

    st.markdown("---")

    run_button = st.button(
        "▶ RUN EXPERIMENTS",
        type="primary",
        use_container_width=True,
    )

    st.caption(
        "Experiments use the supplied dataset and the "
        "settings selected above."
    )

    st.markdown("---")
    st.caption("Heart Disease FL + DP Research Lab")
    st.caption("Research prototype — not a clinical tool")


# ------------------------------------------------------------
# 12. EXECUTE EXPERIMENTS ON REQUEST
# ------------------------------------------------------------

if run_button:

    with st.spinner(
        "Running centralized and federated learning experiments..."
    ):

        try:
            results = run_all_experiments(
                df=df,
                rounds=rounds,
                epochs=epochs,
                learning_rate=learning_rate,
                clip_norm=clip_norm,
                noise_multiplier=noise_multiplier,
            )

            st.session_state["experiment_results"] = results
            st.session_state["experiment_settings"] = {
                "rounds": rounds,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "clip_norm": clip_norm,
                "noise_multiplier": noise_multiplier,
            }

            st.success("Experiments completed successfully.")

        except Exception as error:
            st.error(f"Experiment failed: {error}")


# ------------------------------------------------------------
# 13. COMMON PAGE HEADER
# ------------------------------------------------------------

st.markdown(
    """
    <div class="main-title">
        Heart Disease Federated Learning & Differential Privacy
    </div>
    <div class="sub-title">
        A research environment for privacy-aware machine learning,
        collaborative model training and performance evaluation.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")


# ------------------------------------------------------------
# 14. RESEARCH OVERVIEW
# ------------------------------------------------------------

if page == "Research Overview":

    st.markdown(
        """
        <div class="hero">
            <h2>Privacy-aware collaborative healthcare AI</h2>
            <p>
                Explore how multiple simulated healthcare data holders
                can collaboratively train a machine learning model
                without directly pooling their training records.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_records = len(df)
    total_features = len(get_feature_columns(df))
    positive_cases = int(df["target"].sum())
    negative_cases = total_records - positive_cases

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "DATASET RECORDS",
            f"{total_records:,}",
            "Available observations",
        )

    with c2:
        metric_card(
            "MODEL FEATURES",
            str(total_features),
            "Input variables",
        )

    with c3:
        metric_card(
            "DISEASE POSITIVE",
            f"{positive_cases:,}",
            "Target class = 1",
        )

    with c4:
        metric_card(
            "DISEASE NEGATIVE",
            f"{negative_cases:,}",
            "Target class = 0",
        )

    st.markdown("")
    section_heading(
        "Research workflow",
        "Navigate through the research modules using the left sidebar.",
    )

    workflow = [
        ("01", "Dataset Explorer",
         "Inspect records, features, missing values and target distribution."),

        ("02", "Centralized Machine Learning",
         "Train and evaluate conventional machine learning models."),

        ("03", "Federated Learning",
         "Simulate multiple clients and aggregate local model updates."),

        ("04", "Differential Privacy",
         "Investigate update clipping and Gaussian noise."),

        ("05", "Evaluation and Exports",
         "Compare model performance and export experiment results."),
    ]

    for number, title, description in workflow:
        with st.container(border=True):
            col1, col2 = st.columns([0.12, 0.88])

            with col1:
                st.markdown(
                    f"### {number}"
                )

            with col2:
                st.markdown(f"**{title}**")
                st.caption(description)

    st.markdown("")
    section_heading("Research objectives")

    st.markdown(
        """
        - Evaluate centralized machine learning models for heart disease classification.
        - Simulate collaborative model training across multiple data clients.
        - Investigate the effect of communication rounds and local training.
        - Examine the effect of clipping and Gaussian noise on model performance.
        - Compare centralized and federated model performance.
        """
    )

    st.markdown(
        """
        <div class="warning-panel">
        <strong>Research limitation:</strong>
        The federated clients in this application are simulated.
        The Gaussian-noise mechanism is an experimental privacy
        mechanism and does not establish a formal
        (epsilon, delta)-differential privacy guarantee.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------
# 15. DATASET EXPLORER
# ------------------------------------------------------------

elif page == "Dataset Explorer":

    section_heading(
        "Dataset Explorer",
        "Explore the heart disease dataset before model training.",
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "TOTAL RECORDS",
            f"{len(df):,}",
            "Rows in the dataset",
        )

    with c2:
        metric_card(
            "TOTAL COLUMNS",
            str(df.shape[1]),
            "Including target and metadata",
        )

    with c3:
        metric_card(
            "MISSING VALUES",
            f"{int(df.isna().sum().sum()):,}",
            "Across all columns",
        )

    st.markdown("")
    section_heading("Dataset preview")

    st.dataframe(
        df.head(20),
        use_container_width=True,
        height=350,
    )

    section_heading("Dataset structure")

    structure = pd.DataFrame({
        "Column": df.columns,
        "Data Type": [
            str(dtype) for dtype in df.dtypes
        ],
        "Missing Values": [
            int(df[col].isna().sum())
            for col in df.columns
        ],
        "Unique Values": [
            int(df[col].nunique(dropna=True))
            for col in df.columns
        ],
    })

    st.dataframe(
        structure,
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        section_heading("Target distribution")

        target_counts = (
            df["target"]
            .value_counts()
            .reindex([0, 1], fill_value=0)
        )

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.bar(
            ["No disease", "Disease"],
            target_counts.values,
        )

        ax.set_ylabel("Number of records")
        ax.set_title("Heart disease target distribution")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        section_heading("Missing values by variable")

        missing = (
            df.isna().sum()
            .sort_values(ascending=False)
        )

        missing = missing[missing > 0]

        if len(missing) > 0:
            fig, ax = plt.subplots(figsize=(6, 4))

            missing.plot(
                kind="bar",
                ax=ax,
            )

            ax.set_ylabel("Missing values")
            ax.set_title("Missing values by column")
            plt.xticks(rotation=45, ha="right")

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.success("No missing values were detected.")

    section_heading("Numerical feature distributions")

    numeric_columns = [
        col for col in get_feature_columns(df)
        if pd.api.types.is_numeric_dtype(df[col])
    ]

    selected_feature = st.selectbox(
        "Choose a numerical feature",
        numeric_columns,
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    df[selected_feature].dropna().hist(
        bins=25,
        ax=ax,
    )

    ax.set_title(
        f"Distribution of {selected_feature}"
    )
    ax.set_xlabel(selected_feature)
    ax.set_ylabel("Frequency")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.download_button(
        "Download dataset CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="heart_disease_dataset.csv",
        mime="text/csv",
    )


# ------------------------------------------------------------
# 16. CENTRALIZED MACHINE LEARNING
# ------------------------------------------------------------

elif page == "Centralized ML":

    section_heading(
        "Centralized Machine Learning",
        "Train conventional machine learning algorithms using "
        "a centralized training dataset.",
    )

    if "experiment_results" not in st.session_state:
        st.info(
            "Run experiments using the button in the sidebar "
            "to display model results."
        )

    else:
        results = st.session_state["experiment_results"]

        central_results = results["central_results"]
        predictions = results["central_predictions"]
        y_test = results["data"]["y_test"]

        st.markdown("### Model performance")

        display_results = central_results.copy()

        metric_columns = [
            "Accuracy", "Precision", "Recall",
            "F1 Score", "ROC AUC"
        ]

        st.dataframe(
            display_results[
                ["Model"] + metric_columns
            ].style.format({
                col: "{:.4f}"
                for col in metric_columns
            }),
            use_container_width=True,
            hide_index=True,
        )

        section_heading("Model accuracy comparison")

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.bar(
            central_results["Model"],
            central_results["Accuracy"],
        )

        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.set_title("Centralized model accuracy")

        plt.xticks(rotation=20, ha="right")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        section_heading("Confusion matrix")

        selected_model = st.selectbox(
            "Select a model",
            list(predictions.keys()),
        )

        show_confusion_matrix(
            y_test,
            predictions[selected_model]["predicted"],
            f"{selected_model} — Confusion Matrix",
        )

        section_heading("Classification report")

        report = classification_report(
            y_test,
            predictions[selected_model]["predicted"],
            output_dict=True,
            zero_division=0,
        )

        st.dataframe(
            pd.DataFrame(report).transpose(),
            use_container_width=True,
        )

        section_heading("ROC curve comparison")

        show_roc_curves(
            predictions,
            y_test,
        )


# ------------------------------------------------------------
# 17. FEDERATED LEARNING
# ------------------------------------------------------------

elif page == "Federated Learning":

    section_heading(
        "Federated Learning",
        "Simulate local model training across multiple clients "
        "and global model aggregation using FedAvg.",
    )

    if "experiment_results" not in st.session_state:
        st.info(
            "Run experiments using the sidebar button "
            "to generate federated learning results."
        )

    else:
        results = st.session_state["experiment_results"]

        fl_metrics = results["fl_metrics"]
        history = results["fl_history"]
        clients = results["client_summary"]

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "CLIENTS",
                str(len(clients)),
                "Participating training clients",
            )

        with c2:
            metric_card(
                "COMMUNICATION ROUNDS",
                str(len(history)),
                "Global aggregation rounds",
            )

        with c3:
            metric_card(
                "FEDERATED ACCURACY",
                f"{fl_metrics['Accuracy']:.3f}",
                "Final global model",
            )

        section_heading("Federated client distribution")

        st.dataframe(
            clients,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            f"Client construction method: {results['cohort_method']}"
        )

        section_heading("Global model convergence")

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.plot(
            history["Round"],
            history["Accuracy"],
            linewidth=2,
        )

        ax.set_xlabel("Communication round")
        ax.set_ylabel("Test accuracy")
        ax.set_ylim(0, 1)
        ax.set_title("FedAvg global model accuracy")

        ax.grid(alpha=0.2)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        section_heading("Final federated model metrics")

        metric_table = pd.DataFrame(
            [
                {
                    "Metric": key,
                    "Value": value,
                }
                for key, value in fl_metrics.items()
                if key != "Model"
            ]
        )

        st.dataframe(
            metric_table.style.format(
                {"Value": "{:.4f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(
            """
            <div class="info-panel">
            <strong>How this experiment works:</strong>
            Each client trains a local logistic regression model.
            The client updates are weighted by the number of local
            training records and aggregated into a global model.
            The global model is then evaluated on the common test set.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------
# 18. DIFFERENTIAL PRIVACY
# ------------------------------------------------------------

# ------------------------------------------------------------
# 18. DIFFERENTIAL PRIVACY - VISUAL RESEARCH DASHBOARD
# ------------------------------------------------------------

elif page == "Differential Privacy":

    section_heading(
        "Differential Privacy Research Dashboard",
        "Visual analysis of client update clipping, Gaussian noise "
        "and their potential effect on federated model utility."
    )

    settings = st.session_state.get("experiment_settings")
    results = st.session_state.get("experiment_results")

    if settings is None or results is None:

        st.info(
            "Run experiments using the sidebar before viewing "
            "the differential privacy visualizations."
        )

    else:

        clip = float(settings["clip_norm"])
        noise = float(settings["noise_multiplier"])

        # ----------------------------------------------------
        # A. PRIVACY CONFIGURATION KPI CARDS
        # ----------------------------------------------------

        st.markdown("### 1. Privacy configuration")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "CLIPPING NORM",
                f"{clip:.3f}",
                "Maximum client update norm"
            )

        with c2:
            metric_card(
                "NOISE MULTIPLIER",
                f"{noise:.3f}",
                "Gaussian noise factor"
            )

        with c3:
            metric_card(
                "NOISE STANDARD DEVIATION",
                f"{noise * clip:.4f}",
                "Noise scale used in this implementation"
            )

        with c4:
            metric_card(
                "COMMUNICATION ROUNDS",
                str(settings["rounds"]),
                "Global aggregation rounds"
            )

        st.markdown("---")

        # ----------------------------------------------------
        # B. PRIVACY MECHANISM WORKFLOW DIAGRAM
        # ----------------------------------------------------

        st.markdown("### 2. Differential privacy mechanism")

        fig, ax = plt.subplots(figsize=(12, 3.2))

        ax.set_xlim(0, 12)
        ax.set_ylim(0, 3)
        ax.axis("off")

        stages = [
            (0.3, "CLIENT\nUPDATES"),
            (2.7, "UPDATE\nCLIPPING"),
            (5.1, "FEDAVG\nAGGREGATION"),
            (7.5, "GAUSSIAN\nNOISE"),
            (9.9, "GLOBAL\nMODEL"),
        ]

        for x, label in stages:

            rect = plt.Rectangle(
                (x, 1.0),
                1.7,
                1.0,
                linewidth=1.5,
                edgecolor="#24527A",
                facecolor="#E5F0FA",
                joinstyle="round",
            )

            ax.add_patch(rect)

            ax.text(
                x + 0.85,
                1.5,
                label,
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color="#14263D",
            )

        for x in [2.0, 4.4, 6.8, 9.2]:
            ax.annotate(
                "",
                xy=(x + 0.55, 1.5),
                xytext=(x, 1.5),
                arrowprops=dict(
                    arrowstyle="->",
                    lw=2,
                    color="#24527A",
                ),
            )

        ax.text(
            3.55,
            0.55,
            f"Clip norm = {clip:.2f}",
            ha="center",
            fontsize=9,
        )

        ax.text(
            8.35,
            0.55,
            f"Noise SD = {noise * clip:.4f}",
            ha="center",
            fontsize=9,
        )

        ax.set_title(
            "Experimental Privacy Mechanism",
            fontsize=15,
            fontweight="bold",
            color="#14263D",
            pad=10,
        )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Conceptual workflow: client updates are clipped, "
            "aggregated, perturbed with Gaussian noise, and used "
            "to update the global model."
        )

        st.markdown("---")

        # ----------------------------------------------------
        # C. UPDATE CLIPPING VISUALIZATION
        # ----------------------------------------------------

        st.markdown("### 3. Understanding update clipping")

        st.write(
            "Clipping limits the L2 norm of a client update. "
            "An update already within the clipping threshold "
            "is unchanged; an update exceeding the threshold "
            "is scaled down."
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        # Conceptual 2D example, not actual client updates
        example_update = np.array([3.0, 4.0])
        example_norm = np.linalg.norm(example_update)

        direction = example_update / example_norm

        clipped_update = direction * min(
            example_norm, clip
        )

        ax.axhline(0, color="grey", linewidth=0.8)
        ax.axvline(0, color="grey", linewidth=0.8)

        ax.quiver(
            0, 0,
            example_update[0],
            example_update[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color="#24527A",
            label=f"Original update (norm={example_norm:.2f})",
        )

        ax.quiver(
            0, 0,
            clipped_update[0],
            clipped_update[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color="#D97706",
            label=f"Clipped update (norm={np.linalg.norm(clipped_update):.2f})",
        )

        circle = plt.Circle(
            (0, 0),
            clip,
            fill=False,
            linestyle="--",
            linewidth=2,
            color="#16865B",
            label=f"Clipping boundary C={clip:.2f}",
        )

        ax.add_patch(circle)

        limit = max(clip, example_norm) + 1.5

        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal", adjustable="box")

        ax.set_xlabel("Update dimension 1")
        ax.set_ylabel("Update dimension 2")
        ax.set_title("Illustration of L2 Update Clipping")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.2)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Illustrative two-dimensional update, not an actual "
            "measured client update from the experiment."
        )

        # ----------------------------------------------------
        # D. GAUSSIAN NOISE DISTRIBUTION
        # ----------------------------------------------------

        st.markdown("---")
        st.markdown("### 4. Gaussian noise distribution")

        noise_sd = noise * clip

        if noise_sd > 0:

            rng = np.random.default_rng(42)

            simulated_noise = rng.normal(
                loc=0,
                scale=noise_sd,
                size=10000,
            )

            fig, ax = plt.subplots(figsize=(9, 4.5))

            ax.hist(
                simulated_noise,
                bins=65,
                density=True,
                alpha=0.65,
                label="Simulated Gaussian noise",
            )

            x = np.linspace(
                -4 * noise_sd,
                4 * noise_sd,
                500,
            )

            pdf = (
                1 / (noise_sd * np.sqrt(2 * np.pi))
            ) * np.exp(
                -(x ** 2) / (2 * noise_sd ** 2)
            )

            ax.plot(
                x,
                pdf,
                linewidth=2.5,
                label="Theoretical Gaussian density",
            )

            ax.axvline(
                0,
                linestyle="--",
                linewidth=1,
                label="Zero mean",
            )

            ax.set_title(
                "Gaussian Noise Distribution"
            )

            ax.set_xlabel("Noise value")
            ax.set_ylabel("Probability density")
            ax.legend()
            ax.grid(alpha=0.2)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        else:

            st.warning(
                "Noise multiplier is zero. No Gaussian noise "
                "is added in the current experiment."
            )

        st.caption(
            "This chart shows simulated noise generated for "
            "visualization using the selected noise scale. "
            "It is not a plot of the actual noise values used "
            "in every federated communication round."
        )

        # ----------------------------------------------------
        # E. NOISE SCALE SENSITIVITY
        # ----------------------------------------------------

        st.markdown("---")
        st.markdown("### 5. Effect of noise multiplier")

        multipliers = np.array([
            0.0, 0.005, 0.01, 0.02,
            0.05, 0.1, 0.2, 0.5, 1.0
        ])

        noise_scales = multipliers * clip

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.plot(
            multipliers,
            noise_scales,
            marker="o",
            linewidth=2,
        )

        ax.axvline(
            noise,
            linestyle="--",
            label=f"Selected multiplier = {noise:.3f}",
        )

        ax.set_xlabel("Noise multiplier")
        ax.set_ylabel("Gaussian noise standard deviation")
        ax.set_title(
            "Noise Scale versus Noise Multiplier"
        )

        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "The standard deviation in this implementation "
            "is calculated as noise multiplier × clipping norm."
        )

        # ----------------------------------------------------
        # F. ACTUAL MODEL PERFORMANCE
        # ----------------------------------------------------

        st.markdown("---")
        st.markdown("### 6. Federated model performance")

        fl_metrics = results["fl_metrics"]

        accuracy = fl_metrics["Accuracy"]
        precision = fl_metrics["Precision"]
        recall = fl_metrics["Recall"]
        f1 = fl_metrics["F1 Score"]
        auc = fl_metrics["ROC AUC"]

        c1, c2, c3, c4, c5 = st.columns(5)

        with c1:
            metric_card(
                "ACCURACY",
                f"{accuracy:.3f}",
                "Actual test-set result",
            )

        with c2:
            metric_card(
                "PRECISION",
                f"{precision:.3f}",
                "Actual test-set result",
            )

        with c3:
            metric_card(
                "RECALL",
                f"{recall:.3f}",
                "Actual test-set result",
            )

        with c4:
            metric_card(
                "F1 SCORE",
                f"{f1:.3f}",
                "Actual test-set result",
            )

        with c5:
            metric_card(
                "ROC AUC",
                f"{auc:.3f}" if pd.notna(auc) else "N/A",
                "Actual test-set result",
            )

        st.markdown("### Federated model convergence")

        history = results["fl_history"]

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.plot(
            history["Round"],
            history["Accuracy"],
            linewidth=2,
            marker="o",
            markersize=3,
        )

        ax.set_xlabel("Communication round")
        ax.set_ylabel("Test accuracy")
        ax.set_ylim(0, 1)
        ax.set_title(
            "Global Model Accuracy Across Communication Rounds"
        )

        ax.grid(alpha=0.2)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # ----------------------------------------------------
        # G. PRIVACY INTERPRETATION
        # ----------------------------------------------------

        st.markdown("---")
        st.markdown("### 7. Research interpretation")

        if noise == 0:
            noise_message = (
                "No Gaussian noise was added in this experiment. "
                "The selected configuration therefore does not "
                "provide noise-based protection through this mechanism."
            )

        elif noise < 0.05:
            noise_message = (
                "The selected noise multiplier is relatively small. "
                "The perturbation scale is limited, but its privacy "
                "effect cannot be established from this value alone."
            )

        else:
            noise_message = (
                "The selected noise multiplier introduces a larger "
                "perturbation scale. This may affect model utility, "
                "but the privacy guarantee requires formal accounting."
            )

        st.markdown(
            f"""
            <div class="info-panel">
                <strong>Selected experiment:</strong><br>
                Clipping norm: {clip:.3f}<br>
                Noise multiplier: {noise:.3f}<br>
                Noise standard deviation: {noise_sd:.4f}<br><br>
                <strong>Interpretation:</strong><br>
                {noise_message}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="warning-panel">
                <strong>Formal privacy warning:</strong><br>
                This application demonstrates clipping and Gaussian
                noise injection. It does not calculate epsilon
                (ε), delta (δ), or a cumulative privacy budget.
                A formal differential privacy claim requires a
                defined adjacency model, calibrated noise,
                sampling assumptions and a privacy accountant.
                Do not interpret the selected noise multiplier
                as an epsilon value.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ----------------------------------------------------
        # H. EXPORT PRIVACY SETTINGS
        # ----------------------------------------------------

        st.markdown("---")
        st.markdown("### 8. Export privacy experiment settings")

        privacy_export = pd.DataFrame([
            {
                "Parameter": "Clipping norm",
                "Value": clip,
            },
            {
                "Parameter": "Noise multiplier",
                "Value": noise,
            },
            {
                "Parameter": "Noise standard deviation",
                "Value": noise_sd,
            },
            {
                "Parameter": "Communication rounds",
                "Value": settings["rounds"],
            },
            {
                "Parameter": "Local epochs",
                "Value": settings["epochs"],
            },
            {
                "Parameter": "Learning rate",
                "Value": settings["learning_rate"],
            },
            {
                "Parameter": "Federated accuracy",
                "Value": accuracy,
            },
            {
                "Parameter": "Federated F1 score",
                "Value": f1,
            },
        ])

        st.dataframe(
            privacy_export,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download differential privacy experiment CSV",
            data=privacy_export.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="differential_privacy_experiment.csv",
            mime="text/csv",
        )




# ------------------------------------------------------------
# 19. EVALUATION AND EXPORTS
# ------------------------------------------------------------

elif page == "Evaluation & Exports":

    section_heading(
        "Evaluation & Exports",
        "Compare centralized and federated performance "
        "and download the experiment outputs.",
    )

    if "experiment_results" not in st.session_state:
        st.info(
            "Run experiments using the sidebar button "
            "before viewing evaluation results."
        )

    else:
        results = st.session_state["experiment_results"]

        comparison = results["comparison"]

        section_heading("Centralized versus federated comparison")

        metrics_to_show = [
            "Accuracy", "Precision",
            "Recall", "F1 Score", "ROC AUC"
        ]

        st.dataframe(
            comparison[
                ["Model"] + metrics_to_show
            ].style.format({
                col: "{:.4f}"
                for col in metrics_to_show
            }),
            use_container_width=True,
            hide_index=True,
        )

        section_heading("Accuracy comparison")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.bar(
            comparison["Model"],
            comparison["Accuracy"],
        )

        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.set_title(
            "Centralized and federated model accuracy"
        )

        plt.xticks(rotation=25, ha="right")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        section_heading("Federated learning history")

        st.dataframe(
            results["fl_history"],
            use_container_width=True,
            hide_index=True,
        )

        section_heading("Download experiment outputs")

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                "Download model comparison CSV",
                data=comparison.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="model_comparison_results.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with col2:
            st.download_button(
                "Download FL convergence CSV",
                data=results["fl_history"].to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="federated_learning_history.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.download_button(
            "Download federated client summary",
            data=results["client_summary"].to_csv(
                index=False
            ).encode("utf-8"),
            file_name="federated_client_summary.csv",
            mime="text/csv",
        )

        st.markdown("---")

        section_heading("Research interpretation")

        best_model = comparison.sort_values(
            "Accuracy",
            ascending=False,
        ).iloc[0]

        st.markdown(
            f"""
            The highest accuracy in this experiment was achieved by
            **{best_model['Model']}**, with an accuracy of
            **{best_model['Accuracy']:.4f}**.

            Interpret this result in the context of the test split,
            class distribution, preprocessing choices and simulated
            client configuration. Accuracy alone is not sufficient
            to establish clinical usefulness.
            """
        )


# ------------------------------------------------------------
# 20. FOOTER
# ------------------------------------------------------------

st.markdown("---")

st.caption(
    "Heart Disease Federated Learning + Differential Privacy Research Lab | "
    "Experimental research prototype | "
    "Not intended for medical diagnosis or clinical decision-making."
)