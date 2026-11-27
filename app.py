
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import sqlite3

from datetime import datetime
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Professional AI Dashboard",
    page_icon="🌸",
    layout="wide"
)

# ==========================================
# 2. CUSTOM DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}

h1, h2, h3 {
    color: #23395d;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e9f0;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("iris_model.pkl")

try:
    model = load_model()

except FileNotFoundError:
    st.error("iris_model.pkl was not found. Check your project folder.")
    st.stop()

# ==========================================
# 4. LOAD IRIS DATASET
# ==========================================

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

# ==========================================
# 5. SQLITE DATABASE
# ==========================================

DATABASE = "predictions.db"


def create_database():

    connection = sqlite3.connect(DATABASE)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            prediction TEXT NOT NULL,
            sepal_length REAL,
            sepal_width REAL,
            petal_length REAL,
            petal_width REAL,
            confidence REAL
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(record):

    connection = sqlite3.connect(DATABASE)

    connection.execute("""
        INSERT INTO predictions (
            date,
            prediction,
            sepal_length,
            sepal_width,
            petal_length,
            petal_width,
            confidence
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        record["Date"],
        record["Prediction"],
        record["Sepal Length"],
        record["Sepal Width"],
        record["Petal Length"],
        record["Petal Width"],
        record["Confidence (%)"]
    ))

    connection.commit()
    connection.close()


def get_predictions():

    connection = sqlite3.connect(DATABASE)

    data = pd.read_sql_query(
        "SELECT * FROM predictions ORDER BY id DESC",
        connection
    )

    connection.close()

    return data


def clear_predictions():

    connection = sqlite3.connect(DATABASE)

    connection.execute("DELETE FROM predictions")

    connection.commit()
    connection.close()


create_database()

# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🌸 AI Dashboard")

st.sidebar.write("Machine Learning Center")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Make Prediction",
        "Prediction History",
        "AI Analytics",
        "Model Evaluation",
        "AI Model Comparison"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by Python, Streamlit and Scikit-learn"
)

# ==========================================
# 7. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.title("📊 AI Dashboard Overview")

    st.write(
        "Welcome to your machine learning control center."
    )

    history = get_predictions()

    total_predictions = len(history)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "AI Model",
        "Random Forest"
    )

    col2.metric(
        "Model Accuracy",
        f"{accuracy * 100:.1f}%"
    )

    col3.metric(
        "Total Predictions",
        total_predictions
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("🌺 Flower Distribution")

        flower_counts = pd.DataFrame({
            "Flower": iris.target_names,
            "Count": [
                int((y == i).sum())
                for i in range(3)
            ]
        })

        st.bar_chart(
            flower_counts.set_index("Flower")
        )

    with right:

        st.subheader("🧮 Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            predictions
        )

        fig, ax = plt.subplots(figsize=(6, 4))

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=iris.target_names
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        st.pyplot(fig)

        plt.close(fig)

    st.divider()

    st.subheader("📈 Prediction Statistics")

    if not history.empty:

        summary = (
            history["prediction"]
            .value_counts()
            .rename_axis("Flower")
            .reset_index(name="Predictions")
        )

        st.bar_chart(
            summary.set_index("Flower")
        )

    else:

        st.info(
            "Make your first prediction to see statistics here."
        )

# ==========================================
# 8. MAKE PREDICTION PAGE
# ==========================================

elif page == "Make Prediction":

    st.title("🔍 AI Flower Prediction")

    st.write(
        "Enter the measurements of an Iris flower in centimetres."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            sepal_length = st.number_input(
                "Sepal Length (cm)",
                min_value=0.1,
                max_value=10.0,
                value=5.1
            )

            sepal_width = st.number_input(
                "Sepal Width (cm)",
                min_value=0.1,
                max_value=10.0,
                value=3.5
            )

        with col2:

            petal_length = st.number_input(
                "Petal Length (cm)",
                min_value=0.1,
                max_value=10.0,
                value=1.4
            )

            petal_width = st.number_input(
                "Petal Width (cm)",
                min_value=0.1,
                max_value=10.0,
                value=0.2
            )

        submitted = st.form_submit_button(
            "Predict Flower Type"
        )

    if submitted:

        measurements = [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]]

        prediction = int(
            model.predict(measurements)[0]
        )

        flower_name = iris.target_names[
            prediction
        ].title()

        probabilities = model.predict_proba(
            measurements
        )[0]

        confidence = float(
            max(probabilities)
        ) * 100

        st.success(
            f"AI Prediction: {flower_name}"
        )

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        probability_data = pd.DataFrame({
            "Flower": [
                name.title()
                for name in iris.target_names
            ],
            "Probability": probabilities
        })

        st.subheader("Prediction Probabilities")

        st.bar_chart(
            probability_data.set_index("Flower")
        )

        # SAVE PREDICTION PERMANENTLY

        record = {
            "Date": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Prediction": flower_name,
            "Sepal Length": sepal_length,
            "Sepal Width": sepal_width,
            "Petal Length": petal_length,
            "Petal Width": petal_width,
            "Confidence (%)": round(
                confidence,
                2
            )
        }

        save_prediction(record)

        st.success(
            "Prediction permanently saved to database!"
        )

# ==========================================
# 9. PREDICTION HISTORY PAGE
# ==========================================


elif page == "Prediction History":

    st.title("📋 Prediction History")
    st.write("Search, filter, download, and manage your saved AI predictions.")

    history = get_predictions()

    st.metric("Total Saved Predictions", len(history))

    if not history.empty:

        # Convert saved dates into datetime format
        history["date"] = pd.to_datetime(
            history["date"],
            errors="coerce"
        )

        st.subheader("🔎 Search Predictions")

        search_term = st.text_input(
            "Search by flower type",
            placeholder="Example: Iris Setosa"
        )

        filtered_history = history.copy()

        if search_term:
            filtered_history = filtered_history[
                filtered_history["prediction"].str.contains(
                    search_term,
                    case=False,
                    na=False
                )
            ]

        st.subheader("📅 Filter by Date")

        valid_dates = history["date"].dropna()

        if not valid_dates.empty:

            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()

            date_range = st.date_input(
                "Choose a date range",
                value=(min_date, max_date)
            )

            if isinstance(date_range, tuple) and len(date_range) == 2:

                start_date, end_date = date_range

                filtered_history = filtered_history[
                    (filtered_history["date"].dt.date >= start_date) &
                    (filtered_history["date"].dt.date <= end_date)
                ]

        st.subheader("📊 Filtered Results")

        st.metric(
            "Matching Predictions",
            len(filtered_history)
        )

        st.dataframe(
            filtered_history,
            use_container_width=True
        )

        # Download filtered records
        csv_data = filtered_history.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Filtered CSV",
            data=csv_data,
            file_name="iris_prediction_report.csv",
            mime="text/csv"
        )

        st.divider()

        # Delete one individual record
        st.subheader("🗑️ Delete Individual Prediction")

        record_ids = filtered_history["id"].tolist()

        if record_ids:

            selected_id = st.selectbox(
                "Select prediction ID to delete",
                record_ids
            )

            confirm_delete = st.checkbox(
                "I confirm that I want to delete this prediction."
            )

            if st.button("Delete Selected Prediction"):

                if confirm_delete:

                    with sqlite3.connect("predictions.db") as conn:
                        conn.execute(
                            "DELETE FROM predictions WHERE id = ?",
                            (int(selected_id),)
                        )

                    st.success(
                        f"Prediction ID {selected_id} deleted successfully."
                    )

                    st.rerun()

                else:

                    st.warning(
                        "Please confirm before deleting a record."
                    )

        st.divider()

        # Summary chart
        st.subheader("🌸 Predictions by Flower Type")

        summary = (
            filtered_history["prediction"]
            .value_counts()
            .rename_axis("Flower")
            .reset_index(name="Number of Predictions")
        )

        if not summary.empty:
            st.bar_chart(
                summary.set_index("Flower")
            )
        else:
            st.info("No predictions match your filters.")

        st.divider()

        # Clear all records
        st.warning(
            "Clearing history permanently deletes ALL saved prediction records."
        )

        confirm_clear = st.checkbox(
            "I understand and want to delete all prediction history."
        )

        if st.button("Clear All Prediction History"):

            if confirm_clear:
                clear_predictions()

                st.success("All prediction records have been deleted.")
                st.rerun()

            else:
                st.warning("Please confirm before clearing all records.")

    else:

        st.info(
            "No saved predictions yet. Go to Make Prediction to get started."
        )


# ==========================================
# 11. AI ANALYTICS DASHBOARD
# ==========================================

elif page == "AI Analytics":

    st.title("📊 AI Analytics Dashboard")

    st.write(
        "Explore your saved Iris flower predictions and model confidence."
    )

    history = get_predictions()

    if not history.empty:

        # Total predictions
        total_predictions = len(history)

        # Average confidence
        average_confidence = history["confidence"].mean()

        # Most predicted flower
        most_common = history["prediction"].mode().iloc[0]

        # Display metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Predictions",
            total_predictions
        )

        col2.metric(
            "Average Confidence",
            f"{average_confidence:.2f}%"
        )

        col3.metric(
            "Most Predicted Flower",
            most_common
        )

        st.divider()

        # Flower distribution
        st.subheader("🌸 Flower Prediction Distribution")

        flower_counts = (
            history["prediction"]
            .value_counts()
            .rename_axis("Flower")
            .reset_index(name="Predictions")
        )

        st.bar_chart(
            flower_counts.set_index("Flower")
        )

        # Confidence analysis
        st.subheader("🎯 Prediction Confidence")

        confidence_data = history[
            ["prediction", "confidence"]
        ]

        st.dataframe(
            confidence_data,
            use_container_width=True
        )

        st.bar_chart(
            confidence_data.set_index("prediction")
        )

        # Prediction activity over time
        st.subheader("📅 Prediction Activity Over Time")

        history["date"] = pd.to_datetime(
            history["date"],
            errors="coerce"
        )

        activity = (
            history.dropna(subset=["date"])
            .assign(day=lambda df: df["date"].dt.date)
            .groupby("day")
            .size()
            .reset_index(name="Predictions")
        )

        if not activity.empty:

            st.line_chart(
                activity.set_index("day")
            )

        else:

            st.info("No valid prediction dates are available.")

    else:

        st.info(
            "No prediction data available yet. "
            "Make some predictions to see your analytics."
        )


# ==========================================
# 12. MODEL EVALUATION DASHBOARD
# ==========================================

elif page == "Model Evaluation":

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        classification_report,
        confusion_matrix
    )
    from sklearn.datasets import load_iris

    st.title("🧠 Professional AI Model Evaluation")

    st.write(
        "Evaluate the performance of your Random Forest Iris classifier."
    )

    # Load dataset labels
    iris_data = load_iris()

    # Generate fresh test predictions
    evaluation_predictions = model.predict(X_test)

    # Calculate performance metrics
    accuracy = accuracy_score(
        y_test,
        evaluation_predictions
    )

    precision = precision_score(
        y_test,
        evaluation_predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        evaluation_predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        evaluation_predictions,
        average="weighted",
        zero_division=0
    )

    # Display performance metrics
    st.subheader("📊 Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Precision", f"{precision * 100:.2f}%")
    col3.metric("Recall", f"{recall * 100:.2f}%")
    col4.metric("F1-Score", f"{f1 * 100:.2f}%")

    st.divider()

    # Classification report
    st.subheader("📋 Classification Report")

    report = classification_report(
        y_test,
        evaluation_predictions,
        target_names=iris_data.target_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    st.divider()

    # Confusion matrix
    st.subheader("🎯 Confusion Matrix")

    matrix = confusion_matrix(
        y_test,
        evaluation_predictions
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=iris_data.target_names,
        columns=iris_data.target_names
    )

    st.dataframe(
        matrix_df,
        use_container_width=True
    )

    st.bar_chart(matrix_df)

    st.divider()

    # Feature importance
    st.subheader("🌱 Feature Importance")

    if hasattr(model, "feature_importances_"):

        importance_df = pd.DataFrame({
            "Feature": iris_data.feature_names,
            "Importance": model.feature_importances_
        }).sort_values(
            by="Importance",
            ascending=False
        )

        st.bar_chart(
            importance_df.set_index("Feature")
        )

        st.dataframe(
            importance_df,
            use_container_width=True
        )

    else:

        st.info(
            "Feature importance is not available for this model."
        )

    st.divider()

    st.success(
        "Model evaluation completed successfully."
    )


# ==========================================
# 13. AI MODEL COMPARISON DASHBOARD
# ==========================================

elif page == "AI Model Comparison":

    import time

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score
    )

    st.title("🤖 AI Model Comparison Dashboard")

    st.write(
        "Compare three machine-learning algorithms "
        "using the same Iris dataset and test data."
    )

    # Define the three models
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000)
        )
    }

    results = []

    # Train and evaluate each model
    with st.spinner("Training and comparing AI models..."):

        for model_name, comparison_model in models.items():

            start_time = time.perf_counter()

            comparison_model.fit(X_train, y_train)

            training_time = time.perf_counter() - start_time

            predictions = comparison_model.predict(X_test)

            results.append({
                "Model": model_name,
                "Accuracy": accuracy_score(
                    y_test, predictions
                ) * 100,

                "Precision": precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ) * 100,

                "Recall": recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ) * 100,

                "F1 Score": f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ) * 100,

                "Training Time (seconds)": training_time
            })

    # Create comparison table
    results_df = pd.DataFrame(results)

    st.success("All three models were trained and evaluated!")

    st.subheader("📊 Model Performance Comparison")

    display_df = results_df.copy()

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]

    display_df[metric_columns] = (
        display_df[metric_columns].round(2)
    )

    display_df["Training Time (seconds)"] = (
        display_df["Training Time (seconds)"].round(5)
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Accuracy comparison
    st.subheader("🏆 Accuracy Comparison")

    accuracy_chart = results_df.set_index("Model")[["Accuracy"]]

    st.bar_chart(accuracy_chart)

    # Compare all performance metrics
    st.subheader("📈 Performance Metrics Comparison")

    performance_chart = results_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ]

    st.bar_chart(performance_chart)

    # Training time comparison
    st.subheader("⏱️ Training Time Comparison")

    time_chart = results_df.set_index("Model")[
        ["Training Time (seconds)"]
    ]

    st.bar_chart(time_chart)

    # Identify best model by F1 score
    best_model = results_df.loc[
        results_df["F1 Score"].idxmax()
    ]

    st.divider()

    st.subheader("🥇 Best Performing Model")

    st.metric(
        "Best Model",
        best_model["Model"]
    )

    st.metric(
        "Best F1 Score",
        f"{best_model['F1 Score']:.2f}%"
    )

    st.write(
        "The best model is selected using weighted F1-score. "
        "Training time and other metrics should also be considered."
    )

    # Download comparison report
    csv_report = results_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Model Comparison Report",
        data=csv_report,
        file_name="iris_model_comparison.csv",
        mime="text/csv"
    )


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Professional AI Dashboard | "
    "Python | Streamlit | Scikit-learn | SQLite"
)
