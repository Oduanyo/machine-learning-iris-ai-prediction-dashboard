# 🌸 Iris AI Prediction Dashboard

A machine learning web application that predicts Iris flower species using Python, Scikit-learn, and Streamlit.

## 🚀 Live Demo

[Launch the Iris AI Dashboard](https://machine-learning-iris-ai-prediction-dashboard-aj5zrsspbyuku3xb.streamlit.app/)

## 📌 Project Overview

This project demonstrates how machine learning can classify Iris flowers based on four measurements:

- Sepal length
- Sepal width
- Petal length
- Petal width

The application uses a trained Random Forest classification model to predict the flower species and display prediction confidence.

## ✨ Key Features

- Interactive flower predictions
- Prediction confidence display
- Prediction history
- CSV data downloads
- AI analytics and visualizations
- Model evaluation and confusion matrix
- Feature importance analysis
- Comparison of three machine learning algorithms

## 🧠 Machine Learning Models

The project compares:

1. Random Forest
2. Decision Tree
3. Logistic Regression

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Training time

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Joblib
- SQLite

## 📂 Project Structure

```text
machine-learning-iris-ai-prediction-dashboard/
│
├── app.py
├── iris_model.pkl
├── train_model.py
├── predict.py
├── requirements.txt
└── .gitignore
```

## 💻 Run Locally

Clone the repository:

```bash
git clone https://github.com/Oduanyo/machine-learning-iris-ai-prediction-dashboard.git
```

Enter the project folder:

```bash
cd machine-learning-iris-ai-prediction-dashboard
```

Create a virtual environment:

```bash
python -m venv ml-env
```

Activate it on Windows:

```bash
ml-env\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the dashboard:

```bash
streamlit run app.py
```

## 📊 Model Evaluation

The models were evaluated using a train/test split. The initial evaluation produced 100% accuracy on the 30-sample test set. This result is specific to that evaluation and does not guarantee perfect predictions on unseen data.

## 🎯 Project Goals

This project demonstrates practical skills in:

- Machine learning development
- Data analysis
- Python programming
- AI model evaluation
- Interactive dashboard development
- Application deployment

## 👩‍💻 Author

**Oduanyo**

GitHub: [@Oduanyo](https://github.com/Oduanyo)

## 🌐 Live Application

[Try the Iris AI Prediction Dashboard](https://machine-learning-iris-ai-prediction-dashboard-aj5zrsspbyuku3xb.streamlit.app/)
