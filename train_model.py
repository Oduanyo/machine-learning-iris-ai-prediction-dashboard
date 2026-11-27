
# FIRST MACHINE LEARNING PROJECT

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Load flower dataset
iris = load_iris()

X = iris.data
y = iris.target

# 2. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create AI model
model = RandomForestClassifier(random_state=42)

# 4. Train the model
model.fit(X_train, y_train)

# 5. Test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("MACHINE LEARNING PROJECT")
print("------------------------")
print("Training completed!")
print("Model accuracy:", accuracy * 100, "%")

# 6. Save the trained model
joblib.dump(model, "iris_model.pkl")

print("AI model saved successfully!")
