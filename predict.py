
import joblib

model = joblib.load("iris_model.pkl")

flower_names = [
    "Iris Setosa",
    "Iris Versicolor",
    "Iris Virginica"
]

print("IRIS FLOWER PREDICTION SYSTEM")
print("-----------------------------")

try:
    measurements = []

    prompts = [
        "Sepal length (cm): ",
        "Sepal width (cm): ",
        "Petal length (cm): ",
        "Petal width (cm): "
    ]

    for prompt in prompts:
        value = float(input(prompt))
        if value <= 0:
            raise ValueError("Measurements must be positive.")
        measurements.append(value)

    prediction = model.predict([measurements])

    print("\nAI PREDICTION:")
    print("Flower type:", flower_names[prediction[0]])

except ValueError:
    print("Invalid input! Please enter valid positive numbers.")

except Exception as error:
    print("Something went wrong:", error)
