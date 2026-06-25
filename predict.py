import joblib
import numpy as np

# ------------------------------------
# Load model and scaler
# ------------------------------------
model = joblib.load("knn_classifier.pkl")

# Uncomment if you used StandardScaler
scaler = joblib.load("scaler.pkl")


print("="*60)
print("KNN CAR PRICE CLASSIFICATION")
print("="*60)

print("\nEnter values for the 19 features.")

print("""
Example Input

Brand            : 5
Model            : 120
Year             : 2019
Engine_CC        : 1498
Horsepower       : 110
Mileage_kmpl     : 18.5
Fuel_Type        : 1
Transmission     : 0
Owner_Type       : 0
Seats            : 5
Doors            : 4
Color            : 7
City             : 12
Kms_Driven       : 45000
Mileage          : 18
Torque           : 250
Length           : 4300
Width            : 1790
Height           : 1600
""")


features = []

for i in range(19):
    value = float(input(f"Feature {i+1}: "))
    features.append(value)


features = np.array(features).reshape(1, -1)


# Scale input
features = scaler.transform(features)


prediction = model.predict(features)[0]


labels = {
    0: "Low Price",
    1: "Medium Price",
    2: "High Price"
}


print("\n" + "="*60)
print("Prediction Result")
print("="*60)

print("Predicted Class :", prediction)
print("Category        :", labels[prediction])

print("="*60)