import joblib
import numpy as np

# Load trained model
model = joblib.load("model.pkl")

# Example patient data
patient = np.array([[63,1,3,145,233,1,0,150,0,2.3,0,0,1]])

prediction = model.predict(patient)

if prediction[0] == 1:
    print("Disease Detected")
else:
    print("No Disease Detected")