import joblib
import pandas as pd

model = joblib.load('healthcare_model.pkl')

def get_prediction(age, bmi, smoker_text):
    smoker = 1 if smoker_text == "Yes" else 0

    input_data = pd.DataFrame([[age, bmi, smoker]])

    columns = ['age', 'bmi', 'smoker']

    result = get_prediction(age=30, bmi=25.0, smoker_text='no')
    print(f"Step 2 Success: The loaded model predicted a premium of ruppes {result:.2f}")