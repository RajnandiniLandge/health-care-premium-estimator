import numpy as np

#Age of 5 different people
age = np.array([18, 25, 35, 45, 55])

#Their actual premiums
premium = np.array([15000, 18000, 21000, 24000, 29000])

def train_basic_regression(x, y):
    x_mean = np.mean(x)
    y_mean = np.mean(y)

    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sum((x - x_mean) ** 2)

    m = numerator / denominator
    b = y_mean - (m * x_mean)
    return m, b

#TRAIN THE MODEL
slope, intercept = train_basic_regression(age, premium)

#PREDICT
def predict_premium(user_age):
    return (slope * user_age) + intercept

#TEST IT!
test_age = 25
result = predict_premium(test_age)

print(f"-----------------HealthCare Predictor (Basics)----")
print(f"Cost increase per year(slope): rupees{slope:.2f}")
print(f"Best insurance cost(intercept): rupees{intercept:.2f}")
print(f"Predicted Premium for age{test_age}: rupees{result:.2f}")
















