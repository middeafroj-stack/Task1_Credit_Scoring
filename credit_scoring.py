import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Create sample credit data
data = {
    "income": [25000, 30000, 45000, 50000, 60000, 20000, 70000, 80000, 35000, 55000,
               28000, 65000, 75000, 40000, 90000, 22000, 48000, 52000, 68000, 32000],

    "loan_amount": [15000, 20000, 25000, 30000, 20000, 18000, 30000, 35000, 22000, 25000,
                    17000, 28000, 32000, 24000, 30000, 16000, 23000, 26000, 29000, 21000],

    "credit_history": [1, 1, 1, 1, 1, 0, 1, 1, 1, 1,
                       0, 1, 1, 1, 1, 0, 1, 1, 1, 0],

    "approved": [0, 0, 1, 1, 1, 0, 1, 1, 0, 1,
                 0, 1, 1, 0, 1, 0, 1, 1, 1, 0]
}

# Convert data into a DataFrame
df = pd.DataFrame(data)

print("Credit Scoring Dataset:")
print(df)

# Features and target
X = df[["income", "loan_amount", "credit_history"]]
y = df["approved"]

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Create the Machine Learning model
model = LogisticRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Predict a new customer's credit approval
new_customer = [[50000, 20000, 1]]

prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("\nNew Customer: Credit Approved")
else:
    print("\nNew Customer: Credit Not Approved")