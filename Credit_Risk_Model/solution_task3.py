# Task 3: Credit Risk Analysis

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# LOAD DATA
df = pd.read_csv("Task 3 and 4_Loan_Data.csv")

# FEATURE ENGINEERING

# Drop ID column
df = df.drop(columns=['customer_id'])

# Create meaningful financial ratios
df['debt_to_income'] = df['total_debt_outstanding'] / df['income']
df['loan_to_income'] = df['loan_amt_outstanding'] / df['income']

# DATA PREPARATION

# Target variable
y = df['default']

# Select important features (not all raw ones)
X = df[[
    'credit_lines_outstanding',
    'debt_to_income',
    'loan_to_income',
    'years_employed',
    'fico_score'
]]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# MODEL
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# FUNCTION: Expected Loss
def predict_expected_loss(input_data, recovery_rate=0.1):
    
    input_df = pd.DataFrame([input_data])
    
    # Create same features for input
    input_df['debt_to_income'] = input_df['total_debt_outstanding'] / input_df['income']
    input_df['loan_to_income'] = input_df['loan_amt_outstanding'] / input_df['income']
    
    # Select same columns
    input_df = input_df[[
        'credit_lines_outstanding',
        'debt_to_income',
        'loan_to_income',
        'years_employed',
        'fico_score'
    ]]
    
    # Scale input
    input_scaled = scaler.transform(input_df)
    
    # Predict PD
    pd_prob = model.predict_proba(input_scaled)[0][1]
    
    # Clip extreme probabilities
    pd_prob = max(min(pd_prob, 0.95), 0.05)
    
    # Expected Loss
    loan_amount = input_data.get("loan_amt_outstanding", 0)
    expected_loss = pd_prob * (1 - recovery_rate) * loan_amount
    
    return pd_prob, expected_loss


# TEST CASE
if __name__ == "__main__":
    
    sample_input = {
        "credit_lines_outstanding": 3,
        "loan_amt_outstanding": 20000,
        "total_debt_outstanding": 30000,
        "income": 50000,
        "years_employed": 5,
        "fico_score": 650
    }
    
    pd_prob, loss = predict_expected_loss(sample_input)
    
    print("Probability of Default:", pd_prob)
    print("Expected Loss:", loss)