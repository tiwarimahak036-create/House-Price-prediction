# House-Price-prediction
prediction house prices based on their square footage and number of bedroom and bathroom
import kagglehub

# Download latest version
path = kagglehub.dataset_download("shree1992/housedata")

print("Path to dataset files:", path)
import os
import pandas as pd
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Download dataset
path = kagglehub.dataset_download("shree1992/housedata")
print("Dataset downloaded to:", path)

# Find CSV file in downloaded dataset
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]

if not csv_files:
    raise FileNotFoundError("No CSV file found in the dataset directory.")

csv_path = os.path.join(path, csv_files[0])
print("Using file:", csv_path)

# Load dataset
df = pd.read_csv(csv_path)

# Display available columns
print("\nDataset Columns:")
print(df.columns.tolist())

# Features and target
X = df[['sqft_living', 'bedrooms', 'bathrooms']]
y = df['price']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("-" * 40)
print("Mean Squared Error:", mse)
print("R² Score:", r2)

# Display coefficients
print("\nModel Coefficients")
print("-" * 40)
print("Intercept:", model.intercept_)

for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef}")

# Predict a new house price
new_house = pd.DataFrame({
    'sqft_living': [2500],
    'bedrooms': [4],
    'bathrooms': [3]
})

predicted_price = model.predict(new_house)

print("\nNew House Prediction")
print("-" * 40)
print(f"Square Footage: 2500")
print(f"Bedrooms: 4")
print(f"Bathrooms: 3")
print(f"Predicted Price: ${predicted_price[0]:,.2f}")
