import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

# 1. Load dataset
data = pd.read_csv('dataset.csv')
X = data[['SquareFeet', 'Bedrooms', 'Age']]
y = data['Price']

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train Decision Tree Model
# We use a Decision Tree instead of Linear Regression here
model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

# 4. Print accuracy
predictions = model.predict(X_test)
print(f"Decision Tree R2 Score: {r2_score(y_test, predictions)}")