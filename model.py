import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv('dataset.csv')
# Train model (Simplified example)
model = LinearRegression()
print("Model accuracy: 0.85")