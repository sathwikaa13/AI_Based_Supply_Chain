import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
import joblib
import os
from app.database import sales_collection

def train_model():
    # Load data from MongoDB (excluding _id)
    data = list(sales_collection.find({}, {'_id': 0}))
    df = pd.DataFrame(data)

    # Convert date column to datetime and extract day of year
    df['data'] = pd.to_datetime(df['data'])
    df['day'] = df['data'].dt.dayofyear

    # Select features and target variable
    x = df[['day', 'market_trend_index', 'price']]
    y = df['units_sold']

    # Handle missing values in features using mean imputation
    imputer = SimpleImputer(strategy='mean')
    x = imputer.fit_transform(x)

    # Handle missing values in target by filling with mean
    y = y.fillna(y.mean())

    # Train the Linear Regression model
    model = LinearRegression()
    model.fit(x, y)

    # Ensure model directory exists before saving
    os.makedirs("app/ml_model", exist_ok=True)

    # Save the trained model
    joblib.dump(model, "app/ml_model/demand_model.pkl")
