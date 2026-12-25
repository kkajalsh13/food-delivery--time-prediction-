import pandas as pd 
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

# Load the data
df = pd.read_csv("data/food_delivery.csv")

# Drop duplicates
df = df.drop_duplicates()

# Clean text data
text_cols = ["Zone ","restaurant_type","Weather","traffic","Vehicle Type"]
for col in text_cols:
    df[col] = df[col].str.lower().str.strip()
    df[col] = df[col].replace({
        "rainny": "rainy", "clouds": "cloudy", "fog": "foggy",
        "storm": "stormy", "fastfood": "fast food", "E-scooter":"electric scooter",
        "motorbike": "bike", " chineese": "chinese","traffic jam": "jam"
    })

# Clean numeric data
num_cols = ["Distance (km)","items_count","Order Value","rider_experience_yrs","Rider Rating","prep_time_min","Delivery_Time_min"]
for col in num_cols:
    df[col] = df[col].astype(str).str.replace(r"Rs.\.|₹|km|m|min", "", regex=True)
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Clean Wrong value
df.loc[(df['Rider Rating'] > 5) | (df['Rider Rating'] < 1), 'Rider Rating'] = np.nan
df.loc[(df['items_count'] > 20) | (df['items_count'] < 1), 'items_count'] = np.nan
df.loc[(df['Distance (km)'] > 30) | (df['Distance (km)'] <=0), 'Distance (km)'] = np.nan

# handle missing values
for col in text_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# handle Outliers by using IQR method
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

x = pd.get_dummies(df.drop(["Delivery_Time_min","Order ID", "order_date", "Order Time"], axis=1))
y = df["Delivery_Time_min"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(x_train, y_train)

pred = lr.predict(x_test)

print("R2 : ",r2_score(y_test, pred))
print("MSE : ",mean_squared_error(y_test, pred))
print("MAE : ",mean_absolute_error(y_test, pred))

joblib.dump(lr,"model.pkl")







