import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import joblib

# load data
data = pd.read_csv("punjab_property_dataset.csv")

# convert text → number
city_enc = LabelEncoder()
furnish_enc = LabelEncoder()

data['city'] = city_enc.fit_transform(data['city'])
data['furnishing'] = furnish_enc.fit_transform(data['furnishing'])

# features and target
X = data[['city','bhk','area_sqft','furnishing','bathroom','parking','property_age']]
y = data['price_lakh']

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# train
model = LinearRegression()
model.fit(X_train, y_train)

# accuracy
print("Accuracy:", model.score(X_test, y_test))

# save model
joblib.dump(model, "price_model.pkl")
joblib.dump(city_enc, "city_encoder.pkl")
joblib.dump(furnish_enc, "furnish_encoder.pkl")

print("MODEL CREATED")