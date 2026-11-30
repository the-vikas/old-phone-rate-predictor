import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


df = pd.read_csv("phones_practice.csv")

df["has_box"] = df["has_box"].map({"yes" : 1, "no":0})
df["has_bill"] = df["has_bill"].map({"yes": 1, "no":0})

X = df.drop("price_rs", axis = 1)
y = df["price_rs"]

cat = ["brand", "condition"]
num = ["age_months", "ram_gb", "storage_gb"]
binary = ["has_box", "has_bill"]

#train test split
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

#one hot encoding on categorical columns
one = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore") # need to understand meaning of sparse_output & handle_unknown
cat_train = one.fit_transform(X_train[cat])
cat_test = one.transform(X_test[cat])

#scaling on numerical columns
scaler = StandardScaler()
scaler.fit(X_train[num])
num_train = scaler.transform(X_train[num])
num_test = scaler.transform(X_test[num])

#Binary to numpy array
bin_train = X_train[binary].to_numpy()
bin_test = X_test[binary].to_numpy()

#final stacking using hstack
X_train_final = np.hstack([cat_train,num_train, bin_train])
X_test_final = np.hstack([cat_test,num_test,bin_test])

#now we will train out model
model = LinearRegression()
model.fit(X_train_final,y_train)

pred = model.predict(X_test_final)

print("MAE:", round(mean_absolute_error(y_test, pred),3))
print("R2:", round(r2_score(y_test, pred), 3))