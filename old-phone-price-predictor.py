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

# print("MAE:", round(mean_absolute_error(y_test, pred),3))
# print("R2:", round(r2_score(y_test, pred), 3))

def predict_phone_price():

    # Take input from user
    brand = input("Enter brand: ").strip().title()
    age = int(input("Enter age in months: "))
    ram = int(input("Enter RAM in GB: "))
    storage = int(input("Enter storage in GB: "))
    condition = input("Enter condition: ").strip().lower()
    box = input("Has box? (yes/no): ").strip().lower()
    bill = input("Has bill? (yes/no): ").strip().lower()

    # Create DataFrame
    new_phone = pd.DataFrame({
        "brand": [brand],
        "age_months": [age],
        "ram_gb": [ram],
        "storage_gb": [storage],
        "condition": [condition],
        "has_box": [box],
        "has_bill": [bill]
    })

    # Convert binary columns into 0 and 1
    new_phone["has_box"] = new_phone["has_box"].map({
        "yes": 1,
        "no": 0
    })

    new_phone["has_bill"] = new_phone["has_bill"].map({
        "yes": 1,
        "no": 0
    })

    # Separate categorical and numerical columns
    cat = ["brand", "condition"]
    num = ["age_months", "ram_gb", "storage_gb"]
    binary = ["has_box", "has_bill"]

    # Apply the already-trained encoder and scaler
    cat_data = one.transform(new_phone[cat])
    num_data = scaler.transform(new_phone[num])
    bin_data = new_phone[binary].to_numpy()

    # Combine all features
    final_data = np.hstack([
        cat_data,
        num_data,
        bin_data
    ])

    # Predict
    predicted_price = model.predict(final_data)

    print("\nEstimated phone price: ₹", round(predicted_price[0], 2))

predict_phone_price()