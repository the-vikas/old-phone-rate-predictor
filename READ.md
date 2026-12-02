# Used Phone Price Predictor

Predicts the resale price of a used phone from its brand, age, RAM, storage,
condition and whether the box and bill are available. Built with Python and
scikit-learn as a learning project.

> **Important:** the dataset in this repo (`phones_practice.csv`) is
> **synthetic practice data, not real marketplace listings**. The scores below
> show that the pipeline works, not what a real phone will sell for.

## Problem

I want to sell my old phone and need a sensible asking price. Given the
details of a phone, the model estimates its price in rupees (a regression
problem).

## Data

| Column | Meaning |
|---|---|
| brand | Samsung, Apple, Xiaomi, Realme, OnePlus |
| age_months | Age of the phone in months |
| ram_gb | RAM in GB |
| storage_gb | Storage in GB |
| condition | like_new, good, fair, poor |
| has_box | yes / no |
| has_bill | yes / no |
| price_rs | Price in rupees (target) |

1000 rows, no missing values.

## Method

1. Map `has_box` and `has_bill` from yes/no to 1/0.
2. Split the data 80% train, 20% test (`random_state=42`).
3. One-hot encode `brand` and `condition` (`drop="first"`, `handle_unknown="ignore"`).
4. Scale `age_months`, `ram_gb`, `storage_gb` with `StandardScaler`.
5. Train a `LinearRegression` on **log(price)** and convert predictions back
   with `exp`. Prices fall by a percentage each year, so the log target fits
   better than the raw price.
6. Evaluate with MAE and R2 on the test set.
7. Take a new phone from the user and predict its price with the same steps.

All encoders and scalers are fitted on the training data only, to avoid
data leakage.

## Results

| Version | MAE (Rs) | R2 |
|---|---|---|
| Raw price (test split) | 2808 | 0.918 |
| log(price) (test split) | 1760 | 0.963 |

The test split has only 12 phones, so these numbers are noisy.
5-fold cross-validation on log(price) gave about MAE 1121 (+/- 200), R2 0.975.

## How to run

```powershell
git clone https://github.com/the-vikas/used-phone-price-predictor.git
cd used-phone-price-predictor
pip install -r requirements.txt
python phone_price_predictor.py
```

Then answer the questions (brand, age, RAM, storage, condition, box, bill)
and the program prints an estimated price.

## Limitations

- The data is synthetic, so the model learned made-up price rules, not the real market.
- A real listing price is an asking price, which is usually higher than the final selling price.
- The model only knows the brands and conditions it saw in training.
- Linear regression cannot capture very complex price patterns.

## Next steps

- [ ] Replace the practice data with 40 to 50 real listings from OLX and Cashify
- [ ] Use cross-validation as the main score
- [ ] Compare with Ridge and Random Forest
- [ ] Turn the script into a small web app
