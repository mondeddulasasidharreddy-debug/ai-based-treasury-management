"""
AI-Based Treasury Management (basic project)

Install:  pip install pandas numpy scikit-learn matplotlib
Run:      python ai_treasury_management.py               (uses sample data)
          python ai_treasury_management.py mydata.csv    (columns: date,inflow,outflow)
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

OPENING_BALANCE = 500_000   # cash before the first day in the data
MINIMUM_BUFFER = 300_000    # cash the company must always keep
FORECAST_DAYS = 30


# 1. DATA
def sample_data(days=730):
    """Creates two years of artificial daily cash flows."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=days)
    workday = dates.dayofweek < 5

    inflow = np.where(workday, 50_000, 10_000) + rng.normal(0, 5_000, days)
    inflow += np.where(dates.day <= 5, 20_000, 0)        # customer collections

    outflow = np.where(workday, 40_000, 8_000) + rng.normal(0, 4_000, days)
    outflow += np.where(dates.day == 28, 250_000, 0)     # salaries
    outflow += np.where(dates.day == 15, 80_000, 0)      # taxes and vendors

    return pd.DataFrame({"date": dates,
                         "inflow": inflow.clip(0),
                         "outflow": outflow.clip(0)})


def load_data(path=None):
    if path is None:
        return sample_data()
    df = pd.read_csv(path, parse_dates=["date"])
    # One row per calendar day; days with no transactions count as zero
    df = df.groupby("date")[["inflow", "outflow"]].sum().asfreq("D", fill_value=0)
    return df.reset_index()


# 2. AI MODEL
def make_features(dates):
    d = pd.DatetimeIndex(dates)
    return pd.DataFrame({"weekday": d.dayofweek,
                         "day": d.day,
                         "month": d.month})


def train_model(df):
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                  random_state=42)
    model.fit(make_features(df["date"]), df["inflow"] - df["outflow"])
    return model


def evaluate(df, test_days=60):
    """Trains on older data and tests on the most recent days."""
    train, test = df.iloc[:-test_days], df.iloc[-test_days:]
    predicted = train_model(train).predict(make_features(test["date"]))
    return mean_absolute_error(test["inflow"] - test["outflow"], predicted)


# 3. FORECAST
def forecast(df, model, current_balance):
    dates = pd.date_range(df["date"].max() + pd.Timedelta(days=1),
                          periods=FORECAST_DAYS)
    net = model.predict(make_features(dates))
    return pd.DataFrame({"date": dates,
                         "net_flow": net,
                         "balance": current_balance + net.cumsum()})


# 4. DECISION ENGINE (simple rules applied to the AI forecast)
def recommend(result):
    lowest = result["balance"].min()
    low_date = result.loc[result["balance"].idxmin(), "date"].date()
    surplus = lowest - MINIMUM_BUFFER

    if lowest < 0:
        return ("HIGH RISK", f"Cash may run out. Arrange at least "
                f"{-surplus:,.0f} in funding before {low_date}.")
    if surplus < 0:
        return ("MEDIUM RISK", f"Balance may fall below the buffer on {low_date}. "
                f"Delay non-urgent payments or arrange {-surplus:,.0f}.")
    return ("LOW RISK", f"About {surplus:,.0f} stays above the buffer for "
            f"{FORECAST_DAYS} days and could go into short-term investments.")


# 5. REPORT
def plot(history, result):
    plt.figure(figsize=(11, 5))
    plt.plot(history["date"].tail(90), history["balance"].tail(90), label="Actual")
    plt.plot(result["date"], result["balance"], "--", label="Forecast")
    plt.axhline(MINIMUM_BUFFER, color="red", label="Minimum buffer")
    plt.title("AI-Based Treasury Management: Cash Position")
    plt.ylabel("Cash balance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("cash_forecast.png")
    plt.show()


def main():
    df = load_data(sys.argv[1] if len(sys.argv) > 1 else None)
    df["balance"] = OPENING_BALANCE + (df["inflow"] - df["outflow"]).cumsum()
    current = df["balance"].iloc[-1]

    error = evaluate(df)
    result = forecast(df, train_model(df), current)
    risk, advice = recommend(result)

    print("===== AI TREASURY REPORT =====")
    print(f"Current balance      : {current:,.0f}")
    print(f"Forecast end balance : {result['balance'].iloc[-1]:,.0f}")
    print(f"Lowest balance       : {result['balance'].min():,.0f}")
    print(f"Model daily error    : {error:,.0f} (mean absolute error)")
    print(f"Liquidity risk       : {risk}")
    print(f"Recommendation       : {advice}")

    result.round(2).to_csv("forecast.csv", index=False)
    plot(df, result)


if __name__ == "__main__":
    main()
