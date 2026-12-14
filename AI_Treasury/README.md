# AI-Based Treasury Management

Forecasts 30 days of cash flow with a Random Forest, rates liquidity risk and suggests an action.

## Run
    pip install -r requirements.txt
    python ai_treasury_management.py               # artificial sample data
    python ai_treasury_management.py mydata.csv    # columns: date,inflow,outflow

## Output
Console report, forecast.csv and cash_forecast.png.

Set OPENING_BALANCE and MINIMUM_BUFFER in the code to match your data.
Recommendations are a demonstration, not financial advice.
