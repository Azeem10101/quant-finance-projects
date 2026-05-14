# Task 2: Price a commodity storage contract

import pandas as pd

# TASK 1: PRICE ESTIMATION MODEL

# Load dataset
df = pd.read_csv("Nat_Gas.csv")

# Convert to datetime
df['Dates'] = pd.to_datetime(df['Dates'])

# Sort data
df = df.sort_values('Dates')

# Set index
df = df.set_index('Dates')

# Create daily date range (extend 1 year for extrapolation)
date_range = pd.date_range(
    start=df.index.min(),
    end=df.index.max() + pd.DateOffset(years=1),
    freq='D'
)

# Reindex and interpolate prices
df = df.reindex(date_range)
df['Prices'] = df['Prices'].interpolate(method='linear')


# Function to estimate price at any date
def estimate_price(input_date):
    input_date = pd.to_datetime(input_date)
    
    if input_date not in df.index:
        return float(df['Prices'].iloc[(df.index - input_date).abs().argmin()])
    
    return float(df.loc[input_date, 'Prices'])


# TASK 2: CONTRACT PRICING MODEL

def price_storage_contract(
    injection_dates,
    withdrawal_dates,
    injection_rate,
    withdrawal_rate,
    max_volume,
    storage_cost_per_day
):
    
    inventory = 0
    total_value = 0
    
    # Convert to datetime
    injection_dates = pd.to_datetime(injection_dates)
    withdrawal_dates = pd.to_datetime(withdrawal_dates)
    
    # Combine all relevant dates
    all_dates = sorted(list(injection_dates) + list(withdrawal_dates))
    
    for date in all_dates:
        price = estimate_price(date)
        
        # Injection (buy gas)
        if date in injection_dates:
            volume = min(injection_rate, max_volume - inventory)
            total_value -= volume * price
            inventory += volume
        
        # Withdrawal (sell gas)
        elif date in withdrawal_dates:
            volume = min(withdrawal_rate, inventory)
            total_value += volume * price
            inventory -= volume
    
    # Storage cost
    total_days = (max(all_dates) - min(all_dates)).days
    total_value -= total_days * storage_cost_per_day
    
    return total_value


# TEST CASE
if __name__ == "__main__":
    
    contract_value = price_storage_contract(
        injection_dates=["2024-05-01", "2024-06-01"],
        withdrawal_dates=["2024-12-01", "2025-01-01"],
        injection_rate=100000,
        withdrawal_rate=100000,
        max_volume=200000,
        storage_cost_per_day=1000
    )
    
    print("Contract Value:", contract_value)