# Task 1

import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("Nat_Gas.csv")

# Convert to datetime
df['Dates'] = pd.to_datetime(df['Dates'])

# Sort data
df = df.sort_values('Dates')

# Set index for interpolation
df = df.set_index('Dates')

# Create a daily date range (for smooth estimation)
date_range = pd.date_range(start=df.index.min(), 
                           end=df.index.max() + pd.DateOffset(years=1), 
                           freq='D')

# Reindex and interpolate
df = df.reindex(date_range)
df['Prices'] = df['Prices'].interpolate(method='linear')

# Function to estimate price
def estimate_price(input_date):
    input_date = pd.to_datetime(input_date)
    
    # If date is outside range, use nearest available
    if input_date not in df.index:
        return float(df['Prices'].iloc[(df.index - input_date).abs().argmin()])
    
    return float(df.loc[input_date, 'Prices'])

# Example test
if __name__ == "__main__":
    print(estimate_price("2023-06-15"))  # past
    print(estimate_price("2025-01-10"))  # future