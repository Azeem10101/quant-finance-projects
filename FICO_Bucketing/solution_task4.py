# Task 4: FICO Bucketing

import pandas as pd
import numpy as np

# LOAD DATA
df = pd.read_csv("Task 3 and 4_Loan_Data.csv")

# SORT BY FICO
df = df.sort_values('fico_score').reset_index(drop=True)

# CREATE INITIAL BUCKETS
def create_initial_buckets(df, num_buckets):
    df['bucket'] = pd.qcut(df.index, q=num_buckets, labels=False)
    return df

# CALCULATE PD PER BUCKET
def calculate_pd(df):
    summary = df.groupby('bucket').agg({
        'default': ['count', 'sum']
    })
    
    summary.columns = ['total', 'defaults']
    summary['PD'] = summary['defaults'] / summary['total']
    
    return summary

# ASSIGN RATINGS BASED ON PD
def assign_ratings(df, summary):
    
    # Sort buckets by PD
    summary = summary.sort_values('PD')
    
    # Assign ratings
    summary['rating'] = range(1, len(summary) + 1)
    
    # Map ratings back
    rating_map = summary['rating'].to_dict()
    df['rating'] = df['bucket'].map(rating_map)
    
    return df, summary

# MAIN FUNCTION
def fico_bucketing(df, num_buckets=5):
    
    df = create_initial_buckets(df, num_buckets)
    summary = calculate_pd(df)
    df, summary = assign_ratings(df, summary)
    
    return df, summary

# RUN
df, summary = fico_bucketing(df, num_buckets=5)

print("FICO Bucket Summary:")
print(summary)