import pandas as pd
import numpy as np
import os

def load_energy_data(filepath='data/energy_dataset.csv'):
    """
    Loads the 24-hour energy consumption dataset, computes summary statistics,
    and returns parameters & constraints for the optimization models.
    """
    if not os.path.exists(filepath):
        # Fallback if script is run directly from inside the src/ folder
        filepath = os.path.join('..', filepath)
        
    df = pd.read_csv(filepath)
    
    # Extract arrays
    p = df['Price'].values                      # Hourly electricity prices ($/kWh)
    x_orig = df['Consumption_kWh'].values       # Baseline hourly consumption (kWh)
    hours = np.arange(len(df))                  # 0 to 23 hours
    
    # Define model constraints based on dataset bounds
    x_min = 0.4                                 # Minimum essential load per hour (kWh)
    x_max = 4.0                                 # Maximum hourly meter capacity (kWh)
    E_total = float(np.sum(x_orig))             # Total required daily energy (56.51 kWh)
    baseline_cost = float(np.sum(p * x_orig))   # Baseline daily cost ($12.29)
    
    return {
        'df': df,
        'p': p,
        'x_orig': x_orig,
        'hours': hours,
        'x_min': x_min,
        'x_max': x_max,
        'E_total': E_total,
        'baseline_cost': baseline_cost
    }

if __name__ == "__main__":
    data = load_energy_data()
    print("=== Task 1: Dataset Summary & Problem Formulation ===")
    print(f"Total Hours: {len(data['df'])}")
    print(f"Min Hourly Consumption in Data: {data['x_orig'].min():.4f} kWh (Constraint x_min = {data['x_min']} kWh)")
    print(f"Max Hourly Consumption in Data: {data['x_orig'].max():.4f} kWh (Constraint x_max = {data['x_max']} kWh)")
    print(f"Total Daily Consumption (E_total): {data['E_total']:.4f} kWh")
    print(f"Baseline Daily Electricity Cost: ${data['baseline_cost']:.4f}")
    print("\nDescriptive Statistics:")
    print(data['df'].describe())
