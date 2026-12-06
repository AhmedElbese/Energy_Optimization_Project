# -*- coding: utf-8 -*-
"""2_convex_model.ipynb

Import Libraries
"""

import os
import numpy as np
import pandas as pd
import cvxpy as cp
import importlib.util

"""Load Data Loader and Dataset"""

src_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(src_dir)

loader_path = os.path.join(src_dir, "1_data_loader.py")
dataset_path = os.path.join(project_dir, "data", "energy_dataset.csv")

# Load the data loader module
spec = importlib.util.spec_from_file_location("data_loader", loader_path)
data_loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data_loader)

# Load the energy dataset
data = data_loader.load_energy_data(dataset_path)

print("p:", data['p'])
print("x_orig:", data['x_orig'])
print("x_min:", data['x_min'])
print("x_max:", data['x_max'])
print("E_total:", data['E_total'])
print("baseline_cost:", data['baseline_cost'])

"""Extract Parameters"""

p = data['p']
x_orig = data['x_orig']
hours = data['hours']

x_min = data['x_min']
x_max = data['x_max']

E_total = data['E_total']
baseline_cost = data['baseline_cost']

print("Energy Dataset Information")

print("Number of Hours:", len(hours))
print("Total Energy Consumption:", E_total, "kWh")
print("Baseline Electricity Cost: $", baseline_cost)

print("Minimum Hourly Consumption:", np.min(x_orig), "kWh")
print("Maximum Hourly Consumption:", np.max(x_orig), "kWh")

print("Minimum Hourly Price:", np.min(p))
print("Maximum Hourly Price:", np.max(p))

"""Optimization Model"""

x = cp.Variable(len(hours))
objective = cp.Minimize(p @ x)
constraints = [
    x >= x_min,
    x <= x_max,
    cp.sum(x) == E_total
]

problem = cp.Problem(objective, constraints)

print("DCP:", problem.is_dcp())
print("Objective convex:", objective.expr.is_convex())

"""Model Solution and Results"""

problem.solve()

print("Status:", problem.status)
print("Optimized Cost: $", problem.value)
print("Optimized Consumption:")

print(x.value)

savings = baseline_cost - problem.value

savings_percentage = (savings / baseline_cost) * 100

print("Optimization Results")

print("Original Cost: ", baseline_cost)

print("Optimized Cost: ", problem.value)

print("Money Saved: ", savings)

print("Savings Percentage:", savings_percentage, "%")

print("Is Minimum Constraint Satisfied:", np.all(x.value >= x_min - 1e-5))

print("Is Maximum Constraint Satisfied:", np.all(x.value <= x_max + 1e-5))

print("Is Total Energy Constraint Satisfied:", np.isclose(np.sum(x.value), E_total))