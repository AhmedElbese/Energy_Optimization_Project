import cvxpy as cp
import sys
import os
import importlib

# file path to the data loader module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
data_loader = importlib.import_module("1_data_loader")

# data loading
data = data_loader.load_energy_data()
p = data['p']
x_min = data['x_min']
x_max = data['x_max']
E_total = data['E_total']

# 2. consumption variable
x = cp.Variable(len(p))

# 3. (Concave Minimization)
objective = cp.Minimize(p @ cp.sqrt(x))

# 4. constraints
constraints = [
    x >= x_min,
    x <= x_max,
    cp.sum(x) == E_total
]

# 5. problem definition and check convexity
prob = cp.Problem(objective, constraints)

print("Is DCP (Convex)?:", prob.is_dcp())

try:
    prob.solve()
except cp.error.DCPError as e:
    print("DCPError:", e)