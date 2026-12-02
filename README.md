# ⚡ Energy Consumption Optimization & Convexity Analysis

## 📌 Project Overview
This project analyzes and optimizes hourly electricity consumption for a household/small building over a 24-hour cycle using **Convex Optimization** (`CVXPY`). By leveraging dynamic hourly electricity pricing ($p_t$), the model shifts non-essential heavy loads from peak-price hours to off-peak hours while satisfying essential minimum loads, maximum meter capacity, and total daily energy requirements.

Additionally, the project demonstrates the mathematical and computational impact of **Convexity** across three stages:
1. **Stage 1 (Original Convex Model):** Linear cost minimization.
2. **Stage 2 (Non-Convex Model):** Introducing concave discount pricing ($p_t \sqrt{x_t}$) that violates Disciplined Convex Programming (DCP) rules.
3. **Stage 3 (Restoring Convexity):** Recovering convexity using a **Convex Piecewise Linear (PWL)** tiered pricing approximation.

---

## 📂 Project Structure

```text
Energy_Optimization_Project/
│
├── data/
│   └── energy_dataset.csv               # 24-hour real dataset (Time, Consumption_kWh, Price)
│
├── src/
│   ├── 1_data_loader.py                 # Member 1: Data loading, EDA & constraints setup
│   ├── 2_convex_model.py                # Member 2: Stage 1 - Baseline Convex Model
│   ├── 3_non_convex_model.py            # Member 3: Stage 2 - Non-Convex Model & DCPError
│   ├── 4_restored_convex_model.py       # Member 4: Stage 3 - Restored Convexity (PWL)
│   └── 5_visualizations.py              # Member 5: Matplotlib/Seaborn plots & comparisons
│
├── outputs/
│   └── energy_optimization_results.png  # Generated comparison charts
│
├── docs/
│   ├── Energy_Optimization_Report.docx  # Member 6: Final MS Word Report
│   └── Energy_Presentation.pptx         # Member 6: Final PowerPoint Presentation
│
├── main.py                              # Master script to run all stages sequentially
├── requirements.txt                     # Required Python libraries
└── README.md                            # Project documentation & team roles
```

---

## 👥 Team Roles & Responsibilities (6 Members)

### 👤 Member 1: Data & Problem Formulation Lead
* **File:** `src/1_data_loader.py`
* **Tasks:**
  * Load and inspect `data/energy_dataset.csv` using `pandas`.
  * Compute descriptive statistics (min/max hourly load, peak hours, baseline daily consumption `56.51 kWh`, and baseline daily cost `$12.29`).
  * Define model parameters and constraints ($x_{\min} = 0.4\text{ kWh}$, $x_{\max} = 4.0\text{ kWh}$, $E_{\text{total}} = 56.51\text{ kWh}$).
  * Write the **Introduction** and **Dataset Description** sections in the final report.

### 👤 Member 2: Stage 1 — Baseline Convex Optimization
* **File:** `src/2_convex_model.py`
* **Tasks:**
  * Formulate and solve the linear objective function: $\min \sum_{t=0}^{23} p_t x_t$ using `CVXPY`.
  * Provide **handwritten/mathematical proof** that the objective function (linear) and constraints (polyhedron) are convex.
  * Verify convexity programmatically via `problem.is_dcp() == True` and calculate total cost savings (~30% reduction to `$8.60`).

### 👤 Member 3: Stage 2 — Non-Convex Modeling
* **File:** `src/3_non_convex_model.py`
* **Tasks:**
  * Modify the objective function to introduce non-linear concave pricing: $\min \sum_{t=0}^{23} p_t \sqrt{x_t}$.
  * Provide **mathematical justification** proving why minimizing a concave function ($g''(x) = -\frac{1}{4}x^{-3/2} < 0$) violates convexity.
  * Capture console proof showing `problem.is_dcp() == False` and the resulting `DCPError` in `CVXPY`.

### 👤 Member 4: Stage 3 — Restoring Convexity
* **File:** `src/4_restored_convex_model.py`
* **Tasks:**
  * Restore convexity by replacing the non-linear term with a **Convex Piecewise Linear (PWL)** tiered pricing function: $h(x_t) = \max(x_t, 1.5x_t - 0.75, 2.2x_t - 2.5)$.
  * Prove mathematically why the pointwise maximum of affine functions preserves convexity.
  * Verify `problem.is_dcp() == True` and solve for the new optimal load schedule (`$11.23`).

### 👤 Member 5: Data Visualization & Insights
* **File:** `src/5_visualizations.py`
* **Tasks:**
  * Use `Matplotlib` / `Seaborn` to generate 3 clear, labeled plots saved in `outputs/`:
    1. **Cost vs. Consumption:** Comparing Convex, Non-Convex, and Restored PWL curves.
    2. **Hourly Load Shifting:** Comparing original consumption vs. optimized load profiles against hourly prices.
    3. **Total Daily Cost Comparison:** Bar chart comparing baseline and optimized costs.
  * Write detailed explanations and insights beneath each figure in the report.

### 👤 Member 6: Report Compilation & Presentation Lead
* **Files:** `docs/Energy_Optimization_Report.docx` & `docs/Energy_Presentation.pptx`
* **Tasks:**
  * Integrate code outputs, mathematical proofs (Members 2–4), dataset summaries (Member 1), and charts (Member 5) into a cohesive **MS Word Report** and **PowerPoint Presentation** (per project guidelines, submission must not be raw code only).
  * Write the **Conclusion & Key Takeaways** section and coordinate final presentation rehearsal.

---

## 🛠️ Setup & Installation

1. **Install required libraries:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run Task 1 (Data Loader):**
   ```bash
   python src/1_data_loader.py
   ```
