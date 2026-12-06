import os
import sys
import importlib
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import ConvexHull
sns.set_theme(style="whitegrid")

src_dir=os.path.dirname(os.path.abspath(__file__))
project_dir=os.path.dirname(src_dir)
sys.path.insert(0,src_dir)
loader=importlib.import_module("1_data_loader")
data=loader.load_energy_data(
    os.path.join(project_dir,"data","energy_dataset.csv")
)
p=data["p"]
x_orig=data["x_orig"]
hours=data["hours"]
x_min=data["x_min"]
x_max=data["x_max"]
E_total=data["E_total"]
baseline_cost=data["baseline_cost"]
out_dir=os.path.join(project_dir,"outputs")
os.makedirs(out_dir,exist_ok=True)

x1=cp.Variable(len(p))
problem1=cp.Problem(
    cp.Minimize(p @ x1),
    [
        x1>=x_min,
        x1<=x_max,
        cp.sum(x1)==E_total
    ]
)
problem1.solve()

x3=cp.Variable(len(p))
h=cp.maximum(
    x3,
    1.5*x3-0.75,
    2.2*x3-2.5
)
problem3=cp.Problem(
    cp.Minimize(p @ h),
    [
        x3>=x_min,
        x3<=x_max,
        cp.sum(x3)==E_total
    ]
)
problem3.solve()

if problem1.status not in ["optimal","optimal_inaccurate"]:
    raise ValueError("Convex model did not solve successfully")
if problem3.status not in ['optimal',"optimal_inaccurate"]:
    raise ValueError("PWL model did not solve successfully")

xs=np.linspace(x_min,x_max,100)
pwl=np.maximum.reduce([
    xs,
    1.5*xs-0.75,
    2.2*xs-2.5
])
plt.figure(figsize=(8,5))
plt.plot(xs,xs,label="Convex: x")
plt.plot(xs,np.sqrt(xs),label="Concave: sqrt(x)")
plt.plot(xs,pwl,label="Restored Convex (PWL)")
plt.scatter(x_orig,x_orig,color="C0",s=15)
plt.scatter(x_orig,np.sqrt(x_orig),color="C1",s=15)
pwl_points=np.maximum.reduce([x_orig,1.5*x_orig-0.75,2.2*x_orig-2.5])
plt.scatter(x_orig,pwl_points,color="C2",s=15,label="PWL Dataset Points")
plt.xlabel("Consumption (kWh)")
plt.ylabel("Cost Function Value")
plt.title("Cost VS Consumption")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(out_dir,"plot1_cost_vs_consumption.png"),dpi=300)
plt.close()

fig ,(axis1,axis2)=plt.subplots(2,1,figsize=(10,7),sharex=True)
axis1.plot(hours,x_orig,marker="o",label="Original")
axis1.plot(hours,x1.value,marker="s",label="Convex Optimization")
axis1.plot(hours,x3.value,marker="^",label="Restored PWL")
axis1.set_ylabel("Consumption (kWh)")
axis1.set_title("Hourly Load Shifting")
axis1.legend()
axis2.plot(hours,p,color="red",marker="o")
axis2.set_xlabel("Hours")
axis2.set_ylabel("Price ($/kWh)")
axis2.set_xticks(hours)
plt.tight_layout()
plt.savefig(os.path.join(out_dir,"plot2_hourly_load_shifting.png"),dpi=300)
plt.close()

names=["Original\n(linear)","Optimized\n(linear)","Original\n(tiered)","Optimized\n(tiered)"]
costs=[
    baseline_cost,
    problem1.value,
    float(p @ pwl_points),
    problem3.value
]
plt.figure(figsize=(8,5))
bars=plt.bar(names,costs)
plt.ylabel("Total Daily Cost ($)")
plt.title("Total Daily Cost Comparison")
for bar,cost in zip(bars,costs):
    plt.text(
        bar.get_x() + bar.get_width() /2,
        bar.get_height(),
        f"${cost:.2f}",
        ha="center",
        va="bottom"
    )
plt.tight_layout()
plt.savefig(os.path.join(out_dir,"plot3_total_cost_comparison.png"),dpi=300)
plt.close()

slope=(np.sqrt(x_max)-np.sqrt(x_min))/(x_max - x_min)
envelope=np.sqrt(x_min)+slope*(xs-x_min)
plt.figure(figsize=(8,5))
plt.plot(xs,np.sqrt(xs),label="Original sqrt(x)")
plt.plot(xs,envelope,label="Convex Envelope")
plt.scatter(
    x_orig,
    np.sqrt(x_orig),
    label="Dataset Points"
)
points=np.column_stack((x_orig,np.sqrt(x_orig)))
hull=ConvexHull(points)
for side in hull.simplices:
    plt.plot(points[side,0],points[side,1],"k:")
plt.xlabel("Consumption (kWh)")
plt.ylabel("Function Value")
plt.title("Convex Hull and Convex Envelope of sqrt(x)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(out_dir,"plot4_convex_envelope.png"),dpi=300)
plt.close()

dataset_points=np.column_stack((x_orig,p))
dataset_hull=ConvexHull(dataset_points)
hull_points=dataset_points[dataset_hull.vertices]
hull_points=np.vstack([hull_points,hull_points[0]])
plt.figure(figsize=(8,5))
plt.scatter(x_orig,p,label="Original Dataset")
plt.plot(hull_points[:,0],hull_points[:,1],label="Convex Hull")
plt.fill(hull_points[:,0],hull_points[:,1],alpha=0.15,color="red")
plt.xlabel("Energy Consumption (kWh)")
plt.ylabel("Electricity Price ($/kWh)")
plt.title("Convex Hull of the Original Energy Dataset")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(out_dir,"plot5_dataset_convex_hull.png"),dpi=300)
plt.close()

print("Figures saved successfully")
print("Baseline Cost:",round(baseline_cost,2))
print("Convex Cost:",round(problem1.value,2))
print("Restored PWL Cost:",round(problem3.value,2))
print("Convex Envelope slope:",round(slope,4))
print("Dataset Hull Area:",round(dataset_hull.volume,4))
