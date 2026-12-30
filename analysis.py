"""Run once: prints every table and saves every figure for the report."""
import os
import matplotlib
matplotlib.use("Agg")
from model import load_data, train
from plots import all_plots, confusion_plot

raw = __import__("pandas").read_csv("titanic.csv")
df = load_data()
print("Shape:", raw.shape, "| duplicates:", raw.duplicated().sum())
print(df.dtypes, df.describe().round(2), df.isnull().sum(), sep="\n\n")
print(df.groupby("Sex").Survived.mean(), df.groupby("Pclass").Survived.mean())
print("Median age:", df.Age.median(), "| median fare:", df.Fare.median())
_, metrics, cm, scores = train(df)
print(metrics, cm, scores.to_string(index=False), sep="\n")
os.makedirs("figures", exist_ok=True)
figs = all_plots(df) | {"confusion_matrix": confusion_plot(cm)}
for name, fig in figs.items():
    fig.savefig(f"figures/{name}.png", dpi=150)
