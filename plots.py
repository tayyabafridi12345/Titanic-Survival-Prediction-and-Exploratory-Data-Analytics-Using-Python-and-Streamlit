import matplotlib.pyplot as plt
import seaborn as sns


def _fig(draw, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    draw(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def all_plots(df):
    return {
        "age": _fig(lambda a: sns.histplot(df, x="Age", bins=30, kde=True, ax=a), "Age distribution"),
        "fare": _fig(lambda a: sns.histplot(df, x="Fare", bins=40, ax=a), "Fare distribution"),
        "gender": _fig(lambda a: sns.barplot(df, x="Sex", y="Survived", errorbar=None, ax=a), "Survival rate by gender"),
        "class": _fig(lambda a: sns.barplot(df, x="Pclass", y="Survived", errorbar=None, ax=a), "Survival rate by class"),
        "corr": _fig(lambda a: sns.heatmap(df.corr(numeric_only=True).drop(index="PassengerId", columns="PassengerId"),
                                           annot=True, fmt=".2f", cmap="vlag", center=0, ax=a), "Correlation"),
    }


def confusion_plot(cm):
    def draw(a):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=a,
                    xticklabels=["Died", "Survived"], yticklabels=["Died", "Survived"])
        a.set_xlabel("Predicted")
        a.set_ylabel("Actual")
    return _fig(draw, "Confusion matrix")
