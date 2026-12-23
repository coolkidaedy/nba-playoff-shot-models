import json

import matplotlib
import numpy as np
import pandas as pd

from scripts.forecast_pivot import R, SAVE

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#14354e"
TEAL = "#00786d"
ORANGE = "#be521e"


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(SAVE / f"{name}.{ext}", bbox_inches="tight", dpi=170)
    plt.close(fig)


def comparison():
    data = pd.read_csv(SAVE / "intervals.csv").query("reference == 'ols'")
    models = ["forest","boosting","pcr","ridge","lasso","stage_nested","pooled","pooled_tensor"]
    labels = ["Random forest","Boosting","PCR","Ridge","Lasso","Two weights","Pooled ridge","Pooled ridge + timing"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    for ax, split, title, color in zip(axes, ["validation","test"],
                                      ["Validation · 684 forecasts","Reused test · 272 forecasts"], [TEAL,NAVY]):
        d = data.query("split == @split").set_index("model").loc[models]
        ax.axvline(0, color="#889999", linewidth=1)
        ax.errorbar(d.gain, range(len(d)), xerr=[d.gain-d.lower,d.upper-d.gain],
                    color=color, fmt="o", capsize=3)
        ax.set(yticks=range(len(d)), yticklabels=labels, xlim=(-.23,.32), xlabel="MAE reduction (percentage points)")
        ax.set_title(title, loc="left", color=color)
        ax.grid(axis="x", alpha=.15)
    fig.suptitle("Improvement over full OLS with 95% series bootstrap intervals", color=NAVY)
    save(fig,"model_comparison")


def selection():
    f = pd.read_csv(SAVE / "frequency.csv", index_col=0).sort_index()
    labels = f.index.str.replace("rs_opponent_offensive_", "Offense · ").str.replace(
        "rs_defending_defensive_", "Allowed · ").str.replace("history_", "Series · ").str.replace(
        "opponent_", "Shooting team ").str.replace("_share","").str.replace("_"," ")
    labels = [label.replace("rs Shooting team ", "Offense · ").replace("rs defending ", "Defense · ")
              .replace("series to date Shooting team efg", "Series · eFG")
              .replace("Shooting team facing elimination", "Offense facing elimination")
              .replace("Shooting team ", "Latest · ").replace("above break three", "above-break 3")
              for label in labels]
    fig, ax = plt.subplots(figsize=(7.4,10.6), layout="constrained")
    a = f[R].values
    ax.imshow(a, cmap="BuGn", vmin=0, vmax=5, aspect="auto")
    ax.set(yticks=range(len(f)), yticklabels=labels, xticks=range(5),
           xticklabels=["Restricted","Other paint","Midrange","Corner 3","Above arc 3"])
    ax.xaxis.tick_top()
    ax.tick_params(labelsize=9, length=0)
    for (i,j), val in np.ndenumerate(a):
        ax.text(j,i,str(val),ha="center",va="center",fontsize=9,color="white" if val>=4 else NAVY)
    ax.set_title("Lasso selection by target region · number of folds out of five", pad=14, color=NAVY)
    save(fig,"lasso_selection")


def timing():
    audit = json.loads((SAVE / "representations.json").read_text())
    fig, axes = plt.subplots(1,2,figsize=(9,3.3),layout="constrained")
    for a in audit[2:]:
        final = a["year"] == 2023
        w = np.array(a["axis"])
        for ax, values, start in zip(axes,[w,w[1:]*w[:-1]],[1,2]):
            ax.plot(range(start,5),values,"o-",lw=2 if final else 1,alpha=1 if final else .45,
                    color=ORANGE if final else TEAL)
    for ax, title, start in zip(axes,["Learned time weights","Product for consecutive games"],[1,2]):
        ax.axhline(0,color=NAVY,lw=.8)
        ax.set(xticks=range(start,5),xlabel="Game number" if start==1 else "Game being forecast")
        ax.set_title(title,color=NAVY)
    fig.suptitle("Teal shows five training windows. Orange shows the final development fit.",fontsize=11)
    save(fig,"timing")


if __name__ == "__main__":
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False})
    comparison()
    selection()
    timing()
