"""Part C, Task 5: three chart functions. Each returns a matplotlib Figure and never saves a file."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities, as bars starting at 0."""
    t = _closed(tickets)
    means = t[t["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    slowest = means.idxmax()
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#c0392b" if c == slowest else "#95a5a6" for c in means.index]
    ax.bar(means.index, means.values, color=colors)
    for i, v in enumerate(means.values):
        ax.text(i, v + 0.3, "%.1f" % v, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f hours on average, vs %.1f in %s"
                 % (slowest, means.max(), means.min(), means.idxmin()))
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours for closed tickets."""
    h = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(h, bins=40, color="#2980b9", edgecolor="white")
    ax.axvline(h.median(), color="#c0392b", linestyle="--", linewidth=1)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Right-skewed: median %.1f h, mean %.1f h, longest %.0f h" % (h.median(), h.mean(), h.max()))
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of outputs/subscriber_features.csv."""
    corr = features.select_dtypes(include="number").corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=6,
                        color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    churn = corr["churned"].drop("churned").dropna()
    top = churn.abs().idxmax()
    ax.set_title("%s correlates most with churn (r = %.2f)" % (top, churn[top]))
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    tk = pd.read_csv("data/clean/tickets.csv")
    for f in (chart_city_bar(tk), chart_resolution_hist(tk),
              chart_corr_heatmap(pd.read_csv("outputs/subscriber_features.csv"))):
        print(f.axes[0].get_title())
        plt.close(f)
