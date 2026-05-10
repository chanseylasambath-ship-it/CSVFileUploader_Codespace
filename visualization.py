import numpy as np
from matplotlib import pyplot as plt

from sklearn.datasets import make_hastie_10_2
from sklearn.metrics import accuracy_score, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

# -----------------------------
# 1. Generate sample dataset
# -----------------------------
X, y = make_hastie_10_2(n_samples=800, random_state=42)

# -----------------------------
# 2. Define model + scoring
# -----------------------------
clf = DecisionTreeClassifier(random_state=42)

scoring = {
    "accuracy": make_scorer(accuracy_score),
    "neg_gini": make_scorer(lambda y_true, y_pred: -clf.cost_complexity_pruning_path(X, y)["ccp_alphas"][0])
}

param_grid = {"min_samples_split": np.arange(2, 400, 20)}

# -----------------------------
# 3. Run GridSearchCV
# -----------------------------
grid = GridSearchCV(
    clf,
    param_grid=param_grid,
    scoring=scoring,
    refit="accuracy",
    return_train_score=True,
)

grid.fit(X, y)
results = grid.cv_results_

# -----------------------------
# 4. Plotting
# -----------------------------
plt.figure(figsize=(13, 13))
plt.title("GridSearchCV evaluating using multiple scorers simultaneously", fontsize=16)

plt.xlabel("paramgram_sample_split")
plt.ylabel("Score")

ax = plt.gca()
ax.set_xlim(0, 402)
ax.set_ylim(0.73, 1)

# Convert MaskedArray to numpy array
X_axis = np.array(results["param_min_samples_split"].data, dtype=float)

for scorer, color in zip(sorted(scoring), ["g", "k"]):
    for sample, style in (("train", "--"), ("test", "-")):
        sample_score_mean = results[f"mean_{sample}_{scorer}"]
        sample_score_std = results[f"std_{sample}_{scorer}"]

        ax.fill_between(
            X_axis,
            sample_score_mean - sample_score_std,
            sample_score_mean + sample_score_std,
            alpha=0.1 if sample == "test" else 0,
            color=color,
        )

        ax.plot(
            X_axis,
            sample_score_mean,
            style,
            color=color,
            alpha=1 if sample == "test" else 0.7,
            label=f"{scorer} ({sample})",
        )

    best_index = np.nonzero(results[f"rank_test_{scorer}"] == 1)[0][0]
    best_score = results[f"mean_test_{scorer}"][best_index]

    ax.plot(
        [X_axis[best_index]] * 2,
        [0, best_score],
        linestyle="-.",
        color=color,
        marker="x",
        markeredgewidth=3,
        ms=8,
    )

    ax.annotate(f"{best_score:.2f}", (X_axis[best_index], best_score + 0.005))

plt.legend(loc="best")
plt.grid(False)
plt.savefig("figure.png", dpi=450)
print("Saved figure.png")
