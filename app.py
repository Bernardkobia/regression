import json
import time
import warnings

import streamlit as st

st.set_page_config(page_title="Regression Model Lab", page_icon="📈", layout="wide")

# ---------- Friendly dependency check ----------
PIP_NAMES = {"sklearn": "scikit-learn"}
try:
    import numpy as np
    import pandas as pd
    import altair as alt
    from scipy import stats
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Lasso, LinearRegression, Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor, export_text
except ModuleNotFoundError as err:
    st.error(f"Missing package: **{PIP_NAMES.get(err.name, err.name)}**")
    st.code("pip install -r requirements.txt", language="bash")
    st.stop()

warnings.filterwarnings("ignore")  # e.g. Lasso convergence notices on tiny data

st.title("📈 Regression Model Lab")
st.caption(
    "Load data, compare nine regression models side by side, pick one, and predict y "
    "from x values you type in. Everything updates as you type."
)

MODEL_NAMES = [
    "Linear regression",
    "Polynomial regression",
    "Ridge regression",
    "Lasso regression",
    "Decision tree",
    "Random forest",
    "Gradient boosting",
    "K-nearest neighbours",
    "Support vector regression",
]
LINEAR_FAMILY = MODEL_NAMES[:4]
MODEL_BLURBS = {
    "Linear regression": "Ordinary least squares: the straight line with the smallest squared errors.",
    "Polynomial regression": "Least squares on x, x², x³ … so the fitted line can bend.",
    "Ridge regression": "A straight line with an L2 penalty that shrinks the slope toward 0.",
    "Lasso regression": "A straight line with an L1 penalty that can shrink the slope to exactly 0.",
    "Decision tree": "Splits x into intervals and predicts the mean y in each one (a step function).",
    "Random forest": "Averages many decision trees fitted on bootstrap samples, so it is less jumpy.",
    "Gradient boosting": "Adds small trees one after another, each fixing the errors left by the last.",
    "K-nearest neighbours": "Predicts the average y of the k training points nearest to x.",
    "Support vector regression": "Fits a curve that ignores errors smaller than ε and penalises larger ones.",
}
AUTO = "Auto (best cross-validated R²)"


# ---------- Helpers ----------
@st.cache_data
def make_sample_data(n, slope, intercept, noise, curve, seed):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 10, n)
    y = slope * x + intercept + curve * (x - 5) ** 2 + rng.normal(0, noise, n)
    return pd.DataFrame({"x": x, "y": y})


def clean_xy(frame):
    return frame[["x", "y"]].apply(pd.to_numeric, errors="coerce").dropna()


def parse_numbers(text):
    """Turn '1, 2.5 7\n10' into [1.0, 2.5, 7.0, 10.0]. Returns (values, bad_tokens)."""
    tokens = text.replace(",", " ").replace(";", " ").split()
    values, bad = [], []
    for t in tokens:
        try:
            values.append(float(t))
        except ValueError:
            bad.append(t)
    return np.array(values, dtype=float), bad


def line_equation(slope, intercept):
    sign = "+" if intercept >= 0 else "−"
    return f"y = {slope:.4f} · x {sign} {abs(intercept):.4f}"


def build_model(name, P, fit_intercept, seed, n_train):
    """Return an unfitted estimator for `name`."""
    if name == "Linear regression":
        return LinearRegression(fit_intercept=fit_intercept)
    if name == "Polynomial regression":
        return make_pipeline(
            PolynomialFeatures(P["poly_degree"], include_bias=False),
            LinearRegression(fit_intercept=fit_intercept),
        )
    if name == "Ridge regression":
        return Ridge(alpha=P["ridge_alpha"], fit_intercept=fit_intercept)
    if name == "Lasso regression":
        return Lasso(alpha=P["lasso_alpha"], fit_intercept=fit_intercept, max_iter=50_000)
    if name == "Decision tree":
        return DecisionTreeRegressor(
            max_depth=P["tree_depth"], min_samples_leaf=P["tree_leaf"], random_state=seed
        )
    if name == "Random forest":
        return RandomForestRegressor(
            n_estimators=P["rf_trees"], max_depth=P["rf_depth"], random_state=seed, n_jobs=-1
        )
    if name == "Gradient boosting":
        return GradientBoostingRegressor(
            n_estimators=P["gb_trees"],
            learning_rate=P["gb_lr"],
            max_depth=P["gb_depth"],
            random_state=seed,
        )
    if name == "K-nearest neighbours":
        return KNeighborsRegressor(n_neighbors=max(1, min(P["knn_k"], n_train)), weights=P["knn_weights"])
    if name == "Support vector regression":
        return make_pipeline(
            StandardScaler(), SVR(kernel=P["svr_kernel"], C=P["svr_C"], epsilon=P["svr_eps"])
        )
    raise ValueError(name)


def hyperparameters(name, P, fit_intercept, n):
    return {
        "Linear regression": {"fit_intercept": fit_intercept},
        "Polynomial regression": {"degree": P["poly_degree"], "fit_intercept": fit_intercept},
        "Ridge regression": {"alpha": P["ridge_alpha"], "fit_intercept": fit_intercept},
        "Lasso regression": {"alpha": P["lasso_alpha"], "fit_intercept": fit_intercept},
        "Decision tree": {"max_depth": P["tree_depth"], "min_samples_leaf": P["tree_leaf"]},
        "Random forest": {"n_estimators": P["rf_trees"], "max_depth": P["rf_depth"]},
        "Gradient boosting": {
            "n_estimators": P["gb_trees"],
            "learning_rate": P["gb_lr"],
            "max_depth": P["gb_depth"],
        },
        "K-nearest neighbours": {"k (used)": min(P["knn_k"], n), "weights": P["knn_weights"]},
        "Support vector regression": {"kernel": P["svr_kernel"], "C": P["svr_C"], "epsilon": P["svr_eps"]},
    }[name]


@st.cache_resource(max_entries=16, show_spinner="Training and cross-validating all models…")
def train_all(xs, ys, params_json, fit_intercept, folds, seed):
    """Fit every model on all the data and get out-of-fold (cross-validated) predictions."""
    P = json.loads(params_json)
    X = np.asarray(xs, dtype=float).reshape(-1, 1)
    y = np.asarray(ys, dtype=float)
    n = len(y)
    k = max(2, min(folds, n))
    cv = KFold(n_splits=k, shuffle=True, random_state=seed)
    smallest_fold_train = n - int(np.ceil(n / k))

    results = {}
    for name in MODEL_NAMES:
        rec = {"name": name}
        try:
            t0 = time.perf_counter()
            model = build_model(name, P, fit_intercept, seed, n).fit(X, y)
            rec["seconds"] = time.perf_counter() - t0
            train_pred = model.predict(X)
            oof = cross_val_predict(
                build_model(name, P, fit_intercept, seed, smallest_fold_train), X, y, cv=cv
            )
            rec.update(
                model=model,
                train_pred=train_pred,
                oof=oof,
                metrics={
                    "Train R²": r2_score(y, train_pred),
                    "Train RMSE": float(np.sqrt(mean_squared_error(y, train_pred))),
                    "CV R²": r2_score(y, oof),
                    "CV RMSE": float(np.sqrt(mean_squared_error(y, oof))),
                    "CV MAE": mean_absolute_error(y, oof),
                },
            )
            rec["metrics"]["Overfit gap"] = rec["metrics"]["Train R²"] - rec["metrics"]["CV R²"]
        except Exception as e:  # keep the app running if one model fails
            rec["error"] = str(e)
        results[name] = rec
    return results, k


def ols_summary(x, y, fit_intercept):
    """statsmodels-style OLS summary computed with numpy/scipy."""
    n = len(y)
    X = np.column_stack([np.ones(n), x]) if fit_intercept else x.reshape(-1, 1)
    p = X.shape[1]
    dof = n - p
    if dof <= 0:
        return None
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    sse = float(resid @ resid)
    s2 = sse / dof
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(np.diag(s2 * XtX_inv))
        t = beta / se
    pvals = 2 * stats.t.sf(np.abs(t), dof)
    tcrit = stats.t.ppf(0.975, dof)
    table = pd.DataFrame(
        {
            "coef": beta,
            "std err": se,
            "t": t,
            "P>|t|": pvals,
            "[0.025": beta - tcrit * se,
            "0.975]": beta + tcrit * se,
        },
        index=["Intercept", "x"] if fit_intercept else ["x"],
    )
    if fit_intercept:
        sst = float(np.sum((y - y.mean()) ** 2))
        df_model = p - 1
        r2 = 1 - sse / sst if sst else float("nan")
        adj = 1 - (1 - r2) * (n - 1) / dof
    else:  # uncentred, as statsmodels does without a constant
        sst = float(y @ y)
        df_model = p
        r2 = 1 - sse / sst if sst else float("nan")
        adj = 1 - (1 - r2) * n / dof
    with np.errstate(divide="ignore", invalid="ignore"):
        F = ((sst - sse) / df_model) / s2 if s2 else float("inf")
    pF = stats.f.sf(F, df_model, dof)
    loglik = -n / 2 * (np.log(2 * np.pi) + np.log(sse / n if sse else 1e-300) + 1)
    rows = [
        ("Observations", f"{n}"),
        ("Df residuals", f"{dof}"),
        ("Df model", f"{df_model}"),
        ("R-squared", f"{r2:.4f}"),
        ("Adj. R-squared", f"{adj:.4f}"),
        ("F-statistic", f"{F:.4f}"),
        ("Prob (F-statistic)", f"{pF:.4g}"),
        ("Residual std error", f"{np.sqrt(s2):.4f}"),
        ("Log-likelihood", f"{loglik:.4f}"),
        ("AIC", f"{2 * p - 2 * loglik:.4f}"),
        ("BIC", f"{p * np.log(n) - 2 * loglik:.4f}"),
        ("Durbin-Watson", f"{np.sum(np.diff(resid) ** 2) / sse:.4f}" if sse else "n/a"),
    ]
    if 3 <= n <= 5000 and sse:
        w, sp = stats.shapiro(resid)
        rows.append(("Shapiro-Wilk W (residuals)", f"{w:.4f}  (p = {sp:.4g})"))
    return {
        "table": table,
        "stats": pd.DataFrame(rows, columns=["Statistic", "Value"]),
        "XtX_inv": XtX_inv,
        "s2": s2,
        "tcrit": tcrit,
    }


def prediction_interval(summary, x0, fit_intercept, pred):
    """95% prediction interval for new x values from the OLS summary."""
    X0 = np.column_stack([np.ones(len(x0)), x0]) if fit_intercept else x0.reshape(-1, 1)
    se = np.sqrt(summary["s2"] * (1 + np.einsum("ij,jk,ik->i", X0, summary["XtX_inv"], X0)))
    return pred - summary["tcrit"] * se, pred + summary["tcrit"] * se


# ---------- 1. Data source ----------
st.sidebar.header("1. Data source")
source = st.sidebar.radio(
    "Where should the data come from?",
    ["Sample data", "Type values manually", "Upload CSV"],
)

if source == "Sample data":
    n_pts = st.sidebar.slider("Number of points", 10, 300, 80)
    true_slope = st.sidebar.slider("True slope", -10.0, 10.0, 2.5, 0.1)
    true_intercept = st.sidebar.slider("True intercept", -20.0, 20.0, 5.0, 0.5)
    curve = st.sidebar.slider(
        "Curvature (0 = straight line)", -2.0, 2.0, 0.4, 0.1,
        help="Adds a curve so you can see where non-linear models beat a straight line.",
    )
    noise = st.sidebar.slider("Noise level", 0.0, 10.0, 2.0, 0.1)
    data_seed = st.sidebar.number_input("Data seed", 0, 9999, 42, key="data_seed")
    df = make_sample_data(n_pts, true_slope, true_intercept, noise, curve, int(data_seed))

elif source == "Type values manually":
    st.subheader("Enter your training data")
    st.write("Edit the table below. Use the bottom row to add more rows.")
    starter = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "y": [2.1, 4.3, 6.2, 8.1, 10.4, 11.8, 14.5, 15.9],
        }
    )
    df = st.data_editor(starter, num_rows="dynamic", key="train_editor")

else:
    file = st.sidebar.file_uploader("Upload a CSV file", type="csv")
    if file is None:
        st.info("Upload a CSV file in the sidebar to continue.")
        st.stop()
    raw = pd.read_csv(file)
    numeric_cols = raw.select_dtypes(include="number").columns.tolist()
    if len(numeric_cols) < 2:
        st.error("The CSV needs at least two numeric columns.")
        st.stop()
    x_col = st.sidebar.selectbox("Feature (X)", numeric_cols, index=0)
    y_col = st.sidebar.selectbox("Target (Y)", numeric_cols, index=1)
    df = raw[[x_col, y_col]].rename(columns={x_col: "x", y_col: "y"})
    st.subheader("Uploaded data preview")
    st.dataframe(raw.head())

df = clean_xy(df)

# ---------- 2-4. Model choice, evaluation and tuning ----------
st.sidebar.header("2. Choose the model")
choice = st.sidebar.selectbox("Model used for predictions", [AUTO] + MODEL_NAMES)
fit_intercept = st.sidebar.checkbox(
    "Fit intercept", value=True, help="Applies to linear, polynomial, ridge and lasso."
)

st.sidebar.header("3. Evaluation")
folds = st.sidebar.slider("Cross-validation folds", 2, 10, 5)
model_seed = int(st.sidebar.number_input("Random state", 0, 9999, 42, key="model_seed"))

st.sidebar.header("4. Tune the models")
P = {}
with st.sidebar.expander("Polynomial regression"):
    P["poly_degree"] = st.slider("Degree", 2, 10, 2, key="poly_degree")
with st.sidebar.expander("Ridge regression"):
    P["ridge_alpha"] = st.select_slider(
        "Alpha (penalty)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], 1.0, key="ridge_alpha"
    )
with st.sidebar.expander("Lasso regression"):
    P["lasso_alpha"] = st.select_slider(
        "Alpha (penalty)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], 0.1, key="lasso_alpha"
    )
with st.sidebar.expander("Decision tree"):
    P["tree_depth"] = st.slider("Max depth", 1, 20, 4, key="tree_depth")
    P["tree_leaf"] = st.slider("Min samples per leaf", 1, 30, 3, key="tree_leaf")
with st.sidebar.expander("Random forest"):
    P["rf_trees"] = st.slider("Number of trees", 10, 500, 200, 10, key="rf_trees")
    P["rf_depth"] = st.slider("Max depth", 1, 20, 6, key="rf_depth")
with st.sidebar.expander("Gradient boosting"):
    P["gb_trees"] = st.slider("Number of stages", 10, 500, 150, 10, key="gb_trees")
    P["gb_lr"] = st.select_slider("Learning rate", [0.01, 0.05, 0.1, 0.2, 0.5], 0.1, key="gb_lr")
    P["gb_depth"] = st.slider("Max depth per tree", 1, 6, 2, key="gb_depth")
with st.sidebar.expander("K-nearest neighbours"):
    P["knn_k"] = st.slider("k (neighbours)", 1, 30, 5, key="knn_k")
    P["knn_weights"] = st.radio("Weights", ["uniform", "distance"], key="knn_weights")
with st.sidebar.expander("Support vector regression"):
    P["svr_kernel"] = st.selectbox("Kernel", ["rbf", "linear", "poly"], key="svr_kernel")
    P["svr_C"] = st.select_slider("C", [0.1, 1.0, 10.0, 100.0, 1000.0], 100.0, key="svr_C")
    P["svr_eps"] = st.select_slider("Epsilon", [0.01, 0.1, 0.5, 1.0, 2.0], 0.1, key="svr_eps")
params_json = json.dumps(P, sort_keys=True)

# Results are drawn near the top but filled in after the inputs below are read.
results_box = st.container()

# ---------- 5. Inputs typed directly on the page ----------
st.divider()
st.subheader("🔢 Enter your values")
left, right = st.columns(2, gap="large")

with left:
    st.markdown("**Predict y from x**")
    st.caption("Type x values here; predictions appear in the results above.")
    x_ref = df["x"] if len(df) else pd.Series([0.0, 10.0])
    ref_min, ref_max = float(x_ref.min()), float(x_ref.max())

    mode = st.radio(
        "How do you want to enter x?",
        ["One value", "Type or paste a list", "Edit a table", "Range"],
        horizontal=True,
    )
    new_x = np.array([])
    if mode == "One value":
        value = st.number_input(
            "x value", value=float(round(x_ref.mean(), 2)), step=0.1, format="%.4f", key="single_x"
        )
        new_x = np.array([value])
    elif mode == "Type or paste a list":
        text = st.text_area(
            "x values (separate with commas, spaces or new lines)", "1, 2.5, 7", height=110, key="list_x"
        )
        new_x, bad = parse_numbers(text)
        if bad:
            st.error(f"These entries are not numbers and were skipped: {', '.join(bad)}")
    elif mode == "Edit a table":
        x_table = st.data_editor(
            pd.DataFrame({"x": [1.0, 2.5, 7.0]}),
            num_rows="dynamic",
            column_config={"x": st.column_config.NumberColumn("x", format="%.4f")},
            key="table_x",
        )
        new_x = pd.to_numeric(x_table["x"], errors="coerce").dropna().to_numpy(dtype=float)
    else:
        r1, r2c, r3 = st.columns(3)
        start = r1.number_input("Start", value=ref_min, key="range_start")
        stop = r2c.number_input("Stop", value=ref_max, key="range_stop")
        steps = r3.number_input("Points", 2, 500, 10, key="range_steps")
        new_x = np.linspace(start, stop, int(steps))

with right:
    st.markdown("**Add new (x, y) points to retrain every model**")
    st.caption("Each complete row joins the training data and all models are refitted. Clear the table to undo.")
    added_raw = st.data_editor(
        pd.DataFrame({"x": pd.Series(dtype=float), "y": pd.Series(dtype=float)}),
        num_rows="dynamic",
        column_config={
            "x": st.column_config.NumberColumn("x", format="%.4f"),
            "y": st.column_config.NumberColumn("y (observed)", format="%.4f"),
        },
        key="added_points",
    )
    added = clean_xy(added_raw)
    if len(added):
        st.success(f"{len(added)} new point(s) added to the training data.")

# ---------- 6. Train every model ----------
train = pd.concat([df, added], ignore_index=True)
if len(train) < 3:
    results_box.warning("Please provide at least 3 valid (x, y) rows so the models can be cross-validated.")
    st.stop()
if train["x"].nunique() < 2:
    results_box.warning("The X values are all the same, so no model can be fitted.")
    st.stop()

x = train["x"].to_numpy(dtype=float)
y = train["y"].to_numpy(dtype=float)
results, k_used = train_all(tuple(x), tuple(y), params_json, fit_intercept, folds, model_seed)
ok = {n: r for n, r in results.items() if "error" not in r}
if not ok:
    results_box.error("No model could be trained on this data.")
    st.stop()

best_name = max(ok, key=lambda n: ok[n]["metrics"]["CV R²"])
selected = best_name if choice == AUTO or choice not in ok else choice
sel = ok[selected]

# Same model on the original data only, to show how much the new points moved it
base = None
if len(added) and len(df) >= 3 and df["x"].nunique() >= 2:
    base_results, _ = train_all(
        tuple(df["x"]), tuple(df["y"]), params_json, fit_intercept, folds, model_seed
    )
    if "error" not in base_results[selected]:
        base = base_results[selected]

ols = ols_summary(x, y, fit_intercept)
x_min, x_max = float(x.min()), float(x.max())

pred_df = None
if new_x.size:
    preds = sel["model"].predict(new_x.reshape(-1, 1))
    pred_df = pd.DataFrame({"x": new_x, "predicted y": preds})
    if selected == "Linear regression" and ols is not None:
        lo_pi, hi_pi = prediction_interval(ols, new_x, fit_intercept, preds)
        pred_df["95% PI low"], pred_df["95% PI high"] = lo_pi, hi_pi

# ---------- 7. Results (top of page) ----------
with results_box:
    # --- Comparison of all models ---
    st.subheader("Model comparison")
    st.caption(
        f"Every model was fitted on all {len(train)} points and scored with {k_used}-fold "
        "cross-validation (CV): each point is predicted by a model that never saw it. "
        "Pick models by CV scores; a large overfit gap means the model memorises the data."
    )
    rows = []
    for name in MODEL_NAMES:
        r = results[name]
        if "error" in r:
            rows.append({"Model": name, "Note": f"failed: {r['error'][:60]}"})
            continue
        note = []
        if name == best_name:
            note.append("🏆 best CV R²")
        if name == selected:
            note.append("✅ selected")
        rows.append({"Model": name, **r["metrics"], "Fit time (s)": r["seconds"], "Note": " · ".join(note)})
    comp = pd.DataFrame(rows).sort_values("CV R²", ascending=False, na_position="last")
    comp.insert(0, "Rank", range(1, len(comp) + 1))
    num_fmt = {c: st.column_config.NumberColumn(format="%.4f") for c in comp.columns if c not in ("Rank", "Model", "Note")}
    st.dataframe(comp, hide_index=True, column_config=num_fmt)

    cmp_chart_df = comp.dropna(subset=["CV R²"]).assign(
        Selected=lambda d: np.where(d["Model"] == selected, "Selected", "Other")
    )
    lo_r2 = max(-1.0, min(0.0, float(cmp_chart_df["CV R²"].min())))
    st.altair_chart(
        alt.Chart(cmp_chart_df)
        .mark_bar()
        .encode(
            x=alt.X("CV R²:Q", scale=alt.Scale(domain=[lo_r2, 1], clamp=True), title="Cross-validated R²"),
            y=alt.Y("Model:N", sort="-x", title=None),
            color=alt.Color(
                "Selected:N",
                scale=alt.Scale(domain=["Selected", "Other"], range=["#d62728", "#9ecae1"]),
                legend=None,
            ),
            tooltip=["Model", alt.Tooltip("CV R²:Q", format=".4f"), alt.Tooltip("CV RMSE:Q", format=".4f")],
        )
        .properties(height=260)
    )
    st.download_button(
        "Download comparison (CSV)", comp.to_csv(index=False).encode("utf-8"), "model_comparison.csv", "text/csv"
    )

    # --- Selected model ---
    st.divider()
    how = "chosen automatically (best CV R²)" if choice == AUTO else "your choice"
    st.subheader(f"Selected model: {selected}")
    st.caption(f"{MODEL_BLURBS[selected]} — {how}.")

    def delta(key):
        if base is None:
            return None
        return f"{sel['metrics'][key] - base['metrics'][key]:+.4f}"

    m = sel["metrics"]
    c = st.columns(5)
    c[0].metric("Train R²", f"{m['Train R²']:.4f}", delta("Train R²"))
    c[1].metric("CV R²", f"{m['CV R²']:.4f}", delta("CV R²"))
    c[2].metric("CV RMSE", f"{m['CV RMSE']:.4f}", delta("CV RMSE"), delta_color="inverse")
    c[3].metric("CV MAE", f"{m['CV MAE']:.4f}", delta("CV MAE"), delta_color="inverse")
    c[4].metric("Training points", len(train), f"+{len(added)}" if len(added) else None)
    if base is not None:
        st.caption(f"Arrows compare with the same model before your {len(added)} new point(s).")

    st.markdown("#### Your predictions")
    if pred_df is None:
        st.info("Enter at least one x value below to see a prediction.")
    else:
        p = st.columns(3)
        if len(pred_df) == 1:
            p[0].metric("Your x", f"{new_x[0]:.4f}")
            p[1].metric("Predicted y", f"{pred_df['predicted y'].iloc[0]:.4f}")
            if "95% PI low" in pred_df:
                p[2].metric(
                    "95% prediction interval",
                    f"{pred_df['95% PI low'].iloc[0]:.2f} to {pred_df['95% PI high'].iloc[0]:.2f}",
                )
            else:
                p[2].metric("Typical error (± CV RMSE)", f"{m['CV RMSE']:.4f}")
        else:
            p[0].metric("x values entered", len(pred_df))
            p[1].metric("Mean predicted y", f"{pred_df['predicted y'].mean():.4f}")
            p[2].metric(
                "Predicted y range",
                f"{pred_df['predicted y'].min():.2f} to {pred_df['predicted y'].max():.2f}",
            )
            st.dataframe(pred_df, hide_index=True)

        if (new_x < x_min).any() or (new_x > x_max).any():
            st.warning(
                f"Some inputs are outside the training range ({x_min:.2f} to {x_max:.2f}). "
                "Predictions there are extrapolations; tree, forest, boosting and KNN models "
                "just repeat the nearest edge value there."
            )

        with st.expander("Compare: what every model predicts for your x values"):
            all_preds = pd.DataFrame({"x": new_x})
            for name, r in ok.items():
                all_preds[name] = r["model"].predict(new_x.reshape(-1, 1))
            st.dataframe(all_preds, hide_index=True)
            st.download_button(
                "Download all-model predictions (CSV)",
                all_preds.to_csv(index=False).encode("utf-8"),
                "predictions_all_models.csv",
                "text/csv",
            )
        st.download_button(
            "Download predictions (CSV)", pred_df.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv"
        )

# ---------- 8. Summary of every model ----------
st.divider()
st.subheader("📋 Model summaries")
st.caption("One tab per model: its settings, scores, model-specific details and residuals.")

tabs = st.tabs(MODEL_NAMES)
for tab, name in zip(tabs, MODEL_NAMES):
    with tab:
        r = results[name]
        st.markdown(f"**{name}** — {MODEL_BLURBS[name]}")
        if "error" in r:
            st.error(f"This model could not be trained: {r['error']}")
            continue
        model, mt = r["model"], r["metrics"]

        mc = st.columns(5)
        mc[0].metric("Train R²", f"{mt['Train R²']:.4f}")
        mc[1].metric("CV R²", f"{mt['CV R²']:.4f}")
        mc[2].metric("CV RMSE", f"{mt['CV RMSE']:.4f}")
        mc[3].metric("CV MAE", f"{mt['CV MAE']:.4f}")
        mc[4].metric("Overfit gap", f"{mt['Overfit gap']:.4f}")

        d1, d2 = st.columns([1, 1.4], gap="large")
        with d1:
            st.markdown("**Hyperparameters**")
            hp = hyperparameters(name, P, fit_intercept, len(train))
            st.dataframe(
                pd.DataFrame({"Setting": list(hp), "Value": [str(v) for v in hp.values()]}), hide_index=True
            )

            st.markdown("**Model details**")
            if name == "Linear regression":
                st.write(f"**Equation:** {line_equation(float(model.coef_[0]), float(model.intercept_))}")
            elif name == "Polynomial regression":
                lr = model.named_steps["linearregression"]
                sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
                terms = [f"{lr.intercept_:.4f}"] + [
                    f"{b:+.4f}·x{str(i + 1).translate(sup) if i else ''}" for i, b in enumerate(lr.coef_)
                ]
                st.write("**Equation:** y = " + " ".join(terms))
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Term": ["Intercept"] + [f"x^{i + 1}" for i in range(len(lr.coef_))],
                            "Coefficient": [lr.intercept_] + list(lr.coef_),
                        }
                    ),
                    hide_index=True,
                )
            elif name in ("Ridge regression", "Lasso regression"):
                slope_k, int_k = float(np.ravel(model.coef_)[0]), float(model.intercept_)
                ols_slope = float(LinearRegression(fit_intercept=fit_intercept).fit(x.reshape(-1, 1), y).coef_[0])
                st.write(f"**Equation:** {line_equation(slope_k, int_k)}")
                st.write(f"OLS slope for comparison: {ols_slope:.4f}")
                if ols_slope:
                    st.write(f"Shrinkage of the slope: {100 * (1 - abs(slope_k) / abs(ols_slope)):.2f}%")
                if name == "Lasso regression" and slope_k == 0:
                    st.warning("Lasso shrank the slope to exactly 0: the penalty is too strong for this data.")
            elif name == "Decision tree":
                st.write(f"Depth reached: **{model.get_depth()}** · Leaves: **{model.get_n_leaves()}**")
                rules = export_text(model, feature_names=["x"], decimals=3).splitlines()
                st.code("\n".join(rules[:60]) + ("\n… (truncated)" if len(rules) > 60 else ""), language="text")
            elif name == "Random forest":
                depths = [e.get_depth() for e in model.estimators_]
                leaves = [e.get_n_leaves() for e in model.estimators_]
                st.write(
                    f"Trees: **{len(model.estimators_)}** · Mean depth: **{np.mean(depths):.1f}** · "
                    f"Mean leaves per tree: **{np.mean(leaves):.1f}**"
                )
            elif name == "Gradient boosting":
                st.write(
                    f"Stages fitted: **{model.n_estimators_}** · Final training loss (MSE): "
                    f"**{model.train_score_[-1]:.4f}**"
                )
                loss = pd.DataFrame({"Stage": np.arange(1, len(model.train_score_) + 1), "Training loss": model.train_score_})
                st.altair_chart(
                    alt.Chart(loss).mark_line().encode(x="Stage:Q", y="Training loss:Q").properties(height=160)
                )
            elif name == "K-nearest neighbours":
                st.write(
                    f"Each prediction averages the **{model.n_neighbors}** nearest training points "
                    f"({model.weights} weights)."
                )
            elif name == "Support vector regression":
                svr, sc = model.named_steps["svr"], model.named_steps["standardscaler"]
                n_sv = len(svr.support_)
                st.write(
                    f"Support vectors: **{n_sv}** of {len(train)} points ({100 * n_sv / len(train):.1f}%) — "
                    "points on or outside the ε-tube."
                )
                if svr.kernel == "linear":
                    s = float(svr.coef_[0][0]) / sc.scale_[0]
                    b = float(svr.intercept_[0]) - float(svr.coef_[0][0]) * sc.mean_[0] / sc.scale_[0]
                    st.write(f"**Equation:** {line_equation(s, b)}")

        with d2:
            if name == "Linear regression":
                st.markdown("**OLS regression results**")
                if ols is None:
                    st.info("Need more points than coefficients to compute standard errors.")
                else:
                    st.dataframe(
                        ols["table"].style.format(
                            {"coef": "{:.4f}", "std err": "{:.4f}", "t": "{:.3f}", "P>|t|": "{:.4g}",
                             "[0.025": "{:.4f}", "0.975]": "{:.4f}"}
                        )
                    )
                    st.dataframe(ols["stats"], hide_index=True)
            st.markdown("**Residuals vs fitted**")
            res_df = pd.DataFrame({"Fitted": r["train_pred"], "Residual": y - r["train_pred"]})
            st.altair_chart(
                (
                    alt.Chart(res_df).mark_circle(size=45, opacity=0.7).encode(
                        x="Fitted:Q", y="Residual:Q", tooltip=["Fitted", "Residual"]
                    )
                    + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeDash=[4, 4]).encode(y="y:Q")
                ).properties(height=220)
            )

# ---------- 9. Chart ----------
st.divider()
st.subheader("Visualisation")
show_all = st.checkbox("Show every model's fitted curve", value=False)

lo = min(x_min, new_x.min()) if new_x.size else x_min
hi = max(x_max, new_x.max()) if new_x.size else x_max
grid = np.linspace(lo, hi, 400)
curves = []
for name, r in ok.items():
    if show_all or name == selected:
        curves.append(pd.DataFrame({"x": grid, "y": r["model"].predict(grid.reshape(-1, 1)), "Model": name}))
curve_df = pd.concat(curves, ignore_index=True)

chart = alt.Chart(df).mark_circle(size=55, opacity=0.6, color="#1f77b4").encode(
    x=alt.X("x:Q", title="x"), y=alt.Y("y:Q", title="y"), tooltip=["x", "y"]
)
if show_all:
    chart += alt.Chart(curve_df).mark_line(strokeWidth=2).encode(
        x="x:Q", y="y:Q", color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")), tooltip=["Model"]
    )
else:
    chart += alt.Chart(curve_df).mark_line(color="red", strokeWidth=2.5).encode(x="x:Q", y="y:Q")
if len(added):
    chart += alt.Chart(added).mark_square(size=110, color="orange").encode(x="x:Q", y="y:Q", tooltip=["x", "y"])
if pred_df is not None:
    chart += alt.Chart(pred_df).mark_point(shape="diamond", size=180, filled=True, color="green").encode(
        x="x:Q", y="predicted y:Q", tooltip=["x", "predicted y"]
    )

st.altair_chart(chart.interactive())
st.caption(
    f"Blue: original data · Orange: your added points · "
    f"{'Coloured lines: each model' if show_all else 'Red: ' + selected} · Green: your predictions"
)

with st.expander("View training data used for the fit"):
    st.dataframe(train)
