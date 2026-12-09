import streamlit as st

st.set_page_config(page_title="Simple Regression", page_icon="📈", layout="wide")

# ---------- Friendly dependency check ----------
try:
    import numpy as np
    import pandas as pd
    import altair as alt
except ModuleNotFoundError as err:
    st.error(f"Missing package: **{err.name}**")
    st.code("pip install streamlit pandas numpy altair", language="bash")
    st.stop()

st.title("📈 Simple Linear Regression")
st.caption(
    "Choose your data, type in x values to predict y, and add new (x, y) points "
    "to retrain the model. Results update as you type."
)


# ---------- Helpers ----------
@st.cache_data
def make_sample_data(n, slope, intercept, noise, seed):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 10, n)
    y = slope * x + intercept + rng.normal(0, noise, n)
    return pd.DataFrame({"x": x, "y": y})


def fit_line(x, y, fit_intercept=True):
    """Least-squares straight line. Returns slope, intercept."""
    if fit_intercept:
        A = np.column_stack([x, np.ones_like(x)])
        (slope, intercept), *_ = np.linalg.lstsq(A, y, rcond=None)
    else:
        sxx = np.sum(x * x)
        slope = float(np.sum(x * y) / sxx) if sxx else 0.0
        intercept = 0.0
    return float(slope), float(intercept)


def evaluate(x, y, slope, intercept):
    """R² and RMSE of a line on (x, y)."""
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    rmse = float(np.sqrt(ss_res / len(y)))
    return r2, rmse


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


def clean_xy(frame):
    return frame[["x", "y"]].apply(pd.to_numeric, errors="coerce").dropna()


# ---------- 1. Data source ----------
st.sidebar.header("1. Data source")
source = st.sidebar.radio(
    "Where should the data come from?",
    ["Sample data", "Type values manually", "Upload CSV"],
)

df = None

if source == "Sample data":
    n = st.sidebar.slider("Number of points", 10, 200, 50)
    true_slope = st.sidebar.slider("True slope", -10.0, 10.0, 2.5, 0.1)
    true_intercept = st.sidebar.slider("True intercept", -20.0, 20.0, 5.0, 0.5)
    noise = st.sidebar.slider("Noise level", 0.0, 10.0, 2.0, 0.1)
    seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
    df = make_sample_data(n, true_slope, true_intercept, noise, int(seed))

elif source == "Type values manually":
    st.subheader("Enter your training data")
    st.write("Edit the table below. Use the bottom row to add more rows.")
    starter = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.1, 4.3, 6.2, 8.1, 10.4]}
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

st.sidebar.header("2. Model settings")
fit_intercept = st.sidebar.checkbox("Fit intercept", value=True)

# The results panel is drawn here (near the top) but filled in after the
# inputs below are read, so it always reflects what you have just typed.
results_box = st.container()

# ---------- 2. Inputs typed directly on the page ----------
st.divider()
st.subheader("🔢 Enter your values")
left, right = st.columns(2, gap="large")

# --- 2a. x values to predict ---
with left:
    st.markdown("**Predict y from x**")
    st.caption("Type x values here; the predictions show in Model results above.")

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
            "x value",
            value=float(round(x_ref.mean(), 2)),
            step=0.1,
            format="%.4f",
            key="single_x",
        )
        new_x = np.array([value])

    elif mode == "Type or paste a list":
        text = st.text_area(
            "x values (separate with commas, spaces or new lines)",
            "1, 2.5, 7",
            height=110,
            key="list_x",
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

    else:  # Range
        r1, r2c, r3 = st.columns(3)
        start = r1.number_input("Start", value=ref_min, key="range_start")
        stop = r2c.number_input("Stop", value=ref_max, key="range_stop")
        steps = r3.number_input("Points", 2, 500, 10, key="range_steps")
        new_x = np.linspace(start, stop, int(steps))

# --- 2b. new (x, y) observations that retrain the model ---
with right:
    st.markdown("**Add new (x, y) points to retrain the model**")
    st.caption(
        "Each complete row is added to the training data and the model is refitted, "
        "so slope, intercept, R² and RMSE change. Clear the table to undo."
    )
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

# ---------- 3. Fit the model ----------
train = pd.concat([df, added], ignore_index=True)

if len(train) < 2:
    results_box.warning("Please provide at least 2 valid (x, y) rows.")
    st.stop()
if train["x"].nunique() < 2:
    results_box.warning("The X values are all the same, so a line cannot be fitted.")
    st.stop()

x = train["x"].to_numpy(dtype=float)
y = train["y"].to_numpy(dtype=float)
slope, intercept = fit_line(x, y, fit_intercept)
r2, rmse = evaluate(x, y, slope, intercept)

# Model on the original data only, to show how much your new points moved it
base = None
if len(added) and len(df) >= 2 and df["x"].nunique() >= 2:
    bx, by = df["x"].to_numpy(dtype=float), df["y"].to_numpy(dtype=float)
    b_slope, b_int = fit_line(bx, by, fit_intercept)
    b_r2, b_rmse = evaluate(bx, by, b_slope, b_int)
    base = dict(slope=b_slope, intercept=b_int, r2=b_r2, rmse=b_rmse)


def delta(key, now):
    if base is None:
        return None
    d = now - base[key]
    return f"{d:+.4f}"


x_min, x_max = float(x.min()), float(x.max())
pred_df = None
if new_x.size > 0:
    pred_df = pd.DataFrame({"x": new_x, "predicted y": slope * new_x + intercept})

# ---------- 4. Model results (updates with every input) ----------
with results_box:
    st.subheader("Model results")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Slope", f"{slope:.4f}", delta("slope", slope))
    c2.metric("Intercept", f"{intercept:.4f}", delta("intercept", intercept))
    c3.metric("R²", f"{r2:.4f}", delta("r2", r2))
    c4.metric("RMSE", f"{rmse:.4f}", delta("rmse", rmse), delta_color="inverse")
    c5.metric("Training points", len(train), f"+{len(added)}" if len(added) else None)

    sign = "+" if intercept >= 0 else "-"
    st.write(f"**Equation:** y = {slope:.4f} · x {sign} {abs(intercept):.4f}")
    if base is not None:
        st.caption(
            f"Arrows compare with the model before your {len(added)} new point(s) "
            f"(slope {base['slope']:.4f}, intercept {base['intercept']:.4f})."
        )

    st.markdown("#### Your predictions")
    if pred_df is None:
        st.info("Enter at least one x value below to see a prediction.")
    else:
        p1, p2, p3 = st.columns(3)
        if len(pred_df) == 1:
            p1.metric("Your x", f"{new_x[0]:.4f}")
            p2.metric("Predicted y", f"{pred_df['predicted y'].iloc[0]:.4f}")
            p3.metric("Typical error (± RMSE)", f"{rmse:.4f}")
        else:
            p1.metric("x values entered", len(pred_df))
            p2.metric("Mean predicted y", f"{pred_df['predicted y'].mean():.4f}")
            p3.metric(
                "Predicted y range",
                f"{pred_df['predicted y'].min():.2f} to {pred_df['predicted y'].max():.2f}",
            )
            st.dataframe(pred_df, hide_index=True)

        if (new_x < x_min).any() or (new_x > x_max).any():
            st.warning(
                f"Some inputs are outside the training range ({x_min:.2f} to {x_max:.2f}). "
                "Predictions there are extrapolations and may be unreliable."
            )
        st.download_button(
            "Download predictions (CSV)",
            pred_df.to_csv(index=False).encode("utf-8"),
            "predictions.csv",
            "text/csv",
        )

# ---------- 5. Chart ----------
st.divider()
st.subheader("Visualisation")
lo = min(x_min, new_x.min()) if new_x.size else x_min
hi = max(x_max, new_x.max()) if new_x.size else x_max
line_df = pd.DataFrame({"x": [lo, hi]})
line_df["y"] = slope * line_df["x"] + intercept

chart = (
    alt.Chart(df)
    .mark_circle(size=60, opacity=0.7, color="#1f77b4")
    .encode(x=alt.X("x:Q", title="x"), y=alt.Y("y:Q", title="y"), tooltip=["x", "y"])
) + (
    alt.Chart(line_df).mark_line(color="red", strokeWidth=2).encode(x="x:Q", y="y:Q")
)

if base is not None:
    old_line = pd.DataFrame({"x": [lo, hi]})
    old_line["y"] = base["slope"] * old_line["x"] + base["intercept"]
    chart += (
        alt.Chart(old_line)
        .mark_line(color="gray", strokeDash=[6, 4])
        .encode(x="x:Q", y="y:Q")
    )

if len(added):
    chart += (
        alt.Chart(added)
        .mark_square(size=110, color="orange")
        .encode(x="x:Q", y="y:Q", tooltip=["x", "y"])
    )

if pred_df is not None:
    chart += (
        alt.Chart(pred_df)
        .mark_point(shape="diamond", size=180, filled=True, color="green")
        .encode(x="x:Q", y="predicted y:Q", tooltip=["x", "predicted y"])
    )

st.altair_chart(chart.interactive())
st.caption(
    "Blue: original data · Orange: your added points · Red: current regression line · "
    "Grey dashed: line before your points · Green: your predictions"
)

with st.expander("View training data used for the fit"):
    st.dataframe(train)
