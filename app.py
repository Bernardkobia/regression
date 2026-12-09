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
st.caption("Choose your data, train the model, then type in x values to get predictions.")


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

# ---------- Clean data ----------
df = df.apply(pd.to_numeric, errors="coerce").dropna()
if len(df) < 2:
    st.warning("Please provide at least 2 valid (x, y) rows.")
    st.stop()
if df["x"].nunique() < 2:
    st.warning("The X values are all the same, so a line cannot be fitted.")
    st.stop()

# ---------- 2. Train model ----------
st.sidebar.header("2. Model settings")
fit_intercept = st.sidebar.checkbox("Fit intercept", value=True)

x = df["x"].to_numpy(dtype=float)
y = df["y"].to_numpy(dtype=float)
slope, intercept = fit_line(x, y, fit_intercept)
y_hat = slope * x + intercept

ss_res = float(np.sum((y - y_hat) ** 2))
ss_tot = float(np.sum((y - y.mean()) ** 2))
r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
rmse = float(np.sqrt(ss_res / len(y)))

st.subheader("Model results")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Slope", f"{slope:.4f}")
c2.metric("Intercept", f"{intercept:.4f}")
c3.metric("R²", f"{r2:.4f}")
c4.metric("RMSE", f"{rmse:.4f}")
sign = "+" if intercept >= 0 else "-"
st.write(f"**Equation:** y = {slope:.4f} · x {sign} {abs(intercept):.4f}")

# ---------- 3. Enter x values directly on the page ----------
st.divider()
st.subheader("🔢 Enter x values to predict y")

x_min, x_max = float(x.min()), float(x.max())
new_x = np.array([])

mode = st.radio(
    "How do you want to enter x?",
    ["One value", "Type or paste a list", "Edit a table", "Range"],
    horizontal=True,
)

if mode == "One value":
    col_in, col_out = st.columns([1, 1])
    with col_in:
        value = st.number_input(
            "x value",
            value=float(round(x.mean(), 2)),
            step=0.1,
            format="%.4f",
            key="single_x",
        )
    new_x = np.array([value])
    with col_out:
        st.metric("Predicted y", f"{slope * value + intercept:.4f}")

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
    if new_x.size == 0:
        st.info("Type at least one number above.")

elif mode == "Edit a table":
    st.caption("Click a cell to change it; use the bottom row to add more x values.")
    x_table = st.data_editor(
        pd.DataFrame({"x": [1.0, 2.5, 7.0]}),
        num_rows="dynamic",
        column_config={"x": st.column_config.NumberColumn("x", format="%.4f")},
        key="table_x",
    )
    new_x = pd.to_numeric(x_table["x"], errors="coerce").dropna().to_numpy(dtype=float)
    if new_x.size == 0:
        st.info("Add at least one x value to the table.")

else:  # Range
    r1, r2c, r3 = st.columns(3)
    start = r1.number_input("Start", value=x_min, key="range_start")
    stop = r2c.number_input("Stop", value=x_max, key="range_stop")
    steps = r3.number_input("Number of points", 2, 500, 10, key="range_steps")
    new_x = np.linspace(start, stop, int(steps))

pred_df = None
if new_x.size > 0:
    pred_df = pd.DataFrame({"x": new_x, "predicted y": slope * new_x + intercept})

    if mode != "One value":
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

# ---------- Chart ----------
st.divider()
st.subheader("Visualisation")
lo = min(x_min, new_x.min()) if new_x.size else x_min
hi = max(x_max, new_x.max()) if new_x.size else x_max
line_df = pd.DataFrame({"x": [lo, hi]})
line_df["y"] = slope * line_df["x"] + intercept

points = (
    alt.Chart(df)
    .mark_circle(size=60, opacity=0.7, color="#1f77b4")
    .encode(x=alt.X("x:Q", title="x"), y=alt.Y("y:Q", title="y"), tooltip=["x", "y"])
)
line = (
    alt.Chart(line_df)
    .mark_line(color="red", strokeWidth=2)
    .encode(x="x:Q", y="y:Q")
)
chart = points + line

if pred_df is not None:
    pred_points = (
        alt.Chart(pred_df)
        .mark_point(shape="diamond", size=180, filled=True, color="green")
        .encode(x="x:Q", y="predicted y:Q", tooltip=["x", "predicted y"])
    )
    chart = chart + pred_points

st.altair_chart(chart.interactive())
st.caption("Blue: data · Red: regression line · Green: your predictions")

with st.expander("View training data"):
    st.dataframe(df)
