"""RailWear dashboard (Synthetic data). Run:  streamlit run app.py
Reads Synthetic Wheel Wear.csv from the same folder and re-runs the notebook's modeling
steps on first load (cached afterwards).
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_PATH = Path(__file__).parent / "Synthetic Wheel Wear.csv"
TARGET = "target_remaining_life_km"
FEATURES = [
    "cumulative_distance_km", "coach_type", "route_profile", "axle_load_t",
    "braking_intensity", "flange_thickness_mm", "flange_height_mm",
    "tread_diameter_mm", "hollow_wear_mm",
]
CATEGORICAL = ["coach_type", "route_profile"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
# Every record at or below ~22 mm has 0 km remaining, so ~22 mm is the modeled limit.
FLANGE_LIMIT_MM = 22.0

st.set_page_config(page_title="RailWear Dashboard", layout="wide")


@st.cache_data(show_spinner="Training models on the CSV (same setup as the notebook)...")
def load_and_train(file_signature):
    """Re-runs the notebook's modeling steps on Synthetic Wheel Wear.csv.
    file_signature only makes the cache refresh when the CSV changes."""
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBRegressor

    df = pd.read_csv(DATA_PATH)
    raw_dates = df["inspection_date"].astype(str).str.strip()
    parsed = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    if parsed.isna().any():  # fall back for other date styles (dd-mm-yyyy, with times, ...)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fallback = pd.to_datetime(raw_dates, format="mixed", dayfirst=True, errors="coerce")
        parsed = parsed.fillna(fallback)
    bad_dates = raw_dates[parsed.isna()].unique()[:5].tolist()
    df["inspection_date"] = parsed
    X, y, groups = df[FEATURES], df[TARGET], df["wheel_id"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    groups_train = groups.iloc[train_idx]

    def prep():
        return ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("numeric", "passthrough", NUMERIC),
        ])

    dummy = Pipeline([("preprocess", prep()), ("model", DummyRegressor(strategy="median"))])
    rf = Pipeline([("preprocess", prep()), ("model", RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, max_features=0.9, random_state=42, n_jobs=-1))])
    xgb = Pipeline([("preprocess", prep()), ("model", XGBRegressor(
        objective="reg:squarederror", tree_method="hist", n_jobs=4,
        random_state=42, verbosity=0))])
    grid = {
        "model__n_estimators": [200, 400], "model__max_depth": [2, 3],
        "model__learning_rate": [0.03, 0.07], "model__min_child_weight": [3, 8],
        "model__subsample": [0.85], "model__colsample_bytree": [0.9],
        "model__reg_lambda": [1.0],
    }
    search = GridSearchCV(xgb, grid, scoring="neg_mean_absolute_error",
                          cv=GroupKFold(n_splits=3), n_jobs=1, refit=True)
    dummy.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    search.fit(X_train, y_train, groups=groups_train)
    best = search.best_estimator_

    out = df.copy()
    out["split"] = "train"
    out.loc[out.index[test_idx], "split"] = "test"
    out["pred_dummy"] = np.clip(dummy.predict(X), 0, None)
    out["pred_rf"] = np.clip(rf.predict(X), 0, None)
    out["pred_xgb"] = np.clip(best.predict(X), 0, None)

    test = out[out.split == "test"]
    rows = []
    for name, col in [("Median dummy", "pred_dummy"), ("Random Forest", "pred_rf"),
                      ("Tuned XGBoost", "pred_xgb")]:
        a, p = test[TARGET], test[col]
        pos = a > 0
        rows.append({
            "model": name,
            "MAE_km": mean_absolute_error(a, p),
            "RMSE_km": float(np.sqrt(mean_squared_error(a, p))),
            "R2": r2_score(a, p),
            "MAE_km_records_above_zero": mean_absolute_error(a[pos], p[pos]),
            "records_above_zero": int(pos.sum()),
            "records_total": int(len(a)),
        })
    metrics = pd.DataFrame(rows)

    importance = (pd.DataFrame({
        "feature": best.named_steps["preprocess"].get_feature_names_out(),
        "importance": best.named_steps["model"].feature_importances_})
        .sort_values("importance", ascending=False).reset_index(drop=True))

    rf_mae, xgb_mae = rows[1]["MAE_km"], rows[2]["MAE_km"]
    meta = {
        "xgb_vs_rf_mae_reduction_pct": float((rf_mae - xgb_mae) / rf_mae * 100),
        "train_wheels": int(groups.iloc[train_idx].nunique()),
        "test_wheels": int(groups.iloc[test_idx].nunique()),
        "bad_dates": bad_dates,
        "n_rows": int(len(df)),
    }
    return out, metrics, importance, meta


if not DATA_PATH.exists():
    st.error("Place synthetic_wheel_wear.csv in the same folder as app.py.")
    st.stop()

stat = DATA_PATH.stat()
df, metrics, importance, meta = load_and_train((stat.st_mtime_ns, stat.st_size))
if meta["bad_dates"]:
    st.error(
        "Some inspection_date values in synthetic_wheel_wear.csv could not be read as dates. "
        f"Examples: {meta['bad_dates']}. Check that the repo's CSV is the original file "
        f"(this copy has {meta['n_rows']:,} rows; the original has 3,600).")
    st.stop()
df["past_limit"] = df[TARGET] == 0

st.title("RailWear: Railway Wheel Wear Dashboard")
st.warning(
    "All data is **synthetic**. Labels come from invented wear rules, and the model "
    "scores show fit to those labels, not real-world accuracy or maintenance guidance."
)

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
coach = st.sidebar.multiselect("Coach type", sorted(df.coach_type.unique()),
                               default=sorted(df.coach_type.unique()))
route = st.sidebar.multiselect("Route profile", sorted(df.route_profile.unique()),
                               default=sorted(df.route_profile.unique()))
test_only = st.sidebar.checkbox(
    "Unseen test wheels only", value=True,
    help="Predictions for training wheels are in-sample, so they look better than "
         "they should. Keep this on for an honest view.")

view = df[df.coach_type.isin(coach) & df.route_profile.isin(route)]
if test_only:
    view = view[view.split == "test"]
if view.empty:
    st.info("No wheels match these filters.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(
    ["Fleet overview", "Wheel explorer", "Model performance", "Maintenance watchlist"])

# ---------- Tab 1: Fleet overview ----------
with tab1:
    last = view.sort_values("inspection_number").groupby("wheel_id").tail(1)
    first_cross = (view[view.past_limit].groupby("wheel_id").inspection_number.min())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Wheels", f"{view.wheel_id.nunique():,}")
    c2.metric("Inspections", f"{len(view):,}")
    c3.metric("Past limit by final inspection", f"{last.past_limit.mean() * 100:.0f}%")
    c4.metric("Median inspection # when limit first crossed",
              f"{first_cross.median():.0f}" if len(first_cross) else "n/a")

    by_insp = (view.groupby(["inspection_number", "coach_type"]).past_limit.mean()
               .mul(100).reset_index())
    fig = px.line(by_insp, x="inspection_number", y="past_limit", color="coach_type",
                  markers=True,
                  labels={"inspection_number": "Inspection number",
                          "past_limit": "% of wheels past limit", "coach_type": "Coach type"},
                  title="Share of wheels past the modeled limit, by inspection number")
    st.plotly_chart(fig, width="stretch")

    fig = px.histogram(view, x="flange_thickness_mm", nbins=40,
                       labels={"flange_thickness_mm": "Flange thickness (mm)"},
                       title="Flange thickness across all inspections")
    fig.add_vline(x=FLANGE_LIMIT_MM, line_dash="dash", line_color="red",
                  annotation_text=f"modeled limit ~{FLANGE_LIMIT_MM:.0f} mm")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Every wheel crosses the limit within the 12 inspections, and values below 0 mm are "
        "simulator artefacts: the simulation keeps wearing wheels past the limit with no "
        "reprofiling or replacement, which a real fleet would not.")

# ---------- Tab 2: Wheel explorer ----------
with tab2:
    wheel = st.selectbox("Select a wheel", sorted(view.wheel_id.unique()))
    w = view[view.wheel_id == wheel].sort_values("inspection_date")
    info = w.iloc[0]
    st.write(f"**{wheel}** | {info.coach_type} | {info.route_profile} | "
             f"axle load {info.axle_load_t:.1f} t | braking intensity {info.braking_intensity:.2f} | "
             f"{'unseen test wheel' if info.split == 'test' else 'training wheel (in-sample predictions)'}")

    a, b = st.columns(2)
    fig = px.line(w, x="inspection_date", y="flange_thickness_mm", markers=True,
                  labels={"inspection_date": "Inspection date",
                          "flange_thickness_mm": "Flange thickness (mm)"},
                  title="Flange thickness over time")
    fig.add_hline(y=FLANGE_LIMIT_MM, line_dash="dash", line_color="red",
                  annotation_text="modeled limit")
    a.plotly_chart(fig, width="stretch")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w.inspection_date, y=w[TARGET], mode="lines+markers",
                             name="Actual (simulated)"))
    fig.add_trace(go.Scatter(x=w.inspection_date, y=w.pred_xgb, mode="lines+markers",
                             name="Tuned XGBoost prediction"))
    fig.update_layout(title="Remaining life: actual vs predicted",
                      xaxis_title="Inspection date", yaxis_title="Remaining life (km)")
    b.plotly_chart(fig, width="stretch")

    table = w[["inspection_number", "inspection_date", "cumulative_distance_km",
               "flange_thickness_mm", "hollow_wear_mm", TARGET, "pred_xgb"]].copy()
    table["inspection_date"] = pd.to_datetime(table["inspection_date"], errors="coerce").dt.date
    table = table.rename(columns={TARGET: "actual_remaining_km",
                                  "pred_xgb": "predicted_remaining_km"})
    num_cols = table.select_dtypes("number").columns
    table[num_cols] = table[num_cols].round(1)
    st.dataframe(table, width="stretch", hide_index=True)

# ---------- Tab 3: Model performance ----------
with tab3:
    st.subheader("Results on unseen test wheels")
    st.caption(f"Split by wheel: {meta['train_wheels']} training wheels, "
               f"{meta['test_wheels']} test wheels. The test set was not used for tuning.")
    shown = metrics.rename(columns={
        "MAE_km": "MAE (km)", "RMSE_km": "RMSE (km)",
        "MAE_km_records_above_zero": "MAE, records above 0 km (km)"
    })[["model", "MAE (km)", "RMSE (km)", "R2", "MAE, records above 0 km (km)"]]
    st.dataframe(shown.round(3), width="stretch", hide_index=True)
    n_pos = int(metrics.records_above_zero.iloc[0])
    n_all = int(metrics.records_total.iloc[0])
    st.caption(
        f"Only {n_pos} of {n_all} test records have remaining life above 0 km, so the overall "
        "MAE is flattered by the many zero-label records. The last column shows the error on "
        "records that are still within the limit.")
    st.write(f"Tuned XGBoost reduced MAE by **{meta['xgb_vs_rf_mae_reduction_pct']:.1f}%** "
             "versus Random Forest on this Synthetic split.")

    test = df[df.split == "test"]
    c1, c2 = st.columns(2)
    fig = px.scatter(test, x=TARGET, y="pred_xgb", opacity=0.5,
                     labels={TARGET: "Actual remaining life (km)",
                             "pred_xgb": "Predicted remaining life (km)"},
                     title="Predicted vs actual (test wheels)")
    top = float(max(test[TARGET].max(), test.pred_xgb.max()))
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="perfect",
                             line=dict(dash="dash", color="grey")))
    c1.plotly_chart(fig, width="stretch")

    imp = importance.head(8).iloc[::-1]
    fig = px.bar(imp, x="importance", y="feature", orientation="h",
                 title="Feature importance (fitted XGBoost)")
    c2.plotly_chart(fig, width="stretch")
    st.caption("Importance reflects the simulator's rules, not a causal finding.")

# ---------- Tab 4: Maintenance watchlist ----------
with tab4:
    st.subheader("Wheels still within the limit, lowest predicted remaining life first")
    n_insp = st.slider("As of inspection number", 1, 12, 3)
    st.caption("Shows wheels that are still above the modeled limit at the chosen inspection. "
               "In this simulation every wheel is past the limit by inspection 7, so later "
               "inspections show an empty list.")
    snap = view[view.inspection_number == n_insp]
    watch = snap[~snap.past_limit].sort_values("pred_xgb")
    st.write(f"{len(watch)} wheels within limit | {int(snap.past_limit.sum())} already past limit")
    if watch.empty:
        st.info("No wheels within the limit at this inspection.")
    else:
        table = watch[["wheel_id", "coach_type", "route_profile", "cumulative_distance_km",
                       "flange_thickness_mm", TARGET, "pred_xgb"]].rename(
            columns={TARGET: "actual_remaining_km", "pred_xgb": "predicted_remaining_km"})
        num_cols = table.select_dtypes("number").columns
        table[num_cols] = table[num_cols].round(1)
        st.dataframe(table, width="stretch", hide_index=True)
