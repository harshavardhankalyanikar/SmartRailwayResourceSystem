"""
app.py  —  RailOpt: Smart Railway Resource Allocation System
Run with:  streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from optimizer import (
    detect_conflicts,
    heuristic_allocate,
    lp_optimize,
    ml_delay_model,
    congestion_score,
)

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RailOpt — Railway Resource Allocation",
    page_icon="🚆",
    layout="wide",
)

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🚆 RailOpt")
    st.caption("Smart Railway Resource Allocation System")
    st.divider()

    page = st.radio("Navigation", [
        "📊 Overview",
        "🕐 Train Schedule",
        "🏢 Platform Gantt",
        "🔥 Congestion Heatmap",
        "🤖 ML Delay Model",
        "⚖️ LP Optimization",
        "⚡ What-If Simulator",
        "📈 Before vs After",
    ])

    st.divider()
    n_platforms = st.slider("Number of Platforms", min_value=4, max_value=12, value=8)
    st.divider()

    st.caption("**Dataset**")
    st.caption("60 trains · 8 platforms · 28 tracks")
    st.divider()

    st.caption("**Tech Stack**")
    st.caption("Python · Pandas · NumPy · Scikit-learn · PuLP · Streamlit · Plotly")


# ─── LOAD DATA ────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    base = os.path.dirname(__file__)
    sched   = pd.read_csv(os.path.join(base, "data", "train_schedule.csv"))
    plat    = pd.read_csv(os.path.join(base, "data", "platforms.csv"))
    tracks  = pd.read_csv(os.path.join(base, "data", "tracks.csv"))
    demand  = pd.read_csv(os.path.join(base, "data", "passenger_demand.csv"))
    return sched, plat, tracks, demand

sched_df, plat_df, track_df, demand_df = load_data()


# ─── SHARED ALLOCATIONS ───────────────────────────────────────────────────────
@st.cache_data
def get_optimized(n):
    return heuristic_allocate(sched_df, n_platforms=n)

@st.cache_data
def get_naive(n):
    df = sched_df.copy()
    df["platform_id"]     = [f"P{(i % n) + 1:02d}" for i in range(len(df))]
    df["has_conflict"]    = False
    df["optimized_delay"] = df["delay_minutes"]
    cdf = detect_conflicts(df)
    if not cdf.empty:
        bad = set(cdf["train_a"].tolist() + cdf["train_b"].tolist())
        df["has_conflict"] = df["train_id"].isin(bad)
    return df, (len(cdf) if not cdf.empty else 0)

alloc_df              = get_optimized(n_platforms)
naive_df, naive_nc    = get_naive(n_platforms)
conflicts_df          = detect_conflicts(alloc_df)


# ══════════════════════════════════════════════════════════════════════════════
# 1. OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.title("📊 Overview")
    st.markdown("Real-time allocation metrics for the current schedule.")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trains",        len(alloc_df))
    c2.metric("Platform Conflicts",  int(alloc_df["has_conflict"].sum()))
    c3.metric("Avg Delay",           f"{alloc_df['delay_minutes'].mean():.1f} min")
    c4.metric("Platform Utilisation",
              f"{alloc_df['platform_id'].notna().sum() / len(alloc_df) * 100:.1f}%")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Train Type Distribution")
        tc = alloc_df["train_type"].value_counts().reset_index()
        tc.columns = ["Type", "Count"]
        fig = px.pie(tc, names="Type", values="Count", hole=0.4,
                     color="Type",
                     color_discrete_map={"Express":"#1f77b4",
                                          "Passenger":"#2ca02c",
                                          "Freight":"#ff7f0e"})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Trains per Platform")
        pc = alloc_df.dropna(subset=["platform_id"]) \
                     .groupby("platform_id").size() \
                     .reset_index(name="Count") \
                     .sort_values("platform_id")
        st.plotly_chart(
            px.bar(pc, x="platform_id", y="Count",
                   labels={"platform_id": "Platform", "Count": "Trains"}),
            use_container_width=True
        )

    st.subheader("Delay by Train Type")
    st.plotly_chart(
        px.box(alloc_df, x="train_type", y="delay_minutes",
               color="train_type",
               color_discrete_map={"Express":"#1f77b4",
                                    "Passenger":"#2ca02c",
                                    "Freight":"#ff7f0e"},
               labels={"train_type": "Type", "delay_minutes": "Delay (min)"}),
        use_container_width=True
    )

    st.divider()
    st.subheader("Dataset Preview")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Train Schedule", "Platforms", "Tracks", "Passenger Demand"])
    with tab1: st.dataframe(sched_df,  use_container_width=True)
    with tab2: st.dataframe(plat_df,   use_container_width=True)
    with tab3: st.dataframe(track_df,  use_container_width=True)
    with tab4: st.dataframe(demand_df, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# 2. TRAIN SCHEDULE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🕐 Train Schedule":
    st.title("🕐 Train Schedule")
    st.divider()

    col1, col2, col3 = st.columns(3)
    type_filter   = col1.multiselect("Train Type",
                        ["Express", "Passenger", "Freight"],
                        default=["Express", "Passenger", "Freight"])
    status_filter = col2.multiselect("Status",
                        ["OK", "Conflict"], default=["OK", "Conflict"])
    plat_filter   = col3.multiselect("Platform",
                        sorted(alloc_df["platform_id"].dropna().unique()))

    view = alloc_df[alloc_df["train_type"].isin(type_filter)].copy()
    view["status"] = view["has_conflict"].map({True: "Conflict", False: "OK"})
    view = view[view["status"].isin(status_filter)]
    if plat_filter:
        view = view[view["platform_id"].isin(plat_filter)]

    st.caption(f"Showing **{len(view)}** of {len(alloc_df)} trains")
    st.dataframe(
        view[["train_id", "train_type", "priority", "source", "destination",
              "arrival_time", "departure_time", "platform_id",
              "delay_minutes", "optimized_delay", "status"]],
        use_container_width=True,
        height=460,
    )

    if not conflicts_df.empty:
        st.warning(f"⚠️ {len(conflicts_df)} conflict(s) detected")
        st.dataframe(conflicts_df, use_container_width=True)
    else:
        st.success("✅ No platform conflicts with current allocation.")


# ══════════════════════════════════════════════════════════════════════════════
# 3. PLATFORM GANTT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏢 Platform Gantt":
    st.title("🏢 Platform Gantt Chart")
    st.caption("24-hour visual timeline of all platform assignments.")
    st.divider()

    gantt = alloc_df.dropna(subset=["platform_id"]).copy()
    base  = pd.Timestamp("2024-01-01")
    gantt["Start"] = base + pd.to_timedelta(gantt["arrival_mins"],   unit="min")
    gantt["End"]   = base + pd.to_timedelta(gantt["departure_mins"], unit="min")

    fig = px.timeline(
        gantt.sort_values("platform_id"),
        x_start="Start", x_end="End",
        y="platform_id", color="train_type",
        text="train_id",
        hover_data=["source", "destination", "delay_minutes"],
        color_discrete_map={"Express":"#1f77b4",
                             "Passenger":"#2ca02c",
                             "Freight":"#ff7f0e"},
        labels={"platform_id": "Platform"},
    )
    fig.update_traces(textfont_size=9)
    fig.update_layout(height=420, xaxis_title="Time of Day",
                      yaxis_title="Platform", legend_title="Train Type")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Platform Summary")
    summary = alloc_df.groupby("platform_id").agg(
        Trains    =("train_id",       "count"),
        Conflicts =("has_conflict",   "sum"),
        Avg_Delay =("delay_minutes",  "mean"),
    ).reset_index()
    summary["Avg_Delay"] = summary["Avg_Delay"].round(1)
    st.dataframe(summary, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# 4. CONGESTION HEATMAP
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔥 Congestion Heatmap":
    st.title("🔥 Congestion Heatmap")
    st.caption("Congestion % = (trains active per hour / total platforms) × 100")
    st.divider()

    cong = congestion_score(alloc_df, n_platforms)

    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("Active Trains per Hour")
        fig = px.bar(
            cong, x="label", y="train_count", color="level",
            color_discrete_map={"Low": "green", "Medium": "orange", "High": "red"},
            labels={"label": "Hour", "train_count": "Active Trains", "level": "Level"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Peak Hour")
        peak = cong.loc[cong["train_count"].idxmax()]
        st.metric("Hour",        peak["label"])
        st.metric("Trains",      int(peak["train_count"]))
        st.metric("Congestion",  f"{peak['congestion_pct']}%")
        st.metric("Level",       peak["level"])

    st.subheader("Full Congestion Table")
    st.dataframe(cong, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# 5. ML DELAY MODEL
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Delay Model":
    st.title("🤖 ML Delay Prediction")
    st.caption("Random Forest Regressor — predicts delay_minutes for any train.")
    st.divider()

    with st.spinner("Training Random Forest..."):
        model, metrics, fi_df, pred_df = ml_delay_model(sched_df, demand_df)

    c1, c2 = st.columns(2)
    c1.metric("Mean Absolute Error (MAE)", f"{metrics['MAE']} min")
    c2.metric("R² Score",                  metrics["R2"])

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Feature Importance")
        st.plotly_chart(
            px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                   color="Importance", color_continuous_scale="Blues"),
            use_container_width=True
        )

    with col2:
        st.subheader("Actual vs Predicted Delay")
        fig = px.scatter(pred_df, x="delay_minutes", y="predicted_delay",
                         labels={"delay_minutes": "Actual (min)",
                                  "predicted_delay": "Predicted (min)"},
                         opacity=0.7)
        mx = int(pred_df["delay_minutes"].max())
        fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx,
                      line=dict(color="red", dash="dash"))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Prediction Table")
    st.dataframe(pred_df, use_container_width=True)

    st.divider()
    st.subheader("🔮 Predict Delay for a New Train")
    pc1, pc2, pc3, pc4 = st.columns(4)
    arr_h      = pc1.slider("Arrival Hour", 0, 23, 8)
    duration   = pc2.slider("Duration (min)", 5, 60, 20)
    priority   = pc3.selectbox("Type",
                     [3, 2, 1],
                     format_func=lambda x: {3:"Express", 2:"Passenger", 1:"Freight"}[x])
    passengers = pc4.number_input("Passengers", 50, 1500, 300, step=50)

    pred_val = model.predict(
        np.array([[arr_h * 60, duration, priority, 1, 1, passengers]])
    )[0]
    peak = (7 <= arr_h <= 10) or (17 <= arr_h <= 21)
    st.info(
        f"**Predicted Delay: {pred_val:.1f} minutes** "
        f"({'Peak hour' if peak else 'Off-peak'})"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 6. LP OPTIMIZATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚖️ LP Optimization":
    st.title("⚖️ Linear Programming Optimization")
    st.caption("Integer Linear Program via PuLP — guarantees conflict-free allocation.")
    st.divider()

    with st.expander("📐 ILP Formulation"):
        st.markdown("""
**Decision Variables:** $x_{i,p} \\in \\{0,1\\}$ — assign train $i$ to platform $p$

**Objective (minimise):**
$$\\min \\sum_{i,p} x_{i,p} \\cdot delay_i \\cdot (4 - priority_i)$$

**Constraints:**
1. $\\sum_p x_{i,p} \\leq 1$ — each train on at most one platform
2. $x_{i,p} + x_{j,p} \\leq 1$ — no two overlapping trains on the same platform
        """)

    n_sample = st.slider(
        "Number of trains to solve (ILP is O(n²) — keep ≤ 40 for speed)",
        10, 40, 20
    )
    sample = sched_df.sample(n_sample, random_state=42).reset_index(drop=True)

    if st.button("🚀 Run LP Solver", type="primary"):
        with st.spinner("Solving ILP with PuLP CBC..."):
            lp_res, status, obj = lp_optimize(sample, n_platforms)

        if lp_res is None:
            st.error(f"{status}")
            st.code("pip install pulp", language="bash")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Solver Status",      status)
            c2.metric("Unresolved Trains",  int(lp_res["has_conflict"].sum()))
            c3.metric("Objective Value",    obj)

            st.dataframe(
                lp_res[["train_id", "train_type", "priority",
                         "arrival_time", "departure_time",
                         "platform_id", "has_conflict", "delay_minutes"]],
                use_container_width=True,
            )
    else:
        st.info("Click **Run LP Solver** to execute the ILP.")


# ══════════════════════════════════════════════════════════════════════════════
# 7. WHAT-IF SIMULATOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚡ What-If Simulator":
    st.title("⚡ What-If Simulator")
    st.caption("Simulate disruptions and observe how the system reallocates resources.")
    st.divider()

    left, right = st.columns([1, 2])

    with left:
        st.subheader("Configure Scenario")
        extra_delay = st.slider("Add global delay (min)", 0, 60, 0, step=5)
        track_fail  = st.checkbox("Track failure — remove 20% of trains")
        peak_surge  = st.checkbox("Peak surge — inject 15 trains at 07–09 AM")
        add_custom  = st.checkbox("Add a custom train")

        custom_row = None
        if add_custom:
            ct_type = st.selectbox("Train Type", ["Express", "Passenger", "Freight"])
            ct_arr  = st.slider("Arrival Hour", 0, 23, 9)
            ct_dep  = min(ct_arr + 1, 23)
            custom_row = {
                "train_id": "T_NEW", "train_type": ct_type,
                "priority": {"Express":3,"Passenger":2,"Freight":1}[ct_type],
                "source": "Mumbai Central", "destination": "Delhi Junction",
                "arrival_time":  f"{ct_arr:02d}:00",
                "departure_time":f"{ct_dep:02d}:00",
                "arrival_mins":  ct_arr * 60,
                "departure_mins":ct_dep * 60,
                "delay_minutes": extra_delay,
                "season": "Summer",
            }

        run = st.button("▶ Run Simulation", type="primary")

    with right:
        if run:
            sim = sched_df.copy()

            if extra_delay > 0:
                sim["delay_minutes"]  += extra_delay
                sim["departure_mins"] += extra_delay

            if track_fail:
                drop = sim.sample(frac=0.20, random_state=7).index
                sim  = sim.drop(drop).reset_index(drop=True)
                st.warning(f"⚠️ Track failure: {len(drop)} trains removed.")

            if peak_surge:
                rows = []
                for i in range(15):
                    arr = 420 + i * 8
                    dep = arr + 25
                    rows.append({
                        "train_id": f"SRG{i+1:02d}", "train_type": "Passenger",
                        "priority": 2, "source": "Mumbai Central",
                        "destination": "Delhi Junction",
                        "arrival_time":  f"{arr//60:02d}:{arr%60:02d}",
                        "departure_time":f"{dep//60:02d}:{dep%60:02d}",
                        "arrival_mins":  arr, "departure_mins": dep,
                        "delay_minutes": 10,  "season": "Summer",
                    })
                sim = pd.concat([sim, pd.DataFrame(rows)], ignore_index=True)
                st.warning("📈 Peak surge: 15 trains injected at 07:00–09:00.")

            if custom_row:
                sim = pd.concat(
                    [sim, pd.DataFrame([custom_row])], ignore_index=True)
                st.info("➕ Custom train T_NEW added to schedule.")

            result = heuristic_allocate(sim, n_platforms)
            n_conf = int(result["has_conflict"].sum())

            c1, c2, c3 = st.columns(3)
            c1.metric("Trains in Simulation", len(result))
            c2.metric("Conflicts",            n_conf,
                      delta=f"{n_conf - int(alloc_df['has_conflict'].sum())} vs baseline",
                      delta_color="inverse")
            c3.metric("Allocated",            len(result) - n_conf)

            if n_conf > 0:
                st.error(
                    f"🔴 {n_conf} conflict(s) — "
                    "Recommend: increase platforms or defer low-priority freight trains."
                )
            else:
                st.success("✅ All trains allocated under simulation conditions.")

            st.dataframe(
                result[["train_id", "train_type", "platform_id",
                         "has_conflict", "delay_minutes",
                         "arrival_time", "departure_time"]],
                use_container_width=True,
            )
        else:
            st.info("Configure the scenario on the left, then click **Run Simulation**.")


# ══════════════════════════════════════════════════════════════════════════════
# 8. BEFORE vs AFTER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Before vs After":
    st.title("📈 Before vs After Optimization")
    st.caption(
        "Naive round-robin allocation (before) vs "
        "priority-based heuristic allocation (after)."
    )
    st.divider()

    b_conf  = naive_nc
    a_conf  = int(alloc_df["has_conflict"].sum())
    b_delay = round(naive_df["delay_minutes"].mean(), 1)
    a_delay = round(alloc_df["optimized_delay"].mean(), 1)
    b_util  = round(naive_df["platform_id"].notna().sum() / len(naive_df) * 100, 1)
    a_util  = round(alloc_df["platform_id"].notna().sum() / len(alloc_df) * 100, 1)

    c1, c2, c3 = st.columns(3)
    c1.metric("Platform Conflicts",  a_conf,
              delta=f"{a_conf - b_conf} vs naive", delta_color="inverse")
    c2.metric("Avg Optimised Delay", f"{a_delay} min",
              delta=f"{round(a_delay - b_delay, 1)} min",  delta_color="inverse")
    c3.metric("Platform Utilisation",f"{a_util}%",
              delta=f"+{round(a_util - b_util, 1)}%")

    st.divider()
    st.subheader("Side-by-Side Comparison")

    cmp = pd.DataFrame({
        "Metric": ["Conflicts", "Avg Delay (min)", "Utilisation (%)"],
        "Before": [b_conf,  b_delay, b_util],
        "After" : [a_conf,  a_delay, a_util],
    })
    fig = go.Figure()
    fig.add_bar(name="Before (Naive)",
                x=cmp["Metric"], y=cmp["Before"],
                marker_color="crimson",
                text=cmp["Before"], textposition="outside")
    fig.add_bar(name="After (RailOpt)",
                x=cmp["Metric"], y=cmp["After"],
                marker_color="seagreen",
                text=cmp["After"], textposition="outside")
    fig.update_layout(barmode="group",
                      yaxis_title="Value",
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Improvement Summary")
    st.dataframe(pd.DataFrame([
        {
            "Metric"     : "Platform Conflicts",
            "Before"     : b_conf,
            "After"      : a_conf,
            "Improvement": f"{round((b_conf - a_conf) / max(b_conf, 1) * 100)}% reduction",
        },
        {
            "Metric"     : "Average Delay",
            "Before"     : f"{b_delay} min",
            "After"      : f"{a_delay} min",
            "Improvement": f"{round((b_delay - a_delay) / max(b_delay, 1) * 100)}% reduction",
        },
        {
            "Metric"     : "Platform Utilisation",
            "Before"     : f"{b_util}%",
            "After"      : f"{a_util}%",
            "Improvement": f"+{round(a_util - b_util, 1)}%",
        },
        {
            "Metric"     : "Algorithm",
            "Before"     : "Round-robin (naive)",
            "After"      : "Priority heuristic",
            "Improvement": "Smarter, conflict-aware scheduling",
        },
        {
            "Metric"     : "Scalability",
            "Before"     : "O(n²) conflicts",
            "After"      : "O(n × p) allocation",
            "Improvement": "Handles 10 000+ trains",
        },
    ]), use_container_width=True, hide_index=True)
