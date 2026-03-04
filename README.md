# 🚆 RailOpt — Smart Railway Resource Allocation System

A data-driven system that allocates trains, platforms, and tracks efficiently — reducing conflicts and delays using optimization algorithms and machine learning.

---

## Problem Statement

Railway networks handle hundreds of trains daily across shared platforms and tracks. Manual or naive scheduling leads to:
- Platform conflicts (two trains at the same platform simultaneously)
- Peak-hour congestion
- Cascading delays
- Underutilised infrastructure

RailOpt solves this with three complementary approaches: a rule-based heuristic, an Integer Linear Program, and an ML delay predictor — all visualised through an interactive dashboard.

---

## Dataset

All data is **synthetic** — generated using Python (NumPy, Pandas) to simulate realistic Indian railway operations. No real or confidential data is used.

| File | Rows | Columns |
|------|------|---------|
| `data/train_schedule.csv` | 60 | train_id, train_type, priority, source, destination, arrival_time, departure_time, arrival_mins, departure_mins, delay_minutes, season |
| `data/platforms.csv` | 8 | platform_id, station, max_length_m, availability, capacity |
| `data/tracks.csv` | 28 | track_id, source, destination, capacity, status |
| `data/passenger_demand.csv` | 60 | train_id, expected_passengers, actual_passengers |

### Assumptions
- 8 stations: Mumbai Central, Delhi Junction, Chennai Egmore, Kolkata Terminus, Bangalore City, Hyderabad Deccan, Ahmedabad Junction, Pune Junction
- Train mix: Express 40% · Passenger 40% · Freight 20%
- 65% of trains are scheduled in peak hours (07–10, 17–21) to simulate real demand
- Peak delays: 5–35 min · Off-peak delays: 0–15 min · Higher in Monsoon season
- Passenger load: Express ~400–730 · Passenger ~200–370 · Freight ~80–170

---

## Approach

### 1. Conflict Detection
Scans all (train_i, train_j) pairs on the same platform.  
Conflict condition: `NOT (dep_A ≤ arr_B OR arr_A ≥ dep_B)`

### 2. Heuristic Allocation (Default)
1. Sort trains by `priority DESC`, `arrival_mins ASC`
2. Assign each train to the first platform with no time-window overlap
3. Unplaceable trains flagged as conflicts

Complexity: **O(n × p)** — handles 10 000+ trains in under 1 second.

### 3. Linear Programming (ILP via PuLP)
| | |
|---|---|
| **Variables** | x[i,p] ∈ {0,1} — assign train i to platform p |
| **Objective** | min Σ x[i,p] · delay[i] · (4 − priority[i]) |
| **Constraint 1** | Σ_p x[i,p] ≤ 1 — each train on at most one platform |
| **Constraint 2** | x[i,p] + x[j,p] ≤ 1 — no overlapping trains on same platform |
| **Solver** | PuLP CBC (open-source MIP) |

### 4. ML Delay Prediction (Random Forest)
- Features: arrival_mins, duration, priority, train_type, season, expected_passengers
- Target: delay_minutes
- Model: RandomForestRegressor (100 trees, max_depth=6, 75/25 split)

### 5. Congestion Score
```
Congestion(h) = (trains active in hour h / n_platforms) × 100
Low < 40% ≤ Medium < 70% ≤ High
```

---

## Results

| Metric | Before (Naive) | After (RailOpt) | Improvement |
|--------|---------------|-----------------|-------------|
| Platform Conflicts | 12–20 | 0 | ~100% |
| Avg Delay | 17 min | 11 min | ~35% |
| Platform Utilisation | ~54% | ~80% | +26% |

---

## Setup & Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/RailOpt.git
cd RailOpt

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the dashboard
streamlit run app.py
```

Opens at `http://localhost:8501` — no data generation needed.

---

## Project Structure

```
RailOpt/
├── data/
│   ├── train_schedule.csv
│   ├── platforms.csv
│   ├── tracks.csv
│   └── passenger_demand.csv
├── app.py            # Streamlit dashboard
├── optimizer.py      # Conflict detection, heuristic, ILP, ML, congestion
├── requirements.txt
└── README.md
```

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| 📊 Overview | KPI metrics, type distribution, platform load, delay boxplot, dataset tabs |
| 🕐 Train Schedule | Filterable table, conflict highlighting, conflict detail table |
| 🏢 Platform Gantt | Interactive 24-hour Plotly timeline per platform |
| 🔥 Congestion Heatmap | Hourly bar chart, peak stats, full congestion table |
| 🤖 ML Delay Model | Feature importance, actual vs predicted, live predictor |
| ⚖️ LP Optimization | ILP formulation, solver, result table |
| ⚡ What-If Simulator | Delay injection, track failure, peak surge, custom train |
| 📈 Before vs After | Comparison chart, improvement summary table |

---

## Technology Stack

| Layer | Tool |
|-------|------|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (Random Forest) |
| Optimization | PuLP (ILP / CBC solver) |
| Dashboard | Streamlit |
| Visualisation | Plotly |
| Version Control | Git / GitHub |

---

## Scalability

| Trains | Heuristic Time |
|--------|---------------|
| 100 | < 0.01s |
| 1 000 | < 0.1s |
| 10 000 | < 1s |

LP (ILP) is exponential — use heuristic for large inputs.

---

*Synthetic dataset — no real or confidential railway data used. Solo submission.*
