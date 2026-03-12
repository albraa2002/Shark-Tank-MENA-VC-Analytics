# ============================================================
#  SHARK TANK MENA: VC Investment & Portfolio Analytics Dashboard
#  Single-Cell Google Colab Script — Production Ready
# ============================================================

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from google.colab import files

np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# STEP 1: SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────────────────────
N = 150
industries   = ["Tech", "F&B", "E-commerce", "HealthTech", "FinTech"]
sharks       = ["Shark_Ahmed", "Shark_Ayman", "Shark_Hilda", "Shark_Abdallah", "Shark_Mohamed"]
ind_weights  = [0.28, 0.18, 0.22, 0.16, 0.16]
deal_prob    = 0.45   # ~45 % of pitches close

startup_prefixes = [
    "Nova","Apex","Wadi","Nile","Sahara","Oasis","Delta","Cedar","Falcon",
    "Sphinx","Badr","Zafar","Majd","Reef","Karma","Lotus","Atlas","Misr",
    "Horus","Amber","Zenith","Orbit","Surge","Crest","Vega","Solace","Axiom",
    "Beacon","Cipher","Drift","Echo","Flare","Gleam","Haven","Inkl","Jade"
]
startup_suffixes = [
    "Labs","Hub","Tech","Go","Plus","AI","Pay","Health","Market","Connect",
    "Nest","Pulse","Link","Io","X","One","Edge","Flow","Spot","Ventures"
]
rng_names = np.random.default_rng(99)
names = [
    f"{rng_names.choice(startup_prefixes)}{rng_names.choice(startup_suffixes)}"
    for _ in range(N)
]
# Ensure uniqueness
names = list(dict.fromkeys(names))
while len(names) < N:
    names.append(f"Startup_{len(names)+1}")
names = names[:N]

industry_col   = np.random.choice(industries, size=N, p=ind_weights)
ask_amount     = np.random.randint(200_000, 5_000_001, size=N)   # EGP
ask_equity     = np.round(np.random.uniform(5, 30, size=N), 1)

# Deal assignment
deal_mask      = np.random.rand(N) < deal_prob
deal_status    = np.where(deal_mask, "Deal", "No Deal")

# Shark preferences per industry (who is more likely to invest in what)
shark_industry_bias = {
    "Shark_Ahmed":    {"Tech": 3, "FinTech": 3, "E-commerce": 2, "HealthTech": 1, "F&B": 1},
    "Shark_Ayman":    {"F&B": 4, "E-commerce": 3, "Tech": 1, "HealthTech": 1, "FinTech": 1},
    "Shark_Hilda":    {"HealthTech": 4, "Tech": 2, "FinTech": 2, "F&B": 1, "E-commerce": 1},
    "Shark_Abdallah": {"E-commerce": 4, "F&B": 2, "Tech": 2, "FinTech": 1, "HealthTech": 1},
    "Shark_Mohamed":  {"FinTech": 4, "Tech": 2, "HealthTech": 2, "E-commerce": 1, "F&B": 1},
}

def pick_shark(industry):
    weights = np.array([shark_industry_bias[s][industry] for s in sharks], dtype=float)
    weights /= weights.sum()
    return np.random.choice(sharks, p=weights)

shark_list        = [pick_shark(ind) if dm else None for ind, dm in zip(industry_col, deal_mask)]
shark_col         = np.array(shark_list, dtype=object)
invested_raw      = ask_amount * np.random.uniform(0.7, 1.2, size=N)
invested_amount   = np.array([invested_raw[i] if deal_mask[i] else np.nan for i in range(N)])
final_equity_raw  = np.round(ask_equity * np.random.uniform(1.1, 2.0, size=N), 1)
final_equity      = np.array([final_equity_raw[i] if deal_mask[i] else np.nan for i in range(N)])

df = pd.DataFrame({
    "Startup_Name":      names,
    "Industry":          industry_col,
    "Ask_Amount_EGP":    ask_amount,
    "Ask_Equity_Pct":    ask_equity,
    "Deal_Status":       deal_status,
    "Shark":             shark_col,
    "Invested_Amount_EGP": invested_amount,
    "Final_Equity_Pct":  final_equity,
})

deals_df = df[df["Deal_Status"] == "Deal"].copy()
deals_df["Invested_Amount_EGP"] = deals_df["Invested_Amount_EGP"].astype(float)
deals_df["Final_Equity_Pct"]    = deals_df["Final_Equity_Pct"].astype(float)

print(f"✅  Dataset: {len(df)} pitches | {len(deals_df)} deals ({len(deals_df)/len(df)*100:.1f}% deal rate)")

# ─────────────────────────────────────────────────────────────
# STEP 2: BUSINESS INTELLIGENCE PIPELINE
# ─────────────────────────────────────────────────────────────

# Per-shark aggregation
shark_agg = deals_df.groupby("Shark").agg(
    Total_Invested   = ("Invested_Amount_EGP", "sum"),
    Avg_Equity       = ("Final_Equity_Pct",    "mean"),
    Num_Deals        = ("Startup_Name",         "count"),
).reset_index()
shark_agg["Avg_Equity"] = shark_agg["Avg_Equity"].round(2)

# Overall KPIs
total_deployed     = deals_df["Invested_Amount_EGP"].sum()
deal_rate          = len(deals_df) / len(df) * 100
most_funded_ind    = deals_df.groupby("Industry")["Invested_Amount_EGP"].sum().idxmax()
most_funded_val    = deals_df.groupby("Industry")["Invested_Amount_EGP"].sum().max()

# Heatmap cross-tab: Sharks × Industries
heatmap_data = deals_df.groupby(["Shark", "Industry"])["Invested_Amount_EGP"].sum().unstack(fill_value=0)
heatmap_data = heatmap_data.reindex(columns=industries, fill_value=0)

# Funnel stages
top_industry_deals = deals_df[deals_df["Industry"] == most_funded_ind].shape[0]
funnel_labels  = ["Total Pitches", "Deals Closed", f"Top Sector ({most_funded_ind})"]
funnel_values  = [N, len(deals_df), top_industry_deals]

print(f"📊  Total Deployed: EGP {total_deployed:,.0f} | Deal Rate: {deal_rate:.1f}% | Top Industry: {most_funded_ind}")

# ─────────────────────────────────────────────────────────────
# STEP 3: PLOTLY VISUALIZATIONS
# ─────────────────────────────────────────────────────────────

SHARK_COLORS = {
    "Shark_Ahmed":    "#FFD700",   # Gold
    "Shark_Ayman":    "#00D4AA",   # Emerald
    "Shark_Hilda":    "#FF6B9D",   # Rose
    "Shark_Abdallah": "#4FC3F7",   # Sky Blue
    "Shark_Mohamed":  "#FF8A65",   # Coral
}

PLOT_BG    = "rgba(0,0,0,0)"
PAPER_BG   = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(255,255,255,0.07)"
FONT_COLOR = "#E2E8F0"

BASE_LAYOUT = dict(
    paper_bgcolor = PAPER_BG,
    plot_bgcolor  = PLOT_BG,
    font          = dict(family="'IBM Plex Mono', monospace", color=FONT_COLOR, size=12),
    margin        = dict(l=50, r=30, t=60, b=50),
)

# ── CHART 1: Bubble Chart — The Shark Portfolio ──────────────
fig_bubble = go.Figure()

for _, row in shark_agg.iterrows():
    shark  = row["Shark"]
    color  = SHARK_COLORS.get(shark, "#FFFFFF")
    fig_bubble.add_trace(go.Scatter(
        x    = [row["Total_Invested"]],
        y    = [row["Avg_Equity"]],
        mode = "markers+text",
        name = shark,
        text = [shark.replace("Shark_", "")],
        textposition = "top center",
        textfont     = dict(color=color, size=11, family="'IBM Plex Mono', monospace"),
        marker = dict(
            size    = [row["Num_Deals"] * 6.5],
            color   = color,
            opacity = 0.85,
            line    = dict(width=2, color="rgba(255,255,255,0.3)"),
            sizemode= "diameter",
        ),
        hovertemplate=(
            f"<b>{shark}</b><br>"
            "Total Invested: EGP %{x:,.0f}<br>"
            "Avg Equity: %{y:.1f}%<br>"
            f"Deals: {int(row['Num_Deals'])}"
            "<extra></extra>"
        ),
    ))

update_params = dict(BASE_LAYOUT)
update_params.update(dict(
    title = dict(text="🦈 The Shark Portfolio", font=dict(size=18, color="#FFD700"), x=0.03),
    xaxis = dict(
        title="Total Capital Deployed (EGP)", gridcolor=GRID_COLOR,
        tickformat=",.0f", color=FONT_COLOR, showline=False,
    ),
    yaxis = dict(
        title="Avg Equity Taken (%)", gridcolor=GRID_COLOR,
        color=FONT_COLOR, showline=False,
    ),
    showlegend=True,
    legend=dict(bgcolor="rgba(255,255,255,0.05)", bordercolor="rgba(255,255,255,0.1)",
                borderwidth=1, font=dict(size=10)),
    height=440,
))
fig_bubble.update_layout(**update_params)

# ── CHART 2: Heatmap — Industry Domination ───────────────────
hm_sharks = list(heatmap_data.index)
hm_inds   = list(heatmap_data.columns)
hm_vals   = heatmap_data.values / 1_000_000   # millions EGP

fig_heat = go.Figure(go.Heatmap(
    z           = hm_vals,
    x           = hm_inds,
    y           = hm_sharks,
    colorscale  = [[0, "#0A1628"], [0.3, "#1a3a5c"], [0.6, "#00875A"], [1.0, "#FFD700"]],
    text        = [[f"{v:.1f}M" for v in row] for row in hm_vals],
    texttemplate= "%{text}",
    textfont    = dict(size=11, color="#E2E8F0"),
    hovertemplate="<b>%{y}</b><br>Industry: %{x}<br>Invested: EGP %{z:.2f}M<extra></extra>",
    showscale   = True,
    colorbar    = dict(
        title=dict(text="EGP (M)", font=dict(color=FONT_COLOR, size=10)),
        tickfont=dict(color=FONT_COLOR, size=9),
        thickness=14,
    ),
))
heat_params = dict(BASE_LAYOUT)
heat_params.update(dict(
    title  = dict(text="🗺️ Industry Domination Heatmap", font=dict(size=18, color="#00D4AA"), x=0.03),
    xaxis  = dict(color=FONT_COLOR, side="bottom"),
    yaxis  = dict(color=FONT_COLOR),
    height = 360,
))
fig_heat.update_layout(**heat_params)

# ── CHART 3: Funnel — Deal Pipeline ──────────────────────────
funnel_colors = ["#4FC3F7", "#00D4AA", "#FFD700"]

fig_funnel = go.Figure(go.Funnel(
    y              = funnel_labels,
    x              = funnel_values,
    textinfo       = "value+percent initial",
    textfont       = dict(size=13, color="#0A1628", family="'IBM Plex Mono', monospace"),
    marker         = dict(color=funnel_colors,
                          line=dict(width=2, color="rgba(255,255,255,0.15)")),
    connector      = dict(line=dict(color="rgba(255,255,255,0.1)", width=1)),
    hovertemplate  = "<b>%{label}</b><br>Count: %{value}<br>%{percentInitial} of pitches<extra></extra>",
    opacity        = 0.9,
))
funnel_params = dict(BASE_LAYOUT)
funnel_params.update(dict(
    title  = dict(text="📊 Deal Conversion Funnel", font=dict(size=18, color="#4FC3F7"), x=0.03),
    height = 380,
))
fig_funnel.update_layout(**funnel_params)

# ─────────────────────────────────────────────────────────────
# STEP 4: HTML DASHBOARD ASSEMBLY & EXPORT
# ─────────────────────────────────────────────────────────────
bubble_html = fig_bubble.to_html(full_html=False, include_plotlyjs=False)
heat_html   = fig_heat.to_html(full_html=False, include_plotlyjs=False)
funnel_html = fig_funnel.to_html(full_html=False, include_plotlyjs=False)

def fmt_egp(val):
    if val >= 1_000_000_000:
        return f"EGP {val/1_000_000_000:.2f}B"
    elif val >= 1_000_000:
        return f"EGP {val/1_000_000:.1f}M"
    else:
        return f"EGP {val:,.0f}"

kpi_total    = fmt_egp(total_deployed)
kpi_rate     = f"{deal_rate:.1f}%"
kpi_industry = most_funded_ind

shark_rows_html = ""
for _, row in shark_agg.sort_values("Total_Invested", ascending=False).iterrows():
    color = SHARK_COLORS.get(row["Shark"], "#FFF")
    pct   = row["Total_Invested"] / total_deployed * 100
    shark_rows_html += f"""
        <div class="shark-row">
          <div class="shark-dot" style="background:{color}"></div>
          <div class="shark-info">
            <span class="shark-name">{row['Shark'].replace('Shark_','')}</span>
            <span class="shark-stat">{int(row['Num_Deals'])} deals · {row['Avg_Equity']:.1f}% avg eq.</span>
          </div>
          <div class="shark-bar-wrap">
            <div class="shark-bar" style="width:{pct:.0f}%;background:{color}"></div>
          </div>
          <span class="shark-pct">{pct:.0f}%</span>
        </div>"""

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Shark Tank MENA — VC Analytics</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600;700&family=Syne:wght@400;700;800&display=swap" rel="stylesheet">
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  :root {{
    --navy:    #060D1A;
    --navy2:   #0A1628;
    --navy3:   #0F2040;
    --gold:    #FFD700;
    --emerald: #00D4AA;
    --sky:     #4FC3F7;
    --rose:    #FF6B9D;
    --coral:   #FF8A65;
    --text:    #E2E8F0;
    --muted:   #7A90A8;
    --glass:   rgba(255,255,255,0.04);
    --glass-b: rgba(255,255,255,0.09);
  }}

  *, *::before, *::after {{ box-sizing: border-box; margin:0; padding:0 }}

  body {{
    background: var(--navy);
    color: var(--text);
    font-family: 'IBM Plex Mono', monospace;
    min-height: 100vh;
    overflow-x: hidden;
  }}

  /* animated grain overlay */
  body::before {{
    content:''; position:fixed; inset:0; z-index:0; pointer-events:none;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.03'/%3E%3C/svg%3E");
    opacity:.4;
  }}

  /* radial glow */
  body::after {{
    content:''; position:fixed; inset:0; z-index:0; pointer-events:none;
    background: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(255,215,0,0.07) 0%, transparent 70%),
                radial-gradient(ellipse 60% 40% at 90% 80%,  rgba(0,212,170,0.05) 0%, transparent 70%);
  }}

  .page {{ position:relative; z-index:1; max-width:1400px; margin:0 auto; padding:32px 24px 60px; }}

  /* ── HEADER ── */
  header {{
    display:flex; align-items:center; justify-content:space-between;
    padding-bottom:28px; border-bottom:1px solid rgba(255,255,255,0.07);
    margin-bottom:36px;
  }}
  .logo-block {{ display:flex; align-items:center; gap:16px; }}
  .logo-icon {{
    width:52px; height:52px; border-radius:14px;
    background: linear-gradient(135deg, #FFD700, #FF8A65);
    display:flex; align-items:center; justify-content:center;
    font-size:26px; flex-shrink:0;
    box-shadow: 0 0 30px rgba(255,215,0,0.25);
  }}
  .logo-text h1 {{
    font-family:'Syne', sans-serif; font-weight:800; font-size:22px;
    letter-spacing:-0.5px; line-height:1;
    background: linear-gradient(90deg, #FFD700 0%, #00D4AA 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
  }}
  .logo-text span {{ font-size:11px; color:var(--muted); letter-spacing:2px; text-transform:uppercase; }}
  .header-badge {{
    background:var(--glass); border:1px solid var(--glass-b);
    padding:8px 18px; border-radius:30px;
    font-size:11px; color:var(--muted); letter-spacing:1.5px; text-transform:uppercase;
  }}
  .header-badge span {{ color:var(--emerald); }}

  /* ── KPI CARDS ── */
  .kpi-grid {{
    display:grid; grid-template-columns:repeat(3,1fr); gap:20px;
    margin-bottom:36px;
  }}
  .kpi-card {{
    background: var(--glass);
    border: 1px solid var(--glass-b);
    border-radius:20px;
    padding:28px 28px 24px;
    backdrop-filter:blur(12px);
    position:relative; overflow:hidden;
    transition: transform 0.25s, box-shadow 0.25s;
  }}
  .kpi-card:hover {{ transform:translateY(-3px); box-shadow:0 16px 40px rgba(0,0,0,0.35); }}
  .kpi-card::before {{
    content:''; position:absolute; top:-40px; right:-40px;
    width:120px; height:120px; border-radius:50%;
    background:var(--accent); opacity:0.07; filter:blur(30px);
  }}
  .kpi-card:nth-child(1) {{ --accent:#FFD700; border-top:2px solid rgba(255,215,0,0.4); }}
  .kpi-card:nth-child(2) {{ --accent:#00D4AA; border-top:2px solid rgba(0,212,170,0.4); }}
  .kpi-card:nth-child(3) {{ --accent:#4FC3F7; border-top:2px solid rgba(79,195,247,0.4); }}
  .kpi-label {{ font-size:10px; letter-spacing:2.5px; text-transform:uppercase; color:var(--muted); margin-bottom:12px; }}
  .kpi-value {{
    font-family:'Syne', sans-serif; font-weight:800;
    font-size:clamp(20px,3vw,30px); line-height:1;
    color:var(--text);
    animation: countUp 1s ease-out both;
  }}
  .kpi-card:nth-child(1) .kpi-value {{ color:#FFD700; }}
  .kpi-card:nth-child(2) .kpi-value {{ color:#00D4AA; }}
  .kpi-card:nth-child(3) .kpi-value {{ color:#4FC3F7; }}
  .kpi-sub {{ font-size:10px; color:var(--muted); margin-top:8px; }}

  @keyframes countUp {{ from {{ opacity:0; transform:translateY(10px); }} to {{ opacity:1; transform:translateY(0); }} }}

  /* ── GRID ── */
  .main-grid {{
    display:grid;
    grid-template-columns:2fr 1fr;
    gap:20px;
    margin-bottom:20px;
  }}
  .row-2 {{
    display:grid;
    grid-template-columns:1fr 1fr;
    gap:20px;
    margin-bottom:20px;
  }}
  .full-width {{ grid-column: 1 / -1; }}

  /* ── PANEL ── */
  .panel {{
    background:var(--glass);
    border:1px solid var(--glass-b);
    border-radius:20px;
    padding:24px;
    backdrop-filter:blur(10px);
  }}
  .panel-title {{
    font-size:10px; letter-spacing:2px; text-transform:uppercase;
    color:var(--muted); margin-bottom:18px;
    display:flex; align-items:center; gap:8px;
  }}
  .panel-title::after {{
    content:''; flex:1; height:1px; background:rgba(255,255,255,0.06);
  }}

  /* ── SHARK LEADERBOARD ── */
  .shark-row {{
    display:grid;
    grid-template-columns:10px 1fr 80px 36px;
    align-items:center;
    gap:12px;
    padding:10px 0;
    border-bottom:1px solid rgba(255,255,255,0.04);
  }}
  .shark-row:last-child {{ border-bottom:none; }}
  .shark-dot {{ width:10px; height:10px; border-radius:50%; flex-shrink:0; }}
  .shark-info {{ display:flex; flex-direction:column; gap:2px; }}
  .shark-name {{ font-size:13px; font-weight:600; color:var(--text); }}
  .shark-stat {{ font-size:10px; color:var(--muted); }}
  .shark-bar-wrap {{ background:rgba(255,255,255,0.05); border-radius:4px; height:5px; overflow:hidden; }}
  .shark-bar {{ height:100%; border-radius:4px; transition:width 1s ease; opacity:0.75; }}
  .shark-pct {{ font-size:11px; color:var(--muted); text-align:right; }}

  /* ── FOOTER ── */
  footer {{
    margin-top:50px; padding-top:22px;
    border-top:1px solid rgba(255,255,255,0.06);
    display:flex; justify-content:space-between; align-items:center;
  }}
  footer span {{ font-size:10px; color:var(--muted); letter-spacing:1px; text-transform:uppercase; }}
  .footer-dot {{ width:6px; height:6px; border-radius:50%; background:var(--emerald); animation:pulse 2s infinite; }}
  @keyframes pulse {{ 0%,100%{{opacity:1}} 50%{{opacity:0.3}} }}

  /* scrollbar */
  ::-webkit-scrollbar {{ width:6px; }} 
  ::-webkit-scrollbar-track {{ background:var(--navy2); }}
  ::-webkit-scrollbar-thumb {{ background:rgba(255,255,255,0.12); border-radius:3px; }}
</style>
</head>
<body>
<div class="page">

  <!-- HEADER -->
  <header>
    <div class="logo-block">
      <div class="logo-icon">🦈</div>
      <div class="logo-text">
        <h1>SHARK TANK MENA</h1>
        <span>VC Investment & Portfolio Intelligence</span>
      </div>
    </div>
    <div class="header-badge">MENA Region · <span>LIVE ANALYTICS</span></div>
  </header>

  <!-- KPI CARDS -->
  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Total Market Deployment</div>
      <div class="kpi-value">{kpi_total}</div>
      <div class="kpi-sub">Across {len(deals_df)} closed deals</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Overall Deal Rate</div>
      <div class="kpi-value">{kpi_rate}</div>
      <div class="kpi-sub">of {N} total pitches</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Most Funded Industry</div>
      <div class="kpi-value">{kpi_industry}</div>
      <div class="kpi-sub">{fmt_egp(most_funded_val)} deployed</div>
    </div>
  </div>

  <!-- ROW 1: Bubble + Leaderboard -->
  <div class="main-grid">
    <div class="panel">
      <div class="panel-title">Shark Portfolio Map</div>
      {bubble_html}
    </div>
    <div class="panel">
      <div class="panel-title">Shark Leaderboard</div>
      {shark_rows_html}
    </div>
  </div>

  <!-- ROW 2: Heatmap + Funnel -->
  <div class="row-2">
    <div class="panel">
      <div class="panel-title">Industry Domination Heatmap</div>
      {heat_html}
    </div>
    <div class="panel">
      <div class="panel-title">Deal Conversion Funnel</div>
      {funnel_html}
    </div>
  </div>

  <!-- FOOTER -->
  <footer>
    <span>Shark Tank MENA · Synthetic Data · Portfolio Intelligence Engine</span>
    <div class="footer-dot"></div>
    <span>Powered by Plotly &amp; Python</span>
  </footer>

</div>
</body>
</html>"""

OUTPUT_FILE = "Shark_Tank_VC_Dashboard.html"
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(HTML)

print(f"\n✅  Dashboard saved → {OUTPUT_FILE}")
print("📥  Initiating download...")
files.download(OUTPUT_FILE)
print("🎉  Done! Open the HTML file in any browser for the full interactive experience.")
