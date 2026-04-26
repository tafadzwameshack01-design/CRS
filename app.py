"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ZEUS ⚡ CORRECT SCORE INTELLIGENCE SYSTEM v6.0                            ║
║  Live Probability Evolution Tracker — Soccer Correct Scores                 ║
║  Dixon-Coles · XGBoost Ensemble · Bayesian Live Updates · Poisson Matrix   ║
║  Portfolio Kelly · Pipeline Health · Adaptive Weights · 75+ Leagues        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st

st.set_page_config(
    page_title="ZEUS ⚡ Correct Score Intelligence v6",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"About": "ZEUS Neural Football AI v6.0 — Correct Score Probability Intelligence"},
)

# ─── Standard library ─────────────────────────────────────────────────────────
import json, math, time, hashlib, sqlite3, logging, threading, os, pickle
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from typing import Optional, Any
from pathlib import Path

# ─── Third-party ──────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import requests
import pytz
from scipy.optimize import minimize
from scipy.stats import poisson as sp_poisson
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

try:
    from streamlit_autorefresh import st_autorefresh
    _AUTOREFRESH_OK = True
except ImportError:
    _AUTOREFRESH_OK = False

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("zeus_cs_v6")

# ══════════════════════════════════════════════════════════════════════════════
#  MODULE-LEVEL CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
APP_VERSION         = "6.0.0"
ESPN_SOCCER         = "https://site.api.espn.com/apis/site/v2/sports/soccer"
TSDB_BASE           = "https://www.thesportsdb.com/api/v1/json/3"

# Live match API (configurable — uses mock/ESPN fallback when not set)
LIVE_MATCH_API      = os.environ.get("LIVE_MATCH_API", "")
LIVE_MATCH_API_KEY  = os.environ.get("LIVE_MATCH_API_KEY", "")

UTC                 = pytz.UTC
WINDOW_HOURS        = 48
MIN_GAMES           = 5
HISTORY_GAMES       = 38
TOP_N               = 10
LEARNING_RATE       = 0.004

DB_PATH             = Path("/tmp/zeus_cs_v6.db")

MAX_GOALS           = 6        # score matrix dimension (MAX_GOALS+1 × MAX_GOALS+1)
POLL_INTERVAL       = 60       # seconds between live API polls
REFRESH_INTERVAL    = 10       # seconds between Streamlit auto-reruns

# Default scores to track in evolution chart
DEFAULT_TRACK_SCORES = ["1-0", "2-1", "0-0", "1-1", "2-0", "0-1", "1-2", "2-2"]

DC_MIN_LEAGUE_MATCHES = 150
DC_MIN_TEAM_MATCHES   = 5
XGB_MIN_TRAIN         = 300
XGB_MIN_CALIB         = 80
KELLY_FRACTION        = 0.25
KELLY_MAX_STAKE       = 0.05
MIN_ROI_SAMPLE        = 100

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

LEAGUES: list[tuple[str, str, str]] = [
    ("eng.1","Premier League","🏴󠁧󠁢󠁥󠁮󠁧󠁿"), ("eng.2","Championship","🏴󠁧󠁢󠁥󠁮󠁧󠁿"),
    ("eng.3","League One","🏴󠁧󠁢󠁥󠁮󠁧󠁿"), ("eng.4","League Two","🏴󠁧󠁢󠁥󠁮󠁧󠁿"),
    ("esp.1","La Liga","🇪🇸"), ("esp.2","Segunda División","🇪🇸"),
    ("ger.1","Bundesliga","🇩🇪"), ("ger.2","2. Bundesliga","🇩🇪"),
    ("ita.1","Serie A","🇮🇹"), ("ita.2","Serie B","🇮🇹"),
    ("fra.1","Ligue 1","🇫🇷"), ("fra.2","Ligue 2","🇫🇷"),
    ("ned.1","Eredivisie","🇳🇱"), ("por.1","Primeira Liga","🇵🇹"),
    ("sco.1","Scottish Premiership","🏴󠁧󠁢󠁳󠁣󠁴󠁿"),
    ("tur.1","Süper Lig","🇹🇷"), ("bel.1","Belgian Pro League","🇧🇪"),
    ("usa.1","MLS","🇺🇸"), ("bra.1","Brasileirão","🇧🇷"),
    ("arg.1","Primera División","🇦🇷"), ("mex.1","Liga MX","🇲🇽"),
    ("jpn.1","J1 League","🇯🇵"), ("sau.1","Saudi Pro League","🇸🇦"),
    ("uefa.champions","Champions League","🏆"), ("uefa.europa","Europa League","🟠"),
]

TIMEZONE_OPTIONS = [
    "UTC", "Africa/Johannesburg", "Europe/London", "Europe/Paris",
    "Europe/Berlin", "America/New_York", "America/Sao_Paulo",
    "Asia/Dubai", "Asia/Tokyo", "Australia/Sydney",
]

DEFAULT_WEIGHTS: dict[str, float] = {
    "poisson":      0.35,
    "dixon_coles":  0.30,
    "bayesian":     0.20,
    "historical":   0.15,
}

FEATURE_COLS: list[str] = [
    "home_avg_scored", "home_avg_conceded",
    "away_avg_scored", "away_avg_conceded",
    "home_cs_rate", "away_cs_rate",
    "home_under15_rate", "away_under15_rate",
    "home_form3", "away_form3",
    "home_n_clipped", "away_n_clipped",
    "h2h_avg_total", "poisson_total_xg",
]

# ══════════════════════════════════════════════════════════════════════════════
#  CSS — STADIUM-AT-NIGHT v6 (Correct Score Edition)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Barlow+Condensed:wght@400;600;700&family=Barlow:wght@400;500&display=swap');

:root {
  --bg:       #040b04;
  --surface:  #0a160a;
  --card:     #0d1b0d;
  --border:   #183018;
  --green:    #39ff14;
  --green2:   #00c853;
  --gold:     #ffb300;
  --gold2:    #ff8f00;
  --cyan:     #00e5ff;
  --red:      #ff1744;
  --purple:   #ea80fc;
  --orange:   #ff6d00;
  --blue:     #2979ff;
  --teal:     #1de9b6;
  --text:     #d4f0d4;
  --muted:    #4e724e;
}

html, body, .stApp { background: var(--bg) !important; font-family: 'Barlow', sans-serif; color: var(--text); }

.stApp::before {
  content: '';
  position: fixed; inset: 0;
  background-image:
    linear-gradient(rgba(57,255,20,0.015) 1px, transparent 1px),
    linear-gradient(90deg, rgba(57,255,20,0.015) 1px, transparent 1px);
  background-size: 60px 60px;
  animation: gridMove 30s linear infinite;
  pointer-events: none; z-index: 0;
}
@keyframes gridMove { 100% { background-position: 60px 60px, 60px 60px; } }

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 0.5rem !important; max-width: 1400px; position: relative; z-index: 1; }

/* ── Hero ── */
.zeus-hero { text-align: center; padding: 22px 0 8px; }
.zeus-logo {
  font-family: 'Bebas Neue', cursive; font-size: 5.5rem; letter-spacing: 12px; line-height: 1;
  background: linear-gradient(135deg, #39ff14 0%, #69ff47 40%, #ffb300 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
  animation: logoGlow 4s ease-in-out infinite;
}
@keyframes logoGlow {
  0%,100% { filter: drop-shadow(0 0 8px rgba(57,255,20,0.4)); }
  50%      { filter: drop-shadow(0 0 28px rgba(57,255,20,0.9)); }
}
.zeus-tagline { font-family:'Barlow Condensed',sans-serif; font-size:0.78rem; letter-spacing:4px; text-transform:uppercase; color:var(--muted); margin-top:4px; }
.zeus-version { font-family:'Barlow Condensed',sans-serif; font-size:0.66rem; letter-spacing:3px; text-transform:uppercase; color:var(--cyan); margin-top:2px; opacity:0.75; }
.zeus-bar { width:80px; height:2px; background:linear-gradient(90deg,transparent,var(--green),transparent); margin:12px auto 0; animation:barPulse 2s ease-in-out infinite; }
@keyframes barPulse { 0%,100%{width:80px;opacity:.6;} 50%{width:200px;opacity:1;} }

/* ── Metrics ── */
.metrics-row { display:flex; gap:10px; margin:14px 0; flex-wrap:wrap; }
.metric-box { flex:1; min-width:90px; background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:12px 14px; text-align:center; transition:border-color .3s; }
.metric-box:hover { border-color:var(--green); }
.metric-val { font-family:'Bebas Neue',cursive; font-size:2rem; color:var(--green); line-height:1; display:block; }
.metric-val.gold   { color:var(--gold); }
.metric-val.cyan   { color:var(--cyan); }
.metric-val.purple { color:var(--purple); }
.metric-val.red    { color:var(--red); }
.metric-val.teal   { color:var(--teal); }
.metric-val.blue   { color:var(--blue); }
.metric-lbl { font-family:'Barlow Condensed',sans-serif; font-size:0.67rem; color:var(--muted); text-transform:uppercase; letter-spacing:1.5px; }

/* ── Scan line ── */
.scan-line { font-family:'Barlow Condensed',sans-serif; font-size:0.78rem; color:var(--green); letter-spacing:3px; text-transform:uppercase; text-align:center; padding:8px; animation:scanFade .9s ease-in-out infinite; }
@keyframes scanFade { 0%,100%{opacity:1;} 50%{opacity:0.2;} }

/* ── Score Matrix ── */
.matrix-cell {
  display:inline-flex; align-items:center; justify-content:center;
  border-radius:6px; font-family:'Bebas Neue',cursive; font-size:0.85rem;
  letter-spacing:1px; margin:1px; min-width:52px; min-height:40px;
  transition:transform .15s, box-shadow .15s; cursor:default;
  position:relative;
}
.matrix-cell:hover { transform:scale(1.12); box-shadow:0 0 16px rgba(57,255,20,.4); z-index:10; }
.matrix-header { font-family:'Barlow Condensed',sans-serif; font-size:0.68rem; color:var(--muted); text-align:center; padding:2px; }

/* ── Pick cards ── */
.pick-card {
  background:var(--card); border:1px solid var(--border); border-radius:18px; padding:22px 26px; margin:14px 0;
  position:relative; overflow:hidden; opacity:0;
  animation:cardReveal .5s ease forwards; transition:transform .25s, box-shadow .25s;
}
.pick-card:hover { transform:translateY(-4px); box-shadow:0 14px 44px rgba(57,255,20,.14); }
.pick-card:nth-child(1){animation-delay:.04s} .pick-card:nth-child(2){animation-delay:.12s}
.pick-card:nth-child(3){animation-delay:.20s} .pick-card:nth-child(4){animation-delay:.28s}
.pick-card:nth-child(5){animation-delay:.36s}
@keyframes cardReveal { from{opacity:0;transform:translateY(18px);} to{opacity:1;transform:translateY(0);} }

.pick-card.elite  { border-color:var(--gold);   background:linear-gradient(135deg,#0d1b0d 0%,#1a1400 100%); animation:cardReveal .5s ease forwards,eliteGlow 3s ease-in-out infinite; }
.pick-card.strong { border-color:var(--green2); }
.pick-card.live   { border-color:var(--red);    background:linear-gradient(135deg,#0d1b0d 0%,#1a0000 100%); animation:cardReveal .5s ease forwards,liveGlow 1.5s ease-in-out infinite; }
@keyframes eliteGlow { 0%,100%{box-shadow:0 0 16px rgba(255,179,0,.1);} 50%{box-shadow:0 0 44px rgba(255,179,0,.32);} }
@keyframes liveGlow  { 0%,100%{box-shadow:0 0 16px rgba(255,23,68,.2);}  50%{box-shadow:0 0 44px rgba(255,23,68,.5);} }

.rank-badge { position:absolute; top:14px; right:20px; font-family:'Bebas Neue',cursive; font-size:4rem; line-height:1; color:rgba(57,255,20,.05); pointer-events:none; user-select:none; }
.card-league { font-family:'Barlow Condensed',sans-serif; font-size:0.7rem; letter-spacing:3px; text-transform:uppercase; color:var(--muted); margin-bottom:6px; }
.card-teams { font-family:'Bebas Neue',cursive; font-size:2rem; letter-spacing:3px; color:var(--text); line-height:1.1; margin-bottom:10px; }
.card-vs { color:var(--muted); font-size:1rem; padding:0 8px; }

.conf-track { background:rgba(255,255,255,.06); border-radius:999px; height:6px; margin:8px 0 10px; overflow:hidden; }
.conf-fill  { height:100%; border-radius:999px; animation:fillBar 1.2s cubic-bezier(.22,1,.36,1) forwards; transform-origin:left; }
.conf-fill.elite  { background:linear-gradient(90deg,var(--gold2),var(--gold)); }
.conf-fill.strong { background:linear-gradient(90deg,var(--green2),var(--green)); }
.conf-fill.live   { background:linear-gradient(90deg,#ff1744,#ff6d00); }
@keyframes fillBar { from{width:0 !important;} }

.conf-row { display:flex; justify-content:space-between; align-items:center; margin-bottom:4px; }
.conf-pct { font-family:'Bebas Neue',cursive; font-size:1.6rem; letter-spacing:2px; }
.conf-pct.elite  { color:var(--gold); }
.conf-pct.strong { color:var(--green); }
.conf-pct.live   { color:var(--red); }

.tier-chip { font-family:'Barlow Condensed',sans-serif; font-size:0.7rem; font-weight:700; letter-spacing:2px; text-transform:uppercase; padding:3px 10px; border-radius:999px; }
.tier-chip.elite  { background:rgba(255,179,0,.15);  color:var(--gold);  border:1px solid rgba(255,179,0,.4); }
.tier-chip.strong { background:rgba(57,255,20,.1);   color:var(--green); border:1px solid rgba(57,255,20,.3); }
.tier-chip.live   { background:rgba(255,23,68,.15);  color:var(--red);   border:1px solid rgba(255,23,68,.4); }

.pills-row { display:flex; gap:6px; flex-wrap:wrap; margin-top:10px; }
.pill { font-family:'Barlow Condensed',sans-serif; font-size:0.73rem; letter-spacing:1px; padding:3px 9px; border-radius:6px; white-space:nowrap; }
.pill-time   { background:rgba(57,255,20,.08);  color:var(--green);  border:1px solid rgba(57,255,20,.2); }
.pill-xg     { background:rgba(255,179,0,.08);  color:var(--gold);   border:1px solid rgba(255,179,0,.2); }
.pill-score  { background:rgba(0,229,255,.1);   color:var(--cyan);   border:1px solid rgba(0,229,255,.3); font-weight:700; font-size:0.85rem; }
.pill-edge   { background:rgba(57,255,20,.12);  color:var(--green);  border:1px solid rgba(57,255,20,.3); font-weight:700; }
.pill-warn   { background:rgba(255,23,68,.08);  color:var(--red);    border:1px solid rgba(255,23,68,.2); }
.pill-h2h    { background:rgba(255,64,64,.08);  color:#ff6464;       border:1px solid rgba(255,64,64,.2); }
.pill-learn  { background:rgba(0,200,83,.08);   color:#00c853;       border:1px solid rgba(0,200,83,.2); }
.pill-live   { background:rgba(255,23,68,.15);  color:var(--red);    border:1px solid rgba(255,23,68,.4); animation:scanFade .9s ease-in-out infinite; }

.ai-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:6px; margin-top:10px; }
.ai-factor { background:rgba(57,255,20,.04); border:1px solid rgba(57,255,20,.1); border-radius:8px; padding:6px 8px; text-align:center; }
.ai-factor-val { font-family:'Bebas Neue',cursive; font-size:1.1rem; color:var(--green); display:block; line-height:1; }
.ai-factor-val.gold   { color:var(--gold); }
.ai-factor-val.cyan   { color:var(--cyan); }
.ai-factor-val.purple { color:var(--purple); }
.ai-factor-val.teal   { color:var(--teal); }
.ai-factor-val.red    { color:var(--red); }
.ai-factor-lbl { font-family:'Barlow Condensed',sans-serif; font-size:0.62rem; color:var(--muted); text-transform:uppercase; letter-spacing:1px; }

.card-reason { font-family:'Barlow',sans-serif; font-size:0.8rem; color:var(--muted); margin-top:10px; line-height:1.55; border-left:2px solid var(--border); padding-left:10px; }
.countdown { font-family:'Bebas Neue',cursive; font-size:0.85rem; letter-spacing:2px; color:var(--green); }
.live-badge { font-family:'Bebas Neue',cursive; font-size:0.85rem; letter-spacing:3px; color:var(--red); animation:scanFade .7s ease-in-out infinite; }
.no-picks { text-align:center; padding:52px 24px; font-family:'Barlow Condensed',sans-serif; font-size:1.1rem; color:var(--muted); letter-spacing:2px; }
.no-picks-icon { font-size:3rem; display:block; margin-bottom:12px; }

/* ── Health banners ── */
.health-ok   { background:rgba(57,255,20,.07); border:1px solid rgba(57,255,20,.25); border-radius:8px; padding:8px 14px; font-family:'Barlow Condensed',sans-serif; font-size:0.8rem; color:var(--green); letter-spacing:1px; margin-bottom:12px; }
.health-warn { background:rgba(255,179,0,.07); border:1px solid rgba(255,179,0,.25); border-radius:8px; padding:8px 14px; font-family:'Barlow Condensed',sans-serif; font-size:0.8rem; color:var(--gold);  letter-spacing:1px; margin-bottom:12px; }
.health-fail { background:rgba(255,23,68,.07); border:1px solid rgba(255,23,68,.25);  border-radius:8px; padding:8px 14px; font-family:'Barlow Condensed',sans-serif; font-size:0.8rem; color:var(--red);   letter-spacing:1px; margin-bottom:12px; }

hr { border-color:rgba(57,255,20,.08) !important; }
.stTabs [data-baseweb="tab-list"] { background:var(--surface); border-radius:12px; padding:4px; gap:2px; border:1px solid var(--border); }
.stTabs [data-baseweb="tab"] { border-radius:8px; font-family:'Barlow Condensed',sans-serif; letter-spacing:1px; color:var(--muted); font-size:.9rem; }
.stTabs [aria-selected="true"] { background:rgba(57,255,20,.12) !important; color:var(--green) !important; }

/* Evolution chart container */
.chart-container { background:var(--surface); border:1px solid var(--border); border-radius:16px; padding:16px; margin:12px 0; }
.chart-title { font-family:'Bebas Neue',cursive; font-size:1.2rem; letter-spacing:3px; color:var(--cyan); margin-bottom:8px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALIZATION
# ══════════════════════════════════════════════════════════════════════════════
def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "pipeline_health": {},
        "user_timezone": "UTC",
        "xgb_model": None,
        "dc_models": {},
        "refresh_count": 0,
        "iteration_log": [],
        "zeus_ready": False,
        "live_matches_cache": {},
        "last_event_hashes": {},
        "bg_thread_started": False,
        "model_initialized": False,
        "track_scores": DEFAULT_TRACK_SCORES,
        "selected_match_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_session_state()


# ══════════════════════════════════════════════════════════════════════════════
#  DATABASE — SQLite schema + helpers
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def get_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row

    conn.execute("""
        CREATE TABLE IF NOT EXISTS correct_score_snapshots (
            match_id        TEXT,
            home_team       TEXT,
            away_team       TEXT,
            league_id       TEXT DEFAULT '',
            timestamp       TEXT,
            home_score      INTEGER DEFAULT -1,
            away_score      INTEGER DEFAULT -1,
            minute          INTEGER DEFAULT 0,
            events_hash     TEXT DEFAULT '',
            poisson_matrix  TEXT,
            dc_matrix       TEXT,
            bayesian_matrix TEXT,
            combined_matrix TEXT,
            ensemble_weights TEXT DEFAULT '{}',
            PRIMARY KEY (match_id, timestamp)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS api_cache (
            cache_key TEXT PRIMARY KEY, data TEXT, ts REAL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS match_results (
            match_id     TEXT PRIMARY KEY,
            league_id    TEXT,
            home_team    TEXT,
            away_team    TEXT,
            home_goals   INTEGER,
            away_goals   INTEGER,
            match_date   TEXT,
            validated    INTEGER DEFAULT 0,
            created_at   TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_log (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            source     TEXT,
            status     TEXT,
            message    TEXT,
            rows       INTEGER DEFAULT 0,
            latency_ms REAL DEFAULT 0,
            logged_at  TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS ensemble_weights (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            weights TEXT,
            wins    INTEGER DEFAULT 0,
            losses  INTEGER DEFAULT 0,
            updates INTEGER DEFAULT 0,
            updated_at TEXT
        )
    """)

    # Auto-migrate snapshots table
    for col, defval in [
        ("league_id", "''"), ("home_score", "-1"), ("away_score", "-1"),
        ("minute", "0"), ("events_hash", "''"), ("dc_matrix", "null"),
        ("bayesian_matrix", "null"), ("ensemble_weights", "'{}'"),
    ]:
        try:
            conn.execute(f"ALTER TABLE correct_score_snapshots ADD COLUMN {col} TEXT DEFAULT {defval}")
        except Exception:
            pass

    conn.commit()
    _init_ensemble_weights(conn)
    return conn


def _init_ensemble_weights(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT COUNT(*) FROM ensemble_weights").fetchone()
    if row and row[0] == 0:
        conn.execute(
            "INSERT INTO ensemble_weights (weights, updated_at) VALUES (?,?)",
            (json.dumps(DEFAULT_WEIGHTS), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        )
        conn.commit()


def get_ensemble_weights() -> dict[str, float]:
    try:
        conn = get_db()
        row = conn.execute(
            "SELECT weights FROM ensemble_weights ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row:
            w = json.loads(row[0])
            total = sum(w.values())
            if total > 0:
                return {k: v / total for k, v in w.items()}
    except Exception:
        pass
    return dict(DEFAULT_WEIGHTS)


def update_ensemble_weights(factors: dict[str, float], won: bool) -> None:
    try:
        conn = get_db()
        current = get_ensemble_weights()
        signal = 1.0 if won else -0.5
        new_w: dict[str, float] = {}
        for k, w in current.items():
            delta = LEARNING_RATE * signal * (factors.get(k, 0.5) - 0.5)
            new_w[k] = max(0.05, min(0.70, w + delta))
        total = sum(new_w.values())
        if total > 0:
            new_w = {k: v / total for k, v in new_w.items()}
        result_col = "wins" if won else "losses"
        conn.execute(
            f"""UPDATE ensemble_weights SET weights=?,{result_col}={result_col}+1,
                updates=updates+1, updated_at=? WHERE id=(SELECT MAX(id) FROM ensemble_weights)""",
            (json.dumps(new_w), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        )
        conn.commit()
    except Exception:
        pass


def cache_get(key: str, ttl: int) -> Optional[Any]:
    try:
        conn = get_db()
        row = conn.execute("SELECT data, ts FROM api_cache WHERE cache_key=?", (key,)).fetchone()
        if row and (time.time() - row[1]) < ttl:
            return json.loads(row[0])
    except Exception:
        pass
    return None


def cache_set(key: str, data: Any) -> None:
    try:
        conn = get_db()
        conn.execute(
            "INSERT OR REPLACE INTO api_cache VALUES (?,?,?)",
            (key, json.dumps(data, default=str), time.time())
        )
        conn.commit()
    except Exception:
        pass


def log_pipeline(source: str, status: str, message: str, rows: int = 0, latency_ms: float = 0.0) -> None:
    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO pipeline_log (source,status,message,rows,latency_ms,logged_at) VALUES (?,?,?,?,?,?)",
            (source, status, message, rows, latency_ms,
             datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        )
        conn.commit()
        st.session_state["pipeline_health"][source] = {
            "status": status, "message": message, "rows": rows,
            "latency_ms": latency_ms, "timestamp": datetime.now(timezone.utc),
        }
    except Exception:
        pass


def store_match_result(
    league_id: str, home_team: str, away_team: str,
    home_goals: int, away_goals: int, match_date: str
) -> None:
    match_id = hashlib.md5(
        f"{match_date[:10]}_{home_team}_{away_team}_{league_id}".encode()
    ).hexdigest()[:16]
    try:
        conn = get_db()
        conn.execute(
            """INSERT OR IGNORE INTO match_results
               (match_id,league_id,home_team,away_team,home_goals,away_goals,
                match_date,validated,created_at)
               VALUES (?,?,?,?,?,?,?,1,?)""",
            (match_id, league_id, home_team, away_team, home_goals, away_goals,
             match_date, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        )
        conn.commit()
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
#  TIMEZONE UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def display_datetime(dt: datetime, user_tz_str: str = "UTC") -> str:
    try:
        user_tz = pytz.timezone(user_tz_str)
        return dt.astimezone(user_tz).strftime("%d %b · %H:%M %Z")
    except Exception:
        return dt.strftime("%d %b · %H:%M UTC")


def parse_utc(utc_str: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
    except Exception:
        return None


def in_window(utc_str: str) -> bool:
    dt = parse_utc(utc_str)
    if not dt:
        return False
    n = now_utc()
    # Include games from 2h ago (in case live) up to WINDOW_HOURS ahead
    return n - timedelta(hours=2) <= dt <= n + timedelta(hours=WINDOW_HOURS)


def minutes_to_kickoff(utc_str: str) -> int:
    dt = parse_utc(utc_str)
    if not dt:
        return 9999
    return max(0, int((dt - now_utc()).total_seconds() / 60))


def format_kickoff(utc_str: str) -> str:
    tz_str = st.session_state.get("user_timezone", "UTC")
    dt = parse_utc(utc_str)
    if not dt:
        return "—"
    return display_datetime(dt, tz_str)


# ══════════════════════════════════════════════════════════════════════════════
#  HTTP HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def safe_get(
    url: str, params: Optional[dict] = None,
    headers: Optional[dict] = None, timeout: int = 6, retries: int = 1,
) -> Optional[dict]:
    h = {**HTTP_HEADERS, **(headers or {})}
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, headers=h, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError as e:
            code = e.response.status_code if e.response else 0
            if code in (401, 403):
                return None
            if attempt < retries:
                time.sleep(0.5)
        except Exception:
            if attempt < retries:
                time.sleep(0.5)
    return None


def _parse_score(raw: Any) -> int:
    if raw is None:
        return 0
    if isinstance(raw, dict):
        raw = raw.get("value", raw.get("displayValue", 0))
    try:
        return int(float(str(raw)))
    except (ValueError, TypeError):
        return 0


# ══════════════════════════════════════════════════════════════════════════════
#  ESPN DATA FETCHERS
# ══════════════════════════════════════════════════════════════════════════════
def fetch_scoreboard(league_id: str) -> list[dict]:
    result: list[dict] = []
    for delta in [0, 1, 2]:
        date_str = (now_utc() + timedelta(days=delta)).strftime("%Y%m%d")
        key = f"sb_{league_id}_{date_str}"
        cached = cache_get(key, ttl=300)
        if cached is not None:
            result.extend(cached)
            continue
        t0 = time.time()
        data = safe_get(f"{ESPN_SOCCER}/{league_id}/scoreboard", params={"dates": date_str})
        latency = (time.time() - t0) * 1000
        if not data:
            continue
        events: list[dict] = []
        for ev in data.get("events", []):
            comps = ev.get("competitions", [])
            if not comps:
                continue
            comp = comps[0]
            competitors = comp.get("competitors", [])
            if len(competitors) < 2:
                continue
            home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
            status_type = comp.get("status", {}).get("type", {})
            period      = comp.get("status", {}).get("period", 1)
            clock_val   = comp.get("status", {}).get("displayClock", "0:00")
            hs  = _parse_score(home_c.get("score"))
            ags = _parse_score(away_c.get("score"))
            events.append({
                "event_id":   ev.get("id", ""),
                "date":       ev.get("date", ""),
                "home_id":    str(home_c.get("team", {}).get("id", "")),
                "home_name":  home_c.get("team", {}).get("displayName", ""),
                "away_id":    str(away_c.get("team", {}).get("id", "")),
                "away_name":  away_c.get("team", {}).get("displayName", ""),
                "status":     status_type.get("name", ""),
                "completed":  status_type.get("completed", False),
                "live":       status_type.get("name", "").lower() in ("in progress", "halftime"),
                "home_score": hs,
                "away_score": ags,
                "minute":     int(period) * 45 if period else 0,
                "clock":      clock_val,
                "league_id":  league_id,
            })
        cache_set(key, events)
        result.extend(events)
        if events:
            log_pipeline("espn_scoreboard", "ok", f"{league_id}: {len(events)} events",
                         rows=len(events), latency_ms=latency)
    return result


def fetch_team_schedule_espn(league_id: str, team_id: str) -> list[dict]:
    date_tag = now_utc().strftime("%Y%m%d")
    key = f"sched_{league_id}_{team_id}_{date_tag}"
    cached = cache_get(key, ttl=3600)
    if cached is not None:
        return cached
    data = safe_get(f"{ESPN_SOCCER}/{league_id}/teams/{team_id}/schedule")
    if not data:
        return []
    games: list[dict] = []
    for ev in data.get("events", []):
        comps = ev.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]
        if not comp.get("status", {}).get("type", {}).get("completed", False):
            continue
        competitors = comp.get("competitors", [])
        if len(competitors) < 2:
            continue
        home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
        away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
        hs = _parse_score(home_c.get("score"))
        ags = _parse_score(away_c.get("score"))
        ev_date = ev.get("date", "")
        if hs < 0 or ags < 0 or hs > 15 or ags > 15:
            continue
        games.append({
            "date": ev_date,
            "home_name": home_c.get("team", {}).get("displayName", ""),
            "away_name": away_c.get("team", {}).get("displayName", ""),
            "home_score": hs, "away_score": ags, "total": hs + ags,
        })
        store_match_result(league_id,
            home_c.get("team", {}).get("displayName", ""),
            away_c.get("team", {}).get("displayName", ""),
            hs, ags, ev_date)
    games.sort(key=lambda g: g["date"])
    games = games[-HISTORY_GAMES:]
    cache_set(key, games)
    return games


def fetch_team_schedule(league_id: str, team_id: str, team_name: str) -> list[dict]:
    return fetch_team_schedule_espn(league_id, team_id)


# ══════════════════════════════════════════════════════════════════════════════
#  STATISTICS ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def safe_mean(lst: list) -> float:
    return float(np.mean(lst)) if lst else 0.0


def team_stats(games: list[dict], team_name: str) -> Optional[dict]:
    completed = [g for g in games if g.get("home_score", -1) >= 0 and g.get("away_score", -1) >= 0]
    if len(completed) < MIN_GAMES:
        return None
    all_sc, all_co, all_tot = [], [], []
    home_sc_list, home_co_list = [], []
    away_sc_list, away_co_list = [], []
    for g in completed:
        is_home = g.get("home_name", "") == team_name
        sc = g["home_score"] if is_home else g["away_score"]
        co = g["away_score"] if is_home else g["home_score"]
        all_sc.append(sc); all_co.append(co); all_tot.append(sc + co)
        if is_home:
            home_sc_list.append(sc); home_co_list.append(co)
        else:
            away_sc_list.append(sc); away_co_list.append(co)
    n = len(completed)
    avg_sc = safe_mean(all_sc)
    avg_co = safe_mean(all_co)
    avg_tot = safe_mean(all_tot)
    over15_r = sum(1 for t in all_tot if t > 1.5) / n
    under15_r = sum(1 for t in all_tot if t <= 1.0) / n
    cs_r = sum(1 for c in all_co if c == 0) / n
    home_cs = (sum(1 for c in home_co_list if c == 0) / len(home_co_list)) if home_co_list else cs_r
    away_cs = (sum(1 for c in away_co_list if c == 0) / len(away_co_list)) if away_co_list else cs_r
    home_under15 = (
        sum(1 for s, c in zip(home_sc_list, home_co_list) if (s + c) <= 1) / len(home_sc_list)
        if home_sc_list else under15_r
    )
    away_under15 = (
        sum(1 for s, c in zip(away_sc_list, away_co_list) if (s + c) <= 1) / len(away_sc_list)
        if away_sc_list else under15_r
    )
    home_avg_sc = safe_mean(home_sc_list) if home_sc_list else avg_sc
    away_avg_sc = safe_mean(away_sc_list) if away_sc_list else avg_sc
    home_avg_co = safe_mean(home_co_list) if home_co_list else avg_co
    away_avg_co = safe_mean(away_co_list) if away_co_list else avg_co
    recent5 = all_tot[-5:] if n >= 5 else all_tot
    older   = all_tot[:-5] if n > 5 else all_tot
    form_score = max(0.0, min(1.0, 0.5 + (safe_mean(recent5) - safe_mean(older)) / 4.0))
    last3_avg = safe_mean(all_tot[-3:]) if n >= 3 else avg_tot
    return {
        "n": n, "avg_scored": avg_sc, "avg_conceded": avg_co, "avg_total": avg_tot,
        "over15_rate": over15_r, "under15_rate": under15_r,
        "cs_rate": cs_r, "home_cs_rate": home_cs, "away_cs_rate": away_cs,
        "home_under15_rate": home_under15, "away_under15_rate": away_under15,
        "home_avg_scored": home_avg_sc, "away_avg_scored": away_avg_sc,
        "home_avg_conceded": home_avg_co, "away_avg_conceded": away_avg_co,
        "form_score": form_score, "last3_avg": last3_avg,
    }


def get_h2h_stats(
    home_sched: list[dict], away_sched: list[dict],
    home_name: str, away_name: str
) -> Optional[dict]:
    seen: set[str] = set()
    totals = []
    for g in home_sched + away_sched:
        gk = f"{g.get('date','')[:10]}_{g.get('home_name','')}_{g.get('away_name','')}"
        if gk in seen:
            continue
        seen.add(gk)
        names = {g.get("home_name", ""), g.get("away_name", "")}
        if {home_name, away_name} != names:
            continue
        totals.append(g.get("home_score", 0) + g.get("away_score", 0))
    if len(totals) < 3:
        return None
    return {"avg_total": safe_mean(totals), "count": len(totals)}


# ══════════════════════════════════════════════════════════════════════════════
#  POISSON MATHEMATICS ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def _pois_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    try:
        return (lam ** k) * math.exp(-lam) / math.factorial(k)
    except Exception:
        return 0.0


def generate_poisson_matrix(
    home_avg: float, away_avg: float, max_goals: int = MAX_GOALS
) -> np.ndarray:
    """Full (max_goals+1)×(max_goals+1) joint Poisson probability matrix."""
    home_avg = max(0.05, float(home_avg))
    away_avg = max(0.05, float(away_avg))
    matrix = np.zeros((max_goals + 1, max_goals + 1))
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            matrix[h, a] = _pois_pmf(h, home_avg) * _pois_pmf(a, away_avg)
    total = matrix.sum()
    if total > 0:
        matrix /= total
    return matrix


def compute_xg(home_st: dict, away_st: dict) -> tuple[float, float]:
    xg_h = 0.55 * home_st["home_avg_scored"] + 0.45 * away_st["away_avg_conceded"]
    xg_a = 0.55 * away_st["away_avg_scored"] + 0.45 * home_st["home_avg_conceded"]
    return max(0.05, xg_h), max(0.05, xg_a)


def best_single_prediction(matrix: np.ndarray) -> dict:
    """Return single highest-confidence correct score prediction."""
    flat = [
        {"score": f"{h}-{a}", "probability": float(matrix[h, a]), "h": h, "a": a}
        for h in range(MAX_GOALS + 1)
        for a in range(MAX_GOALS + 1)
    ]
    flat.sort(key=lambda x: x["probability"], reverse=True)
    return flat[0] if flat else {"score": "1-0", "probability": 0.0, "h": 1, "a": 0}


def compute_ht_prediction(xg_h: float, xg_a: float,
                           home_st: dict, away_st: dict) -> dict:
    """
    Predict halftime correct score.
    Uses ~45% of full-match xG (goals arrive roughly uniformly across 90 min)
    blended with defensive stats to sharpen the halftime distribution.
    """
    ht_xg_h = xg_h * 0.44
    ht_xg_a = xg_a * 0.44
    # Weight defensive solidity more at HT (fewer goals in first half on average)
    cs_adj = 0.5 * (home_st.get("home_cs_rate", 0.25) + away_st.get("away_cs_rate", 0.25))
    ht_xg_h = max(0.04, ht_xg_h * (1.0 - 0.3 * cs_adj))
    ht_xg_a = max(0.04, ht_xg_a * (1.0 - 0.3 * cs_adj))
    ht_matrix = generate_poisson_matrix(ht_xg_h, ht_xg_a, max_goals=3)  # HT scores capped at 3
    # Sharpen: reduce noise by raising probs to a power and renormalising
    sharpened = np.power(ht_matrix, 1.4)
    total = sharpened.sum()
    if total > 0:
        sharpened /= total
    flat = [
        {"score": f"{h}-{a}", "probability": float(sharpened[h, a])}
        for h in range(4) for a in range(4)
    ]
    flat.sort(key=lambda x: x["probability"], reverse=True)
    return flat[0] if flat else {"score": "0-0", "probability": 0.0}


def sharpen_ft_matrix(matrix: np.ndarray, power: float = 1.55) -> np.ndarray:
    """
    Raise the combined matrix to a power to concentrate mass on the top score.
    This reduces diffusion across many scorelines and produces one clear prediction.
    """
    sharpened = np.power(np.clip(matrix, 0, None), power)
    total = sharpened.sum()
    if total > 0:
        sharpened /= total
    return sharpened


# ══════════════════════════════════════════════════════════════════════════════
#  DIXON-COLES MODEL
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class DixonColesResult:
    fitted: bool
    attack: dict[str, float] = field(default_factory=dict)
    defense: dict[str, float] = field(default_factory=dict)
    home_adv: float = 0.1
    rho: float = -0.1
    warning: Optional[str] = None
    n_matches: int = 0
    fit_date: Optional[str] = None


def _dc_tau(h: int, a: int, lam1: float, lam2: float, rho: float) -> float:
    if h == 0 and a == 0: return 1.0 - lam1 * lam2 * rho
    if h == 1 and a == 0: return 1.0 + lam1 * rho
    if h == 0 and a == 1: return 1.0 + lam2 * rho
    if h == 1 and a == 1: return 1.0 - rho
    return 1.0


def _dc_neg_loglik(
    params: np.ndarray, teams: list[str],
    home_idx: np.ndarray, away_idx: np.ndarray,
    home_goals: np.ndarray, away_goals: np.ndarray,
    weights: np.ndarray,
) -> float:
    n_teams  = len(teams)
    attack   = params[:n_teams]
    defense  = params[n_teams:2*n_teams]
    home_adv = params[2*n_teams]
    rho      = params[2*n_teams + 1]
    total    = 0.0
    for i in range(len(home_goals)):
        h_idx, a_idx = home_idx[i], away_idx[i]
        hg, ag = int(home_goals[i]), int(away_goals[i])
        lam1 = max(1e-6, math.exp(attack[h_idx] - defense[a_idx] + home_adv))
        lam2 = max(1e-6, math.exp(attack[a_idx] - defense[h_idx]))
        tau  = _dc_tau(hg, ag, lam1, lam2, rho)
        if tau <= 0:
            total += weights[i] * -20.0
            continue
        ll = (math.log(tau) + hg * math.log(lam1) - lam1 + ag * math.log(lam2) - lam2)
        total -= weights[i] * ll
    reg = 0.01
    total += reg * float(np.sum(attack**2)) + reg * float(np.sum(defense**2))
    return total


def fit_dixon_coles(league_id: str) -> DixonColesResult:
    try:
        conn = get_db()
        rows = conn.execute(
            """SELECT home_team, away_team, home_goals, away_goals, match_date
               FROM match_results WHERE league_id=? AND validated=1 ORDER BY match_date""",
            (league_id,)
        ).fetchall()
    except Exception as e:
        return DixonColesResult(fitted=False, warning=f"DB error: {e}")
    n = len(rows)
    if n < DC_MIN_LEAGUE_MATCHES:
        return DixonColesResult(fitted=False, n_matches=n,
            warning=f"Only {n} matches (need {DC_MIN_LEAGUE_MATCHES})")
    home_teams = [r[0] for r in rows]; away_teams = [r[1] for r in rows]
    home_goals = np.array([int(r[2]) for r in rows])
    away_goals = np.array([int(r[3]) for r in rows])
    dates      = [r[4] for r in rows]
    teams      = sorted(set(home_teams) | set(away_teams))
    n_teams    = len(teams)
    team_idx   = {t: i for i, t in enumerate(teams)}
    home_idx   = np.array([team_idx[t] for t in home_teams])
    away_idx   = np.array([team_idx[t] for t in away_teams])
    today = now_utc()
    weights = np.array([
        math.exp(-0.0065 * max(0, (today - datetime.fromisoformat(
            d.replace("Z", "+00:00"))).days)) if d else 0.5 for d in dates
    ])
    x0 = np.zeros(2*n_teams + 2); x0[2*n_teams] = 0.1; x0[2*n_teams + 1] = -0.1
    bounds = ([(-3, 3)]*n_teams + [(-3, 3)]*n_teams + [(-0.5, 1.0)] + [(-0.5, 0.5)])
    try:
        result = minimize(
            _dc_neg_loglik, x0=x0,
            args=(teams, home_idx, away_idx, home_goals, away_goals, weights),
            method="L-BFGS-B", bounds=bounds, options={"maxiter": 500},
        )
    except Exception as e:
        return DixonColesResult(fitted=False, warning=f"Optimizer error: {e}", n_matches=n)
    params = result.x
    return DixonColesResult(
        fitted=True,
        attack={teams[i]: float(params[i]) for i in range(n_teams)},
        defense={teams[i]: float(params[n_teams + i]) for i in range(n_teams)},
        home_adv=float(params[2*n_teams]),
        rho=float(params[2*n_teams + 1]),
        n_matches=n,
        fit_date=today.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def dc_score_matrix(
    dc: DixonColesResult,
    home_team: str, away_team: str,
    fallback_xg_h: float, fallback_xg_a: float,
    max_goals: int = MAX_GOALS,
) -> np.ndarray:
    """Generate Dixon-Coles correct score probability matrix."""
    if not dc.fitted:
        return generate_poisson_matrix(fallback_xg_h, fallback_xg_a, max_goals)
    mean_att = float(np.mean(list(dc.attack.values()))) if dc.attack else 0.0
    mean_def = float(np.mean(list(dc.defense.values()))) if dc.defense else 0.0
    att_h = dc.attack.get(home_team, mean_att)
    def_a = dc.defense.get(away_team, mean_def)
    att_a = dc.attack.get(away_team, mean_att)
    def_h = dc.defense.get(home_team, mean_def)
    lam1 = max(1e-6, math.exp(att_h - def_a + dc.home_adv))
    lam2 = max(1e-6, math.exp(att_a - def_h))
    matrix = np.zeros((max_goals + 1, max_goals + 1))
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            tau = _dc_tau(h, a, lam1, lam2, dc.rho)
            matrix[h, a] = max(0.0, tau * _pois_pmf(h, lam1) * _pois_pmf(a, lam2))
    total = matrix.sum()
    if total > 0:
        matrix /= total
    return matrix


def get_dc_model(league_id: str) -> DixonColesResult:
    cache_key = f"dc_{league_id}"
    dc_cache: dict = st.session_state.get("dc_models", {})
    if cache_key in dc_cache:
        return dc_cache[cache_key]
    dc = fit_dixon_coles(league_id)
    dc_cache[cache_key] = dc
    st.session_state["dc_models"] = dc_cache
    return dc


# ══════════════════════════════════════════════════════════════════════════════
#  BAYESIAN LIVE UPDATER
# ══════════════════════════════════════════════════════════════════════════════
def bayesian_update(matrix: np.ndarray, event: dict) -> np.ndarray:
    """
    Apply a live in-match event to update score probabilities.
    Handles goals (locks in scoreline floor), red cards, subs.
    """
    updated = np.copy(matrix)
    etype = event.get("type", "")
    team  = event.get("team", "")
    curr_h = event.get("current_home_score", 0)
    curr_a = event.get("current_away_score", 0)

    if etype == "goal":
        # Zero out impossible scores (below current scoreline)
        for h in range(MAX_GOALS + 1):
            for a in range(MAX_GOALS + 1):
                if h < curr_h or a < curr_a:
                    updated[h, a] = 0.0
                elif (team == "home" and h >= curr_h) or (team == "away" and a >= curr_a):
                    updated[h, a] *= 1.25
                else:
                    updated[h, a] *= 0.75

    elif etype == "red_card":
        # Penalise scoring potential of team that received card
        for h in range(MAX_GOALS + 1):
            for a in range(MAX_GOALS + 1):
                if team == "home" and h > curr_h:
                    updated[h, a] *= 0.80
                elif team == "away" and a > curr_a:
                    updated[h, a] *= 0.80

    elif etype == "sub":
        updated *= 1.01  # marginal boost

    elif etype == "minute_update":
        # Time-decay: reduce high-score scenarios as match progresses
        minute = event.get("minute", 0)
        time_factor = max(0.3, 1.0 - minute / 95.0)
        for h in range(MAX_GOALS + 1):
            for a in range(MAX_GOALS + 1):
                if (h + a) > 4:
                    updated[h, a] *= time_factor

    # Re-zero impossible scores and normalise
    for h in range(MAX_GOALS + 1):
        for a in range(MAX_GOALS + 1):
            if h < curr_h or a < curr_a:
                updated[h, a] = 0.0

    total = updated.sum()
    if total > 0:
        updated /= total
    return updated


# ══════════════════════════════════════════════════════════════════════════════
#  HISTORICAL SCORE DISTRIBUTION ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def historical_score_matrix(
    home_st: dict, away_st: dict, max_goals: int = MAX_GOALS
) -> np.ndarray:
    """
    Build a score probability matrix from historical averages.
    Uses venue-split stats for better calibration.
    """
    xg_h = 0.55 * home_st["home_avg_scored"] + 0.45 * away_st["away_avg_conceded"]
    xg_a = 0.55 * away_st["away_avg_scored"] + 0.45 * home_st["home_avg_conceded"]
    # Blend with clean sheet rates as a defensive signal
    cs_adj_h = 1.0 - home_st.get("home_cs_rate", 0.25)  # away scoring capacity
    cs_adj_a = 1.0 - away_st.get("away_cs_rate", 0.25)  # home scoring capacity
    lam_h = max(0.05, xg_h * 0.75 + home_st["home_avg_scored"] * 0.25) * cs_adj_h
    lam_a = max(0.05, xg_a * 0.75 + away_st["away_avg_scored"] * 0.25) * cs_adj_a
    return generate_poisson_matrix(lam_h, lam_a, max_goals)


# ══════════════════════════════════════════════════════════════════════════════
#  ENSEMBLE COMBINER
# ══════════════════════════════════════════════════════════════════════════════
def combine_ensemble(
    poisson_matrix: np.ndarray,
    dc_matrix: np.ndarray,
    bayesian_matrix: np.ndarray,
    historical_matrix: np.ndarray,
    weights: Optional[dict] = None,
) -> np.ndarray:
    """Weighted ensemble of four probability matrices."""
    if weights is None:
        weights = get_ensemble_weights()
    w_poi  = weights.get("poisson",     0.35)
    w_dc   = weights.get("dixon_coles", 0.30)
    w_bay  = weights.get("bayesian",    0.20)
    w_hist = weights.get("historical",  0.15)
    total_w = w_poi + w_dc + w_bay + w_hist
    if total_w <= 0:
        total_w = 1.0
    combined = (
        poisson_matrix    * w_poi  / total_w
        + dc_matrix       * w_dc   / total_w
        + bayesian_matrix * w_bay  / total_w
        + historical_matrix * w_hist / total_w
    )
    total = combined.sum()
    if total > 0:
        combined /= total
    return combined


# ══════════════════════════════════════════════════════════════════════════════
#  LIVE MATCH API + BACKGROUND POLLING THREAD
# ══════════════════════════════════════════════════════════════════════════════
def fetch_live_matches_api() -> list[dict]:
    """Fetch live matches from configured API (returns [] if not configured)."""
    if not LIVE_MATCH_API or not LIVE_MATCH_API_KEY:
        return []
    headers = {"Authorization": f"Bearer {LIVE_MATCH_API_KEY}"}
    try:
        resp = requests.get(LIVE_MATCH_API, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            return []
        return [m for m in data if isinstance(m, dict) and m.get("sport", "").lower() == "soccer"]
    except Exception as exc:
        logger.warning("fetch_live_matches_api error: %s", exc)
        return []


def deterministic_event_hash(events: list) -> str:
    payload = json.dumps(events, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _compute_and_store_snapshot(
    match_id: str, home_name: str, away_name: str,
    league_id: str, home_avg: float, away_avg: float,
    events: list, home_score: int = -1, away_score: int = -1,
    minute: int = 0,
) -> None:
    """Compute all four matrices and store a snapshot in the DB."""
    # 1. Poisson
    poisson_matrix = generate_poisson_matrix(home_avg, away_avg)

    # 2. Dixon-Coles (from pre-match historical data)
    dc = get_dc_model(league_id) if league_id else DixonColesResult(fitted=False)
    dc_matrix = dc_score_matrix(dc, home_name, away_name, home_avg, away_avg)

    # 3. Bayesian live updates from events
    bayesian_matrix = np.copy(poisson_matrix)
    for event in events:
        if isinstance(event, dict):
            if home_score >= 0 and away_score >= 0:
                event = {**event, "current_home_score": home_score, "current_away_score": away_score}
            bayesian_matrix = bayesian_update(bayesian_matrix, event)
    # Apply time-decay if live
    if minute > 0:
        bayesian_matrix = bayesian_update(bayesian_matrix, {
            "type": "minute_update", "minute": minute,
            "current_home_score": max(0, home_score),
            "current_away_score": max(0, away_score),
        })

    # 4. Historical distribution (requires team stats — use Poisson if unavailable)
    hist_matrix = np.copy(poisson_matrix)

    # 5. Ensemble
    weights = get_ensemble_weights()
    combined_matrix = combine_ensemble(poisson_matrix, dc_matrix, bayesian_matrix, hist_matrix, weights)

    ts = datetime.now(timezone.utc).isoformat()
    events_hash = deterministic_event_hash(events)

    try:
        conn = get_db()
        conn.execute(
            """INSERT OR IGNORE INTO correct_score_snapshots
               (match_id, home_team, away_team, league_id, timestamp,
                home_score, away_score, minute, events_hash,
                poisson_matrix, dc_matrix, bayesian_matrix, combined_matrix, ensemble_weights)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                match_id, home_name, away_name, league_id, ts,
                home_score, away_score, minute, events_hash,
                json.dumps(poisson_matrix.tolist()),
                json.dumps(dc_matrix.tolist()),
                json.dumps(bayesian_matrix.tolist()),
                json.dumps(combined_matrix.tolist()),
                json.dumps(weights),
            )
        )
        conn.commit()
        logger.info("Snapshot stored for match %s at %s", match_id, ts)
    except sqlite3.DatabaseError as db_exc:
        logger.error("DB write error for match %s: %s", match_id, db_exc)


def autonomous_loop() -> None:
    """Background polling thread — polls live API every POLL_INTERVAL seconds."""
    last_hashes: dict[str, str] = {}
    logger.info("Autonomous loop started (ZEUS CS v6)")
    while True:
        try:
            live_matches = fetch_live_matches_api()
            for match in live_matches:
                match_id = str(match.get("id", ""))
                if not match_id:
                    continue
                events = match.get("events", [])
                if not isinstance(events, list):
                    events = []
                curr_hash = deterministic_event_hash(events)
                if last_hashes.get(match_id) == curr_hash:
                    continue
                _compute_and_store_snapshot(
                    match_id=match_id,
                    home_name=str(match.get("home_name", "Home")),
                    away_name=str(match.get("away_name", "Away")),
                    league_id=str(match.get("league_id", "")),
                    home_avg=float(match.get("home_avg_goals", 1.3)),
                    away_avg=float(match.get("away_avg_goals", 0.9)),
                    events=events,
                    home_score=int(match.get("home_score", -1)),
                    away_score=int(match.get("away_score", -1)),
                    minute=int(match.get("minute", 0)),
                )
                last_hashes[match_id] = curr_hash
        except Exception as exc:
            logger.error("autonomous_loop error: %s", exc, exc_info=True)
        time.sleep(POLL_INTERVAL)


# Start background thread once
if not st.session_state.get("bg_thread_started", False):
    t = threading.Thread(target=autonomous_loop, daemon=True)
    t.start()
    st.session_state["bg_thread_started"] = True


# ══════════════════════════════════════════════════════════════════════════════
#  UPCOMING MATCH SCANNER — Pre-match snapshot generator
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=300, show_spinner=False)
def scan_upcoming_matches() -> tuple[list[dict], int, int]:
    """
    Scan upcoming matches, generate pre-match probability matrices,
    and store snapshots automatically.
    """
    candidates: list[dict] = []
    leagues_hit = games_eval = 0

    for league_id, league_name, flag in LEAGUES:
        events = fetch_scoreboard(league_id)
        if not events:
            continue
        window_games = [
            e for e in events
            if not e.get("completed", False) and in_window(e.get("date", ""))
        ]
        if not window_games:
            continue
        leagues_hit += 1

        for ev in window_games:
            home_sched = fetch_team_schedule(league_id, ev["home_id"], ev["home_name"])
            away_sched = fetch_team_schedule(league_id, ev["away_id"], ev["away_name"])
            home_st = team_stats(home_sched, ev["home_name"])
            away_st = team_stats(away_sched, ev["away_name"])
            if home_st is None or away_st is None:
                continue
            games_eval += 1
            xg_h, xg_a = compute_xg(home_st, away_st)
            h2h = get_h2h_stats(home_sched, away_sched, ev["home_name"], ev["away_name"])

            # Generate and store pre-match snapshot
            match_id = ev.get("event_id", hashlib.md5(
                f"{ev['date'][:10]}_{ev['home_name']}_{ev['away_name']}".encode()
            ).hexdigest()[:12])

            # Only store if not already present
            try:
                conn = get_db()
                existing = conn.execute(
                    "SELECT COUNT(*) FROM correct_score_snapshots WHERE match_id=?",
                    (match_id,)
                ).fetchone()[0]
                if existing == 0:
                    hist_matrix = historical_score_matrix(home_st, away_st)
                    _compute_and_store_snapshot(
                        match_id=match_id,
                        home_name=ev["home_name"],
                        away_name=ev["away_name"],
                        league_id=league_id,
                        home_avg=xg_h, away_avg=xg_a,
                        events=[],
                    )
            except Exception:
                pass

            # Get poisson matrix for display
            poisson_matrix = generate_poisson_matrix(xg_h, xg_a)
            dc = get_dc_model(league_id)
            dc_matrix = dc_score_matrix(dc, ev["home_name"], ev["away_name"], xg_h, xg_a)
            weights = get_ensemble_weights()
            hist_matrix = historical_score_matrix(home_st, away_st)
            combined = combine_ensemble(poisson_matrix, dc_matrix, np.copy(poisson_matrix), hist_matrix, weights)

            # Sharpen FT matrix → single dominant prediction
            ft_sharpened = sharpen_ft_matrix(combined)
            ft_pred = best_single_prediction(ft_sharpened)
            ht_pred = compute_ht_prediction(xg_h, xg_a, home_st, away_st)

            # Keep top_scores for matrix tab (full list), but card shows only HT+FT singles
            top_scores = []
            for h in range(MAX_GOALS + 1):
                for a in range(MAX_GOALS + 1):
                    top_scores.append({
                        "score": f"{h}-{a}",
                        "probability": float(combined[h, a]),
                        "poisson_p": float(poisson_matrix[h, a]),
                        "dc_p": float(dc_matrix[h, a]),
                    })
            top_scores.sort(key=lambda x: x["probability"], reverse=True)

            candidates.append({
                "match":           f"{ev['home_name']} vs {ev['away_name']}",
                "match_id":        match_id,
                "home":            ev["home_name"],
                "away":            ev["away_name"],
                "league":          f"{flag} {league_name}",
                "league_id":       league_id,
                "kickoff_utc":     ev["date"],
                "kickoff_display": format_kickoff(ev["date"]),
                "mins_away":       minutes_to_kickoff(ev["date"]),
                "xg_home":         round(xg_h, 2),
                "xg_away":         round(xg_a, 2),
                "top_scores":      top_scores[:10],
                "ft_pred":         ft_pred,
                "ht_pred":         ht_pred,
                "home_n":          home_st["n"],
                "away_n":          away_st["n"],
                "home_form":       home_st["form_score"],
                "dc_fitted":       dc.fitted,
                "combined_matrix": combined,
                "h2h_count":       h2h["count"] if h2h else 0,
                "live":            ev.get("live", False),
                "home_score":      ev.get("home_score", -1),
                "away_score":      ev.get("away_score", -1),
                "minute":          ev.get("minute", 0),
            })

    candidates.sort(key=lambda x: x["mins_away"])
    return candidates, leagues_hit, games_eval


# ══════════════════════════════════════════════════════════════════════════════
#  PROBABILITY EVOLUTION CHART
# ══════════════════════════════════════════════════════════════════════════════
def render_evolution_chart(match_id: str, home_name: str, away_name: str, track_scores: list[str]) -> None:
    """Fetch snapshots from DB and render probability evolution chart."""
    try:
        conn = get_db()
        records = pd.read_sql(
            "SELECT * FROM correct_score_snapshots WHERE match_id=? ORDER BY timestamp",
            conn, params=(match_id,)
        )
    except Exception as exc:
        st.error(f"DB read error: {exc}")
        return

    if records.empty:
        st.info("No probability snapshots recorded yet for this match.")
        return

    valid_track = [
        s for s in track_scores
        if len(s.split("-")) == 2
        and all(p.isdigit() for p in s.split("-"))
        and all(int(p) <= MAX_GOALS for p in s.split("-"))
    ]
    if not valid_track:
        st.error("No valid scores to track.")
        return

    evolution: dict[str, list] = {s: [] for s in valid_track}
    timestamps: list = []

    for _, row in records.iterrows():
        try:
            matrix = np.array(json.loads(row["combined_matrix"]))
            if matrix.shape != (MAX_GOALS + 1, MAX_GOALS + 1):
                continue
            timestamps.append(pd.to_datetime(row["timestamp"], utc=True))
            for score in valid_track:
                h, a = map(int, score.split("-"))
                evolution[score].append(float(matrix[h, a]) * 100)
        except Exception:
            continue

    if not timestamps or len(timestamps) < 2:
        st.info(f"Only {len(timestamps)} snapshot(s) — need at least 2 to plot evolution. Check back as more data accumulates.")
        return

    # Plot with ZEUS styling
    fig, ax = plt.subplots(figsize=(12, 4), facecolor="#040b04")
    ax.set_facecolor("#0a160a")

    COLORS = ["#39ff14", "#00e5ff", "#ffb300", "#ff1744", "#ea80fc",
              "#1de9b6", "#ff6d00", "#2979ff", "#ff8f00", "#69ff47"]

    for i, score in enumerate(valid_track):
        if len(evolution[score]) == len(timestamps) and len(evolution[score]) > 0:
            ax.plot(timestamps, evolution[score],
                    label=score, linewidth=2.5, color=COLORS[i % len(COLORS)],
                    alpha=0.9, marker="o", markersize=4)

    ax.set_xlabel("Time (UTC)", color="#4e724e", fontsize=9)
    ax.set_ylabel("Probability (%)", color="#4e724e", fontsize=9)
    ax.set_title(f"Correct Score Probability Evolution — {home_name} vs {away_name}",
                 color="#d4f0d4", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", facecolor="#0d1b0d", edgecolor="#183018",
              labelcolor="#d4f0d4", fontsize=8)
    ax.grid(True, alpha=0.15, color="#183018")
    ax.tick_params(colors="#4e724e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#183018")
    fig.autofmt_xdate()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(f"⚡ {len(timestamps)} snapshots · {len(valid_track)} scores tracked · Ensemble: Poisson + Dixon-Coles + Bayesian + Historical")


# ══════════════════════════════════════════════════════════════════════════════
#  SCORE PROBABILITY MATRIX RENDERER
# ══════════════════════════════════════════════════════════════════════════════
def render_score_matrix(matrix: np.ndarray, home_name: str, away_name: str, title: str = "") -> None:
    """Render an interactive heatmap-style score probability matrix."""
    if title:
        st.markdown(f'<div style="font-family:\'Barlow Condensed\',sans-serif;font-size:0.75rem;color:#4e724e;letter-spacing:2px;text-transform:uppercase;margin-bottom:6px;">{title}</div>', unsafe_allow_html=True)

    max_p = float(matrix.max())
    n = MAX_GOALS + 1

    # Header row
    header_html = '<div style="display:flex;gap:2px;margin-bottom:2px;">'
    header_html += f'<div style="min-width:52px;min-height:28px;"></div>'
    for a in range(n):
        header_html += f'<div class="matrix-header" style="min-width:52px;">{away_name[:6]}·{a}</div>'
    header_html += '</div>'

    rows_html = ""
    for h in range(n):
        row_html = f'<div style="display:flex;gap:2px;margin-bottom:2px;">'
        row_html += f'<div class="matrix-header" style="min-width:52px;min-height:40px;display:flex;align-items:center;justify-content:center;">{home_name[:6]}·{h}</div>'
        for a in range(n):
            p = float(matrix[h, a])
            pct = p * 100
            intensity = p / max_p if max_p > 0 else 0
            # Color interpolation: dark green → bright green → gold for high probability
            if intensity > 0.7:
                r, g, b = int(255 * (intensity - 0.7) / 0.3 * 0.7), 255, int(20 * (1 - intensity))
                color = f"rgb({r},{g},{b})"
                text_color = "#040b04"
            elif intensity > 0.3:
                g_val = int(80 + 175 * (intensity - 0.3) / 0.4)
                color = f"rgb(10,{g_val},10)"
                text_color = "#d4f0d4"
            else:
                color = f"rgba(57,255,20,{0.05 + intensity * 0.15})"
                text_color = "#4e724e" if intensity < 0.15 else "#d4f0d4"
            row_html += (
                f'<div class="matrix-cell" style="background:{color};color:{text_color};" '
                f'title="{h}-{a}: {pct:.2f}%">'
                f'{pct:.1f}%</div>'
            )
        row_html += '</div>'
        rows_html += row_html

    st.markdown(
        f'<div style="overflow-x:auto;padding:8px;background:var(--surface);border:1px solid var(--border);border-radius:12px;">'
        f'{header_html}{rows_html}</div>',
        unsafe_allow_html=True
    )


# ══════════════════════════════════════════════════════════════════════════════
#  PICK CARD RENDERER
# ══════════════════════════════════════════════════════════════════════════════
def countdown_html(kickoff_utc: str, pick_id: str) -> str:
    return f"""
<div id="cd_{pick_id}" class="countdown">⏱ Calculating...</div>
<script>
(function(){{
  var target = new Date("{kickoff_utc}");
  var el = document.getElementById("cd_{pick_id}");
  function tick(){{
    var now = new Date(), diff = target - now;
    if(diff<=0){{ el.innerHTML="🔴 LIVE NOW"; el.style.color="#ff1744"; return; }}
    var h=Math.floor(diff/3600000), m=Math.floor((diff%3600000)/60000), s=Math.floor((diff%60000)/1000);
    var p=[]; if(h>0) p.push(h+"h"); p.push(("0"+m).slice(-2)+"m"); p.push(("0"+s).slice(-2)+"s");
    el.innerHTML="⏱ KICKOFF IN "+p.join(" ");
  }}
  tick(); setInterval(tick,1000);
}})();
</script>
"""


def render_pick_card(pick: dict, rank: int) -> None:
    is_live  = pick.get("live", False)
    tier     = "live" if is_live else ("elite" if pick.get("home_form", 0) >= 0.7 else "strong")
    pick_id  = hashlib.md5(f"{pick['match']}{pick['kickoff_utc']}".encode()).hexdigest()[:6]

    ft_pred  = pick.get("ft_pred") or (pick.get("top_scores", [{}])[0] if pick.get("top_scores") else {"score": "—", "probability": 0})
    ht_pred  = pick.get("ht_pred") or {"score": "—", "probability": 0}

    ft_score = ft_pred.get("score", "—")
    ft_pct   = ft_pred.get("probability", 0) * 100
    ht_score = ht_pred.get("score", "—")
    ht_pct   = ht_pred.get("probability", 0) * 100

    live_badge = '<span class="pill pill-live">🔴 LIVE</span>' if is_live else ""
    score_now  = (
        f'<span class="pill pill-warn">SCORE: {pick["home_score"]}-{pick["away_score"]} [{pick["minute"]}′]</span>'
        if is_live and pick.get("home_score", -1) >= 0 else ""
    )
    h2h_pill = (
        f'<span class="pill pill-h2h">H2H({pick["h2h_count"]}g)</span>'
        if pick.get("h2h_count", 0) > 0 else ""
    )
    dc_pill = (
        '<span class="pill pill-learn">DC ✅</span>'
        if pick.get("dc_fitted") else '<span class="pill pill-warn">DC pending</span>'
    )

    card_html = (
        f'<div class="pick-card {tier}">'
        f'<div class="rank-badge">#{rank}</div>'
        f'<div class="card-league">{pick["league"]}</div>'
        f'<div class="card-teams">{pick["home"]} <span class="card-vs">vs</span> {pick["away"]}</div>'
        f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:14px 0;">'
        f'<div style="background:rgba(0,229,255,0.07);border:1px solid rgba(0,229,255,0.35);border-radius:14px;padding:16px 18px;text-align:center;">'
        f'<div style="font-family:\'Barlow Condensed\',sans-serif;font-size:0.68rem;letter-spacing:3px;text-transform:uppercase;color:#4e724e;margin-bottom:6px;">&#9203; HALFTIME SCORE</div>'
        f'<div style="font-family:\'Bebas Neue\',cursive;font-size:3.2rem;letter-spacing:4px;color:#00e5ff;line-height:1;">{ht_score}</div>'
        f'<div style="font-family:\'Barlow Condensed\',sans-serif;font-size:0.78rem;color:#00e5ff;margin-top:4px;letter-spacing:1px;">CONFIDENCE {ht_pct:.1f}%</div>'
        f'</div>'
        f'<div style="background:rgba(255,179,0,0.07);border:1px solid rgba(255,179,0,0.4);border-radius:14px;padding:16px 18px;text-align:center;">'
        f'<div style="font-family:\'Barlow Condensed\',sans-serif;font-size:0.68rem;letter-spacing:3px;text-transform:uppercase;color:#4e724e;margin-bottom:6px;">&#127937; FULLTIME SCORE</div>'
        f'<div style="font-family:\'Bebas Neue\',cursive;font-size:3.2rem;letter-spacing:4px;color:#ffb300;line-height:1;">{ft_score}</div>'
        f'<div style="font-family:\'Barlow Condensed\',sans-serif;font-size:0.78rem;color:#ffb300;margin-top:4px;letter-spacing:1px;">CONFIDENCE {ft_pct:.1f}%</div>'
        f'</div>'
        f'</div>'
        f'<div class="ai-grid" style="grid-template-columns:repeat(4,1fr);">'
        f'<div class="ai-factor"><span class="ai-factor-val">{pick["xg_home"]:.2f}</span><div class="ai-factor-lbl">Home xG</div></div>'
        f'<div class="ai-factor"><span class="ai-factor-val">{pick["xg_away"]:.2f}</span><div class="ai-factor-lbl">Away xG</div></div>'
        f'<div class="ai-factor"><span class="ai-factor-val red">{pick["home_n"]}+{pick["away_n"]}</span><div class="ai-factor-lbl">Games Data</div></div>'
        f'<div class="ai-factor"><span class="ai-factor-val cyan">{pick["mins_away"]}m</span><div class="ai-factor-lbl">Mins to KO</div></div>'
        f'</div>'
        f'<div class="pills-row">'
        f'<span class="pill pill-time">{pick["kickoff_display"]}</span>'
        f'{live_badge}{score_now}{h2h_pill}{dc_pill}'
        f'</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)
    try:
        st.html(countdown_html(pick["kickoff_utc"], pick_id))
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE HEALTH BANNER
# ══════════════════════════════════════════════════════════════════════════════
def render_health_banner(sources: list[str]) -> None:
    health = st.session_state.get("pipeline_health", {})
    if not health:
        return
    relevant = {k: v for k, v in health.items() if any(s in k for s in sources)}
    if not relevant:
        return
    has_failed   = any(v.get("status") == "failed"   for v in relevant.values())
    has_degraded = any(v.get("status") == "degraded" for v in relevant.values())
    cls  = "health-fail" if has_failed else ("health-warn" if has_degraded else "health-ok")
    icon = "🔴" if has_failed else ("🟡" if has_degraded else "🟢")
    msgs = [v.get("message", "") for v in list(relevant.values())[:2]]
    st.markdown(f'<div class="{cls}">{icon} {" · ".join(msgs)}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB: LIVE TRACKER
# ══════════════════════════════════════════════════════════════════════════════
def render_tab_live_tracker() -> None:
    st.markdown('<div class="scan-line">⚡ ZEUS v6 PROBABILITY EVOLUTION TRACKER — LIVE CORRECT SCORE INTELLIGENCE ⚡</div>',
                unsafe_allow_html=True)
    render_health_banner(["espn"])

    try:
        conn = get_db()
        df_matches = pd.read_sql(
            "SELECT DISTINCT match_id, home_team, away_team, league_id FROM correct_score_snapshots",
            conn,
        )
    except Exception as exc:
        st.error(f"Database read error: {exc}")
        return

    if df_matches.empty:
        st.markdown("""
<div class="no-picks">
  <span class="no-picks-icon">⏳</span>
  No match snapshots yet. Use the <b>🎯 Upcoming Picks</b> tab to scan fixtures and generate pre-match matrices.<br>
  Live matches will auto-populate once the background poller detects events.
</div>
""", unsafe_allow_html=True)
        return

    # Match selector
    match_options = {
        f"{row['home_team']} vs {row['away_team']}  [{row['match_id'][:8]}]": row["match_id"]
        for _, row in df_matches.iterrows()
    }
    selected_label    = st.selectbox("Select Match", list(match_options.keys()), key="live_match_sel")
    selected_match_id = match_options[selected_label]

    # Score tracker config
    col_cfg, col_add = st.columns([3, 1])
    with col_cfg:
        current_tracks = st.session_state.get("track_scores", DEFAULT_TRACK_SCORES)
        scores_input = st.text_input(
            "Track scores (comma-separated, e.g. 1-0,0-1,1-1,2-0)",
            value=",".join(current_tracks),
            key="score_input"
        )
    with col_add:
        st.write("")
        st.write("")
        if st.button("Update Tracker", key="update_tracker"):
            parsed = [s.strip() for s in scores_input.split(",") if s.strip()]
            st.session_state["track_scores"] = parsed

    track_scores = st.session_state.get("track_scores", DEFAULT_TRACK_SCORES)

    # Latest snapshot data
    try:
        conn = get_db()
        matrix_records = pd.read_sql(
            "SELECT * FROM correct_score_snapshots WHERE match_id=? ORDER BY timestamp",
            conn, params=(selected_match_id,)
        )
    except Exception as exc:
        st.error(f"Database read error: {exc}")
        return

    if matrix_records.empty:
        st.info("No snapshots for this match yet.")
        return

    home_name = matrix_records.iloc[0]["home_team"]
    away_name = matrix_records.iloc[0]["away_team"]
    n_snaps   = len(matrix_records)

    # Metrics
    latest = matrix_records.iloc[-1]
    is_live = False
    try:
        hs = int(latest.get("home_score", -1) or -1)
        as_ = int(latest.get("away_score", -1) or -1)
        minute = int(latest.get("minute", 0) or 0)
        is_live = hs >= 0 and as_ >= 0
    except Exception:
        hs = as_ = -1; minute = 0

    st.markdown(f"""
<div class="metrics-row">
  <div class="metric-box"><span class="metric-val">{n_snaps}</span><div class="metric-lbl">Snapshots</div></div>
  <div class="metric-box"><span class="metric-val {'red' if is_live else 'cyan'}">{f'{hs}-{as_}' if is_live else 'PRE'}</span><div class="metric-lbl">{'Live Score' if is_live else 'Pre-Match'}</div></div>
  <div class="metric-box"><span class="metric-val gold">{minute}′</span><div class="metric-lbl">Minute</div></div>
  <div class="metric-box"><span class="metric-val">{len(track_scores)}</span><div class="metric-lbl">Tracked Scores</div></div>
</div>
""", unsafe_allow_html=True)

    st.subheader(f"⚽ {home_name} vs {away_name}")

    # Evolution chart
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📈 PROBABILITY EVOLUTION</div>', unsafe_allow_html=True)
    render_evolution_chart(selected_match_id, home_name, away_name, track_scores)
    st.markdown('</div>', unsafe_allow_html=True)

    # Latest probability matrix (tabbed by model)
    st.markdown("---")
    st.subheader("Latest Probability Matrices")

    tab_combined, tab_poisson, tab_dc, tab_bayesian = st.tabs([
        "🎯 Combined Ensemble", "📊 Poisson", "🔬 Dixon-Coles", "⚡ Bayesian Live"
    ])

    for tab, col_name, title in [
        (tab_combined, "combined_matrix", "Ensemble — Weighted combination of all models"),
        (tab_poisson, "poisson_matrix", "Pure Poisson — based on xG averages"),
        (tab_dc, "dc_matrix", "Dixon-Coles — fitted on league match history"),
        (tab_bayesian, "bayesian_matrix", "Bayesian — live-updated with match events"),
    ]:
        with tab:
            try:
                col_data = latest.get(col_name) or latest.get("combined_matrix")
                m = np.array(json.loads(col_data))
                if m.shape == (MAX_GOALS + 1, MAX_GOALS + 1):
                    render_score_matrix(m, home_name, away_name, title)
                    # Top 15 scores table
                    rows_out = []
                    for h in range(MAX_GOALS + 1):
                        for a in range(MAX_GOALS + 1):
                            rows_out.append({
                                "Score": f"{h}-{a}",
                                "Probability (%)": round(float(m[h, a]) * 100, 3),
                            })
                    df_snap = (pd.DataFrame(rows_out)
                               .sort_values("Probability (%)", ascending=False)
                               .reset_index(drop=True))
                    st.dataframe(df_snap.head(15), width="stretch", hide_index=True)
            except Exception as e:
                st.warning(f"Matrix unavailable: {e}")

    st.caption(f"Auto-refreshes every {REFRESH_INTERVAL}s · {n_snaps} snapshots · MAX_GOALS={MAX_GOALS}")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB: UPCOMING PICKS
# ══════════════════════════════════════════════════════════════════════════════
def render_tab_upcoming() -> None:
    tz_str = st.session_state.get("user_timezone", "UTC")
    st.caption(f"🕐 {display_datetime(now_utc(), tz_str)} · Scanning games in next {WINDOW_HOURS}h · {len(LEAGUES)} leagues")
    render_health_banner(["espn"])

    with st.spinner(""):
        st.markdown('<div class="scan-line">⚡ ZEUS v6 SCANNING — PRE-MATCH CORRECT SCORE INTELLIGENCE ⚡</div>',
                    unsafe_allow_html=True)
        picks, leagues_hit, games_eval = scan_upcoming_matches()

    # Count live
    live_cnt = sum(1 for p in picks if p.get("live"))

    st.markdown(f"""
<div class="metrics-row">
  <div class="metric-box"><span class="metric-val">{len(picks)}</span><div class="metric-lbl">Matches Found</div></div>
  <div class="metric-box"><span class="metric-val red">{live_cnt}</span><div class="metric-lbl">🔴 Live</div></div>
  <div class="metric-box"><span class="metric-val gold">{leagues_hit}</span><div class="metric-lbl">Leagues Hit</div></div>
  <div class="metric-box"><span class="metric-val cyan">{games_eval}</span><div class="metric-lbl">Games Analysed</div></div>
  <div class="metric-box"><span class="metric-val">{MAX_GOALS+1}×{MAX_GOALS+1}</span><div class="metric-lbl">Matrix Size</div></div>
</div>
""", unsafe_allow_html=True)
    st.markdown("---")

    if not picks:
        st.markdown("""
<div class="no-picks">
  <span class="no-picks-icon">⏳</span>
  No upcoming matches with sufficient data in the next 6 hours.<br>
  Scanning 25+ leagues — check back as fixtures enter the window.
</div>
""", unsafe_allow_html=True)
        return

    for i, pick in enumerate(picks, 1):
        render_pick_card(pick, i)
        # Inline matrix for top pick
        if i <= 3:
            with st.expander(f"📊 Full Score Matrix — {pick['home']} vs {pick['away']}", expanded=False):
                m = pick.get("combined_matrix")
                if m is not None:
                    render_score_matrix(m, pick["home"], pick["away"], "Ensemble Score Probability Matrix")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB: MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
def render_tab_brain() -> None:
    st.subheader("🧠 Zeus Adaptive Intelligence — Ensemble Weight Tracker")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Ensemble Weights")
        st.markdown(
            "Zeus adjusts the weighting between Poisson, Dixon-Coles, Bayesian, and Historical "
            "models based on prediction accuracy. Weights are normalised to sum to 1.0."
        )
        weights = get_ensemble_weights()
        for model, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
            pct = w * 100
            st.markdown(f"**{model}**: {pct:.1f}%")
            st.progress(pct / 100)

        try:
            conn = get_db()
            row = conn.execute("SELECT wins, losses, updates FROM ensemble_weights ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                st.markdown(f"Updates: {row[2]} · Wins: {row[0]} · Losses: {row[1]}")
        except Exception:
            pass

        st.markdown("### Model Architecture")
        st.markdown(f"""
**Four-model ensemble:**
1. 📊 **Poisson** — independent scoring based on xG
2. 🔬 **Dixon-Coles** — league-fitted with low-score correction (ρ)
3. ⚡ **Bayesian Live** — Poisson prior updated with match events
4. 📈 **Historical** — venue-split averages with clean sheet weighting

**Matrix dimensions:** {MAX_GOALS+1}×{MAX_GOALS+1} (0-0 to {MAX_GOALS}-{MAX_GOALS})

**Requires ≥{DC_MIN_LEAGUE_MATCHES} stored matches per league for Dixon-Coles**
""")

    with c2:
        st.markdown("### Dixon-Coles League Status")
        dc_models = st.session_state.get("dc_models", {})
        if dc_models:
            dc_rows = [{
                "League": k.replace("dc_", ""),
                "Fitted": "✅" if dc.fitted else "❌",
                "Matches": dc.n_matches,
                "Warning": dc.warning or "—",
            } for k, dc in list(dc_models.items())[:15]]
            st.dataframe(pd.DataFrame(dc_rows), hide_index=True, width="stretch")
        else:
            st.info("DC models will appear after upcoming match scans.")

        st.markdown("### Training Data")
        try:
            conn = get_db()
            n_results = conn.execute("SELECT COUNT(*) FROM match_results WHERE validated=1").fetchone()[0]
            n_snaps   = conn.execute("SELECT COUNT(DISTINCT match_id) FROM correct_score_snapshots").fetchone()[0]
            c_a, c_b = st.columns(2)
            c_a.metric("Match Results Stored", n_results)
            c_b.metric("Matches with Snapshots", n_snaps)
        except Exception:
            pass

        st.markdown("### Bayesian Event Types")
        st.markdown("""
| Event | Effect |
|-------|--------|
| `goal` (home) | Boosts home-scoring scores (+25%), reduces others (-25%) |
| `goal` (away) | Boosts away-scoring scores (+25%), reduces others (-25%) |
| `red_card` (home) | Reduces further home goals (-20%) |
| `red_card` (away) | Reduces further away goals (-20%) |
| `sub` | Marginal symmetric boost (+1%) |
| `minute_update` | Time-decay on high-score scenarios |
""")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB: PIPELINE HEALTH
# ══════════════════════════════════════════════════════════════════════════════
def render_tab_pipeline() -> None:
    st.subheader("🔧 Pipeline Health Dashboard")
    health = st.session_state.get("pipeline_health", {})
    if health:
        rows = [{
            "Source":  source,
            "Status":  info.get("status", "—"),
            "Rows":    info.get("rows", 0),
            "Latency": f"{info.get('latency_ms', 0):.0f}ms",
            "Age":     f"{(now_utc() - info['timestamp']).total_seconds()/60:.0f}m ago" if info.get("timestamp") else "—",
            "Message": info.get("message", "")[:80],
        } for source, info in sorted(health.items())]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No pipeline events recorded yet — health updates on first scan.")

    st.divider()
    st.markdown("### Recent Pipeline Log")
    try:
        conn = get_db()
        log_rows = conn.execute(
            "SELECT source,status,message,rows,latency_ms,logged_at FROM pipeline_log ORDER BY id DESC LIMIT 50"
        ).fetchall()
        if log_rows:
            st.dataframe(
                pd.DataFrame(log_rows, columns=["Source","Status","Message","Rows","Latency ms","Logged At"]),
                hide_index=True, width="stretch"
            )
        else:
            st.info("Pipeline log empty.")
    except Exception as e:
        st.error(str(e))

    st.divider()
    st.markdown("### Snapshot Database Summary")
    try:
        conn = get_db()
        n_snaps = conn.execute("SELECT COUNT(*) FROM correct_score_snapshots").fetchone()[0]
        n_matches = conn.execute("SELECT COUNT(DISTINCT match_id) FROM correct_score_snapshots").fetchone()[0]
        n_results = conn.execute("SELECT COUNT(*) FROM match_results WHERE validated=1").fetchone()[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Snapshots", n_snaps)
        c2.metric("Unique Matches", n_matches)
        c3.metric("Historical Results", n_results)
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
#  TAB: SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
def render_tab_settings() -> None:
    st.subheader("⚙️ Settings")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Display Settings")
        selected_tz = st.selectbox(
            "Display Timezone",
            options=TIMEZONE_OPTIONS,
            index=TIMEZONE_OPTIONS.index(st.session_state.get("user_timezone", "UTC")),
            key="tz_select",
        )
        if selected_tz != st.session_state.get("user_timezone"):
            st.session_state["user_timezone"] = selected_tz
            st.toast(f"Timezone updated to {selected_tz}", icon="🕐")

        st.markdown("### Score Tracking")
        st.markdown("Configure default tracked scores for evolution charts:")
        default_scores = st.text_input(
            "Default tracked scores",
            value=",".join(st.session_state.get("track_scores", DEFAULT_TRACK_SCORES)),
            key="default_scores_input",
        )
        if st.button("Save Default Scores"):
            parsed = [s.strip() for s in default_scores.split(",") if s.strip()]
            st.session_state["track_scores"] = parsed
            st.toast(f"Saved {len(parsed)} tracked scores", icon="✅")

    with col2:
        st.markdown("### Live API Configuration")
        live_api_val = os.environ.get("LIVE_MATCH_API", "")
        if live_api_val:
            st.success(f"✅ Live Match API configured")
        else:
            st.info("ℹ️ Live Match API uses ESPN data fallback. Pre-match matrices and HT/FT predictions are fully operational.")

        st.markdown("### Maintenance")
        if st.button("🗑️ Clear API Cache"):
            try:
                conn = get_db()
                conn.execute("DELETE FROM api_cache")
                conn.commit()
                st.cache_data.clear()
                st.toast("Cache cleared!", icon="🗑️")
            except Exception as e:
                st.error(str(e))

        if st.button("🔄 Reset DC Models"):
            st.session_state["dc_models"] = {}
            st.toast("DC models reset", icon="🔄")

        if st.button("🔄 Reset Ensemble Weights"):
            try:
                conn = get_db()
                conn.execute(
                    "INSERT INTO ensemble_weights (weights,updated_at) VALUES (?,?)",
                    (json.dumps(DEFAULT_WEIGHTS), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
                )
                conn.commit()
                st.toast("Weights reset to defaults", icon="🔄")
            except Exception as e:
                st.error(str(e))

    st.divider()
    st.markdown("### System Configuration")
    st.markdown(f"""
| Parameter | Value |
|-----------|-------|
| App Version | v{APP_VERSION} |
| Matrix Size | {MAX_GOALS+1}×{MAX_GOALS+1} |
| Poll Interval | {POLL_INTERVAL}s |
| Auto-Refresh | {REFRESH_INTERVAL}s |
| Scan Window | {WINDOW_HOURS}h |
| Min Games Required | {MIN_GAMES} |
| History Games | {HISTORY_GAMES} |
| DC Min Matches | {DC_MIN_LEAGUE_MATCHES} |
| DB Path | {DB_PATH} |
| Leagues | {len(LEAGUES)} |
""")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    count = 0
    if _AUTOREFRESH_OK:
        count = st_autorefresh(interval=REFRESH_INTERVAL * 1000, key="zeus_cs_v6_refresh")
    st.session_state["refresh_count"] = count

    # Hero banner
    st.markdown("""
<div class="zeus-hero">
  <span class="zeus-logo">⚡ ZEUS</span>
  <div class="zeus-tagline">Correct Score Intelligence · Probability Evolution Tracker</div>
  <div class="zeus-version">
    v6.0 · Dixon-Coles · Bayesian Live · Poisson · Historical Ensemble · 25+ Leagues
  </div>
  <div class="zeus-bar"></div>
</div>
""", unsafe_allow_html=True)

    # First-render warm-up
    if not st.session_state.get("zeus_ready"):
        st.markdown("""
<div style="text-align:center;padding:3rem 0;font-family:'Barlow Condensed',sans-serif;">
  <div style="font-size:3rem;">⚡</div>
  <div style="font-size:1.4rem;color:#1de9b6;margin:.5rem 0;">Zeus v6 initialising…</div>
  <div style="color:#888;font-size:.95rem;">Connecting to ESPN · TheSportsDB · Loading models</div>
</div>
""", unsafe_allow_html=True)
        st.session_state["zeus_ready"] = True
        st.rerun()
        return

    # Main tabs
    tab_live, tab_upcoming, tab_brain, tab_pipeline, tab_settings = st.tabs([
        "📈 Live Tracker",
        "🎯 Upcoming Picks",
        "🧠 AI Brain",
        "🔧 Pipeline",
        "⚙️ Settings",
    ])

    with tab_live:
        render_tab_live_tracker()

    with tab_upcoming:
        render_tab_upcoming()

    with tab_brain:
        render_tab_brain()

    with tab_pipeline:
        render_tab_pipeline()

    with tab_settings:
        render_tab_settings()


if __name__ == "__main__":
    main()
