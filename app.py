"""
PricePoint — Stock Research Dashboard
--------------------------------------
Personal research tool for comparing potential stock investments.
Data source: Twelve Data (https://twelvedata.com) REST API.

Requires a free Twelve Data API key (https://twelvedata.com/pricing), entered
in the sidebar. The free tier is 800 requests/day, 8/minute, priced per
endpoint in "credits" — responses are cached to disk for 24h, calls are paced
adaptively based on real usage read from Twelve Data's own response headers,
and "extended fundamentals" (QoQ revenue growth, margin trend — a confirmed
100-credits/symbol call) are opt-in.

INFORMATIONAL ONLY — NOT FINANCIAL ADVICE. See methodology tab for how
every score is computed; nothing here is a recommendation to buy or sell.
"""

import json
import time
from pathlib import Path

from google import genai
from google.genai import types as genai_types
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

st.set_page_config(page_title="PricePoint — Stock Research Dashboard", layout="wide")

# ---------------------------------------------------------------------------
# Palette — dark-surface tokens + fixed-order categorical hues for ticker
# identity. Values match the validated reference palette (dark column).
# ---------------------------------------------------------------------------

SURFACE = "#1a1a19"          # card / chart surface
PAGE = "#0d0d0d"             # page plane
INK = "#ffffff"              # primary text
INK_SECONDARY = "#c3c2b7"    # secondary text
INK_MUTED = "#898781"        # axis / muted labels
GRIDLINE = "#2c2c2a"         # hairline gridlines
BASELINE = "#383835"         # axis lines
BORDER = "rgba(255,255,255,0.10)"
GOOD = "#0ca30c"             # gains / bullish
CRITICAL = "#d03b3b"         # losses / bearish
WARNING = "#fab219"
GLOW = "#5dc5ff"              # decorative HUD accent — glows/borders/animation only, never data-carrying

# Fixed-order categorical hues (never cycled/reassigned) for ticker identity
# across every chart in the app.
CATEGORICAL = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#9085e9", "#e66767"]


def ticker_color(idx: int) -> str:
    return CATEGORICAL[idx % len(CATEGORICAL)]


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def render_speak_button(text: str, height: int = 46):
    """A small 'Read aloud' control using the browser's built-in speech
    synthesis (no API, no cost, works offline). Streamlit's normal
    st.markdown(unsafe_allow_html=True) never executes injected <script>
    tags (React ignores scripts in dangerouslySetInnerHTML) — this needs
    components.html(), which renders in a real iframe where scripts run."""
    safe_text = json.dumps(text)
    html = f"""
    <div style="font-family: system-ui, -apple-system, sans-serif;">
      <button id="speak-btn" style="
          background: linear-gradient(90deg, {hex_to_rgba(CATEGORICAL[0], 0.25)}, {hex_to_rgba(GLOW, 0.25)});
          border: 1px solid {hex_to_rgba(GLOW, 0.4)};
          color: {INK};
          padding: 5px 16px;
          border-radius: 999px;
          font-size: 0.78rem;
          font-weight: 600;
          cursor: pointer;
          transition: box-shadow 0.15s ease;
      ">Read aloud</button>
      <span id="speak-status" style="margin-left:10px;font-size:0.72rem;color:{INK_MUTED};"></span>
    </div>
    <script>
      const btn = document.getElementById('speak-btn');
      const status = document.getElementById('speak-status');
      btn.onmouseover = () => btn.style.boxShadow = '0 0 10px {hex_to_rgba(GLOW, 0.5)}';
      btn.onmouseout = () => btn.style.boxShadow = 'none';
      btn.onclick = () => {{
        if (!window.speechSynthesis) {{
          status.textContent = 'Speech synthesis not supported in this browser.';
          return;
        }}
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance({safe_text});
        utter.rate = 1.0;
        utter.onstart = () => status.textContent = 'Speaking…';
        utter.onend = () => status.textContent = '';
        window.speechSynthesis.speak(utter);
      }};
    </script>
    """
    components.html(html, height=height)


def render_boot_sequence(lines: list) -> str:
    """A CSS-only typewriter effect, each line starting after the previous
    one finishes — durations/delays computed from line length so there's
    nothing to hand-tune when the copy changes."""
    parts = []
    delay = 0.0
    for line in lines:
        char_count = max(len(line), 1)
        duration = max(0.6, char_count * 0.035)
        style = (
            f"width:0; max-width:{char_count}ch; "
            f"animation: hud-typing {duration:.2f}s steps({char_count}, end) {delay:.2f}s both, "
            f"hud-caret 0.7s step-end infinite;"
        )
        parts.append(f'<div class="boot-line" style="{style}">{line}</div>')
        delay += duration + 0.3
    return "".join(parts)


def style_fig(fig: go.Figure, height: int = 320) -> go.Figure:
    """Apply the dashboard's dark chart chrome consistently."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK_SECONDARY, size=12),
        margin=dict(t=36, b=20, l=10, r=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK_SECONDARY)),
        hoverlabel=dict(bgcolor=SURFACE, font=dict(color=INK), bordercolor=BORDER),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRIDLINE, zeroline=False, linecolor=BASELINE, showline=True)
    fig.update_yaxes(gridcolor=GRIDLINE, zeroline=False, linecolor=BASELINE, showline=True)
    return fig


def inject_css():
    st.markdown(
        f"""
        <style>
        div[class*="st-key-card_"] {{
            background-color: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 16px;
            padding: 4px 6px;
        }}
        div[data-testid="stMetric"] {{
            background-color: transparent;
        }}
        .stat-row {{
            display: flex;
            justify-content: space-between;
            padding: 5px 0;
            font-size: 0.86rem;
            border-bottom: 1px solid {GRIDLINE};
        }}
        .stat-row:last-child {{ border-bottom: none; }}
        .stat-label {{ color: {INK_MUTED}; }}
        .stat-value {{ color: {INK}; font-weight: 600; font-variant-numeric: tabular-nums; }}
        .card-title {{
            font-size: 0.95rem;
            font-weight: 700;
            color: {INK};
            margin-bottom: 6px;
        }}
        .pill {{
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            margin: 2px 4px 2px 0;
        }}
        .pill-good {{ background: rgba(12,163,12,0.15); color: {GOOD}; }}
        .pill-critical {{ background: rgba(208,59,59,0.15); color: {CRITICAL}; }}
        .pill-warning {{ background: rgba(250,178,25,0.15); color: {WARNING}; }}
        .stock-card-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
            gap: 10px;
            margin-top: 4px;
        }}
        .stock-card {{
            background: linear-gradient(160deg, {SURFACE} 0%, #1f1f1e 100%);
            border: 1px solid {BORDER};
            border-radius: 14px;
            padding: 12px 14px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.28);
            transition: border-color 0.15s ease;
        }}
        .stock-card:hover {{ border-color: rgba(144,133,233,0.5); }}
        .stock-card-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
        }}
        .stock-card-ticker {{ font-weight: 700; color: {INK}; font-size: 0.95rem; letter-spacing: 0.02em; }}
        .stock-card-name {{ color: {INK_MUTED}; font-size: 0.72rem; }}
        .stock-card-price {{ font-size: 1.3rem; font-weight: 700; color: {INK}; margin-top: 6px; font-variant-numeric: tabular-nums; }}
        .stock-card-chg {{ font-size: 0.8rem; font-weight: 600; }}
        .stock-card-spark {{ margin: 6px 0 2px 0; }}
        .score-badge {{
            display: inline-flex;
            align-items: center;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }}
        .ai-badge {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 12px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            color: {INK};
            background: linear-gradient(90deg, rgba(57,135,229,0.25), rgba(144,133,233,0.25));
            border: 1px solid rgba(144,133,233,0.4);
            box-shadow: 0 0 12px rgba(144,133,233,0.25);
        }}
        .accent-bar {{
            height: 3px;
            width: 100%;
            border-radius: 3px;
            margin-bottom: 14px;
            background: linear-gradient(90deg, {CATEGORICAL[0]}, {GLOW}, {CATEGORICAL[5]}, {CATEGORICAL[2]}, {GLOW});
            background-size: 300% 100%;
            animation: hud-scan 6s linear infinite;
        }}
        .app-title {{
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            display: flex;
            align-items: baseline;
            gap: 14px;
            flex-wrap: wrap;
        }}
        .app-title-name {{
            background: linear-gradient(90deg, {INK} 0%, {GLOW} 55%, {CATEGORICAL[0]} 100%);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            text-shadow: 0 0 28px rgba(93,197,255,0.4);
        }}

        /* ---- HUD motion system ---- */
        @keyframes hud-scan {{
            0% {{ background-position: 0% 50%; }}
            100% {{ background-position: 300% 50%; }}
        }}
        @keyframes hud-pulse {{
            0%, 100% {{ box-shadow: 0 0 10px rgba(93,197,255,0.25), inset 0 0 0 rgba(93,197,255,0); }}
            50% {{ box-shadow: 0 0 20px rgba(93,197,255,0.55), inset 0 0 6px rgba(93,197,255,0.08); }}
        }}
        @keyframes hud-fade-in {{
            from {{ opacity: 0; transform: translateY(6px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        div[data-testid="stTabPanel"] {{
            animation: hud-fade-in 0.35s ease-out;
        }}
        div[class*="st-key-card_"] {{
            position: relative;
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
        }}
        div[class*="st-key-card_"]:hover {{
            border-color: rgba(93,197,255,0.45);
            box-shadow: 0 0 16px rgba(93,197,255,0.12);
        }}
        div[class*="st-key-card_"]::before,
        div[class*="st-key-card_"]::after {{
            content: "";
            position: absolute;
            width: 10px;
            height: 10px;
            border: 1.5px solid {GLOW};
            opacity: 0.55;
            pointer-events: none;
        }}
        div[class*="st-key-card_"]::before {{
            top: -1px; left: -1px; border-right: none; border-bottom: none; border-radius: 6px 0 0 0;
        }}
        div[class*="st-key-card_"]::after {{
            bottom: -1px; right: -1px; border-left: none; border-top: none; border-radius: 0 0 6px 0;
        }}
        .ai-badge {{ animation: hud-pulse 3s ease-in-out infinite; }}
        .stock-card {{ transition: transform 0.15s ease, border-color 0.15s ease; }}
        .stock-card:hover {{ transform: translateY(-2px); }}
        div[data-testid="stButton"] button {{
            transition: box-shadow 0.15s ease, transform 0.1s ease;
        }}
        div[data-testid="stButton"] button:hover {{
            box-shadow: 0 0 10px rgba(93,197,255,0.35);
        }}
        div[data-testid="stButton"] button:active {{ transform: scale(0.97); }}
        .hud-number {{
            font-family: "SF Mono", "Cascadia Code", Consolas, "Courier New", monospace;
            letter-spacing: 0.01em;
        }}
        .status-dot {{
            display: inline-block;
            width: 9px; height: 9px;
            border-radius: 50%;
            margin-right: 8px;
            vertical-align: middle;
        }}
        [data-testid="stTab"] {{
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-size: 0.8rem !important;
            font-weight: 600;
            transition: color 0.15s ease, border-color 0.15s ease;
            border-bottom: 2px solid transparent;
        }}
        [data-testid="stTab"][aria-selected="true"] {{
            color: {GLOW} !important;
            text-shadow: 0 0 8px rgba(93,197,255,0.5);
            border-bottom: 2px solid {GLOW};
            box-shadow: 0 2px 8px -2px rgba(93,197,255,0.7);
        }}
        @keyframes hud-typing {{ from {{ width: 0; }} to {{ width: 100%; }} }}
        @keyframes hud-caret {{ 0%, 100% {{ border-color: transparent; }} 50% {{ border-color: {GLOW}; }} }}
        .boot-line {{
            font-family: "SF Mono", Consolas, "Courier New", monospace;
            font-size: 0.92rem;
            color: {GLOW};
            white-space: nowrap;
            overflow: hidden;
            border-right: 2px solid {GLOW};
            margin: 5px 0;
            display: block;
        }}
        .landing-status-pill {{
            display: inline-flex;
            align-items: center;
            padding: 3px 12px 3px 10px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            margin: 3px 6px 3px 0;
            background: rgba(12,163,12,0.12);
            border: 1px solid rgba(12,163,12,0.3);
            color: {GOOD};
        }}
        @keyframes hud-dot-pulse {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.35; }}
        }}
        .landing-status-pill .status-dot {{ animation: hud-dot-pulse 1.8s ease-in-out infinite; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def stat_row(label: str, value: str, color: str = INK) -> str:
    return (
        f'<div class="stat-row"><span class="stat-label">{label}</span>'
        f'<span class="stat-value" style="color:{color}">{value}</span></div>'
    )


def chg_color(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return INK_MUTED
    return GOOD if v >= 0 else CRITICAL


def svg_sparkline(values: list, color: str, width: int = 150, height: int = 36) -> str:
    """Compact inline SVG line, cheaper than a full Plotly chart when rendering
    many small cards at once (card grid)."""
    vals = [v for v in values if v is not None and not pd.isna(v)]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    step = width / (len(vals) - 1)
    points = " ".join(
        f"{i * step:.1f},{height - (v - lo) / rng * height:.1f}" for i, v in enumerate(vals)
    )
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none" style="display:block;">'
        f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linejoin="round" stroke-linecap="round"/></svg>'
    )


def render_stock_card_grid(comp_df: pd.DataFrame):
    cards = []
    for _, row in comp_df.iterrows():
        chg = row["Chg %"]
        color = chg_color(chg)
        chg_txt = f"{chg:+.2f}%" if pd.notna(chg) else "n/a"
        price_txt = f"${row['Price']:.2f}" if pd.notna(row["Price"]) else "n/a"
        score = row["Score"]
        score_color = GOOD if score >= 65 else (WARNING if score >= 45 else CRITICAL)
        score_label = "Bullish tilt" if score >= 65 else ("Neutral" if score >= 45 else "Bearish tilt")
        spark = svg_sparkline(row["Trend"], color)
        cards.append(
            f'<div class="stock-card">'
            f'<div class="stock-card-top">'
            f'<div><div class="stock-card-ticker">{row["Ticker"]}</div>'
            f'<div class="stock-card-name">{row["Name"][:22]}</div></div>'
            f'<span class="pill" style="background:{hex_to_rgba(score_color, 0.15)};color:{score_color};">{score:.0f}</span>'
            f'</div>'
            f'<div class="stock-card-price">{price_txt}</div>'
            f'<div class="stock-card-chg" style="color:{color};">{chg_txt} today</div>'
            f'<div class="stock-card-spark">{spark}</div>'
            f'<div style="font-size:0.68rem;color:{INK_MUTED};">{score_label} (this model)</div>'
            f'</div>'
        )
    st.markdown(f'<div class="stock-card-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def score_gauge_chart(score: float, ticker: str) -> go.Figure:
    """Semicircle gauge styled after a Strong-Sell/.../Strong-Buy analyst
    consensus meter — but driven entirely by this app's own transparent
    score, never real analyst data. Labeled accordingly wherever it's shown."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100", "font": {"color": INK, "size": 30}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": INK_MUTED, "tickfont": {"color": INK_MUTED, "size": 10}},
            "bar": {"color": INK, "thickness": 0.25},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 25], "color": CRITICAL},
                {"range": [25, 45], "color": "#e07a4a"},
                {"range": [45, 65], "color": WARNING},
                {"range": [65, 85], "color": "#6fbf3f"},
                {"range": [85, 100], "color": GOOD},
            ],
        },
    ))
    fig = style_fig(fig, height=200)
    fig.update_layout(margin=dict(t=10, b=10, l=20, r=20))
    return fig


# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

# Rough, static sector P/E benchmarks used only as a fallback when we don't
# have enough peer tickers loaded to compute a live sector average. These are
# approximate long-run levels, not a live feed — treat them as a sanity
# check, not ground truth.
SECTOR_PE_BENCHMARKS = {
    "Technology": 28.0,
    "Healthcare": 22.0,
    "Life Sciences": 22.0,
    "Financial Services": 14.0,
    "Finance": 14.0,
    "Consumer Cyclical": 20.0,
    "Trade & Services": 20.0,
    "Industrials": 20.0,
    "Manufacturing": 20.0,
    "Energy": 12.0,
    "Energy & Transportation": 14.0,
    "Utilities": 18.0,
    "Communication Services": 20.0,
    "Consumer Defensive": 22.0,
    "Basic Materials": 16.0,
    "Real Estate": 18.0,
    "Real Estate & Construction": 18.0,
}
DEFAULT_SECTOR_PE = 20.0

DEFAULT_WEIGHTS = {
    "Valuation": 25,
    "Growth": 25,
    "Momentum": 25,
    "Financial Health": 25,
}

DEFAULT_TICKERS = [
    {"symbol": "AAPL", "name": "Apple Inc."},
    {"symbol": "NVDA", "name": "NVIDIA Corporation"},
    {"symbol": "TSLA", "name": "Tesla, Inc."},
]

# ---------------------------------------------------------------------------
# Local persistence — the ticker list and weights live only in Streamlit's
# session state by default, which resets on every restart. This saves the
# current selection to a small local JSON file next to the script (never
# uploaded anywhere) and restores it automatically, plus named presets for
# switching between different watchlists.
# ---------------------------------------------------------------------------

STATE_FILE = Path(__file__).parent / ".dashboard_state.json"


def load_saved_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state_to_disk(state: dict):
    try:
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception:
        pass  # persistence is a convenience, never worth crashing the app over


# ---------------------------------------------------------------------------
# Score history — one score is a snapshot; what's actually useful is seeing
# whether it's been climbing or sliding. Every real (non-demo) load appends
# today's score for each loaded ticker to a local file, so this builds up
# naturally the more you use the app — nothing to configure, no backdated
# history invented for tickers you haven't loaded before.
# ---------------------------------------------------------------------------

SCORE_HISTORY_FILE = Path(__file__).parent / ".score_history.json"


def load_score_history() -> dict:
    if SCORE_HISTORY_FILE.exists():
        try:
            return json.loads(SCORE_HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def log_score_snapshot(history: dict, ticker: str, score: float, price):
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    entries = history.setdefault(ticker, [])
    entries = [e for e in entries if e["date"] != today]  # one entry per day, latest wins
    entries.append({"date": today, "score": round(score, 1), "price": round(price, 2) if price is not None else None})
    entries.sort(key=lambda e: e["date"])
    history[ticker] = entries[-365:]  # cap so the file can't grow unbounded


def save_score_history(history: dict):
    try:
        SCORE_HISTORY_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Data fetching — Twelve Data REST API
# ---------------------------------------------------------------------------
# NOTE: any Twelve Data / Alpha Vantage MCP connection available in chat only
# exists for the assistant inside this conversation — a standalone Streamlit
# process can't call MCP tools. It has to hit the public REST endpoint
# directly with its own API key, which is what everything below does.
#
# Twelve Data prices per-endpoint in "credits" rather than a flat per-day cap:
# /time_series is confirmed 1 credit/symbol, /income_statement is confirmed
# 100 credits/symbol (expensive — kept opt-in), and /statistics + /profile
# aren't publicly documented with an exact weight. Rather than guess, every
# response's real api-credits-used/api-credits-left headers (when present —
# the free "demo" key doesn't return them, a real key does) are read and
# shown live in the sidebar, and pacing between calls adapts to whatever the
# last call actually cost instead of a fixed guess.

TWELVE_DATA_URL = "https://api.twelvedata.com"
TD_FREE_CREDITS_PER_MINUTE = 8  # documented Basic/free-plan rate limit

# Mutable module-level tracker for the most recent credit-usage headers seen
# this run. A plain global is fine here — Streamlit reruns this script
# top-to-bottom per interaction in a single-user local process, no threading.
_td_credit_state = {"used": None, "left": None}


class TwelveDataRateLimitError(Exception):
    """Raised on a transient per-minute rate-limit response (HTTP 429 or
    {"code": 429, ...}). Worth a short backoff-and-retry."""


def td_get(endpoint: str, symbol: str, api_key: str, **params) -> dict:
    query = {"symbol": symbol, "apikey": api_key, **params}
    resp = requests.get(f"{TWELVE_DATA_URL}/{endpoint}", params=query, timeout=20)

    used = resp.headers.get("api-credits-used")
    left = resp.headers.get("api-credits-left")
    if used is not None:
        _td_credit_state["used"] = int(used)
    if left is not None:
        _td_credit_state["left"] = int(left)

    if resp.status_code == 429:
        raise TwelveDataRateLimitError(f"Rate limited fetching {endpoint} for {symbol}")

    payload = resp.json()
    if isinstance(payload, dict) and payload.get("status") == "error":
        code = payload.get("code")
        message = payload.get("message", "Unknown Twelve Data error")
        if code == 429:
            raise TwelveDataRateLimitError(message)
        raise ValueError(message)
    return payload


def td_call_with_retry(fetch_fn, *args, tries: int = 4, base_delay: float = 8.0, **kwargs):
    """Retry on transient rate-limit errors only; everything else propagates."""
    last_err = None
    for attempt in range(tries):
        try:
            return fetch_fn(*args, **kwargs)
        except TwelveDataRateLimitError as e:
            last_err = e
            time.sleep(base_delay * (attempt + 1))
    raise last_err


def td_pace():
    """Sleep long enough to stay clear of the 8-credits/minute free-tier
    limit, using the real cost of the last call if we've seen one yet."""
    last_used = _td_credit_state["used"] or 2  # conservative guess until we know
    seconds_per_credit = 60.0 / TD_FREE_CREDITS_PER_MINUTE
    time.sleep(max(1.0, last_used * seconds_per_credit))


@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def fetch_time_series(symbol: str, api_key: str) -> pd.DataFrame:
    payload = td_get("time_series", symbol, api_key, interval="1day", outputsize=1300)
    values = payload.get("values", [])
    if not values:
        return pd.DataFrame()
    df = pd.DataFrame(values)
    df = df.rename(columns={
        "datetime": "Date", "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def fetch_statistics(symbol: str, api_key: str) -> dict:
    return td_get("statistics", symbol, api_key)


@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def fetch_profile(symbol: str, api_key: str) -> dict:
    return td_get("profile", symbol, api_key)


@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def fetch_income_statement_quarterly(symbol: str, api_key: str) -> dict:
    return td_get("income_statement", symbol, api_key, period="quarterly")


@st.cache_data(ttl=86400, show_spinner=False, persist="disk")
def fetch_symbol_search(query: str, api_key: str) -> list:
    """Autocomplete lookup for the ticker search box — symbol/name pairs
    essentially never change, so this is cached hard to avoid re-spending
    quota on the same query twice."""
    payload = td_get("symbol_search", query, api_key, outputsize=8)
    results = payload.get("data") or []

    def sort_key(r):
        is_us = r.get("country") == "United States"
        is_common = r.get("instrument_type") in ("Common Stock", "ETF")
        is_major = r.get("exchange") in ("NASDAQ", "NYSE")
        return (not is_us, not is_common, not is_major)

    results.sort(key=sort_key)
    return results[:6]


def fetch_ticker_data(ticker: str, api_key: str, extended: bool) -> dict:
    """Orchestrates the calls for one ticker. Core tier = 3 API calls
    (time series, statistics, profile) covering price, P/E, margins, YoY
    growth, D/E, FCF, and sector. Extended tier adds quarterly income
    statement (confirmed 100 credits/symbol — expensive) for QoQ revenue
    growth and margin trend."""
    data = {"ticker": ticker, "fetch_error": None}

    try:
        data["hist_5y"] = td_call_with_retry(fetch_time_series, ticker, api_key)
    except Exception as e:
        data["hist_5y"] = pd.DataFrame()
        data["fetch_error"] = str(e)
    td_pace()

    hist_5y = data["hist_5y"]
    if not hist_5y.empty:
        last_date = hist_5y.index[-1]
        data["hist_1y"] = hist_5y[hist_5y.index >= last_date - pd.Timedelta(days=365)]
        data["hist_6mo"] = hist_5y[hist_5y.index >= last_date - pd.Timedelta(days=182)]
    else:
        data["hist_1y"] = pd.DataFrame()
        data["hist_6mo"] = pd.DataFrame()

    try:
        data["statistics"] = td_call_with_retry(fetch_statistics, ticker, api_key)
    except Exception as e:
        data["statistics"] = {}
        data["fetch_error"] = data["fetch_error"] or str(e)
    td_pace()

    try:
        data["profile"] = td_call_with_retry(fetch_profile, ticker, api_key)
    except Exception as e:
        data["profile"] = {}
        data["fetch_error"] = data["fetch_error"] or str(e)

    data["income_statement_q"] = {}
    if extended:
        td_pace()
        try:
            data["income_statement_q"] = td_call_with_retry(fetch_income_statement_quarterly, ticker, api_key)
        except Exception as e:
            data["fetch_error"] = data["fetch_error"] or str(e)

    return data


def td_float(v):
    if v is None:
        return None
    if isinstance(v, str) and v.strip().lower() in ("none", "-", "", "nan"):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Demo mode — synthetic data shaped exactly like a real fetch_ticker_data()
# result, so every downstream function (extract_metrics, scoring, charts)
# runs completely unchanged. Lets the layout be previewed with zero API key
# and zero network calls. Every number here is fabricated and clearly
# labeled as such everywhere it surfaces in the UI — never presented as if
# it were real market data.
# ---------------------------------------------------------------------------

DEMO_TICKERS = ["AAPL", "NVDA", "TSLA", "MSFT", "GOOGL"]

DEMO_PROFILES = {
    "AAPL": dict(name="Apple Inc.", sector="Technology", industry="Consumer Electronics",
                 price=310.0, drift=0.0004, vol=0.014, pe=35.0, fwd_pe=32.0, eps=8.7,
                 rev_yoy=16.0, eps_yoy=27.0, net_margin=27.6, gross_margin=50.0, de=0.78,
                 fcf=107.7e9, mcap=4.52e12),
    "NVDA": dict(name="NVIDIA Corporation", sector="Technology", industry="Semiconductors",
                 price=180.0, drift=0.0012, vol=0.030, pe=55.0, fwd_pe=40.0, eps=3.2,
                 rev_yoy=60.0, eps_yoy=70.0, net_margin=52.0, gross_margin=74.0, de=0.35,
                 fcf=40.0e9, mcap=4.4e12),
    "TSLA": dict(name="Tesla, Inc.", sector="Consumer Cyclical", industry="Auto Manufacturers",
                 price=250.0, drift=-0.0003, vol=0.035, pe=70.0, fwd_pe=60.0, eps=3.5,
                 rev_yoy=-3.0, eps_yoy=-8.0, net_margin=7.0, gross_margin=18.0, de=0.18,
                 fcf=3.0e9, mcap=800.0e9),
    "MSFT": dict(name="Microsoft Corporation", sector="Technology", industry="Software—Infrastructure",
                 price=420.0, drift=0.0005, vol=0.013, pe=34.0, fwd_pe=30.0, eps=12.3,
                 rev_yoy=14.0, eps_yoy=18.0, net_margin=36.0, gross_margin=69.0, de=0.45,
                 fcf=65.0e9, mcap=3.1e12),
    "GOOGL": dict(name="Alphabet Inc.", sector="Communication Services", industry="Internet Content & Information",
                  price=175.0, drift=0.0004, vol=0.016, pe=24.0, fwd_pe=21.0, eps=7.3,
                  rev_yoy=13.0, eps_yoy=20.0, net_margin=29.0, gross_margin=58.0, de=0.10,
                  fcf=70.0e9, mcap=2.1e12),
}


def _demo_price_series(ticker: str, profile: dict, n_days: int = 1300) -> pd.DataFrame:
    seed = sum(ord(c) for c in ticker) * 7919  # deterministic per ticker, stable across reruns
    rng = np.random.default_rng(seed)
    daily_returns = rng.normal(profile["drift"], profile["vol"], n_days)
    raw = 100 * np.exp(np.cumsum(daily_returns))  # arbitrary GBM path starting at 100
    close = raw * (profile["price"] / raw[-1])  # rescale so the last close matches the profile exactly

    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    close_s = pd.Series(close, index=dates)
    intraday_wiggle = rng.uniform(0.996, 1.004, n_days)
    df = pd.DataFrame({
        "Open": close_s.shift(1).fillna(close_s.iloc[0]) * intraday_wiggle,
        "High": close_s * (1 + rng.uniform(0.001, 0.012, n_days)),
        "Low": close_s * (1 - rng.uniform(0.001, 0.012, n_days)),
        "Close": close_s,
        "Volume": rng.uniform(2e7, 9e7, n_days),
    }, index=dates)
    return df


def generate_demo_ticker_data(ticker: str) -> dict:
    profile = DEMO_PROFILES.get(ticker, DEMO_PROFILES["AAPL"])
    hist_5y = _demo_price_series(ticker, profile)
    last_date = hist_5y.index[-1]

    statistics = {
        "statistics": {
            "valuations_metrics": {
                "market_capitalization": profile["mcap"],
                "trailing_pe": profile["pe"],
                "forward_pe": profile["fwd_pe"],
            },
            "financials": {
                "profit_margin": profile["net_margin"] / 100,
                "gross_margin": profile["gross_margin"] / 100,
                "income_statement": {
                    "revenue_ttm": profile["fcf"] * 4.2,
                    "quarterly_revenue_growth": profile["rev_yoy"] / 100,
                    "quarterly_earnings_growth_yoy": profile["eps_yoy"] / 100,
                    "diluted_eps_ttm": profile["eps"],
                },
                "balance_sheet": {"total_debt_to_equity_mrq": profile["de"] * 100},
                "cash_flow": {"levered_free_cash_flow_ttm": profile["fcf"]},
            },
        }
    }
    profile_payload = {"name": f"{profile['name']} (DEMO)", "sector": profile["sector"], "industry": profile["industry"]}

    data = {
        "ticker": ticker,
        "fetch_error": None,
        "hist_5y": hist_5y,
        "hist_1y": hist_5y[hist_5y.index >= last_date - pd.Timedelta(days=365)],
        "hist_6mo": hist_5y[hist_5y.index >= last_date - pd.Timedelta(days=182)],
        "statistics": statistics,
        "profile": profile_payload,
        "income_statement_q": {},
        "is_demo": True,
    }
    return data


def generate_demo_data(tickers: list) -> dict:
    return {tk: generate_demo_ticker_data(tk) for tk in tickers if tk in DEMO_PROFILES}


def search_demo_tickers(query: str) -> list:
    """Local-only stand-in for fetch_symbol_search when demo mode is on —
    no API key or network call needed, just filters the fixed demo set."""
    q = query.strip().lower()
    matches = []
    for tk, profile in DEMO_PROFILES.items():
        if q in tk.lower() or q in profile["name"].lower():
            matches.append({"symbol": tk, "instrument_name": f"{profile['name']} (DEMO)", "exchange": "NASDAQ", "country": "United States"})
    return matches


# ---------------------------------------------------------------------------
# Indicator / metric helpers
# ---------------------------------------------------------------------------

def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def pct_change(new, old):
    if new is None or old is None:
        return None
    if pd.isna(new) or pd.isna(old) or old == 0:
        return None
    return (new - old) / abs(old) * 100.0


# ---------------------------------------------------------------------------
# Metric extraction — turns raw Twelve Data responses into the fields the
# scoring model consumes. Kept separate from scoring so the "what" and "why"
# are easy to inspect independently.
# ---------------------------------------------------------------------------

def extract_metrics(data: dict) -> dict:
    stats = (data.get("statistics", {}) or {}).get("statistics", {}) or {}
    profile = data.get("profile", {}) or {}
    hist_1y = data.get("hist_1y", pd.DataFrame())
    income_q = (data.get("income_statement_q", {}) or {}).get("income_statement") or []

    val = stats.get("valuations_metrics", {}) or {}
    fin = stats.get("financials", {}) or {}
    inc_ttm = fin.get("income_statement", {}) or {}
    bal = fin.get("balance_sheet", {}) or {}
    cf = fin.get("cash_flow", {}) or {}

    sector = profile.get("sector") or None
    industry = profile.get("industry") or None
    price = td_float(hist_1y["Close"].iloc[-1]) if not hist_1y.empty else None

    m = {
        "ticker": data["ticker"],
        "name": profile.get("name") or data["ticker"],
        "sector": sector,
        "industry": industry,
        "price": price,
        "market_cap": td_float(val.get("market_capitalization")),
        "pe": td_float(val.get("trailing_pe")),
        "forward_pe": td_float(val.get("forward_pe")),
        "eps_ttm": td_float(inc_ttm.get("diluted_eps_ttm")),
    }

    # --- Growth: /statistics gives YoY directly (core tier) ---
    rev_yoy_raw = td_float(inc_ttm.get("quarterly_revenue_growth"))
    m["rev_yoy"] = rev_yoy_raw * 100 if rev_yoy_raw is not None else None
    eps_yoy_raw = td_float(inc_ttm.get("quarterly_earnings_growth_yoy"))
    m["eps_yoy"] = eps_yoy_raw * 100 if eps_yoy_raw is not None else None

    net_margin_raw = td_float(fin.get("profit_margin"))
    net_margin = net_margin_raw * 100 if net_margin_raw is not None else None
    gross_margin_raw = td_float(fin.get("gross_margin"))
    m["gross_margin"] = gross_margin_raw * 100 if gross_margin_raw is not None else None

    # --- Extended-tier fields: QoQ revenue growth + margin trend, only
    # present when the "extended fundamentals" toggle fetched the quarterly
    # income statement (confirmed 100 credits/symbol — the expensive call) ---
    rev_qoq = None
    margin_trend = None
    q_income = income_q[:8]
    if len(q_income) >= 2:
        rev_qoq = pct_change(td_float(q_income[0].get("sales")), td_float(q_income[1].get("sales")))
    if len(q_income) >= 4:
        quarterly_margins = []
        for q in q_income[:4]:
            rev_i = td_float(q.get("sales"))
            ni_i = td_float(q.get("net_income"))
            if rev_i not in (None, 0) and ni_i is not None:
                quarterly_margins.append(ni_i / rev_i * 100)
        if len(quarterly_margins) >= 2:
            net_margin = net_margin if net_margin is not None else quarterly_margins[0]
            margin_trend = quarterly_margins[0] - np.mean(quarterly_margins[1:])

    m["rev_qoq"] = rev_qoq
    m["net_margin"] = net_margin
    m["margin_trend"] = margin_trend

    # --- Debt to equity (core tier: /statistics, reported as a percentage) ---
    de_raw = td_float(bal.get("total_debt_to_equity_mrq"))
    m["debt_to_equity"] = de_raw / 100.0 if de_raw is not None else None

    # --- Free cash flow (core tier: /statistics gives it pre-computed) ---
    fcf = td_float(cf.get("levered_free_cash_flow_ttm"))
    m["fcf"] = fcf
    revenue_ttm = td_float(inc_ttm.get("revenue_ttm"))
    m["fcf_margin"] = (fcf / revenue_ttm * 100) if (fcf is not None and revenue_ttm) else None

    # --- Price history derived stats ---
    if not hist_1y.empty:
        close = hist_1y["Close"]
        m["sma50"] = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else None
        m["sma200"] = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else None
        rsi_series = compute_rsi(close)
        m["rsi"] = rsi_series.iloc[-1] if not rsi_series.empty else None
        m["return_6mo"] = pct_change(close.iloc[-1], close.iloc[-126]) if len(close) > 126 else pct_change(close.iloc[-1], close.iloc[0])
        m["return_1y"] = pct_change(close.iloc[-1], close.iloc[0])
        m["avg_volume_recent"] = hist_1y["Volume"].iloc[-20:].mean() if len(hist_1y) >= 20 else hist_1y["Volume"].mean()
        m["avg_volume_prior"] = hist_1y["Volume"].iloc[-60:-20].mean() if len(hist_1y) >= 60 else None
    else:
        m["sma50"] = m["sma200"] = m["rsi"] = None
        m["return_6mo"] = m["return_1y"] = None
        m["avg_volume_recent"] = m["avg_volume_prior"] = None

    return m


# ---------------------------------------------------------------------------
# Scoring model — every function returns (score 0-100, explanation string).
# All breakpoints are simple and stated in-line so the "why" is inspectable.
# ---------------------------------------------------------------------------

def clip(x, lo=0, hi=100):
    return max(lo, min(hi, x))


def score_valuation(pe, sector_pe):
    if pe is None or pe <= 0:
        return 50.0, "No usable trailing P/E (missing or negative earnings) — scored neutral."
    ratio = pe / sector_pe
    if ratio <= 0.7:
        score = 95
    elif ratio <= 1.0:
        score = 95 - (ratio - 0.7) / 0.3 * 20
    elif ratio <= 1.5:
        score = 75 - (ratio - 1.0) / 0.5 * 35
    elif ratio <= 2.5:
        score = 40 - (ratio - 1.5) / 1.0 * 30
    else:
        score = 10
    expl = f"P/E {pe:.1f} vs sector benchmark {sector_pe:.1f} = {ratio:.2f}x."
    return clip(score), expl


def growth_to_score(g, lo=-20, mid=0, hi=40):
    if g is None:
        return 50.0
    # Linear map: g<=lo -> 5, g==mid -> 50, g>=hi -> 100
    if g <= lo:
        return 5.0
    if g >= hi:
        return 100.0
    if g <= mid:
        return 5 + (g - lo) / (mid - lo) * 45
    return 50 + (g - mid) / (hi - mid) * 50


def score_growth(rev_yoy, rev_qoq, eps_yoy):
    sub = {
        "Revenue growth (YoY)": rev_yoy,
        "Revenue growth (QoQ, annualizing not applied)": rev_qoq,
        "EPS growth (YoY)": eps_yoy,
    }
    scores = [growth_to_score(v) for v in sub.values()]
    score = float(np.mean(scores))
    parts = ", ".join(f"{k}: {('%.1f%%' % v) if v is not None else 'n/a'}" for k, v in sub.items())
    return clip(score), parts


def score_momentum(price, sma50, sma200, rsi, return_6mo):
    # Trend structure
    if price and sma50 and sma200:
        if price > sma50 > sma200:
            trend_score, trend_note = 90, "price above both 50D & 200D MA (uptrend)"
        elif price > sma50 and sma50 <= sma200:
            trend_score, trend_note = 65, "price above 50D MA but 50D below 200D (early recovery)"
        elif price <= sma50 and sma50 > sma200:
            trend_score, trend_note = 40, "price below 50D MA in an uptrend (pullback)"
        else:
            trend_score, trend_note = 15, "price below both MAs (downtrend)"
    else:
        trend_score, trend_note = 50, "insufficient history for moving averages"

    # RSI zone
    if rsi is None or pd.isna(rsi):
        rsi_score, rsi_note = 50, "RSI unavailable"
    elif rsi >= 70:
        rsi_score, rsi_note = 45, f"RSI {rsi:.0f} (overbought — extended)"
    elif rsi >= 50:
        rsi_score, rsi_note = 80, f"RSI {rsi:.0f} (firm)"
    elif rsi >= 30:
        rsi_score, rsi_note = 55, f"RSI {rsi:.0f} (neutral/weak)"
    else:
        rsi_score, rsi_note = 25, f"RSI {rsi:.0f} (oversold)"

    return_score = growth_to_score(return_6mo, lo=-30, mid=0, hi=40) if return_6mo is not None else 50

    score = float(np.mean([trend_score, rsi_score, return_score]))
    expl = f"Trend: {trend_note}. {rsi_note}. 6mo return: {('%.1f%%' % return_6mo) if return_6mo is not None else 'n/a'}."
    return clip(score), expl


def score_financial_health(de, fcf_margin, net_margin, margin_trend):
    if de is None:
        de_score, de_note = 50, "D/E unavailable"
    elif de <= 0.3:
        de_score, de_note = 95, f"D/E {de:.2f} (very low leverage)"
    elif de <= 0.6:
        de_score, de_note = 80, f"D/E {de:.2f} (low leverage)"
    elif de <= 1.0:
        de_score, de_note = 65, f"D/E {de:.2f} (moderate leverage)"
    elif de <= 2.0:
        de_score, de_note = 45, f"D/E {de:.2f} (elevated leverage)"
    elif de <= 3.0:
        de_score, de_note = 25, f"D/E {de:.2f} (high leverage)"
    else:
        de_score, de_note = 10, f"D/E {de:.2f} (very high leverage)"

    if fcf_margin is None:
        fcf_score, fcf_note = 50, "FCF margin unavailable"
    elif fcf_margin < 0:
        fcf_score, fcf_note = 20, f"FCF margin {fcf_margin:.1f}% (cash burning)"
    elif fcf_margin < 5:
        fcf_score, fcf_note = 50, f"FCF margin {fcf_margin:.1f}% (thin)"
    elif fcf_margin < 15:
        fcf_score, fcf_note = 75, f"FCF margin {fcf_margin:.1f}% (healthy)"
    elif fcf_margin < 25:
        fcf_score, fcf_note = 90, f"FCF margin {fcf_margin:.1f}% (strong)"
    else:
        fcf_score, fcf_note = 95, f"FCF margin {fcf_margin:.1f}% (excellent)"

    if net_margin is None:
        margin_score, margin_note = 50, "net margin unavailable"
    elif net_margin < 0:
        margin_score, margin_note = 15, f"net margin {net_margin:.1f}% (unprofitable)"
    elif net_margin < 5:
        margin_score, margin_note = 45, f"net margin {net_margin:.1f}% (thin)"
    elif net_margin < 15:
        margin_score, margin_note = 65, f"net margin {net_margin:.1f}% (solid)"
    elif net_margin < 25:
        margin_score, margin_note = 80, f"net margin {net_margin:.1f}% (strong)"
    else:
        margin_score, margin_note = 92, f"net margin {net_margin:.1f}% (excellent)"

    base = float(np.mean([de_score, fcf_score, margin_score]))
    trend_note = ""
    if margin_trend is not None:
        if margin_trend >= 1:
            base = clip(base + 5)
            trend_note = f" Margins improving (+{margin_trend:.1f}pt vs trailing quarters)."
        elif margin_trend <= -1:
            base = clip(base - 10)
            trend_note = f" Margins declining ({margin_trend:.1f}pt vs trailing quarters)."

    expl = f"{de_note}. {fcf_note}. {margin_note}.{trend_note}"
    return clip(base), expl


def compute_red_flags(m: dict) -> list[str]:
    flags = []
    if m.get("margin_trend") is not None and m["margin_trend"] <= -1:
        flags.append(f"Declining net margin trend ({m['margin_trend']:.1f}pt vs trailing quarters)")
    if m.get("net_margin") is not None and m["net_margin"] < 0:
        flags.append(f"Unprofitable — net margin {m['net_margin']:.1f}%")
    if m.get("debt_to_equity") is not None and m["debt_to_equity"] > 2.0:
        flags.append(f"High leverage — D/E {m['debt_to_equity']:.2f}")
    if m.get("fcf") is not None and m["fcf"] < 0:
        flags.append("Negative free cash flow")
    if m.get("rev_yoy") is not None and m["rev_yoy"] < 0:
        flags.append(f"Revenue declining YoY ({m['rev_yoy']:.1f}%)")
    if m.get("eps_yoy") is not None and m["eps_yoy"] < 0:
        flags.append(f"EPS declining YoY ({m['eps_yoy']:.1f}%)")
    if m.get("rsi") is not None and not pd.isna(m["rsi"]):
        if m["rsi"] >= 75:
            flags.append(f"Overbought — RSI {m['rsi']:.0f} (pullback risk)")
        elif m["rsi"] <= 25:
            flags.append(f"Oversold — RSI {m['rsi']:.0f} (weak momentum)")
    return flags


def score_ticker(m: dict, sector_pe_map: dict, weights: dict) -> dict:
    sector_pe = sector_pe_map.get(m.get("sector"), DEFAULT_SECTOR_PE)

    val_score, val_note = score_valuation(m.get("pe"), sector_pe)
    growth_score, growth_note = score_growth(m.get("rev_yoy"), m.get("rev_qoq"), m.get("eps_yoy"))
    momentum_score, momentum_note = score_momentum(
        m.get("price"), m.get("sma50"), m.get("sma200"), m.get("rsi"), m.get("return_6mo")
    )
    health_score, health_note = score_financial_health(
        m.get("debt_to_equity"), m.get("fcf_margin"), m.get("net_margin"), m.get("margin_trend")
    )

    components = {
        "Valuation": (val_score, val_note),
        "Growth": (growth_score, growth_note),
        "Momentum": (momentum_score, momentum_note),
        "Financial Health": (health_score, health_note),
    }

    total_weight = sum(weights.values()) or 1
    total = sum(components[k][0] * weights[k] for k in components) / total_weight

    return {
        "total": total,
        "components": components,
        "sector_pe_used": sector_pe,
        "red_flags": compute_red_flags(m),
    }


# ---------------------------------------------------------------------------
# Backtest — tests only the Momentum component of the score against history.
# It's the only component computable at any past date without lookahead
# bias: trend/RSI/6-month-return depend only on price data available as of
# that date. Valuation, Growth, and Financial Health would need historical
# point-in-time fundamentals (what the P/E, growth rate, etc. actually WERE
# on a given past date) — Twelve Data's /statistics only gives today's
# snapshot, so those three can't be honestly backtested here. This is a
# disclosed limitation, not an oversight: a "full score" backtest built on
# today's fundamentals applied to the past would silently bake in lookahead
# bias, which is worse than just not testing it.
# ---------------------------------------------------------------------------

BACKTEST_HOLD_PERIODS = {"1 Week": 5, "1 Month": 21, "3 Months": 63}
BACKTEST_SCORE_THRESHOLD = 65  # matches the "Looking Strong" bucket used everywhere else


def backtest_momentum(hist: pd.DataFrame, hold_days: int) -> dict | None:
    close = hist["Close"].dropna()
    if len(close) < 260 + hold_days:
        return None

    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rsi = compute_rsi(close)
    n = len(close)

    def score_at(idx: int) -> float:
        price_i = close.iloc[idx]
        ret_6mo_i = pct_change(price_i, close.iloc[idx - 126]) if idx >= 126 else None
        score, _ = score_momentum(price_i, sma50.iloc[idx], sma200.iloc[idx], rsi.iloc[idx], ret_6mo_i)
        return score

    # Bucket analysis: every trading day is one observation (overlapping
    # windows), enough sample size to see whether high-momentum-score days
    # were actually followed by better forward returns for this stock.
    records = []
    for i in range(200, n - hold_days):
        score = score_at(i)
        fwd_return = pct_change(close.iloc[i + hold_days], close.iloc[i])
        if fwd_return is not None:
            records.append({"score": score, "fwd_return": fwd_return})
    if not records:
        return None
    obs_df = pd.DataFrame(records)
    bins = [-1, 40, 65, 101]
    labels = ["Low (<40)", "Mid (40-65)", "High (>=65)"]
    obs_df["bucket"] = pd.cut(obs_df["score"], bins=bins, labels=labels)
    bucket_stats = obs_df.groupby("bucket", observed=True)["fwd_return"].agg(
        avg_return="mean", win_rate=lambda x: (x > 0).mean() * 100, count="count",
    ).reindex(labels)

    # Simple rule, non-overlapping periods to avoid autocorrelation inflating
    # the sample: rebalance every hold_days, invested (get that period's real
    # return) only when the score was >=65 at the start of the period, else flat.
    step_idx = list(range(200, n - hold_days, hold_days))
    if not step_idx:
        return None
    dates = [close.index[step_idx[0]]]
    strategy_equity = [100.0]
    bh_equity = [100.0]
    periods_invested = 0
    for idx in step_idx:
        score = score_at(idx)
        period_return = pct_change(close.iloc[idx + hold_days], close.iloc[idx]) or 0.0
        invested = score >= BACKTEST_SCORE_THRESHOLD
        periods_invested += int(invested)
        strategy_equity.append(strategy_equity[-1] * (1 + (period_return if invested else 0.0) / 100))
        bh_equity.append(bh_equity[-1] * (1 + period_return / 100))
        dates.append(close.index[idx + hold_days])

    return {
        "bucket_stats": bucket_stats,
        "dates": dates,
        "strategy_equity": strategy_equity,
        "bh_equity": bh_equity,
        "n_periods": len(step_idx),
        "periods_invested": periods_invested,
        "strategy_total_return": strategy_equity[-1] - 100,
        "bh_total_return": bh_equity[-1] - 100,
    }


def backtest_equity_chart(bt: dict, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bt["dates"], y=bt["strategy_equity"], name="Momentum-rule strategy", mode="lines", line=dict(width=2, color=CATEGORICAL[0])))
    fig.add_trace(go.Scatter(x=bt["dates"], y=bt["bh_equity"], name="Buy & hold", mode="lines", line=dict(width=2, color=CATEGORICAL[3], dash="dot")))
    fig = style_fig(fig, height=320)
    fig.update_layout(showlegend=True, margin=dict(t=20, b=20, l=10, r=10), title=dict(text=f"{ticker} — growth of $100", font=dict(color=INK, size=13)))
    return fig


# ---------------------------------------------------------------------------
# Price projection — NOT a forecast. This is a plain statistical
# extrapolation of a stock's own recent drift and volatility (a geometric
# random walk), the same technique underlying textbook option-pricing range
# estimates. It has no view on earnings, news, or anything else that
# actually moves prices, and it assumes the recent past keeps behaving like
# the recent past — which real markets routinely violate. Treat the output
# as "how wide a range has this stock's own historical behavior implied,"
# not "where the price will be." No API calls — derived from price history
# already fetched for the charts.
# ---------------------------------------------------------------------------

PROJECTION_HORIZONS = [("1 Day", 1), ("1 Week", 5), ("1 Month", 21), ("1 Year", 252)]
PROJECTION_Z = 1.2816  # ~80% interval (10th-90th percentile) on the log-return distribution


def compute_projection(hist: pd.DataFrame) -> dict | None:
    if hist.empty or "Close" not in hist.columns:
        return None
    close = hist["Close"].dropna()
    if len(close) < 30:
        return None

    log_returns = np.log(close / close.shift(1)).dropna()
    mu = float(log_returns.mean())
    sigma = float(log_returns.std())
    if sigma == 0 or pd.isna(sigma):
        return None
    drift = mu - 0.5 * sigma ** 2
    last_price = float(close.iloc[-1])

    rows = []
    for label, h in PROJECTION_HORIZONS:
        expected = last_price * np.exp(drift * h)
        spread = sigma * np.sqrt(h) * PROJECTION_Z
        rows.append({
            "Horizon": label,
            "Low": last_price * np.exp(drift * h - spread),
            "Expected": expected,
            "High": last_price * np.exp(drift * h + spread),
            "Expected Chg %": (expected / last_price - 1) * 100,
        })

    return {
        "last_price": last_price,
        "rows": rows,
        "daily_vol_pct": sigma * 100,
        "annualized_vol_pct": sigma * np.sqrt(252) * 100,
    }


# ---------------------------------------------------------------------------
# Narrative generation
# ---------------------------------------------------------------------------

def fmt_pct(v):
    return f"{v:.1f}%" if v is not None and not pd.isna(v) else "n/a"


def fmt_num(v, prefix="", suffix=""):
    return f"{prefix}{v:,.2f}{suffix}" if v is not None and not pd.isna(v) else "n/a"


def style_status_color(v):
    """Style helper for a 0-100 score column: good/warning/critical buckets."""
    if pd.isna(v):
        return f"color:{INK_MUTED}"
    c = GOOD if v >= 65 else (WARNING if v >= 45 else CRITICAL)
    return f"color:{c}; font-weight:700"


def style_signed_color(v):
    """Style helper for a +/- metric column: green if >=0, red if <0."""
    if pd.isna(v):
        return f"color:{INK_MUTED}"
    return f"color:{GOOD if v >= 0 else CRITICAL}"


def generate_bottom_line(m: dict, result: dict, projection: dict | None) -> dict:
    """A short, plain-English read on 'is this doing well' and 'what's the
    outlook' — the quick version. The detailed Written Summary below covers
    the same ground with the full numbers for anyone who wants them."""
    total = result["total"]
    comps = result["components"]
    flags = result["red_flags"]

    if total >= 65:
        verdict, color = "Looking Strong", GOOD
    elif total >= 45:
        verdict, color = "Mixed Signals", WARNING
    else:
        verdict, color = "Facing Headwinds", CRITICAL

    health_bits = []
    if comps["Financial Health"][0] >= 65:
        health_bits.append("a solid balance sheet")
    elif comps["Financial Health"][0] <= 40:
        health_bits.append("some balance-sheet strain")
    if comps["Growth"][0] >= 65:
        health_bits.append("growing revenue and earnings")
    elif comps["Growth"][0] <= 40:
        health_bits.append("slowing or shrinking growth")
    if comps["Valuation"][0] >= 65:
        health_bits.append("a reasonable price tag relative to peers")
    elif comps["Valuation"][0] <= 40:
        health_bits.append("a rich valuation relative to peers")

    current = (
        f"{m['ticker']} currently shows " + ", ".join(health_bits) + "."
        if health_bits else f"{m['ticker']}'s fundamentals are fairly middle-of-the-road right now."
    )

    mom_score = comps["Momentum"][0]
    if mom_score >= 65:
        trend_words = "an upward price trend"
    elif mom_score <= 40:
        trend_words = "a downward price trend"
    else:
        trend_words = "a sideways, directionless price trend"

    proj_bit = ""
    if projection:
        one_yr = projection["rows"][-1]
        proj_bit = (
            f" Purely statistically, its own recent volatility implies a 1-year range of "
            f"roughly ${one_yr['Low']:.0f} to ${one_yr['High']:.0f} — a wide band reflecting "
            f"how much it moves around, not a promise of where it'll land."
        )
    outlook = f"Right now it's in {trend_words}.{proj_bit}"

    flags_note = ""
    if flags:
        extra = f", plus {len(flags) - 1} more flag(s) below" if len(flags) > 1 else ""
        flags_note = f"Worth noting: {flags[0].lower()}{extra}."

    return {"verdict": verdict, "color": color, "current": current, "outlook": outlook, "flags_note": flags_note}


PLAIN_COMPONENT_SUMMARY = {
    "Valuation": {
        "strong": "Trading at a reasonable-to-cheap price versus similar companies.",
        "mixed": "Priced roughly in line with similar companies.",
        "weak": "Priced expensively compared to similar companies.",
    },
    "Growth": {
        "strong": "Revenue and earnings have been growing well.",
        "mixed": "Growth is roughly flat, not clearly up or down.",
        "weak": "Revenue and/or earnings have been shrinking.",
    },
    "Momentum": {
        "strong": "The price has been trending upward recently.",
        "mixed": "The price has been moving sideways, no clear direction.",
        "weak": "The price has been trending downward recently.",
    },
    "Financial Health": {
        "strong": "Manageable debt and solid cash generation.",
        "mixed": "Financial health is average — nothing alarming, nothing exceptional.",
        "weak": "Elevated debt or weak cash generation.",
    },
}


def plain_component_summary(comp_name: str, score: float) -> str:
    tier = "strong" if score >= 65 else ("mixed" if score >= 45 else "weak")
    return PLAIN_COMPONENT_SUMMARY[comp_name][tier]


def news_links(ticker: str) -> list:
    """Direct links to established finance news/filing sites, filtered for
    this ticker — no embedded headlines (no free API provides those), just
    a fast way to jump to real coverage. Search/ticker-page URL patterns
    only, never a guess at a specific article."""
    q = ticker.upper()
    return [
        {"label": "Google News", "desc": "Aggregated recent headlines", "url": f"https://news.google.com/search?q={q}%20stock&hl=en-US&gl=US&ceid=US:en"},
        {"label": "Yahoo Finance — News", "desc": "Ticker-specific news feed", "url": f"https://finance.yahoo.com/quote/{q}/news"},
        {"label": "Yahoo Finance — Press Releases", "desc": "Official company announcements", "url": f"https://finance.yahoo.com/quote/{q}/press-releases"},
        {"label": "MarketWatch", "desc": "Quote page with news & analysis", "url": f"https://www.marketwatch.com/investing/stock/{q}"},
        {"label": "StockTwits", "desc": "Real-time investor sentiment & chatter", "url": f"https://stocktwits.com/symbol/{q}"},
        {"label": "SEC EDGAR Filings", "desc": "Official 10-K / 10-Q / 8-K filings", "url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&company={q}&type=10-K&dateb=&owner=include&count=40"},
    ]


def generate_narrative(m: dict, result: dict) -> str:
    ticker, name = m["ticker"], m["name"]
    sector = m.get("sector") or "an unclassified sector"
    comp = result["components"]

    lines = []
    lines.append(
        f"**{name} ({ticker})** operates in {sector}"
        + (f" / {m['industry']}" if m.get("industry") else "")
        + f". Current price ~{fmt_num(m.get('price'), prefix='$')}, "
        f"market cap {fmt_num((m.get('market_cap') or 0) / 1e9, suffix='B') if m.get('market_cap') else 'n/a'}."
    )

    lines.append(
        f"**Valuation:** trailing P/E of {fmt_num(m.get('pe'))} against a sector reference of "
        f"{result['sector_pe_used']:.1f} ({comp['Valuation'][1]}) "
        f"→ valuation sub-score {comp['Valuation'][0]:.0f}/100."
    )
    lines.append(
        f"**Growth:** revenue grew {fmt_pct(m.get('rev_yoy'))} YoY and {fmt_pct(m.get('rev_qoq'))} QoQ; "
        f"EPS grew {fmt_pct(m.get('eps_yoy'))} YoY → growth sub-score {comp['Growth'][0]:.0f}/100."
    )
    lines.append(
        f"**Momentum:** {comp['Momentum'][1]} → momentum sub-score {comp['Momentum'][0]:.0f}/100."
    )
    lines.append(
        f"**Financial health:** {comp['Financial Health'][1]} → financial health sub-score "
        f"{comp['Financial Health'][0]:.0f}/100."
    )

    # Bull / bear points driven directly by the sub-scores.
    bull, bear = [], []
    if comp["Valuation"][0] >= 65:
        bull.append("Trades at a reasonable-to-cheap multiple relative to its sector.")
    elif comp["Valuation"][0] <= 35:
        bear.append("Valuation is rich relative to its sector — priced for continued strong execution.")
    if comp["Growth"][0] >= 65:
        bull.append("Revenue and/or EPS growth are running well above flat.")
    elif comp["Growth"][0] <= 35:
        bear.append("Growth is sluggish or contracting on recent revenue/EPS prints.")
    if comp["Momentum"][0] >= 65:
        bull.append("Price trend and RSI both support a constructive near-term technical picture.")
    elif comp["Momentum"][0] <= 35:
        bear.append("Technical trend is weak — price is under its moving averages or momentum is fading.")
    if comp["Financial Health"][0] >= 65:
        bull.append("Balance sheet and cash generation look solid (manageable debt, positive FCF).")
    elif comp["Financial Health"][0] <= 35:
        bear.append("Balance sheet or cash flow show strain (leverage, margins, or FCF).")

    if result["red_flags"]:
        bear.append("Flagged items: " + "; ".join(result["red_flags"]) + ".")

    if bull:
        lines.append("**Supports a bullish case:** " + " ".join(bull))
    if bear:
        lines.append("**Undercuts a bullish case:** " + " ".join(bear))

    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Charting
# ---------------------------------------------------------------------------

def candlestick_chart(hist: pd.DataFrame, ticker: str, height: int = 620) -> go.Figure:
    close = hist["Close"]
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rsi = compute_rsi(close)

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, row_heights=[0.55, 0.2, 0.25],
        vertical_spacing=0.03,
        subplot_titles=(f"{ticker} price & moving averages", "Volume", "RSI (14)"),
    )
    fig.add_trace(
        go.Candlestick(
            x=hist.index, open=hist["Open"], high=hist["High"], low=hist["Low"], close=hist["Close"],
            name=ticker, increasing_line_color=GOOD, decreasing_line_color=CRITICAL,
            increasing_fillcolor=GOOD, decreasing_fillcolor=CRITICAL,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=hist.index, y=sma50, name="SMA 50", line=dict(width=1, color=CATEGORICAL[3], dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=sma200, name="SMA 200", line=dict(width=1, color=CATEGORICAL[0], dash="dash")), row=1, col=1)

    vol_colors = np.where(hist["Close"] >= hist["Open"], GOOD, CRITICAL)
    fig.add_trace(go.Bar(x=hist.index, y=hist["Volume"], name="Volume", marker_color=vol_colors, opacity=0.55), row=2, col=1)

    fig.add_trace(go.Scatter(x=hist.index, y=rsi, name="RSI", line=dict(width=1.2, color=CATEGORICAL[4])), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color=CRITICAL, row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color=GOOD, row=3, col=1)

    fig.update_xaxes(rangeslider_visible=False)
    fig = style_fig(fig, height=height)
    fig.update_layout(showlegend=True)
    return fig


def projection_chart(hist: pd.DataFrame, projection: dict, ticker: str) -> go.Figure:
    """Recent price history plus the projected expected/low/high fan, labeled
    Max/Avg/Min at the 1-year horizon — so the projection's uncertainty is
    visible at a glance rather than implied by a single confident number."""
    close = hist["Close"].dropna().iloc[-500:]
    last_date = close.index[-1]
    horizon_days = {"1 Day": 1, "1 Week": 7, "1 Month": 30, "1 Year": 365}

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=close, name="Past price", mode="lines", line=dict(width=2, color=CATEGORICAL[0])))

    future_dates = [last_date] + [last_date + pd.Timedelta(days=horizon_days[r["Horizon"]]) for r in projection["rows"]]
    expected = [projection["last_price"]] + [r["Expected"] for r in projection["rows"]]
    low = [projection["last_price"]] + [r["Low"] for r in projection["rows"]]
    high = [projection["last_price"]] + [r["High"] for r in projection["rows"]]

    fig.add_trace(go.Scatter(
        x=future_dates + future_dates[::-1], y=high + low[::-1],
        fill="toself", fillcolor="rgba(57,135,229,0.15)", line=dict(width=0),
        name="10th-90th pct range", showlegend=True,
    ))
    fig.add_trace(go.Scatter(x=future_dates, y=expected, name="Expected (drift)", mode="lines+markers", line=dict(width=2, dash="dot", color=CATEGORICAL[3])))

    # Label the terminal (1-year) Max/Avg/Min points explicitly, mirroring a
    # typical forecast-fan layout — values pulled straight from the same
    # rows shown in the table below, nothing extra implied.
    end_x = future_dates[-1]
    for label, y_val, color in (("Max", high[-1], GOOD), ("Avg", expected[-1], CATEGORICAL[3]), ("Min", low[-1], CRITICAL)):
        pct = (y_val / projection["last_price"] - 1) * 100
        fig.add_annotation(
            x=end_x, y=y_val, text=f" {label} {pct:+.0f}%  ${y_val:.2f}", showarrow=False,
            xanchor="left", font=dict(color=color, size=11), bgcolor=hex_to_rgba(color, 0.15),
            bordercolor=color, borderwidth=1, borderpad=3,
        )
    fig.add_annotation(x=last_date, y=projection["last_price"], text="Current", showarrow=True, arrowhead=0,
                        ax=0, ay=-28, font=dict(color=INK, size=10))

    fig = style_fig(fig, height=320)
    fig.update_layout(
        showlegend=True, margin=dict(t=20, b=20, l=10, r=110),
        title=dict(text=f"{ticker} — illustrative projection, not a forecast", font=dict(color=WARNING, size=12)),
    )
    return fig


def normalized_performance_chart(all_data: dict, tickers: list, period: str) -> go.Figure:
    """Overlay each ticker's return, indexed to 100 at the window start, so
    price levels of very different magnitude become directly comparable."""
    fig = go.Figure()
    for i, tk in enumerate(tickers):
        if tk not in all_data:
            continue
        hist = all_data[tk].get(f"hist_{period}", pd.DataFrame())
        if hist.empty:
            continue
        close = hist["Close"]
        indexed = close / close.iloc[0] * 100
        color = ticker_color(i)
        fig.add_trace(go.Scatter(
            x=indexed.index, y=indexed, name=tk, mode="lines",
            line=dict(width=2, color=color),
        ))
        fig.add_annotation(
            x=indexed.index[-1], y=indexed.iloc[-1], text=f" {tk} {indexed.iloc[-1] - 100:+.1f}%",
            showarrow=False, xanchor="left", font=dict(color=color, size=11),
        )
    fig.add_hline(y=100, line_dash="dot", line_color=BASELINE)
    fig = style_fig(fig, height=300)
    fig.update_layout(showlegend=False, margin=dict(t=20, b=20, l=10, r=90))
    fig.update_yaxes(ticksuffix="")
    return fig


def comparison_bar(df: pd.DataFrame, column: str, title: str) -> go.Figure:
    plot_df = df.dropna(subset=[column]).reset_index(drop=True)
    colors = [ticker_color(i) for i in range(len(plot_df))]
    fig = go.Figure(go.Bar(x=plot_df["Ticker"], y=plot_df[column], marker_color=colors, width=0.5))
    fig = style_fig(fig, height=280)
    fig.update_layout(title=dict(text=title, font=dict(color=INK, size=13)))
    return fig


def score_history_chart(entries: list, ticker: str) -> go.Figure:
    df = pd.DataFrame(entries)
    df["date"] = pd.to_datetime(df["date"])
    fig = go.Figure(go.Scatter(
        x=df["date"], y=df["score"], name=ticker, mode="lines+markers",
        line=dict(width=2, color=CATEGORICAL[0]), marker=dict(size=6),
    ))
    fig.add_hline(y=65, line_dash="dot", line_color=GOOD, opacity=0.5)
    fig.add_hline(y=45, line_dash="dot", line_color=WARNING, opacity=0.5)
    fig = style_fig(fig, height=240)
    fig.update_yaxes(range=[0, 100])
    fig.update_layout(margin=dict(t=20, b=20, l=10, r=10), showlegend=False)
    return fig


def correlation_matrix_chart(all_data: dict, tickers: list, period: str = "hist_6mo") -> go.Figure | None:
    """Diverging blue<->red colorscale, gray midpoint — correlation is a
    signed quantity centered on zero, not a magnitude, so a sequential
    single-hue scale would misrepresent it."""
    returns = {}
    for tk in tickers:
        hist = all_data.get(tk, {}).get(period, pd.DataFrame())
        if hist.empty or "Close" not in hist.columns:
            continue
        returns[tk] = hist["Close"].pct_change().dropna()
    if len(returns) < 2:
        return None
    ret_df = pd.DataFrame(returns).dropna()
    if len(ret_df) < 10:
        return None
    corr = ret_df.corr()

    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns.tolist(), y=corr.columns.tolist(),
        zmin=-1, zmax=1,
        colorscale=[[0, CRITICAL], [0.5, BASELINE], [1, CATEGORICAL[0]]],
        text=corr.round(2).values, texttemplate="%{text}",
        textfont=dict(color=INK, size=11),
        colorbar=dict(title="Corr.", tickfont=dict(color=INK_SECONDARY)),
    ))
    fig = style_fig(fig, height=max(280, 55 * len(corr)))
    fig.update_layout(margin=dict(t=20, b=20, l=10, r=10))
    fig.update_yaxes(autorange="reversed")
    return fig


def radar_chart(results: dict, tickers: list) -> go.Figure:
    categories = ["Valuation", "Growth", "Momentum", "Financial Health"]
    theta = categories + [categories[0]]
    fig = go.Figure()
    for i, tk in enumerate(tickers):
        if tk not in results:
            continue
        comps = results[tk]["components"]
        values = [comps[c][0] for c in categories]
        values.append(values[0])
        color = ticker_color(i)
        fig.add_trace(go.Scatterpolar(
            r=values, theta=theta, name=tk, line=dict(color=color, width=2),
            fill="toself", fillcolor=hex_to_rgba(color, 0.08),
        ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRIDLINE, tickfont=dict(color=INK_MUTED, size=9)),
            angularaxis=dict(gridcolor=GRIDLINE, tickfont=dict(color=INK, size=11)),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK_SECONDARY),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK_SECONDARY)),
        height=380,
        margin=dict(t=30, b=20, l=40, r=40),
    )
    return fig


# ---------------------------------------------------------------------------
# AI Assistant — a chat panel grounded in the exact numbers this run already
# computed (scores, metrics, red flags), so it explains real figures rather
# than inventing them. Hard guardrails below keep it from drifting into
# personalized investment advice: no buy/sell/hold calls, no price targets
# beyond the app's own disclosed statistical projection tool. It may point
# to sector/peer tickers worth researching, framed as research leads, not
# recommendations — the same boundary the rest of the app already holds to.
# ---------------------------------------------------------------------------

CHAT_MODEL = "gemini-2.5-flash-lite"

CHAT_SYSTEM_TEMPLATE = """You are the AI Assistant embedded in a personal stock-research dashboard. You help the user understand the data already computed below — you are not a financial advisor and must not act like one.

Hard rules, no exceptions:
- Never tell the user to buy, sell, or hold any security. Never say a stock "is a good investment" or similar.
- Never give a price target or forecast beyond the dashboard's own disclosed statistical projection (which you may reference and explain, always noting it is a historical-volatility extrapolation, not a prediction).
- If asked what to buy, or for a recommendation, decline plainly, explain you're not a licensed advisor, and redirect to the dashboard's transparent score/methodology as a research starting point the user should evaluate themselves.
- You MAY suggest sector or business-model peers of tickers already loaded as things worth researching further (e.g. "AMD and AVGO are common comparisons for NVDA in semiconductors") — frame these explicitly as research leads, never as picks.
- Ground every factual claim about a loaded ticker's price, score, or fundamentals in the data block below. Do not invent numbers.
- If asked about a ticker NOT in the data below, say plainly you don't have live data on it in this session and can only speak generally.
- Keep answers concise and conversational — this is a chat panel, not a report.
{demo_notice}

Current dashboard data (as of this session):
{context}
"""

DEMO_NOTICE = "\nDEMO MODE IS ACTIVE: every number below is fabricated sample data, not real market data. Always say so if the user seems to think it's real.\n"


def build_chat_context(comp_df: pd.DataFrame, results: dict, projections: dict) -> str:
    blocks = []
    for _, row in comp_df.iterrows():
        tk = row["Ticker"]
        r = results.get(tk, {})
        comps = r.get("components", {})
        proj = projections.get(tk)
        proj_1y = proj["rows"][-1]["Expected Chg %"] if proj else None
        flags = r.get("red_flags", [])
        lines = [
            f"### {tk} — {row['Name']} ({row['Sector']})",
            f"Price: ${row['Price']:.2f} | Day chg: {row['Chg %']:+.2f}%" if pd.notna(row["Price"]) else "Price: n/a",
            f"Total score: {row['Score']:.1f}/100",
        ]
        for comp_name, (score, note) in comps.items():
            lines.append(f"  - {comp_name}: {score:.0f}/100 — {note}")
        lines.append(
            f"P/E {row['P/E']:.1f} (sector avg {row['Sector Avg P/E']:.1f}) | Rev YoY {row['Rev YoY %']:.1f}% | "
            f"Net margin {row['Net Margin %']:.1f}% | D/E {row['D/E']:.2f} | FCF margin {row['FCF Margin %']:.1f}% | RSI {row['RSI']:.0f}"
            if pd.notna(row["P/E"]) else "Fundamentals: incomplete for this ticker"
        )
        if proj_1y is not None:
            lines.append(f"1-year statistical projection (not a forecast): {proj_1y:+.1f}% from current price")
        lines.append(f"Red flags: {'; '.join(flags) if flags else 'none'}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def stream_chat_reply(api_key: str, system_prompt: str, history: list):
    """Yields text chunks from Gemini; yields a single error string on failure
    instead of raising, so a bad key or network hiccup shows inline in the
    chat rather than crashing the page."""
    try:
        client = genai.Client(api_key=api_key)
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in history
        ]
        stream = client.models.generate_content_stream(
            model=CHAT_MODEL,
            contents=contents,
            config=genai_types.GenerateContentConfig(system_instruction=system_prompt),
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text
    except Exception as e:
        msg = str(e)
        if "API_KEY_INVALID" in msg or "API key not valid" in msg:
            yield "That Gemini API key was rejected. Double-check it in the sidebar."
        elif "RESOURCE_EXHAUSTED" in msg or "429" in msg:
            yield "Rate limited by Gemini's free tier. Wait a moment and try again."
        else:
            yield f"Chat error: {e}"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

inject_css()

st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)

header_l, header_r = st.columns([3, 2])
with header_l:
    st.markdown(
        f'<div class="app-title"><span class="app-title-name">PricePoint</span>'
        f'<span class="ai-badge">AI-ASSISTED</span></div>'
        f'<div style="font-size:0.86rem;color:{INK_MUTED};letter-spacing:0.06em;margin-top:4px;">'
        f'STOCK RESEARCH DASHBOARD</div>',
        unsafe_allow_html=True,
    )
with header_r:
    st.markdown(
        f'<div style="text-align:right;padding-top:10px;">'
        f'<span class="pill pill-warning">Informational only — not financial advice</span></div>',
        unsafe_allow_html=True,
    )
st.caption(
    "Transparent, rule-based scoring on public Twelve Data data, with an AI assistant to help "
    "you explore it. Nothing here predicts returns or recommends buying/selling any security — "
    "see the Methodology tab for exactly how every number is derived."
)

with st.sidebar:
    st.header("Settings")

    demo_mode = st.checkbox(
        "Demo mode (sample data, no API key needed)", value=False,
        help="Previews the full layout with fabricated data for a fixed set of tickers. "
             "Every number is fake and labeled DEMO throughout — never real market data.",
    )

    try:
        default_key = st.secrets.get("TWELVEDATA_API_KEY", "")
    except Exception:
        default_key = ""
    api_key = st.text_input(
        "Twelve Data API key", value=default_key, type="password",
        help="Free, instant key — no card required.", disabled=demo_mode,
    )
    st.caption("No key yet? Get one free at [twelvedata.com/pricing](https://twelvedata.com/pricing).")

    if "saved_state" not in st.session_state:
        st.session_state.saved_state = load_saved_state()
    saved_state = st.session_state.saved_state

    if "selected_tickers" not in st.session_state:
        saved_tickers = saved_state.get("last_tickers")
        st.session_state.selected_tickers = saved_tickers if saved_tickers else [dict(t) for t in DEFAULT_TICKERS]

    st.markdown("**Tickers**")
    search_query = st.text_input(
        "Search company or ticker", key="ticker_search_box",
        placeholder="e.g. Apple, TSLA, Microsoft", label_visibility="collapsed",
    )

    # In demo mode, only demo-set tickers are usable — filter the persistent
    # selection for display/fetch here without discarding real-mode picks,
    # so switching demo mode off restores them.
    if demo_mode:
        display_tickers = [t for t in st.session_state.selected_tickers if t["symbol"] in DEMO_PROFILES]
        if not display_tickers:
            display_tickers = [dict(t) for t in DEFAULT_TICKERS if t["symbol"] in DEMO_PROFILES]
    else:
        display_tickers = st.session_state.selected_tickers
    selected_symbols = [t["symbol"] for t in display_tickers]

    query = search_query.strip()
    if query and len(query) < 2:
        st.caption("Keep typing…")
    elif query:
        if demo_mode:
            suggestions = search_demo_tickers(query)
            empty_msg = "No matches in the demo set — try Apple, NVIDIA, Tesla, Microsoft, or Alphabet."
        elif not api_key:
            suggestions, empty_msg = [], "Enter your Twelve Data API key above to search."
        else:
            try:
                suggestions = fetch_symbol_search(query, api_key)
                empty_msg = "No matches found."
            except Exception as e:
                suggestions, empty_msg = [], f"Search error: {e}"

        if suggestions:
            st.caption("Did you mean:")
            for s in suggestions:
                sym = s["symbol"]
                label = f"+ {sym} — {s.get('instrument_name', '?')} ({s.get('exchange', '?')})"
                already_added = sym in selected_symbols
                if st.button(label, key=f"add_{sym}_{s.get('exchange', '')}", disabled=already_added, width='stretch'):
                    st.session_state.selected_tickers.append({"symbol": sym, "name": s.get("instrument_name", sym)})
                    st.rerun()
        else:
            st.caption(empty_msg)

    if display_tickers:
        st.caption("Selected:")
        for t in display_tickers:
            row_l, row_r = st.columns([5, 1])
            with row_l:
                st.markdown(
                    f'<div style="line-height:1.2;margin-bottom:4px;">'
                    f'<span style="font-weight:700;color:{INK};">{t["symbol"]}</span><br>'
                    f'<span style="font-size:0.72rem;color:{INK_MUTED};">{t["name"]}</span></div>',
                    unsafe_allow_html=True,
                )
            with row_r:
                if st.button("✕", key=f"remove_{t['symbol']}"):
                    st.session_state.selected_tickers = [
                        x for x in st.session_state.selected_tickers if x["symbol"] != t["symbol"]
                    ]
                    st.rerun()

    tickers = [t["symbol"] for t in display_tickers]

    extended = st.checkbox(
        "Extended fundamentals (QoQ revenue growth, margin trend)", value=False, disabled=demo_mode,
        help="Adds one quarterly income statement call — confirmed 100 credits/symbol, "
             "expensive against the 800/day free budget. The core tier already covers "
             "P/E, margins, YoY growth, D/E, and FCF without this.",
    )
    if not demo_mode:
        st.caption(
            "Core tier: 3 calls/ticker (price history, statistics, profile)."
            + (" Extended adds 1 call/ticker at a confirmed ~100 credits — use sparingly." if extended else "")
        )
        if _td_credit_state["used"] is not None:
            st.caption(f"Last call used {_td_credit_state['used']} credit(s) · {_td_credit_state['left']} left today.")

    st.subheader("Scoring weights (%)")
    st.caption("Adjust how much each component contributes to the total score.")
    saved_weights = saved_state.get("last_weights", {})
    weights = {}
    for k, v in DEFAULT_WEIGHTS.items():
        wkey = f"weight_{k}"
        if wkey not in st.session_state:
            st.session_state[wkey] = saved_weights.get(k, v)
        weights[k] = st.slider(k, 0, 100, step=5, key=wkey)
    weight_sum = sum(weights.values())
    if weight_sum == 0:
        st.error("At least one weight must be > 0.")
        st.stop()
    st.caption(f"Weights normalize automatically (current sum: {weight_sum}%).")

    # Persist the current selection + weights so they survive a restart —
    # local file only, next to the script, never sent anywhere.
    current_state = {
        "last_tickers": st.session_state.selected_tickers,
        "last_weights": weights,
        "presets": saved_state.get("presets", {}),
    }
    if current_state != saved_state:
        save_state_to_disk(current_state)
        st.session_state.saved_state = current_state

    with st.expander("Watchlists"):
        preset_names = list(saved_state.get("presets", {}).keys())
        new_preset_name = st.text_input("Save current tickers + weights as", key="preset_name_input", placeholder="e.g. Tech basket")
        if st.button("Save preset", disabled=not new_preset_name.strip()):
            presets = dict(saved_state.get("presets", {}))
            presets[new_preset_name.strip()] = {"tickers": st.session_state.selected_tickers, "weights": weights}
            new_state = {**current_state, "presets": presets}
            save_state_to_disk(new_state)
            st.session_state.saved_state = new_state
            st.rerun()

        if preset_names:
            chosen_preset = st.selectbox("Load a saved preset", preset_names, key="preset_select")
            load_col, delete_col = st.columns(2)
            with load_col:
                if st.button("Load", width='stretch'):
                    preset = saved_state["presets"][chosen_preset]
                    st.session_state.selected_tickers = [dict(t) for t in preset["tickers"]]
                    for k, v in preset["weights"].items():
                        st.session_state[f"weight_{k}"] = v
                    st.rerun()
            with delete_col:
                if st.button("Delete", width='stretch'):
                    presets = dict(saved_state.get("presets", {}))
                    presets.pop(chosen_preset, None)
                    new_state = {**current_state, "presets": presets}
                    save_state_to_disk(new_state)
                    st.session_state.saved_state = new_state
                    st.rerun()
        else:
            st.caption("No saved presets yet.")

    refresh = st.button("Force refresh data (clears cache)")
    if refresh:
        fetch_time_series.clear()
        fetch_statistics.clear()
        fetch_profile.clear()
        fetch_income_statement_quarterly.clear()

    st.subheader("AI Assistant (optional)")
    try:
        default_gemini_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_gemini_key = ""
    gemini_api_key = st.text_input(
        "Gemini API key", value=default_gemini_key, type="password",
        help="Free — Gemini 2.5 Flash-Lite's free tier (no card required). Get one at "
             "aistudio.google.com/apikey. Leave blank to skip the AI Assistant tab.",
    )
    st.caption(
        "Powers the AI Assistant tab only — everything else works without it. Note: on the free "
        "tier, Google may use submitted prompts to improve their products (their paid tier doesn't "
        "do this) — see Methodology."
    )

if demo_mode:
    st.markdown(
        '<div style="background:rgba(250,178,25,0.15);border:1px solid rgba(250,178,25,0.4);'
        'border-radius:10px;padding:8px 14px;margin-bottom:10px;color:#fab219;font-weight:600;">'
        'DEMO MODE — every number below is fabricated sample data for previewing the layout. '
        'Not real prices, not real fundamentals, not financial data of any kind.</div>',
        unsafe_allow_html=True,
    )

if not demo_mode and not api_key:
    st.markdown(
        '<div style="text-align:center;margin:14px 0 22px 0;">'
        '<span class="ai-badge" style="font-size:0.8rem;padding:5px 18px;">SYSTEM STANDBY</span></div>',
        unsafe_allow_html=True,
    )
    boot_html = render_boot_sequence([
        "> Initializing scoring engine ... OK",
        "> Calibrating market interface ... OK",
        "> Awaiting data link. Standing by.",
    ])
    st.markdown(f'<div style="margin:6px 0 22px 0;">{boot_html}</div>', unsafe_allow_html=True)

    status_pills = "".join(
        f'<span class="landing-status-pill">'
        f'<span class="status-dot" style="background:{GOOD};box-shadow:0 0 6px {hex_to_rgba(GOOD, 0.8)};"></span>{label}</span>'
        for label in ["Scoring Engine", "Backtest Simulator", "AI Assistant",
                       "News Feed", "Score History", "Watchlists"]
    )
    st.markdown(f'<div style="margin-bottom:28px;">{status_pills}</div>', unsafe_allow_html=True)

    cta_l, cta_r = st.columns(2)
    with cta_l:
        with st.container(border=True, key="card_landing_1"):
            st.markdown(
                f'<div style="font-size:1.05rem;font-weight:800;color:{INK};margin-bottom:6px;">Connect Live Data</div>'
                f'<div style="font-size:0.85rem;color:{INK_SECONDARY};line-height:1.5;margin-bottom:12px;">'
                'Add your free Twelve Data key in the sidebar to pull real prices, fundamentals, '
                'and news for any ticker you search.</div>',
                unsafe_allow_html=True,
            )
            st.link_button("Get a free key — no card required", "https://twelvedata.com/pricing", width='stretch')
    with cta_r:
        with st.container(border=True, key="card_landing_2"):
            st.markdown(
                f'<div style="font-size:1.05rem;font-weight:800;color:{INK};margin-bottom:6px;">Try Demo Mode</div>'
                f'<div style="font-size:0.85rem;color:{INK_SECONDARY};line-height:1.5;margin-bottom:12px;">'
                'Preview the full dashboard instantly with sample data — every score, chart, and tab, '
                'no key and no signup.</div>',
                unsafe_allow_html=True,
            )
            st.caption("Flip the switch at the top of the sidebar.")

    st.stop()

if not tickers:
    st.info("Enter at least one ticker in the sidebar to begin.")
    st.stop()

# --- Fetch + compute -------------------------------------------------------

all_data, all_metrics, errors = {}, {}, []
persistent_rate_limit = False

if demo_mode:
    all_data = generate_demo_data(tickers)
    all_metrics = {tk: extract_metrics(d) for tk, d in all_data.items()}
else:
    with st.spinner(f"Fetching data for {', '.join(tickers)}..."):
        for i, tk in enumerate(tickers):
            if persistent_rate_limit:
                errors.append(f"{tk} — skipped (still rate-limited after retries)")
                continue
            try:
                d = fetch_ticker_data(tk, api_key, extended)
                if not d.get("statistics") and d.get("hist_1y", pd.DataFrame()).empty:
                    reason = d.get("fetch_error") or "no data returned"
                    errors.append(f"{tk} — {reason}")
                    continue
                all_data[tk] = d
                all_metrics[tk] = extract_metrics(d)
            except TwelveDataRateLimitError as e:
                errors.append(f"{tk} — {e}")
                persistent_rate_limit = True
            except Exception as e:
                errors.append(f"{tk} — {e}")
            if i < len(tickers) - 1:
                td_pace()

if errors:
    st.error(
        "Could not fetch data for: " + "; ".join(errors)
        + ("\n\nStill rate-limited after retrying with backoff. Wait a minute and click "
           "**Force refresh data**, or the 800/day cap may be exhausted (resets midnight UTC)."
           if persistent_rate_limit else "")
    )

if _td_credit_state["used"] is not None:
    st.caption(f"Twelve Data usage this load: last call {_td_credit_state['used']} credit(s), {_td_credit_state['left']} left today.")

if not all_metrics:
    st.stop()

# Build a live sector-average P/E map from whatever tickers are loaded;
# fall back to the static benchmark table for sectors with < 2 peers loaded.
sector_pe_map = dict(SECTOR_PE_BENCHMARKS)
sector_groups: dict[str, list[float]] = {}
for m in all_metrics.values():
    if m.get("sector") and m.get("pe") and m["pe"] > 0:
        sector_groups.setdefault(m["sector"], []).append(m["pe"])
for sector, pes in sector_groups.items():
    if len(pes) >= 2:
        sector_pe_map[sector] = float(np.mean(pes))

results = {tk: score_ticker(all_metrics[tk], sector_pe_map, weights) for tk in all_metrics}
projections = {tk: compute_projection(all_data[tk].get("hist_1y", pd.DataFrame())) for tk in all_metrics}

if not demo_mode:
    score_history = load_score_history()
    for tk, m in all_metrics.items():
        log_score_snapshot(score_history, tk, results[tk]["total"], m.get("price"))
    save_score_history(score_history)
else:
    score_history = {}

# --- Comparison table --------------------------------------------------

comp_rows = []
for tk, m in all_metrics.items():
    r = results[tk]
    proj = projections[tk]
    hist_1y = all_data[tk].get("hist_1y", pd.DataFrame())
    close = hist_1y["Close"] if not hist_1y.empty else pd.Series(dtype=float)
    day_chg_pct = pct_change(close.iloc[-1], close.iloc[-2]) if len(close) >= 2 else None
    sparkline = list(close.iloc[-30:]) if len(close) >= 2 else []
    comp_rows.append({
        "Ticker": tk,
        "Name": m["name"],
        "Sector": m.get("sector") or "n/a",
        "Price": m.get("price"),
        "Chg %": day_chg_pct,
        "Trend": sparkline,
        "6mo Return %": m.get("return_6mo"),
        "1y Return %": m.get("return_1y"),
        "Proj. 1Y %": proj["rows"][-1]["Expected Chg %"] if proj else None,
        "P/E": m.get("pe"),
        "Sector Avg P/E": r["sector_pe_used"],
        "Rev YoY %": m.get("rev_yoy"),
        "Rev QoQ %": m.get("rev_qoq"),
        "EPS YoY %": m.get("eps_yoy"),
        "Net Margin %": m.get("net_margin"),
        "D/E": m.get("debt_to_equity"),
        "FCF Margin %": m.get("fcf_margin"),
        "RSI": m.get("rsi"),
        "Score": r["total"],
        "Red Flags": len(r["red_flags"]),
    })
comp_df = pd.DataFrame(comp_rows)

tab_summary, tab_overview, tab_charts, tab_deep, tab_chat, tab_backtest, tab_method = st.tabs(
    ["Summary", "Overview", "Charts", "Deep Dive", "AI Assistant", "Backtest", "Methodology"]
)

with tab_summary:
    sum_sel = st.selectbox("Select ticker", tickers, index=0, key="summary_ticker")
    if sum_sel in all_metrics:
        m, r = all_metrics[sum_sel], results[sum_sel]
        bl = generate_bottom_line(m, r, projections.get(sum_sel))

        with st.container(border=True, key="card_summary_1"):
            dot_glow = hex_to_rgba(bl["color"], 0.7)
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:10px;">'
                f'<span class="status-dot" style="width:14px;height:14px;background:{bl["color"]};box-shadow:0 0 12px {dot_glow};"></span>'
                f'<span style="font-size:1.6rem;font-weight:800;color:{bl["color"]};">{sum_sel} — {bl["verdict"]}</span>'
                f'</div>'
                f'<div style="font-size:1.0rem;line-height:1.6;color:{INK};margin-bottom:6px;">{bl["current"]}</div>'
                f'<div style="font-size:1.0rem;line-height:1.6;color:{INK};">{bl["outlook"]}</div>'
                + (f'<div style="font-size:0.85rem;color:{WARNING};margin-top:10px;">{bl["flags_note"]}</div>' if bl["flags_note"] else ""),
                unsafe_allow_html=True,
            )
            speak_text = f"{sum_sel}. {bl['verdict']}. {bl['current']} {bl['outlook']}"
            render_speak_button(speak_text)
            st.caption(
                "This is a plain-language read of this model's transparent score — not a buy, sell, "
                "hold, or wait signal, and not investment advice. See Methodology for exactly how it's built."
            )

        st.markdown('<div class="card-title" style="margin-top:4px;">Why, in Plain Terms</div>', unsafe_allow_html=True)
        why_cols = st.columns(4)
        comp_order = ["Valuation", "Growth", "Momentum", "Financial Health"]
        for i, comp_name in enumerate(comp_order):
            comp_score, _ = r["components"][comp_name]
            comp_color = GOOD if comp_score >= 65 else (WARNING if comp_score >= 45 else CRITICAL)
            with why_cols[i]:
                with st.container(border=True, key=f"card_summary_why_{i}"):
                    st.markdown(
                        f'<div style="font-size:0.72rem;color:{INK_MUTED};text-transform:uppercase;letter-spacing:0.04em;">{comp_name}</div>'
                        f'<div class="hud-number" style="font-size:1.4rem;font-weight:800;color:{comp_color};margin:4px 0;">{comp_score:.0f}</div>'
                        f'<div style="font-size:0.8rem;color:{INK};line-height:1.4;">{plain_component_summary(comp_name, comp_score)}</div>',
                        unsafe_allow_html=True,
                    )

        snap_col, chart_col = st.columns([1, 1.4])
        with snap_col:
            with st.container(border=True, key="card_summary_2"):
                st.markdown('<div class="card-title">At a Glance</div>', unsafe_allow_html=True)
                sum_hist_1y = all_data.get(sum_sel, {}).get("hist_1y", pd.DataFrame())
                sum_close = sum_hist_1y["Close"] if not sum_hist_1y.empty else pd.Series(dtype=float)
                day_chg = pct_change(sum_close.iloc[-1], sum_close.iloc[-2]) if len(sum_close) >= 2 else None
                price_txt = f"${m['price']:.2f}" if m.get("price") is not None else "n/a"
                snap_html = "".join([
                    stat_row("Current price", price_txt),
                    stat_row("Today", f"{day_chg:+.2f}%" if day_chg is not None else "n/a", color=chg_color(day_chg)),
                    stat_row("Past 6 months", f"{m['return_6mo']:+.1f}%" if m.get("return_6mo") is not None else "n/a", color=chg_color(m.get("return_6mo"))),
                    stat_row("Past year", f"{m['return_1y']:+.1f}%" if m.get("return_1y") is not None else "n/a", color=chg_color(m.get("return_1y"))),
                    stat_row("Sector", m.get("sector") or "n/a"),
                ])
                st.markdown(snap_html, unsafe_allow_html=True)

                proj = projections.get(sum_sel)
                if proj:
                    st.markdown('<div class="card-title" style="margin-top:12px;">Statistical Range Ahead</div>', unsafe_allow_html=True)
                    for row in proj["rows"]:
                        chg_c = GOOD if row["Expected Chg %"] >= 0 else CRITICAL
                        st.markdown(
                            f'<div class="stat-row"><span class="stat-label">{row["Horizon"]}</span>'
                            f'<span class="stat-value">${row["Low"]:.2f} – ${row["High"]:.2f}</span>'
                            f'<span class="stat-value" style="color:{chg_c};">{row["Expected Chg %"]:+.1f}%</span></div>',
                            unsafe_allow_html=True,
                        )
                    st.caption("Historical volatility range, not a forecast — see Bottom Line above for context.")

                if r["red_flags"]:
                    st.markdown('<div class="card-title" style="margin-top:12px;">Red Flags</div>', unsafe_allow_html=True)
                    st.markdown(" ".join(f'<span class="pill pill-critical">{f}</span>' for f in r["red_flags"]), unsafe_allow_html=True)

        with chart_col:
            with st.container(border=True, key="card_summary_3"):
                st.markdown(f'<div class="card-title">{sum_sel} — 1 Year</div>', unsafe_allow_html=True)
                if not sum_hist_1y.empty:
                    st.plotly_chart(candlestick_chart(sum_hist_1y, sum_sel, height=380), width='stretch', config={"displayModeBar": False})
                else:
                    st.info("No price history available for this ticker.")

        with st.container(border=True, key="card_summary_4"):
            st.markdown(f'<div class="card-title">News &amp; Further Reading — {sum_sel}</div>', unsafe_allow_html=True)
            news_cols = st.columns(2)
            for i, link in enumerate(news_links(sum_sel)):
                with news_cols[i % 2]:
                    st.markdown(
                        f'<a href="{link["url"]}" target="_blank" style="text-decoration:none;">'
                        f'<div class="stock-card" style="margin-bottom:10px;cursor:pointer;">'
                        f'<div style="font-weight:700;color:{INK};font-size:0.85rem;">{link["label"]} ↗</div>'
                        f'<div style="font-size:0.72rem;color:{INK_MUTED};margin-top:2px;">{link["desc"]}</div>'
                        f'</div></a>',
                        unsafe_allow_html=True,
                    )

with tab_overview:
    col_a, col_b, col_c = st.columns([1, 1.6, 1.1])

    ranked_df = comp_df.sort_values("Score", ascending=False).reset_index(drop=True)

    with col_a:
        with st.container(border=True, key="card_1"):
            st.markdown('<div class="card-title">Top Picks</div>', unsafe_allow_html=True)
            rows_html = ""
            for i, row in ranked_df.iterrows():
                rank = f"{i + 1:02d}"
                score_color = GOOD if row["Score"] >= 65 else (WARNING if row["Score"] >= 45 else CRITICAL)
                rows_html += (
                    f'<div class="stat-row"><span class="stat-label hud-number" style="color:{GLOW};">{rank}</span>'
                    f'<span class="stat-label" style="color:{INK};font-weight:600;">{row["Ticker"]}</span>'
                    f'<span class="stat-value hud-number" style="color:{score_color};">{row["Score"]:.1f}</span></div>'
                )
            st.markdown(rows_html, unsafe_allow_html=True)
            total_flags = int(comp_df["Red Flags"].sum())
            st.caption(
                f"Ranked by this model's transparent score (see Methodology) — not a buy/sell "
                f"signal. {total_flags} red flag(s) across {len(all_metrics)} ticker(s). "
                f"Data: Twelve Data{' · extended fundamentals on' if extended else ''}."
            )

    with col_b:
        with st.container(border=True, key="card_2"):
            st.markdown('<div class="card-title">Relative Performance (indexed to 100)</div>', unsafe_allow_html=True)
            perf_period = st.segmented_control(
                "Period", ["6mo", "1y", "5y"], default="1y", key="perf_period", label_visibility="collapsed",
            ) or "1y"
            st.plotly_chart(
                normalized_performance_chart(all_data, tickers, perf_period),
                width='stretch', config={"displayModeBar": False},
            )

    with col_c:
        with st.container(border=True, key="card_3"):
            st.markdown('<div class="card-title">Market Snapshot</div>', unsafe_allow_html=True)
            rows_html = ""
            for _, row in comp_df.iterrows():
                color = chg_color(row["Chg %"])
                chg_txt = f"{row['Chg %']:+.2f}%" if pd.notna(row["Chg %"]) else "n/a"
                price_txt = f"${row['Price']:.2f}" if pd.notna(row["Price"]) else "n/a"
                rows_html += (
                    f'<div class="stat-row"><span class="stat-label" style="font-weight:600;color:{INK};">{row["Ticker"]}</span>'
                    f'<span class="stat-value">{price_txt}</span>'
                    f'<span class="stat-value" style="color:{color};">{chg_txt}</span></div>'
                )
            st.markdown(rows_html, unsafe_allow_html=True)

    with st.container(border=True, key="card_4"):
        st.markdown('<div class="card-title">Positions</div>', unsafe_allow_html=True)
        render_stock_card_grid(comp_df)
        st.caption("Score badges are this model's own 0–100 rating, not a buy/sell signal — see Methodology.")

        st.markdown('<div class="card-title" style="margin-top:14px;">Red Flags</div>', unsafe_allow_html=True)
        for tk in tickers:
            if tk not in results:
                continue
            flags = results[tk]["red_flags"]
            if flags:
                pills = " ".join(f'<span class="pill pill-critical">{f}</span>' for f in flags)
            else:
                pills = '<span class="pill pill-good">No red flags triggered</span>'
            st.markdown(f'<div style="margin-bottom:6px;"><b>{tk}</b> &nbsp; {pills}</div>', unsafe_allow_html=True)

        with st.expander("Detailed table"):
            styled = (
                comp_df.drop(columns=["Trend"]).style
                .format({
                    "Price": "{:.2f}", "Chg %": "{:+.2f}", "6mo Return %": "{:+.1f}", "1y Return %": "{:+.1f}",
                    "Proj. 1Y %": "{:+.1f}", "P/E": "{:.1f}", "Sector Avg P/E": "{:.1f}", "Rev YoY %": "{:+.1f}",
                    "Rev QoQ %": "{:+.1f}", "EPS YoY %": "{:+.1f}", "Net Margin %": "{:+.1f}",
                    "D/E": "{:.2f}", "FCF Margin %": "{:+.1f}", "RSI": "{:.0f}", "Score": "{:.1f}",
                }, na_rep="n/a")
                .map(style_status_color, subset=["Score"])
                .map(style_signed_color, subset=["Chg %", "6mo Return %", "1y Return %", "Proj. 1Y %", "Rev YoY %", "Rev QoQ %", "EPS YoY %", "Net Margin %"])
            )
            st.dataframe(
                styled,
                width='stretch', height=min(80 + 35 * len(comp_df), 500), hide_index=True,
                column_order=["Ticker", "Name", "Sector", "Price", "Chg %", "Score", "P/E", "Sector Avg P/E",
                              "Rev YoY %", "EPS YoY %", "Net Margin %", "D/E", "FCF Margin %", "RSI",
                              "6mo Return %", "1y Return %", "Proj. 1Y %", "Red Flags"],
            )
            st.caption(
                "**Proj. 1Y %** is a statistical extrapolation of this stock's own historical drift "
                "and volatility — not a forecast or recommendation. See Methodology for how it's computed."
            )

    col_radar, col_corr = st.columns([1, 1])
    with col_radar:
        with st.container(border=True, key="card_18"):
            st.markdown('<div class="card-title">Score Shape by Ticker</div>', unsafe_allow_html=True)
            st.plotly_chart(radar_chart(results, tickers), width='stretch', config={"displayModeBar": False})
            st.caption("Same four sub-scores as everywhere else, overlaid so the shape differences stand out.")
    with col_corr:
        with st.container(border=True, key="card_19"):
            st.markdown('<div class="card-title">Correlation (6mo daily returns)</div>', unsafe_allow_html=True)
            corr_fig = correlation_matrix_chart(all_data, tickers)
            if corr_fig is None:
                st.info("Load at least 2 tickers with enough price history to see correlation.")
            else:
                st.plotly_chart(corr_fig, width='stretch', config={"displayModeBar": False})
                st.caption("+1 = move together, -1 = move opposite, 0 = unrelated. Descriptive only, not a diversification recommendation.")

    default_idx = tickers.index(ranked_df.iloc[0]["Ticker"]) if ranked_df.iloc[0]["Ticker"] in tickers else 0
    focus_ticker = st.selectbox("Chart & projection ticker", tickers, index=default_idx, key="overview_focus_ticker")

    col_chart, col_proj = st.columns([1.4, 1])

    with col_chart:
        with st.container(border=True, key="card_5"):
            st.markdown(f'<div class="card-title">{focus_ticker} — Chart</div>', unsafe_allow_html=True)
            focus_period = st.segmented_control(
                "Period", ["6mo", "1y", "5y"], default="1y", key="overview_chart_period", label_visibility="collapsed",
            ) or "1y"
            if focus_ticker in all_data:
                focus_hist = all_data[focus_ticker].get(f"hist_{focus_period}", pd.DataFrame())
                if not focus_hist.empty:
                    st.plotly_chart(candlestick_chart(focus_hist, focus_ticker, height=460), width='stretch', config={"displayModeBar": False})
                else:
                    st.warning(f"No price history for {focus_ticker}")

    with col_proj:
        with st.container(border=True, key="card_6"):
            st.markdown(f'<div class="card-title">{focus_ticker} — Price Projection</div>', unsafe_allow_html=True)
            focus_proj = projections.get(focus_ticker)
            if focus_proj is None:
                st.info("Not enough price history to project.")
            else:
                proj_rows_html = ""
                for row in focus_proj["rows"]:
                    chg_col = GOOD if row["Expected Chg %"] >= 0 else CRITICAL
                    proj_rows_html += (
                        f'<div class="stat-row"><span class="stat-label">{row["Horizon"]}</span>'
                        f'<span class="stat-value">${row["Low"]:.2f} – ${row["High"]:.2f}</span>'
                        f'<span class="stat-value" style="color:{chg_col};">{row["Expected Chg %"]:+.1f}%</span></div>'
                    )
                st.markdown(proj_rows_html, unsafe_allow_html=True)
                st.caption(f"Annualized volatility: {focus_proj['annualized_vol_pct']:.1f}%. Range = 10th-90th percentile.")
                st.markdown(
                    '<div class="pill pill-warning" style="display:block;margin-top:6px;white-space:normal;">'
                    'Illustrative statistical range from this stock\'s own historical drift/volatility — '
                    'NOT a forecast, prediction, or recommendation. Real prices are driven by news, earnings, '
                    'and events this can\'t see. See Methodology.</div>',
                    unsafe_allow_html=True,
                )

with tab_charts:
    with st.container(border=True, key="card_7"):
        st.markdown('<div class="card-title">Price Trend &amp; Technicals</div>', unsafe_allow_html=True)
        chart_period = st.segmented_control(
            "Chart period", ["6mo", "1y", "5y"], default="1y", key="chart_period", label_visibility="collapsed",
        ) or "1y"
        for tk in tickers:
            if tk not in all_data:
                continue
            hist = all_data[tk][f"hist_{chart_period}"]
            if hist.empty:
                st.warning(f"No price history for {tk}")
                continue
            st.plotly_chart(candlestick_chart(hist, tk), width='stretch', config={"displayModeBar": False})

    with st.container(border=True, key="card_8"):
        st.markdown('<div class="card-title">Cross-Ticker Comparisons</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(comparison_bar(comp_df, "P/E", "P/E ratio"), width='stretch', config={"displayModeBar": False})
            st.plotly_chart(comparison_bar(comp_df, "D/E", "Debt / Equity"), width='stretch', config={"displayModeBar": False})
        with c2:
            st.plotly_chart(comparison_bar(comp_df, "Rev YoY %", "Revenue growth YoY %"), width='stretch', config={"displayModeBar": False})
            st.plotly_chart(comparison_bar(comp_df, "Net Margin %", "Net margin %"), width='stretch', config={"displayModeBar": False})

with tab_deep:
    sel = st.selectbox("Select ticker", tickers, index=0)
    if sel in all_metrics:
        m, r = all_metrics[sel], results[sel]
        bottom_line = generate_bottom_line(m, r, projections.get(sel))

        with st.container(border=True, key="card_9"):
            dot_glow = hex_to_rgba(bottom_line["color"], 0.7)
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">'
                f'<span class="status-dot" style="background:{bottom_line["color"]};box-shadow:0 0 8px {dot_glow};"></span>'
                f'<span style="font-size:1.3rem;font-weight:800;color:{bottom_line["color"]};">{sel} — {bottom_line["verdict"]}</span>'
                f'</div>'
                f'<div style="font-size:0.95rem;line-height:1.55;color:{INK};margin-bottom:6px;">{bottom_line["current"]}</div>'
                f'<div style="font-size:0.95rem;line-height:1.55;color:{INK};">{bottom_line["outlook"]}</div>'
                + (f'<div style="font-size:0.85rem;color:{WARNING};margin-top:8px;">{bottom_line["flags_note"]}</div>' if bottom_line["flags_note"] else ""),
                unsafe_allow_html=True,
            )
            st.caption(
                "The quick read, in plain language. This is the same score and data shown in detail "
                "below — not a separate opinion, and not a recommendation to buy or sell."
            )
            speak_text = f"{sel}. {bottom_line['verdict']}. {bottom_line['current']} {bottom_line['outlook']}"
            render_speak_button(speak_text)

        history_entries = score_history.get(sel, [])
        if len(history_entries) >= 2:
            with st.container(border=True, key="card_score_history"):
                st.markdown('<div class="card-title">Score History</div>', unsafe_allow_html=True)
                st.plotly_chart(score_history_chart(history_entries, sel), width='stretch', config={"displayModeBar": False})
                st.caption(
                    f"{len(history_entries)} snapshot(s) logged from real (non-demo) sessions — one per day you've "
                    "loaded this ticker. Dotted lines mark the same 65/45 thresholds used everywhere else."
                )
        elif not demo_mode:
            st.caption(
                f"Score history builds up automatically each real session — {sel} has "
                f"{len(history_entries)} snapshot(s) logged so far, check back after a few more visits."
            )

        score_col, gauge_col = st.columns([1, 1])
        with score_col:
            with st.container(border=True, key="card_10"):
                score_color = GOOD if r["total"] >= 65 else (WARNING if r["total"] >= 45 else CRITICAL)
                price_txt = f"${m['price']:.2f}" if m.get("price") is not None else "n/a"
                st.markdown(
                    f'<div class="card-title">{sel} — Total Score</div>'
                    f'<div style="font-size:2.2rem;font-weight:800;color:{score_color};">{r["total"]:.1f} <span style="font-size:1rem;color:{INK_MUTED};">/ 100</span></div>'
                    f'<div style="color:{INK_MUTED};font-size:0.85rem;margin-top:2px;">Current price {price_txt}</div>',
                    unsafe_allow_html=True,
                )
        with gauge_col:
            with st.container(border=True, key="card_11"):
                st.markdown('<div class="card-title">Composite Score Gauge</div>', unsafe_allow_html=True)
                st.plotly_chart(score_gauge_chart(r["total"], sel), width='stretch', config={"displayModeBar": False})
                st.caption("This app's own weighted score — not a real analyst rating or consensus.")

        with st.container(border=True, key="card_12"):
            st.markdown('<div class="card-title">Score Breakdown</div>', unsafe_allow_html=True)
            breakdown_rows = []
            for comp_name, (score, note) in r["components"].items():
                w = weights[comp_name] / weight_sum * 100
                breakdown_rows.append({
                    "Component": comp_name,
                    "Sub-score": round(score, 1),
                    "Weight %": round(w, 1),
                    "Contribution": round(score * w / 100, 1),
                    "Why": note,
                })
            bdf = pd.DataFrame(breakdown_rows)
            st.dataframe(
                bdf.style.map(style_status_color, subset=["Sub-score"]),
                width='stretch', hide_index=True,
            )

        if r["red_flags"]:
            with st.container(border=True, key="card_13"):
                st.markdown('<div class="card-title">Red Flags</div>', unsafe_allow_html=True)
                st.markdown(" ".join(f'<span class="pill pill-critical">{f}</span>' for f in r["red_flags"]), unsafe_allow_html=True)

        sel_proj = projections.get(sel)
        if sel_proj:
            with st.container(border=True, key="card_14"):
                st.markdown('<div class="card-title">Price Projection (1D / 1W / 1M / 1Y)</div>', unsafe_allow_html=True)
                sel_hist_1y = all_data.get(sel, {}).get("hist_1y", pd.DataFrame())
                if not sel_hist_1y.empty:
                    st.plotly_chart(projection_chart(sel_hist_1y, sel_proj, sel), width='stretch', config={"displayModeBar": False})
                proj_df = pd.DataFrame(sel_proj["rows"])
                st.dataframe(
                    proj_df.style.format({"Low": "{:.2f}", "Expected": "{:.2f}", "High": "{:.2f}", "Expected Chg %": "{:+.1f}"})
                    .map(style_signed_color, subset=["Expected Chg %"]),
                    width='stretch', hide_index=True,
                )
                st.markdown(
                    f'<div class="pill pill-warning" style="display:block;white-space:normal;">'
                    f'This is a statistical extrapolation of {sel}\'s own historical drift and volatility '
                    f'(annualized: {sel_proj["annualized_vol_pct"]:.1f}%) — a plain geometric random walk, not a '
                    f'model of earnings, news, or anything that actually moves the price. '
                    f'The range is a 10th-90th percentile band, not a guarantee. '
                    f'NOT a forecast, prediction, or recommendation.</div>',
                    unsafe_allow_html=True,
                )

        with st.container(border=True, key="card_15"):
            st.markdown('<div class="card-title">Detailed Analysis</div>', unsafe_allow_html=True)
            st.caption("The full breakdown behind the quick read above, with the actual numbers.")
            st.markdown(generate_narrative(m, r))

        with st.container(border=True, key="card_16"):
            st.markdown(f'<div class="card-title">News &amp; Further Reading — {sel}</div>', unsafe_allow_html=True)
            st.caption(
                "No free data source provides embedded article text, so these are direct links to "
                "real coverage rather than summaries — read the actual reporting before acting on anything."
            )
            link_cols = st.columns(2)
            for i, link in enumerate(news_links(sel)):
                with link_cols[i % 2]:
                    st.markdown(
                        f'<a href="{link["url"]}" target="_blank" style="text-decoration:none;">'
                        f'<div class="stock-card" style="margin-bottom:10px;cursor:pointer;">'
                        f'<div style="font-weight:700;color:{INK};font-size:0.88rem;">{link["label"]} ↗</div>'
                        f'<div style="font-size:0.75rem;color:{INK_MUTED};margin-top:2px;">{link["desc"]}</div>'
                        f'</div></a>',
                        unsafe_allow_html=True,
                    )

with tab_chat:
    st.markdown(
        '<div class="ai-badge">AI ASSISTANT — grounded in the data on this page, not a financial advisor</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    if not gemini_api_key:
        st.info(
            "Add your Gemini API key in the sidebar (under **AI Assistant**) to enable chat. "
            "It's free — no card required. Get a key at "
            "[aistudio.google.com/apikey](https://aistudio.google.com/apikey)."
        )
    else:
        if "chat_messages" not in st.session_state:
            st.session_state.chat_messages = []

        clear_col, _ = st.columns([1, 4])
        with clear_col:
            if st.button("Clear chat"):
                st.session_state.chat_messages = []
                st.rerun()

        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_msg = st.chat_input("Ask why a stock scored the way it did, what a metric means, or what's related...")
        if user_msg:
            st.session_state.chat_messages.append({"role": "user", "content": user_msg})
            with st.chat_message("user"):
                st.markdown(user_msg)

            context_block = build_chat_context(comp_df, results, projections)
            system_prompt = CHAT_SYSTEM_TEMPLATE.format(
                demo_notice=DEMO_NOTICE if demo_mode else "",
                context=context_block,
            )
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat_messages]

            with st.chat_message("assistant"):
                reply = st.write_stream(stream_chat_reply(gemini_api_key, system_prompt, history))
            st.session_state.chat_messages.append({"role": "assistant", "content": reply})

        st.caption(
            "AI-generated — not financial advice, not a recommendation to buy or sell. "
            "Grounded only in the tickers currently loaded above; ask about anything else and "
            "it'll tell you it doesn't have live data on it."
        )

with tab_backtest:
    with st.container(border=True, key="card_bt1"):
        st.markdown('<div class="card-title">Backtest — Momentum Rule vs. History</div>', unsafe_allow_html=True)
        st.markdown(
            "Tests one specific, disclosed rule against this ticker's own price history: "
            f"**if the Momentum sub-score was {BACKTEST_SCORE_THRESHOLD}+ at the start of a period, stay "
            "invested for that period; otherwise stay in cash.** Compared against simple buy-and-hold "
            "over the same window."
        )
        st.markdown(
            '<div class="pill pill-warning" style="display:block;white-space:normal;margin-top:6px;">'
            'Only the Momentum component (price trend, RSI, 6-month return) is backtested here — Valuation, '
            'Growth, and Financial Health would need historical point-in-time fundamentals this app doesn\'t '
            'have access to, so testing them would silently bake in lookahead bias instead of being honest '
            'about the gap. Past performance of any rule, including this one, does not predict future '
            'results. Not investment advice.</div>',
            unsafe_allow_html=True,
        )

    bt_col1, bt_col2 = st.columns([1, 1])
    with bt_col1:
        bt_ticker = st.selectbox("Ticker", tickers, index=0, key="bt_ticker")
    with bt_col2:
        bt_period_label = st.segmented_control(
            "Hold period", list(BACKTEST_HOLD_PERIODS.keys()), default="1 Month", key="bt_period",
        ) or "1 Month"
    hold_days = BACKTEST_HOLD_PERIODS[bt_period_label]

    bt_hist = all_data.get(bt_ticker, {}).get("hist_5y", pd.DataFrame())
    bt_result = backtest_momentum(bt_hist, hold_days) if not bt_hist.empty else None

    if bt_result is None:
        st.info(f"Not enough price history for {bt_ticker} to backtest (need roughly a year or more of daily data).")
    else:
        with st.container(border=True, key="card_bt2"):
            st.markdown('<div class="card-title">Strategy vs. Buy &amp; Hold</div>', unsafe_allow_html=True)
            st.plotly_chart(backtest_equity_chart(bt_result, bt_ticker), width='stretch', config={"displayModeBar": False})
            m1, m2, m3 = st.columns(3)
            delta = bt_result["strategy_total_return"] - bt_result["bh_total_return"]
            m1.metric("Momentum-rule return", f"{bt_result['strategy_total_return']:+.1f}%", delta=f"{delta:+.1f}% vs buy & hold")
            m2.metric("Buy & hold return", f"{bt_result['bh_total_return']:+.1f}%")
            m3.metric("Periods invested", f"{bt_result['periods_invested']} / {bt_result['n_periods']}")
            st.caption(
                f"Over {bt_result['n_periods']} non-overlapping {bt_period_label.lower()} periods across the "
                f"available history, {bt_result['periods_invested']} met the {BACKTEST_SCORE_THRESHOLD}+ "
                "threshold and counted as 'invested'."
            )

        with st.container(border=True, key="card_bt3"):
            st.markdown('<div class="card-title">Does a higher score actually predict better forward returns?</div>', unsafe_allow_html=True)
            st.caption(
                f"Every trading day in the history is one observation: what was the Momentum score that day, "
                f"and what happened to the price over the following {bt_period_label.lower()}? If this rule "
                "has real predictive value for this stock, the High bucket's average return should beat the "
                "Low bucket's — it doesn't always, and that's the honest answer, not a bug."
            )
            bs = bt_result["bucket_stats"].reset_index()
            bs.columns = ["Momentum Score", "Avg Forward Return %", "Win Rate %", "Observations"]
            st.dataframe(
                bs.style.format({"Avg Forward Return %": "{:+.2f}", "Win Rate %": "{:.0f}", "Observations": "{:.0f}"})
                .map(style_signed_color, subset=["Avg Forward Return %"]),
                width='stretch', hide_index=True,
            )

with tab_method:
  with st.container(border=True, key="card_17"):
    st.markdown('<div class="card-title">How the Score is Built</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
The total score is a weighted average of four sub-scores, each 0–100. Current weights
(normalized from the sidebar, sum={weight_sum}%):

- **Valuation — {weights['Valuation']/weight_sum*100:.0f}%**: compares trailing P/E to a sector
  benchmark. The benchmark is the live average P/E of other loaded tickers in the same sector
  when ≥2 are available, otherwise a static reference table
  (Technology 28x, Healthcare 22x, Financials 14x, etc.). Ratio ≤0.7x scores ~95;
  ratio ≥2.5x scores 10. Missing/negative P/E scores neutral (50).
- **Growth — {weights['Growth']/weight_sum*100:.0f}%**: average of Revenue YoY, Revenue QoQ, and
  EPS YoY growth, each linearly mapped so -20% → 5, 0% → 50, +40% → 100.
- **Momentum — {weights['Momentum']/weight_sum*100:.0f}%**: average of (a) trend structure —
  price vs 50-day and 200-day moving averages, (b) RSI(14) zone (50–70 favorable, >70 overbought,
  <30 oversold), and (c) 6-month price return.
- **Financial Health — {weights['Financial Health']/weight_sum*100:.0f}%**: average of
  debt-to-equity, free-cash-flow margin, and net margin, each bucketed from very weak to
  excellent, with a ±5–10 point adjustment for improving/declining margin trend over the
  trailing 4 quarters.

**Red flags** are reported separately from the score — they don't subtract points directly, but
are surfaced so a high score driven by, say, strong momentum doesn't hide a leverage or
profitability problem underneath. Triggers: declining margin trend, negative net margin, D/E > 2.0,
negative free cash flow, negative YoY revenue/EPS growth, RSI ≥75 (overbought) or ≤25 (oversold).

**"Top Picks"** on the Overview tab is nothing more than the comparison table sorted by the score
above — it is not a separate recommendation engine, and a high rank doesn't mean "buy." It means
this specific, adjustable rule set currently scores that ticker highest.

**The Summary tab** is a plain-language repackaging of data shown elsewhere — same score, same
components, same red flags, same statistical range — translated into short sentences instead of
numbers, plus a chart and news links, all for one ticker in one place. It deliberately does **not**
include a buy/sell/hold/wait label or a "how long to hold" call: that would be investment advice
dressed up as a UI feature, not a translation of the data. The "Why, in plain terms" cards use fixed
wording per score tier (≥65 / 45–64 / <45) — same thresholds as everywhere else in the app.

**Price Projection (1D/1W/1M/1Y)** is a plain statistical extrapolation, **not a forecast**:
1. Take daily log returns from the last ~1 year of closing prices.
2. Compute their mean (μ) and standard deviation (σ) — this stock's own historical drift and volatility.
3. Project forward as a geometric random walk: expected price = last price × exp((μ − σ²/2) × days).
4. The shown range is the 10th–90th percentile band: expected × exp(±1.28 × σ × √days).

This is the same math behind textbook option-pricing range estimates — it assumes the future looks
statistically like the recent past, which real markets routinely violate (earnings surprises, news,
macro shocks). A wide range means the stock has been volatile, not that the model is "unsure" in
any deeper sense. Nothing here should be read as a price target.

**"Bottom Line"** at the top of Deep Dive is the same score and component breakdown as everywhere
else, just written out in plain sentences instead of numbers — it's a translation, not a second
opinion. The verdict bucket (Looking Strong / Mixed Signals / Facing Headwinds) uses the same
65/45 thresholds as the score badges throughout the app.

**News & Further Reading** links out to Google News, Yahoo Finance, MarketWatch, StockTwits, and
SEC EDGAR filings for the selected ticker. No free data source provides embedded article text or
summaries, so rather than fabricate one, these are direct links to real, current coverage — read
the actual reporting yourself before acting on anything.

**Backtest** answers "does the Momentum component of the score actually work," honestly, using this
stock's own real history:
1. At every trading day in the available history, compute the Momentum sub-score using only price
   data available up to that day (SMA50/SMA200 trend, RSI(14), 6-month return) — the same formula
   used everywhere else in the app, applied point-in-time so there's no lookahead.
2. Compare that score to what the price actually did over the next hold period (1 week / 1 month /
   3 months), across every trading day (bucket table) and across non-overlapping rebalance periods
   (equity curve): a simple rule — stay invested when the score is ≥65, otherwise sit in cash — vs.
   plain buy-and-hold.

**Why only Momentum, not the full score:** Valuation, Growth, and Financial Health all depend on
fundamentals (P/E, revenue growth, margins, debt) — to backtest them honestly you'd need to know
what those numbers actually *were* on each past date, not what they are today. Twelve Data's
`/statistics` only returns the current snapshot. Applying today's P/E to five years of history
would quietly launder lookahead bias into the results — the backtest would look better than any
real strategy could have performed, because it "knows" today's fundamentals in the past. Rather
than build a backtest that lies a little, this one only tests the piece that can be tested
honestly. A momentum rule beating buy-and-hold historically is also no guarantee it keeps working —
markets change regime, and 5 years of one stock's history is a small, non-independent sample.

**Score History** logs today's score for each ticker to a local file every time you load it in a
real (non-demo) session — one snapshot per day, capped at 365 entries per ticker. It only shows
what you've actually generated by using the app; nothing is backfilled or invented for a ticker
you haven't loaded before. Demo mode never writes to this file.

**Score Shape (radar chart)** and **Correlation matrix** are both computed entirely from data
already fetched for the rest of the page — no extra API calls. The radar chart plots the same four
sub-scores shown everywhere else; the correlation matrix is the Pearson correlation of each
ticker's daily returns over the last ~6 months, using a diverging blue↔red scale since correlation
is signed (a value near 0 is not "low," it's "unrelated"). It's descriptive only — it doesn't
account for how much of each stock you'd actually hold, so it isn't a diversification score.

**Read Aloud** uses the browser's own built-in speech synthesis (the Web Speech API) to read the
Bottom Line verdict — no external service, no API key, nothing leaves your machine. Voice and
quality depend entirely on what your browser/OS provides; if a browser doesn't support it, the
button says so instead of silently doing nothing.

**AI Assistant** (Google Gemini 2.5 Flash-Lite via the Gemini API, your own free key) is given the
exact score breakdown, fundamentals, and red flags computed above as context, so it explains real
numbers rather than inventing them. It's instructed to never issue buy/sell/hold calls or price
targets beyond the projection tool above, and may only suggest sector/business-model peers as
research leads — never as picks. It has no access to data beyond what's already loaded on this page
and no memory between sessions. Its answers are AI-generated text, not vetted analysis — verify
anything material yourself. **Free-tier data use:** Google's terms for the free tier allow them to
use submitted prompts/responses to improve their products, with anonymized human review possible
(their paid tier doesn't do this). The data sent is your questions plus the ticker metrics already
shown on this page — no account or personal information — but it's worth knowing before you type
anything you'd rather keep private.

**Data source:** [Twelve Data](https://twelvedata.com) REST API, called directly with the key
entered in the sidebar (not the same as any Twelve Data/Alpha Vantage connection in Claude's chat
tools — those only work inside the conversation; a standalone app needs its own key). Price/volume
history comes from `/time_series` (1 credit/symbol, confirmed). Valuation, margins, YoY growth,
D/E, and free cash flow all come from one `/statistics` call; sector/industry from `/profile`.
Neither endpoint's exact credit cost is published, so the sidebar reads and displays the real
`api-credits-used`/`api-credits-left` values Twelve Data returns on every response, and paces the
next call based on what the last one actually cost — rather than a guess.

**Two fetch tiers:**
- **Core** (always fetched, 3 calls/ticker): `/time_series` + `/statistics` + `/profile` — covers
  price, P/E, EPS, YoY revenue/EPS growth, margins, debt-to-equity, free cash flow, moving averages,
  RSI, and red flags.
- **Extended** (opt-in checkbox, +1 call/ticker): quarterly `/income_statement` — confirmed **100
  credits/symbol**, expensive against the 800/day free budget. Adds QoQ revenue growth and margin
  trend. Off by default; fields it would fill show as "n/a" and are scored neutral (50) rather than
  skewing the total.

Every response is cached to disk for 24h, so reloading the same tickers within a day costs zero
additional credits — only new tickers or "Force refresh" spend quota. The free plan caps at
800 credits/day and 8 credits/minute, resetting daily at midnight UTC. This tool makes no forecast
and is not investment advice — verify anything material against a primary source (10-K/10-Q,
investor relations) before acting on it.
        """
    )
