import time
import json
from datetime import datetime
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import CONFIG
from i18n import t
from data_layer import (
    fetch_risk_free_rate, fetch_history_raw, fetch_info_raw,
    data_freshness, safe_float, fetch_quote_snapshot,
)
from analytics import (
    analyze_asset, technical_momentum, monte_carlo_simulation, analyze_cashflow,
)
from buffett_engine import buffett_analyze
from regime_ml_engine import (
    run_regime_ml_analysis, compute_confluence, get_backend_capabilities, REGIME_COLORS,
)
import persistence as store


st.set_page_config(
    page_title="Alpha Quant",
    layout="wide",
    page_icon="◈",
    initial_sidebar_state="collapsed",
)

if "lang" not in st.session_state:
    st.session_state.lang = "es"
LANG = st.session_state.lang

if "rf_rate" not in st.session_state:
    st.session_state.rf_rate = fetch_risk_free_rate()
RF = st.session_state.rf_rate


st.markdown("""
<style>
#MainMenu, header, footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stHeader"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}
html, body, [class*="css"], .stApp, button, input, textarea, select,
[data-testid="stMarkdownContainer"] * {
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display',
                 'SF Pro Text', 'Inter', system-ui, sans-serif !important;
    -webkit-font-smoothing: antialiased !important;
    -moz-osx-font-smoothing: grayscale !important;
}
.stApp { background: #FFFFFF !important; color: #1D1D1F !important; }
.block-container { padding: 1.75rem 2.5rem 5rem !important; max-width: 1200px !important; }

.aq-logo { display: flex; align-items: center; gap: 13px; }
.aq-logo-mark { width: 44px; height: 44px; flex-shrink: 0;
                filter: drop-shadow(0 4px 10px rgba(0,0,0,0.14)); }
.aq-logo-mark svg { width: 100%; height: 100%; display: block; }
.aq-logo-text { display: flex; flex-direction: column; justify-content: center; gap: 3px; }
.aq-logo-name { font-size: 18px; font-weight: 700; color: #1D1D1F;
                letter-spacing: -0.5px; line-height: 1; }
.aq-logo-tag { font-size: 9px; font-weight: 600; color: #86868B;
               letter-spacing: 1.5px; text-transform: uppercase; line-height: 1; }

.aq-rf-pill { display: inline-block; padding: 7px 14px; border-radius: 100px;
              background: #F2F7F2; color: #1B7A2C; font-size: 12px;
              font-weight: 600; letter-spacing: 0.2px; white-space: nowrap; }

div[role="radiogroup"] { display: flex !important; flex-direction: row !important;
    flex-wrap: wrap !important; gap: 2px !important;
    background: #F5F5F7 !important; padding: 5px !important;
    border-radius: 100px !important; width: fit-content !important;
    margin: 0 0 28px 0 !important; }
div[role="radiogroup"] label[data-baseweb="radio"] {
    display: flex !important; align-items: center !important;
    padding: 9px 18px !important; border-radius: 100px !important;
    cursor: pointer !important; transition: all 0.2s ease !important;
    margin: 0 !important; min-height: auto !important; background: transparent !important; }
div[role="radiogroup"] label[data-baseweb="radio"]:hover {
    background: rgba(0,0,0,0.03) !important; }
div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child { display: none !important; }
div[role="radiogroup"] label[data-baseweb="radio"] > div:last-child {
    padding: 0 !important; margin: 0 !important; }
div[role="radiogroup"] label[data-baseweb="radio"] > div:last-child p {
    color: #6E6E73 !important; font-size: 13px !important;
    font-weight: 500 !important; margin: 0 !important; }
div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) {
    background: #FFFFFF !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.04) !important; }
div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) p {
    color: #1D1D1F !important; font-weight: 600 !important; }

h1, h2, h3, h4, h5, h6 { color: #1D1D1F !important;
    letter-spacing: -0.03em; font-weight: 700 !important; }
p, span, div, label { color: #1D1D1F; }
[data-testid="stCaptionContainer"] { color: #86868B !important; font-size: 12px !important; }

.aq-page-title { font-size: 28px; font-weight: 700; letter-spacing: -0.7px;
                 color: #1D1D1F; margin-bottom: 24px; line-height: 1.15; }
.aq-section { font-size: 12px; color: #86868B; font-weight: 600;
              text-transform: uppercase; letter-spacing: 1.2px;
              margin: 40px 0 14px 0; }

.aq-hero { background: #FFFFFF; border: 1px solid rgba(0,0,0,0.06);
    border-radius: 24px; padding: 32px; display: flex;
    justify-content: space-between; align-items: center; gap: 24px;
    margin-bottom: 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03), 0 4px 20px rgba(0,0,0,0.03); }
.aq-hero-main { flex: 1; min-width: 0; }
.aq-hero-label { font-size: 11px; color: #86868B; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1.4px; margin-bottom: 8px; }
.aq-hero-ticker { font-size: 52px; font-weight: 800; color: #1D1D1F;
    letter-spacing: -2.5px; line-height: 1; margin: 0;
    font-feature-settings: "tnum" 1; }
.aq-hero-name { font-size: 15px; color: #6E6E73; font-weight: 400; margin-top: 8px; }
.aq-hero-price { font-size: 40px; font-weight: 700; color: #1D1D1F;
    letter-spacing: -1.5px; line-height: 1; margin-top: 22px;
    font-feature-settings: "tnum" 1; }
.aq-hero-pill-wrap { margin-top: 18px; display: flex; gap: 8px; flex-wrap: wrap; }

.aq-ring-wrap { position: relative; width: 168px; height: 168px; flex-shrink: 0; }
.aq-ring-svg { width: 100%; height: 100%; transform: rotate(-90deg); }
.aq-ring-content { position: absolute; inset: 0; display: flex;
    flex-direction: column; align-items: center; justify-content: center; gap: 4px; }
.aq-ring-value { font-size: 44px; font-weight: 800; color: #1D1D1F;
    letter-spacing: -2px; line-height: 1; font-feature-settings: "tnum" 1; }
.aq-ring-label { font-size: 10px; color: #86868B; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1.3px; }

.aq-pill { display: inline-block; padding: 8px 16px; border-radius: 100px;
    font-size: 12px; font-weight: 600; white-space: nowrap; }
.aq-pill-green   { background: #E8F8EC; color: #1B7A2C; }
.aq-pill-blue    { background: #E8F1FF; color: #0062CC; }
.aq-pill-yellow  { background: #FFF4E3; color: #B25000; }
.aq-pill-red     { background: #FFECEA; color: #C7211F; }
.aq-pill-buffett { background: #FDF6E3; color: #8B6914;
                   border: 1px solid rgba(139,105,20,0.18); }

.aq-subscore-grid { display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px; margin-bottom: 8px; }
.aq-subscore { background: #FBFBFD; border-radius: 18px; padding: 22px;
               border: 1px solid rgba(0,0,0,0.04); }
.aq-subscore-label { font-size: 11px; color: #86868B; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 12px; }
.aq-subscore-val { font-size: 32px; font-weight: 700; color: #1D1D1F;
    letter-spacing: -1px; line-height: 1; font-feature-settings: "tnum" 1; }
.aq-subscore-max { font-size: 14px; color: #86868B; font-weight: 500; }
.aq-subscore-bar { background: #E8E8ED; border-radius: 100px; height: 6px;
    margin-top: 16px; overflow: hidden; }
.aq-subscore-fill { height: 100%; border-radius: 100px;
    transition: width 0.9s cubic-bezier(0.4,0,0.2,1); }

.aq-widget-grid { display: grid;
    grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
    gap: 12px; margin: 8px 0 20px 0; }
.aq-widget { background: #FFFFFF; border: 1px solid rgba(0,0,0,0.06);
    border-radius: 18px; padding: 22px; transition: all 0.2s ease; }
.aq-widget:hover { border-color: rgba(0,0,0,0.12);
    box-shadow: 0 4px 14px rgba(0,0,0,0.05); }
.aq-widget-head { display: flex; justify-content: space-between;
    align-items: flex-start; gap: 12px; margin-bottom: 10px; }
.aq-widget-title { font-size: 12px; color: #86868B; font-weight: 500;
    line-height: 1.4; }
.aq-widget-value { font-size: 22px; font-weight: 700; letter-spacing: -0.6px;
    white-space: nowrap; line-height: 1; font-feature-settings: "tnum" 1; }
.aq-widget-desc { font-size: 13px; color: #6E6E73; line-height: 1.5; font-weight: 400; }
.val-good { color: #1B7A2C !important; }
.val-warn { color: #B25000 !important; }
.val-bad  { color: #C7211F !important; }

.aq-ta-grid { display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 10px; margin-bottom: 8px; }
.aq-ta-cell { background: #FBFBFD; border-radius: 16px; padding: 18px 14px;
    text-align: center; border: 1px solid rgba(0,0,0,0.04); }
.aq-ta-label { font-size: 10px; color: #86868B; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px; }
.aq-ta-val { font-size: 20px; font-weight: 700; letter-spacing: -0.4px;
    line-height: 1; font-feature-settings: "tnum" 1; }

.aq-buffett-hero { background: linear-gradient(135deg, #FFFEF8 0%, #FDF6E3 100%);
    border: 1px solid rgba(139,105,20,0.12); border-radius: 22px;
    padding: 28px; margin-bottom: 18px; }
.aq-buffett-score { font-size: 46px; font-weight: 800; color: #4A3410;
    letter-spacing: -2px; line-height: 1; font-feature-settings: "tnum" 1; }
.aq-buffett-score-label { font-size: 11px; color: #8B6914; font-weight: 700;
    text-transform: uppercase; letter-spacing: 1.4px; margin-top: 6px; }
.aq-buffett-verdict { font-size: 15px; font-weight: 700; color: #4A3410;
    margin-top: 4px; letter-spacing: -0.01em; }
.aq-buffett-quote { background: #FDF6E3; border-left: 3px solid #8B6914;
    border-radius: 12px; padding: 18px 22px; font-style: italic;
    color: #4A3410; font-size: 14px; line-height: 1.6; margin: 18px 0;
    font-weight: 400; }
.aq-buffett-focus { display: flex; flex-direction: column; gap: 8px; margin: 16px 0; }
.aq-buffett-focus-item { display: flex; align-items: flex-start; gap: 10px;
    font-size: 13px; color: #4A3410; line-height: 1.5; }
.aq-buffett-focus-dot { width: 6px; height: 6px; background: #8B6914;
    border-radius: 50%; flex-shrink: 0; margin-top: 7px; }
.aq-graham-box { background: #FFFFFF; border: 1px solid rgba(139,105,20,0.15);
    border-radius: 18px; padding: 22px; margin-top: 18px; }
.aq-graham-row { display: flex; justify-content: space-between;
    padding: 10px 0; font-size: 14px; border-bottom: 1px solid rgba(0,0,0,0.04); }
.aq-graham-row:last-child { border-bottom: none; }
.aq-graham-label { color: #6E6E73; font-weight: 500; }
.aq-graham-val { color: #1D1D1F; font-weight: 700; font-feature-settings: "tnum" 1; }

.aq-mc-hero { background: linear-gradient(135deg, #FFFFFF 0%, #F4FBF6 100%);
    border: 1px solid rgba(27,122,44,0.12); border-radius: 22px;
    padding: 26px 28px; margin: 12px 0 18px 0;
    box-shadow: 0 2px 14px rgba(0,0,0,0.03); }
.aq-mc-kicker { font-size: 11px; color: #86868B; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1.3px; margin-bottom: 6px; }
.aq-mc-prob { font-size: 48px; font-weight: 800; letter-spacing: -2px;
    line-height: 1; font-feature-settings: "tnum" 1; }
.aq-mc-sub { font-size: 13px; color: #6E6E73; margin-top: 8px; line-height: 1.45; }
.aq-mc-stats { display: grid; grid-template-columns: repeat(3, minmax(110px, 1fr));
    gap: 14px; margin-top: 4px; }
.aq-mc-stat-lbl { font-size: 10px; color: #86868B; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; }
.aq-mc-stat-val { font-size: 19px; font-weight: 700; color: #1D1D1F;
    letter-spacing: -0.5px; font-feature-settings: "tnum" 1; }
.aq-mc-stat-meta { font-size: 12px; color: #6E6E73; margin-top: 2px;
    font-feature-settings: "tnum" 1; }
.aq-mc-target { background: #FBFBFD; border: 1px solid rgba(0,0,0,0.06);
    border-radius: 16px; padding: 16px 20px; margin-bottom: 18px; }
.aq-mc-target-row { display: flex; justify-content: space-between;
    align-items: center; gap: 12px; flex-wrap: wrap; }
.aq-mc-card { background: #FFFFFF; border: 1px solid rgba(0,0,0,0.06);
    border-radius: 16px; padding: 16px 18px; margin-bottom: 10px; }
.aq-mc-row { display: flex; justify-content: space-between; align-items: center;
    padding: 9px 0; border-bottom: 1px solid rgba(0,0,0,0.04); }
.aq-mc-row:last-child { border-bottom: none; }
.aq-mc-bar-bg { flex: 1; height: 7px; background: #EFEFF4; border-radius: 100px;
    margin: 0 14px; overflow: hidden; }
.aq-mc-bar-fill { height: 100%; border-radius: 100px; }

.aq-conclusion { background: #FBFBFD; border-radius: 18px; padding: 22px 26px;
    font-size: 15px; line-height: 1.6; color: #1D1D1F; text-align: center;
    margin: 24px 0 8px; border: 1px solid rgba(0,0,0,0.04); }
.aq-conclusion-green  { border-left: 3px solid #34C759; }
.aq-conclusion-blue   { border-left: 3px solid #007AFF; }
.aq-conclusion-yellow { border-left: 3px solid #FF9500; }
.aq-conclusion-red    { border-left: 3px solid #FF3B30; }

.aq-empty { text-align: center; padding: 72px 32px; background: #FBFBFD;
    border: 1px solid rgba(0,0,0,0.05); border-radius: 24px; margin: 24px 0; }
.aq-empty-icon { font-size: 44px; margin-bottom: 16px; opacity: 0.35; }
.aq-empty h3 { font-size: 19px !important; font-weight: 600 !important;
    color: #1D1D1F !important; margin-bottom: 8px !important; }
.aq-empty p { font-size: 14px; color: #6E6E73 !important;
    max-width: 400px; margin: 0 auto; line-height: 1.55; }

.aq-list-item { display: flex; justify-content: space-between;
    align-items: center; padding: 16px 20px; margin-bottom: 8px;
    background: #FFFFFF; border: 1px solid rgba(0,0,0,0.06);
    border-radius: 14px; }
.aq-list-label { color: #1D1D1F; font-weight: 600; font-size: 15px; }
.aq-list-meta { color: #86868B; font-size: 13px; }

.aq-scan-item { display: flex; justify-content: space-between;
    align-items: center; padding: 18px 22px; margin-bottom: 10px;
    background: #FFFFFF; border: 1px solid rgba(0,0,0,0.06);
    border-radius: 16px; border-left: 3px solid;
    transition: all 0.2s ease; }
.aq-scan-item:hover { box-shadow: 0 4px 14px rgba(0,0,0,0.05); }
.aq-scan-ticker { font-size: 17px; font-weight: 700; color: #1D1D1F;
    letter-spacing: -0.4px; }
.aq-scan-name { color: #86868B; font-size: 12px; margin-left: 10px; }
.aq-scan-score { font-size: 22px; font-weight: 700; letter-spacing: -0.8px;
    font-feature-settings: "tnum" 1; }

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    background: #FFFFFF !important; color: #1D1D1F !important;
    border: 1px solid rgba(0,0,0,0.1) !important;
    border-radius: 14px !important; padding: 11px 20px !important;
    font-weight: 500 !important; font-size: 14px !important;
    font-family: inherit !important; transition: all 0.15s ease !important;
    min-height: 44px !important; letter-spacing: -0.01em !important; }
.stButton > button:hover, .stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: #F5F5F7 !important;
    border-color: rgba(0,0,0,0.15) !important; }
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background: #1D1D1F !important; color: #FFFFFF !important;
    border: none !important; font-weight: 600 !important; }
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    background: #333336 !important; }
.stButton > button *, .stFormSubmitButton > button *,
.stDownloadButton > button *,
.stButton > button p, .stFormSubmitButton > button p,
.stDownloadButton > button p,
.stButton > button span, .stFormSubmitButton > button span,
.stDownloadButton > button span,
.stButton > button div, .stFormSubmitButton > button div,
.stDownloadButton > button div {
    color: inherit !important; opacity: 1 !important; }
.stButton > button[kind="primary"] *,
.stFormSubmitButton > button[kind="primary"] * {
    color: #FFFFFF !important; }

.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div > div,
.stTextArea textarea {
    background: #FBFBFD !important;
    border: 1px solid rgba(0,0,0,0.08) !important;
    color: #1D1D1F !important; border-radius: 14px !important;
    padding: 12px 16px !important; font-size: 15px !important;
    font-family: inherit !important; }
.stTextInput > div > div > input::placeholder,
.stNumberInput > div > div > input::placeholder {
    color: #A1A1A6 !important; }
.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus {
    border-color: #007AFF !important;
    box-shadow: 0 0 0 3px rgba(0,122,255,0.1) !important;
    background: #FFFFFF !important; }
.stTextInput > label, .stNumberInput > label, .stSelectbox > label {
    color: #86868B !important; font-size: 11px !important;
    font-weight: 600 !important; text-transform: uppercase !important;
    letter-spacing: 1px !important; }

[data-testid="stMetric"] {
    background: #FBFBFD !important; border-radius: 16px !important;
    padding: 20px 22px !important;
    border: 1px solid rgba(0,0,0,0.04) !important; }
[data-testid="stMetricLabel"] {
    color: #86868B !important; font-size: 11px !important;
    font-weight: 600 !important; text-transform: uppercase;
    letter-spacing: 1px; }
[data-testid="stMetricValue"] {
    color: #1D1D1F !important; font-size: 26px !important;
    font-weight: 700 !important; letter-spacing: -0.8px;
    font-feature-settings: "tnum" 1; }

.stAlert {
    background: #FBFBFD !important;
    border: 1px solid rgba(0,0,0,0.06) !important;
    border-radius: 16px !important; color: #1D1D1F !important; }

.stDataFrame {
    border-radius: 16px !important; overflow: hidden !important;
    border: 1px solid rgba(0,0,0,0.06) !important; }

.stSpinner > div { border-top-color: #1D1D1F !important; }
.stProgress > div > div > div > div { background: #1D1D1F !important; }

@media (max-width: 640px) {
    .block-container { padding: 1rem 1rem 4rem !important; }
    .aq-hero { flex-direction: column; padding: 24px; align-items: stretch; }
    .aq-hero-ticker { font-size: 40px; }
    .aq-hero-price { font-size: 32px; }
    .aq-ring-wrap { margin: 0 auto; }
    .aq-page-title { font-size: 22px; }
    div[role="radiogroup"] { width: 100% !important; }
}
</style>
""", unsafe_allow_html=True)


def apply_plotly_style(fig, height=340):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, SF Pro Display, Inter, sans-serif",
                  color="#86868B", size=12),
        height=height, margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
        hoverlabel=dict(bgcolor="#FFFFFF",
                        bordercolor="rgba(0,0,0,0.08)",
                        font=dict(color="#1D1D1F", family="Inter", size=13)),
        xaxis=dict(showgrid=False, showline=False, zeroline=False,
                   showticklabels=False),
        yaxis=dict(showgrid=False, showline=False, zeroline=False,
                   showticklabels=False),
    )
    return fig


@st.cache_data(ttl=CONFIG.CACHE_ANALYSIS_TTL, show_spinner=False)
def cached_analyze(ticker, rf_rounded):
    return analyze_asset(ticker, rf_rounded)


@st.cache_data(ttl=CONFIG.CACHE_HISTORY_TTL, show_spinner=False)
def cached_history(ticker, period="1y", interval="1d"):
    return fetch_history_raw(ticker, period, interval=interval)


@st.cache_data(ttl=CONFIG.CACHE_ANALYSIS_TTL, show_spinner=False)
def cached_buffett(ticker, rf_rounded):
    info = fetch_info_raw(ticker)
    return buffett_analyze(ticker, info, rf_rounded)


@st.cache_data(ttl=CONFIG.CACHE_HISTORY_TTL, show_spinner=False)
def cached_montecarlo(ticker, current_price, days, n_sims, drift_mode, rf_rounded):
    return monte_carlo_simulation(
        ticker,
        current_price=current_price,
        days=days,
        n_sims=n_sims,
        drift_mode=drift_mode,
        rf=rf_rounded,
    )


@st.cache_data(ttl=CONFIG.CACHE_ANALYSIS_TTL, show_spinner=False)
def cached_cashflow(ticker):
    return analyze_cashflow(ticker)


@st.cache_data(ttl=300, show_spinner=False)
def cached_quote_snapshot(ticker):
    return fetch_quote_snapshot(ticker)


@st.cache_data(ttl=CONFIG.CACHE_ANALYSIS_TTL, show_spinner=False)
def cached_regime_ml(
    ticker, benchmark, window, n_states, model_choice,
    task_type, horizon, cost_bps, last_bar_date, rf_rounded, _progress_cb=None,
):
    return run_regime_ml_analysis(
        ticker=ticker,
        benchmark=benchmark,
        window=window,
        n_states=n_states,
        model_choice=model_choice,
        task_type=task_type,
        horizon=horizon,
        cost_bps=cost_bps,
        rf=rf_rounded,
        progress_cb=_progress_cb,
    )


STATUS_COLORS = {"GREEN": "#34C759", "BLUE": "#007AFF",
                 "YELLOW": "#FF9500", "RED": "#FF3B30"}
STATUS_PILL = {"GREEN": "aq-pill-green", "BLUE": "aq-pill-blue",
               "YELLOW": "aq-pill-yellow", "RED": "aq-pill-red"}
STATUS_CONCL = {"GREEN": "aq-conclusion-green", "BLUE": "aq-conclusion-blue",
                "YELLOW": "aq-conclusion-yellow", "RED": "aq-conclusion-red"}

SECTOR_EMOJI = {
    "Technology": "💻", "Financial Services": "🏦",
    "Healthcare": "⚕️", "Consumer Defensive": "🛒",
    "Consumer Cyclical": "🛍️", "Industrials": "🏭",
    "Basic Materials": "⛏️", "Energy": "⚡", "Utilities": "💡",
    "Real Estate": "🏢", "Communication Services": "📡",
}


def empty_state(icon, title, desc):
    st.markdown(
        f'<div class="aq-empty">'
        f'<div class="aq-empty-icon">{icon}</div>'
        f'<h3>{title}</h3>'
        f'<p>{desc}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_title(text):
    st.markdown(f'<div class="aq-section">{text}</div>', unsafe_allow_html=True)


def page_title(text):
    st.markdown(f'<div class="aq-page-title">{text}</div>', unsafe_allow_html=True)


def render_hero(res, bres=None):
    accent = STATUS_COLORS.get(res["Status"], "#1D1D1F")
    pill = STATUS_PILL.get(res["Status"], "aq-pill-blue")
    emoji = SECTOR_EMOJI.get(res.get("Sector", ""), "")
    price_html = ""
    if res.get("Price"):
        price_html = f'<div class="aq-hero-price">{res["Symbol"]}{res["Price"]:,.2f}</div>'
    buffett_pill_html = ""
    if bres and "error" not in bres:
        buffett_pill_html = (
            f'<span class="aq-pill aq-pill-buffett">🎩 Buffett {bres["Score"]}/100</span>'
        )
    ring_size = 168
    radius = 68
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1 - res["Score"] / 100)
    st.markdown(
        f'<div class="aq-hero">'
        f'<div class="aq-hero-main">'
        f'<div class="aq-hero-label">{emoji} {res["Sector"]} · {res["Type"]}</div>'
        f'<div class="aq-hero-ticker">{res["Ticker"]}</div>'
        f'<div class="aq-hero-name">{res["Name"]}</div>'
        f'{price_html}'
        f'<div class="aq-hero-pill-wrap">'
        f'<span class="aq-pill {pill}">{res["Verdict"]}</span>'
        f'{buffett_pill_html}'
        f'</div></div>'
        f'<div class="aq-ring-wrap">'
        f'<svg class="aq-ring-svg" viewBox="0 0 {ring_size} {ring_size}">'
        f'<circle cx="{ring_size//2}" cy="{ring_size//2}" r="{radius}" '
        f'stroke="#E8E8ED" stroke-width="8" fill="none"/>'
        f'<circle cx="{ring_size//2}" cy="{ring_size//2}" r="{radius}" '
        f'stroke="{accent}" stroke-width="8" fill="none" '
        f'stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{offset:.2f}" stroke-linecap="round"/>'
        f'</svg>'
        f'<div class="aq-ring-content">'
        f'<div class="aq-ring-value">{res["Score"]}</div>'
        f'<div class="aq-ring-label">Score</div>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )


def render_subscore_breakdown(res):
    subs = res.get("SubScores", {})
    if not subs:
        return
    if res["Type"] == "STOCK":
        items = [
            ("Calidad", subs.get("Quality", 0), 40, "#34C759"),
            ("Valor", subs.get("Value", 0), 30, "#007AFF"),
            ("Momentum", subs.get("Momentum", 0), 30, "#AF52DE"),
        ]
    else:
        items = [
            ("Coste", subs.get("Cost", 0), 30, "#34C759"),
            ("Momentum", subs.get("Momentum", 0), 30, "#AF52DE"),
            ("Diversificación", subs.get("Diversification", 0), 20, "#007AFF"),
            ("Categoría", subs.get("Category", 0), 20, "#FF9500"),
        ]
    html_items = []
    for label, val, maxv, color in items:
        pct = (val / maxv * 100) if maxv > 0 else 0
        html_items.append(
            f'<div class="aq-subscore">'
            f'<div class="aq-subscore-label">{label}</div>'
            f'<div class="aq-subscore-val">{val}'
            f'<span class="aq-subscore-max"> / {maxv}</span></div>'
            f'<div class="aq-subscore-bar">'
            f'<div class="aq-subscore-fill" style="width:{pct}%;background:{color};"></div>'
            f'</div></div>'
        )
    st.markdown(f'<div class="aq-subscore-grid">{"".join(html_items)}</div>',
                unsafe_allow_html=True)


def render_widgets(details):
    if not details:
        return
    cells = []
    for title, val, cl, expl in details:
        cells.append(
            f'<div class="aq-widget">'
            f'<div class="aq-widget-head">'
            f'<span class="aq-widget-title">{title}</span>'
            f'<span class="aq-widget-value {cl}">{val}</span>'
            f'</div>'
            f'<div class="aq-widget-desc">{expl}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="aq-widget-grid">{"".join(cells)}</div>',
                unsafe_allow_html=True)


def render_ta(ta):
    if not ta:
        st.info("Histórico insuficiente para calcular momentum.")
        return
    t_col = "#1B7A2C" if ta["Trend"] == "UPTREND" else "#C7211F"
    m_col = "#1B7A2C" if "Bullish" in ta["MACD"] else "#C7211F"
    r_col = "#C7211F" if ta["RSI"] > 70 else ("#1B7A2C" if ta["RSI"] < 30 else "#1D1D1F")
    sh_col = "#1B7A2C" if ta.get("Sharpe", 0) > 1 else (
        "#B25000" if ta.get("Sharpe", 0) > 0 else "#C7211F")
    items = [
        ("Trend", ta["Trend"], t_col),
        ("RSI", f'{ta["RSI"]:.1f}', r_col),
        ("MACD", "Bull" if "Bullish" in ta["MACD"] else "Bear", m_col),
        ("Volatilidad", f'{ta["Volatility"]*100:.1f}%', "#1D1D1F"),
        ("Sharpe", f'{ta.get("Sharpe", 0):.2f}', sh_col),
        ("Sortino", f'{ta.get("Sortino", 0):.2f}', "#1D1D1F"),
        ("VaR 95%", f'{ta.get("VaR95", 0)*100:.2f}%', "#B25000"),
        ("Drawdown", f'{ta["Drawdown"]:.1f}%', "#C7211F"),
    ]
    cells = "".join([
        f'<div class="aq-ta-cell">'
        f'<div class="aq-ta-label">{lbl}</div>'
        f'<div class="aq-ta-val" style="color:{col};">{val}</div>'
        f'</div>'
        for lbl, val, col in items
    ])
    st.markdown(f'<div class="aq-ta-grid">{cells}</div>', unsafe_allow_html=True)


def render_price_chart(ticker, period_key="1A", symbol="$"):
    """Render an interactive price + moving averages + RSI(14) chart across 1S–10A."""
    key_norm = {
        "1S": "1S", "1M": "1M", "3M": "3M", "6M": "6M",
        "1A": "1A", "2A": "2A", "5A": "5A", "10A": "10A",
        "5d": "1S", "1mo": "1M", "3mo": "3M", "6mo": "6M",
        "1y": "1A", "2y": "2A", "5y": "5A", "10y": "10A",
    }.get(period_key, "1A")

    is_intraday = False
    if key_norm == "1S":
        hist_full = cached_history(ticker, "1mo", "1h")
        if not hist_full.empty and len(hist_full) >= 20:
            is_intraday = True
            cutoff_days = 7
        else:
            hist_full = cached_history(ticker, "6mo", "1d")
            cutoff_days = 10
    else:
        fetch_cfg = {
            "1M": ("1y", 30),
            "3M": ("1y", 90),
            "6M": ("2y", 180),
            "1A": ("2y", 365),
            "2A": ("5y", 730),
            "5A": ("10y", 1825),
            "10A": ("10y", None),
        }
        fetch_period, cutoff_days = fetch_cfg[key_norm]
        hist_full = cached_history(ticker, fetch_period, "1d")

    if hist_full.empty or "Close" not in hist_full.columns:
        st.info("Sin datos de precio para la temporalidad seleccionada.")
        return

    df = hist_full[["Close"]].dropna().copy()
    if df.empty:
        st.info("Sin datos de precio.")
        return

    close = df["Close"]
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(loss != 0, 100.0).where((gain != 0) | (loss != 0), 50.0)
    df["RSI"] = rsi

    if is_intraday:
        df["MA_FAST"] = close.rolling(20).mean()
        ma_fast_label = "SMA 20 (1h)"
        df["MA_SLOW"] = np.nan
    else:
        df["MA_FAST"] = close.rolling(50).mean()
        ma_fast_label = "SMA 50"
        df["MA_SLOW"] = close.rolling(200).mean()

    if cutoff_days is not None and len(df) > 1:
        cutoff_dt = df.index.max() - pd.Timedelta(days=cutoff_days)
        sliced = df[df.index >= cutoff_dt]
        if len(sliced) >= 2:
            df = sliced

    start_p = float(df["Close"].iloc[0])
    end_p = float(df["Close"].iloc[-1])
    chg_pct = ((end_p / start_p) - 1.0) * 100.0 if start_p > 0 else 0.0
    is_up = chg_pct >= 0
    line_col = "#1B7A2C" if is_up else "#C7211F"
    fill_col = "rgba(52,199,89,0.10)" if is_up else "rgba(255,59,48,0.09)"

    last_rsi = df["RSI"].dropna().iloc[-1] if not df["RSI"].dropna().empty else None
    if last_rsi is not None:
        if last_rsi >= 70:
            rsi_tag, rsi_col = f"RSI(14) {last_rsi:.1f} · Sobrecompra", "#C7211F"
        elif last_rsi <= 30:
            rsi_tag, rsi_col = f"RSI(14) {last_rsi:.1f} · Sobreventa", "#1B7A2C"
        else:
            rsi_tag, rsi_col = f"RSI(14) {last_rsi:.1f} · Neutral", "#5856D6"
    else:
        rsi_tag, rsi_col = "RSI(14) N/D", "#86868B"

    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;'
        f'flex-wrap:wrap;gap:10px;margin:4px 0 6px 0;">'
        f'<span style="font-size:13px;font-weight:700;color:{line_col};'
        f'font-feature-settings:\'tnum\' 1;">'
        f'Variación {key_norm}: {chg_pct:+.2f}% '
        f'<span style="color:#86868B;font-weight:500;">'
        f'({symbol}{start_p:,.2f} → {symbol}{end_p:,.2f})</span></span>'
        f'<span style="font-size:12px;font-weight:700;color:{rsi_col};'
        f'background:#F5F5F7;padding:5px 12px;border-radius:100px;'
        f'font-feature-settings:\'tnum\' 1;">{rsi_tag}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    date_fmt = "%d %b %H:%M" if is_intraday else "%d %b %Y"
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.07, row_heights=[0.68, 0.32],
    )

    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["Close"], mode="lines", name="Precio",
            line=dict(color=line_col, width=2.2),
            fill="tozeroy", fillcolor=fill_col,
            hovertemplate=f"<b>%{{x|{date_fmt}}}</b><br>Precio: {symbol}%{{y:,.2f}}<extra></extra>",
        ),
        row=1, col=1,
    )

    if df["MA_FAST"].notna().sum() >= 2:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["MA_FAST"], mode="lines", name=ma_fast_label,
                line=dict(color="#FF9500", width=1.4),
                hovertemplate=f"{ma_fast_label}: {symbol}%{{y:,.2f}}<extra></extra>",
            ),
            row=1, col=1,
        )

    if df["MA_SLOW"].notna().sum() >= 2:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["MA_SLOW"], mode="lines", name="SMA 200",
                line=dict(color="#007AFF", width=1.4, dash="dash"),
                hovertemplate=f"SMA 200: {symbol}%{{y:,.2f}}<extra></extra>",
            ),
            row=1, col=1,
        )

    if df["RSI"].notna().sum() >= 2:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["RSI"], mode="lines", name="RSI (14)",
                line=dict(color="#5856D6", width=1.9),
                hovertemplate="RSI (14): %{y:.1f}<extra></extra>",
            ),
            row=2, col=1,
        )

    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(255,59,48,0.06)",
                  line_width=0, row=2, col=1)
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(52,199,89,0.06)",
                  line_width=0, row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,59,48,0.55)",
                  line_width=1, row=2, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="rgba(0,0,0,0.18)",
                  line_width=1, row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(52,199,89,0.60)",
                  line_width=1, row=2, col=1)

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, SF Pro Display, Inter, sans-serif",
                  color="#86868B", size=11),
        height=470, margin=dict(l=8, r=8, t=10, b=8),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(size=11, color="#6E6E73")),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="rgba(0,0,0,0.08)",
                        font=dict(color="#1D1D1F", family="Inter", size=12)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False,
                     tickfont=dict(color="#86868B", size=11))
    fig.update_yaxes(tickprefix=symbol, showgrid=True, gridcolor="rgba(0,0,0,0.05)",
                     zeroline=False, tickfont=dict(color="#86868B", size=11),
                     row=1, col=1)
    fig.update_yaxes(range=[0, 100], tickvals=[30, 50, 70],
                     showgrid=True, gridcolor="rgba(0,0,0,0.05)",
                     zeroline=False, title_text="RSI",
                     title_font=dict(size=10, color="#86868B"),
                     tickfont=dict(color="#86868B", size=10),
                     row=2, col=1)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_conclusion(res):
    cls = STATUS_CONCL.get(res["Status"], "")
    st.markdown(
        f'<div class="aq-conclusion {cls}">{res["Desc"]}</div>',
        unsafe_allow_html=True,
    )


def show_freshness(ticker):
    hist = cached_history(ticker, "5d")
    f = data_freshness(hist)
    if f["stale"]:
        st.caption(f"⚠ {t('data_stale', LANG)}")
    elif f["last_bar"]:
        st.caption(f"Datos · {f['last_bar'][:10]} · hace {f['age_hours']}h")


def render_buffett(bres):
    if not bres:
        st.info("El análisis Buffett no está disponible para este activo.")
        return
    if "error" in bres:
        st.warning(f"⚠ Error en el motor Buffett: {bres['error']}")
        if bres.get("traceback"):
            with st.expander("Detalle técnico"):
                st.code(bres["traceback"])
        return
    status_color = STATUS_COLORS.get(bres["Status"], "#1D1D1F")
    emoji = SECTOR_EMOJI.get(bres.get("Sector", ""), "")
    dq = bres.get("DataQuality", {})
    dq_label = dq.get("label", "N/A")
    dq_pct = dq.get("coverage_pct", 0)
    dq_color = "#1B7A2C" if dq_label == "Alta" else (
        "#B25000" if dq_label == "Media" else "#C7211F")

    st.markdown(
        f'<div class="aq-buffett-hero">'
        f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:24px;flex-wrap:wrap;">'
        f'<div style="flex:1;min-width:200px;">'
        f'<div class="aq-buffett-score-label">{emoji} Análisis Warren Buffett · {bres["Sector"]}</div>'
        f'<div class="aq-buffett-score" style="color:{status_color};">{bres["Score"]}'
        f'<span style="font-size:20px;color:#8B6914;"> / 100</span></div>'
        f'<div class="aq-buffett-verdict" style="color:{status_color};">{bres["Verdict"]}</div>'
        f'</div>'
        f'<div style="text-align:right;">'
        f'<div style="font-size:10px;color:#8B6914;font-weight:600;'
        f'text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">'
        f'Calidad datos</div>'
        f'<div style="font-size:14px;font-weight:700;color:{dq_color};">'
        f'{dq_label} · {dq_pct:.0f}%</div>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

    if dq.get("missing"):
        missing_str = ", ".join(dq["missing"])
        st.caption(f"⚠ Métricas no disponibles: {missing_str}")

    st.markdown(
        f'<div class="aq-conclusion {STATUS_CONCL.get(bres["Status"], "")}">'
        f'{bres["Description"]}</div>',
        unsafe_allow_html=True,
    )

    moat = bres.get("MoatStrength", "None")
    raw_moat = bres.get("Raw", {})
    sector_moat = bres.get("Sector", "")
    roic_v = raw_moat.get("roic")
    wacc_v = raw_moat.get("wacc")
    roe_v = raw_moat.get("roe")

    moat_title = None
    moat_badge = ""
    moat_expl = ""
    moat_color = "#86868B"
    moat_bg = "#FFFFFF"

    if sector_moat == "Financial Services" and roe_v is not None:
        moat_badge = f"ROE {roe_v:.1f}%"
        if moat == "Strong":
            moat_color = "#1B7A2C"
            moat_bg = "#F4FBF6"
            moat_title = "🟢 Foso Económico Amplio (ROE ≥ 15%)"
            moat_expl = (
                f"En entidades financieras el foso se mide por la rentabilidad sobre fondos propios (ROE). "
                f"Un ROE de {roe_v:.1f}% supera con holgura el umbral de calidad del 15%, reflejando "
                f"escala de depósitos, disciplina de riesgo y ventaja competitiva duradera."
            )
        elif moat == "Weak":
            moat_color = "#B25000"
            moat_bg = "#FFFBF2"
            moat_title = "🟡 Foso Económico Débil (ROE entre 10% y 15%)"
            moat_expl = (
                f"La entidad genera rentabilidad aceptable (ROE {roe_v:.1f}%), pero por debajo del 15% "
                f"exigido para un foso amplio. Indica cierta estabilidad comercial sin un poder de "
                f"mercado dominante frente a cambios en tipos de interés o morosidad."
            )
        else:
            moat_color = "#C7211F"
            moat_bg = "#FFF6F5"
            moat_title = "🔴 Sin Foso Económico (ROE < 10%)"
            moat_expl = (
                f"El ROE actual ({roe_v:.1f}%) queda por debajo del 10%, lo que sugiere baja "
                f"eficiencia de capital o presión competitiva en márgenes bancarios."
            )
    elif roic_v is not None and wacc_v is not None:
        spread_v = roic_v - wacc_v
        moat_badge = f"ROIC {roic_v:.1f}% vs WACC {wacc_v:.1f}% · Spread {spread_v:+.1f}%"
        if moat == "Strong":
            moat_color = "#1B7A2C"
            moat_bg = "#F4FBF6"
            moat_title = "🟢 Foso Económico Amplio (Ventaja Competitiva Sostenible)"
            moat_expl = (
                f"El retorno sobre el capital invertido (ROIC {roic_v:.1f}%) supera en {spread_v:+.1f} puntos "
                f"porcentuales al coste del capital (WACC {wacc_v:.1f}%), rebasando el umbral Buffett de +5.0%. "
                f"Señal de barreras de entrada sólidas (marca, red, costes de cambio o escala) capaces de "
                f"proteger los beneficios a largo plazo."
            )
        elif moat == "Weak":
            moat_color = "#B25000"
            moat_bg = "#FFFBF2"
            moat_title = "🟡 Foso Económico Débil (ROIC ≥ WACC, margen estrecho)"
            moat_expl = (
                f"La empresa sí crea valor económico porque su rentabilidad sobre el capital (ROIC {roic_v:.1f}%) "
                f"es igual o superior a lo que le cuesta financiarse (WACC {wacc_v:.1f}%), pero el exceso de "
                f"retorno es ajustado ({spread_v:+.1f}%, por debajo del +5.0% requerido para un foso amplio). "
                f"Esto significa que tiene cierta ventaja operativa, aunque con menor colchón si arrecia la "
                f"competencia o suben los costes de capital."
            )
        else:
            moat_color = "#C7211F"
            moat_bg = "#FFF6F5"
            moat_title = "🔴 Sin Foso Económico (ROIC < WACC)"
            moat_expl = (
                f"El ROIC ({roic_v:.1f}%) es inferior al coste de capital WACC ({wacc_v:.1f}%), con un "
                f"spread negativo de {spread_v:+.1f}%. En el marco de Buffett, no existe ventaja competitiva "
                f"visible y cada euro reinvertido destruye valor relativo."
            )
    else:
        moat_color = "#8B6914"
        moat_bg = "#FFFEF8"
        moat_title = "⚪ Foso Económico · ROIC no disponible"
        if roe_v is not None and wacc_v is not None:
            moat_badge = f"ROE {roe_v:.1f}% vs WACC {wacc_v:.1f}%"
            moat_expl = (
                f"Yahoo Finance no devolvió suficientes partidas de balance/impuestos para calcular el ROIC exacto "
                f"y clasificar el foso frente al WACC ({wacc_v:.1f}%). Como referencia alternativa, el ROE actual es "
                f"del {roe_v:.1f}%; el foso mide si la empresa logra rentabilidades muy superiores a su coste de capital "
                f"(+5.0% o más para considerarse amplio)."
            )
        else:
            moat_badge = "ROIC N/D"
            moat_expl = (
                "No hay datos suficientes de ROIC/ROE en Yahoo Finance para cuantificar el spread frente al coste "
                "de capital (WACC). Buffett exige un retorno sostenido sobre el capital invertido claramente superior "
                "al WACC (+5.0% o más para foso amplio)."
            )

    if moat_title:
        st.markdown(
            f'<div style="background:{moat_bg};border:1px solid rgba(139,105,20,0.14);'
            f'border-left:3px solid {moat_color};border-radius:16px;padding:18px 20px;margin:16px 0;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;'
            f'flex-wrap:wrap;gap:8px;margin-bottom:8px;">'
            f'<span style="font-weight:700;color:{moat_color};font-size:14px;">{moat_title}</span>'
            f'<span style="font-size:12px;font-weight:700;color:#4A3410;background:rgba(139,105,20,0.10);'
            f'padding:4px 10px;border-radius:100px;font-feature-settings:\'tnum\' 1;">{moat_badge}</span>'
            f'</div>'
            f'<div style="font-size:13px;color:#4A3410;line-height:1.55;">{moat_expl}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    section_title(f"Principios Buffett para {bres['Sector']}")
    principles = bres.get("Principles", {})
    focus_html = "".join([
        f'<div class="aq-buffett-focus-item">'
        f'<span class="aq-buffett-focus-dot"></span>'
        f'<span>{item}</span></div>'
        for item in principles.get("focus", [])
    ])
    st.markdown(
        f'<div class="aq-buffett-hero" style="padding:22px;">'
        f'<div class="aq-buffett-focus">{focus_html}</div>'
        f'<div class="aq-buffett-quote">{principles.get("quote", "")}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    section_title("Desglose de la puntuación Buffett")
    render_widgets([
        (label, val, cls, desc) for label, val, cls, desc in bres["Breakdown"]
    ])

    checklist = bres.get("Checklist", [])
    if checklist:
        section_title("Checklist clásico de Buffett")
        passed = sum(1 for c in checklist if c["pass"])
        total_checks = len(checklist)
        pct = (passed / total_checks * 100) if total_checks > 0 else 0
        header_color = "#1B7A2C" if pct >= 70 else (
            "#B25000" if pct >= 40 else "#C7211F")
        st.markdown(
            f'<div style="background:#FFFFFF;border:1px solid rgba(139,105,20,0.15);'
            f'border-radius:14px;padding:16px 22px;margin-bottom:16px;'
            f'display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="font-size:14px;color:#6E6E73;font-weight:500;">'
            f'Criterios superados</span>'
            f'<span style="font-size:22px;font-weight:800;color:{header_color};">'
            f'{passed} / {total_checks}</span></div>',
            unsafe_allow_html=True,
        )
        for check in checklist:
            icon = "✓" if check["pass"] else "✗"
            color = "#1B7A2C" if check["pass"] else "#C7211F"
            bg = "rgba(52,199,89,0.06)" if check["pass"] else "rgba(255,59,48,0.06)"
            st.markdown(
                f'<div style="background:{bg};border-radius:12px;'
                f'padding:12px 18px;margin-bottom:6px;'
                f'display:flex;justify-content:space-between;align-items:center;">'
                f'<span style="font-size:14px;color:#1D1D1F;font-weight:500;">'
                f'<span style="color:{color};font-weight:800;margin-right:10px;">'
                f'{icon}</span>{check["criterion"]}</span>'
                f'<span style="font-size:14px;color:{color};font-weight:700;'
                f'font-feature-settings:\'tnum\' 1;">{check["value"]}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    graham = bres.get("Graham", {})
    if (graham.get("graham_number") or graham.get("graham_intrinsic") or graham.get("graham_product")) and graham.get("price"):
        section_title("Margen de seguridad y Coeficientes Graham")
        rows_html = []

        if graham.get("graham_number"):
            rows_html.append(
                f'<div class="aq-graham-row">'
                f'<span class="aq-graham-label">Graham Number (√22.5 × EPS × BVPS)</span>'
                f'<span class="aq-graham-val">${graham["graham_number"]}</span>'
                f'</div>'
            )

        if graham.get("graham_intrinsic"):
            g_used = graham.get("growth_used_pct", 5.0)
            rows_html.append(
                f'<div class="aq-graham-row">'
                f'<span class="aq-graham-label">Valor Intrínseco Graham 1974 (g={g_used}%)</span>'
                f'<span class="aq-graham-val">${graham["graham_intrinsic"]}</span>'
                f'</div>'
            )

        if graham.get("graham_product") is not None:
            gp = graham["graham_product"]
            gp_color = "#1B7A2C" if gp <= 22.5 else ("#B25000" if gp <= 35.0 else "#C7211F")
            rows_html.append(
                f'<div class="aq-graham-row">'
                f'<span class="aq-graham-label">Coeficiente Graham (PER × P/B ≤ 22.5)</span>'
                f'<span class="aq-graham-val" style="color:{gp_color};">{gp}x</span>'
                f'</div>'
            )

        if graham.get("current_ratio") is not None:
            cr = graham["current_ratio"]
            cr_color = "#1B7A2C" if cr >= 1.5 else ("#B25000" if cr >= 1.0 else "#C7211F")
            rows_html.append(
                f'<div class="aq-graham-row">'
                f'<span class="aq-graham-label">Liquidez Graham (Current Ratio ≥ 1.5x)</span>'
                f'<span class="aq-graham-val" style="color:{cr_color};">{cr}x</span>'
                f'</div>'
            )

        if graham.get("earnings_yield_pct") is not None:
            ey = graham["earnings_yield_pct"]
            aaa = graham.get("aaa_yield_pct", 4.4)
            ey_color = "#1B7A2C" if ey >= aaa else "#C7211F"
            rows_html.append(
                f'<div class="aq-graham-row">'
                f'<span class="aq-graham-label">Earnings Yield (1/PER) vs. Bono AAA</span>'
                f'<span class="aq-graham-val" style="color:{ey_color};">{ey}% vs {aaa}%</span>'
                f'</div>'
            )

        rows_html.append(
            f'<div class="aq-graham-row">'
            f'<span class="aq-graham-label">Precio actual</span>'
            f'<span class="aq-graham-val">${graham["price"]}</span>'
            f'</div>'
        )

        if graham.get("margin_of_safety_pct") is not None:
            margin = graham["margin_of_safety_pct"]
            margin_color = "#1B7A2C" if margin > 0 else "#C7211F"
            margin_text = (f"+{margin}% infravalorada" if margin > 0
                           else f"{margin}% sobrevalorada")
            rows_html.append(
                f'<div class="aq-graham-row">'
                f'<span class="aq-graham-label">Margen de seguridad (Graham Number)</span>'
                f'<span class="aq-graham-val" style="color:{margin_color};">{margin_text}</span>'
                f'</div>'
            )

        if graham.get("intrinsic_margin_pct") is not None:
            imargin = graham["intrinsic_margin_pct"]
            imargin_color = "#1B7A2C" if imargin > 0 else "#C7211F"
            imargin_text = (f"+{imargin}% infravalorada" if imargin > 0
                            else f"{imargin}% sobrevalorada")
            rows_html.append(
                f'<div class="aq-graham-row">'
                f'<span class="aq-graham-label">Margen de seguridad (Fórmula Graham 1974)</span>'
                f'<span class="aq-graham-val" style="color:{imargin_color};">{imargin_text}</span>'
                f'</div>'
            )

        st.markdown(
            f'<div class="aq-graham-box">{"".join(rows_html)}</div>',
            unsafe_allow_html=True,
        )

    section_title("Métricas Buffett clave")
    raw = bres.get("Raw", {})
    metrics = []
    if raw.get("roic") is not None:
        metrics.append(("ROIC", f'{raw["roic"]}%'))
    if raw.get("wacc") is not None:
        metrics.append(("WACC", f'{raw["wacc"]}%'))
    if raw.get("roe") is not None:
        metrics.append(("ROE", f'{raw["roe"]}%'))
    if raw.get("roa") is not None:
        metrics.append(("ROA", f'{raw["roa"]}%'))
    if raw.get("gross_margin") is not None:
        metrics.append(("Margen bruto", f'{raw["gross_margin"]}%'))
    if raw.get("op_margin") is not None:
        metrics.append(("Margen operativo", f'{raw["op_margin"]}%'))
    if raw.get("net_margin") is not None:
        metrics.append(("Margen neto", f'{raw["net_margin"]}%'))
    if raw.get("fcf_margin") is not None:
        metrics.append(("FCF Margin", f'{raw["fcf_margin"]}%'))
    if raw.get("pe") is not None:
        metrics.append(("PER", f'{raw["pe"]}x'))
    if raw.get("pb") is not None:
        metrics.append(("P/B", f'{raw["pb"]}x'))
    if raw.get("graham_product") is not None:
        metrics.append(("PER × P/B", f'{raw["graham_product"]}x'))
    if raw.get("earnings_yield_pct") is not None:
        metrics.append(("Earnings Yield", f'{raw["earnings_yield_pct"]}%'))
    if raw.get("current_ratio") is not None:
        metrics.append(("Current Ratio", f'{raw["current_ratio"]}x'))
    if raw.get("de") is not None:
        metrics.append(("Deuda/Equity", f'{raw["de"]}x'))
    if raw.get("interest_coverage") is not None:
        metrics.append(("Cob. intereses", str(raw["interest_coverage"])))
    if raw.get("fcf_yield_pct") is not None:
        metrics.append(("FCF Yield", f'{raw["fcf_yield_pct"]}%'))
    if raw.get("div_yield_pct"):
        metrics.append(("Dividendo", f'{raw["div_yield_pct"]}%'))
    if raw.get("ni_fcf_ratio") is not None:
        metrics.append(("Calidad NI/FCF", f'{raw["ni_fcf_ratio"]}x'))
    if raw.get("capex_ni_pct") is not None:
        metrics.append(("CapEx/NI", f'{raw["capex_ni_pct"]}%'))
    if raw.get("beta") is not None:
        metrics.append(("Beta", f'{raw["beta"]}'))

    if metrics:
        html_metrics = "".join([
            f'<div class="aq-ta-cell" style="background:#FFFFFF;">'
            f'<div class="aq-ta-label">{lbl}</div>'
            f'<div class="aq-ta-val">{val}</div>'
            f'</div>'
            for lbl, val in metrics
        ])
        st.markdown(f'<div class="aq-ta-grid">{html_metrics}</div>',
                    unsafe_allow_html=True)


def render_montecarlo(ticker, current_price, symbol, rf):
    section_title("Simulación Montecarlo · Probabilidad de subida")
    c1, c2, c3, c4 = st.columns(4)
    horizon_map = {
        "1 Mes (21d)": 21,
        "3 Meses (63d)": 63,
        "6 Meses (126d)": 126,
        "1 Año (252d)": 252,
    }
    with c1:
        horizon_lbl = st.selectbox(
            "Horizonte", list(horizon_map.keys()), index=3,
            key=f"mc_h_{ticker}",
        )
    with c2:
        n_sims = st.selectbox(
            "Simulaciones", [2000, 5000, 10000], index=1,
            format_func=lambda x: f"{x:,}".replace(",", "."),
            key=f"mc_n_{ticker}",
        )
    with c3:
        drift_lbl = st.selectbox(
            "Deriva (Drift)", ["Histórica (2A)", "Conservadora (RF)"],
            index=0, key=f"mc_d_{ticker}",
        )
    with c4:
        target_up = st.number_input(
            "Objetivo subida (%)", min_value=1.0, max_value=300.0,
            value=15.0, step=5.0, key=f"mc_t_{ticker}",
        )

    days = horizon_map[horizon_lbl]
    drift_mode = "historical" if drift_lbl.startswith("Hist") else "conservative"

    with st.spinner("Ejecutando trayectorias estocásticas (GBM)..."):
        mc = cached_montecarlo(
            ticker, current_price, days, n_sims, drift_mode, round(rf, 4)
        )

    if "error" in mc:
        st.info(mc["error"])
        return

    prob_up = mc["prob_up"]
    prob_color = (
        "#1B7A2C" if prob_up >= 60 else (
            "#0062CC" if prob_up >= 50 else (
                "#B25000" if prob_up >= 40 else "#C7211F"
            )
        )
    )
    med_ret = mc["median_ret_pct"]
    med_sign = "+" if med_ret >= 0 else ""

    st.markdown(
        f'<div class="aq-mc-hero">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;'
        f'gap:24px;flex-wrap:wrap;">'
        f'<div style="flex:1;min-width:220px;">'
        f'<div class="aq-mc-kicker">Probabilidad de subida (&gt; 0%) · {horizon_lbl}</div>'
        f'<div class="aq-mc-prob" style="color:{prob_color};">{prob_up:.1f}%</div>'
        f'<div class="aq-mc-sub">'
        f'En {mc["n_sims"]:,} simulaciones GBM, el activo cierra por encima de '
        f'<b>{symbol}{mc["s0"]:,.2f}</b> en el <b>{prob_up:.1f}%</b> de los escenarios '
        f'(caída: {mc["prob_down"]:.1f}%).'
        f'</div></div>'
        f'<div class="aq-mc-stats">'
        f'<div><div class="aq-mc-stat-lbl">Mediana (P50)</div>'
        f'<div class="aq-mc-stat-val">{symbol}{mc["median_final_price"]:,.2f}</div>'
        f'<div class="aq-mc-stat-meta">{med_sign}{med_ret:.1f}%</div></div>'
        f'<div><div class="aq-mc-stat-lbl">Alcista (P90)</div>'
        f'<div class="aq-mc-stat-val" style="color:#1B7A2C;">'
        f'{symbol}{mc["p90_price"]:,.2f}</div>'
        f'<div class="aq-mc-stat-meta">+{mc["p90_ret_pct"]:.1f}%</div></div>'
        f'<div><div class="aq-mc-stat-lbl">Bajista (P10)</div>'
        f'<div class="aq-mc-stat-val" style="color:#C7211F;">'
        f'{symbol}{mc["p10_price"]:,.2f}</div>'
        f'<div class="aq-mc-stat-meta">{mc["p10_ret_pct"]:.1f}%</div></div>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

    final_ret_pct = mc["final_ret_pct"]
    prob_target = float(np.mean(final_ret_pct >= target_up) * 100.0)
    target_price = mc["s0"] * (1.0 + target_up / 100.0)
    t_color = "#1B7A2C" if prob_target >= 45 else ("#0062CC" if prob_target >= 25 else "#B25000")
    st.markdown(
        f'<div class="aq-mc-target">'
        f'<div class="aq-mc-target-row">'
        f'<span style="font-size:14px;color:#1D1D1F;font-weight:600;">'
        f'Probabilidad de alcanzar ≥ +{target_up:.1f}% '
        f'<span style="color:#6E6E73;font-weight:500;">({symbol}{target_price:,.2f})</span>'
        f'</span>'
        f'<span style="font-size:20px;font-weight:800;color:{t_color};'
        f'font-feature-settings:\'tnum\' 1;">{prob_target:.1f}%</span>'
        f'</div>'
        f'<div class="aq-subscore-bar" style="margin-top:10px;">'
        f'<div class="aq-subscore-fill" style="width:{min(prob_target, 100.0):.1f}%;'
        f'background:{t_color};"></div></div></div>',
        unsafe_allow_html=True,
    )

    col_up, col_dn = st.columns(2)
    with col_up:
        section_title("Probabilidades de subida (%)")
        rows_up = []
        for item in mc["upside_ladder"]:
            p = item["prob"]
            rows_up.append(
                f'<div class="aq-mc-row">'
                f'<span style="font-size:13px;font-weight:600;color:#1D1D1F;min-width:115px;">'
                f'≥ +{item["pct"]}% <span style="color:#86868B;font-weight:500;">'
                f'({symbol}{item["target_price"]:,.2f})</span></span>'
                f'<div class="aq-mc-bar-bg">'
                f'<div class="aq-mc-bar-fill" style="width:{min(p, 100):.1f}%;'
                f'background:#34C759;"></div></div>'
                f'<span style="font-size:14px;font-weight:700;color:#1B7A2C;'
                f'min-width:52px;text-align:right;font-feature-settings:\'tnum\' 1;">'
                f'{p:.1f}%</span></div>'
            )
        st.markdown(f'<div class="aq-mc-card">{"".join(rows_up)}</div>',
                    unsafe_allow_html=True)

    with col_dn:
        section_title("Probabilidades de caída (%)")
        rows_dn = [
            f'<div class="aq-mc-row">'
            f'<span style="font-size:13px;font-weight:600;color:#1D1D1F;min-width:115px;">'
            f'&lt; 0% <span style="color:#86868B;font-weight:500;">'
            f'(&lt; {symbol}{mc["s0"]:,.2f})</span></span>'
            f'<div class="aq-mc-bar-bg">'
            f'<div class="aq-mc-bar-fill" style="width:{min(mc["prob_down"], 100):.1f}%;'
            f'background:#FF9500;"></div></div>'
            f'<span style="font-size:14px;font-weight:700;color:#B25000;'
            f'min-width:52px;text-align:right;font-feature-settings:\'tnum\' 1;">'
            f'{mc["prob_down"]:.1f}%</span></div>'
        ]
        for item in mc["downside_ladder"]:
            p = item["prob"]
            rows_dn.append(
                f'<div class="aq-mc-row">'
                f'<span style="font-size:13px;font-weight:600;color:#1D1D1F;min-width:115px;">'
                f'≤ {item["pct"]}% <span style="color:#86868B;font-weight:500;">'
                f'({symbol}{item["target_price"]:,.2f})</span></span>'
                f'<div class="aq-mc-bar-bg">'
                f'<div class="aq-mc-bar-fill" style="width:{min(p, 100):.1f}%;'
                f'background:#FF3B30;"></div></div>'
                f'<span style="font-size:14px;font-weight:700;color:#C7211F;'
                f'min-width:52px;text-align:right;font-feature-settings:\'tnum\' 1;">'
                f'{p:.1f}%</span></div>'
            )
        st.markdown(f'<div class="aq-mc-card">{"".join(rows_dn)}</div>',
                    unsafe_allow_html=True)

    section_title("Cono de trayectorias simuladas")
    x_days = list(range(mc["days"] + 1))
    fig_fan = go.Figure()
    sample_paths = mc["sample_paths"]
    for idx in range(sample_paths.shape[1]):
        fig_fan.add_trace(go.Scatter(
            x=x_days, y=sample_paths[:, idx], mode="lines",
            line=dict(color="rgba(142,142,147,0.14)", width=1),
            hoverinfo="skip", showlegend=False,
        ))

    fig_fan.add_trace(go.Scatter(
        x=x_days, y=mc["band_p90"], mode="lines",
        line=dict(color="#34C759", width=1.6, dash="dash"),
        name="P90 (Alcista)", hovertemplate="Día %{x}<br>P90: " + symbol + "%{y:,.2f}<extra></extra>",
    ))
    fig_fan.add_trace(go.Scatter(
        x=x_days, y=mc["band_p10"], mode="lines",
        line=dict(color="#FF3B30", width=1.6, dash="dash"),
        fill="tonexty", fillcolor="rgba(0,122,255,0.06)",
        name="P10 (Bajista)", hovertemplate="Día %{x}<br>P10: " + symbol + "%{y:,.2f}<extra></extra>",
    ))
    fig_fan.add_trace(go.Scatter(
        x=x_days, y=mc["band_p75"], mode="lines",
        line=dict(color="rgba(52,199,89,0.0)"),
        hoverinfo="skip", showlegend=False,
    ))
    fig_fan.add_trace(go.Scatter(
        x=x_days, y=mc["band_p25"], mode="lines",
        line=dict(color="rgba(52,199,89,0.0)"),
        fill="tonexty", fillcolor="rgba(52,199,89,0.13)",
        name="Rango P25–P75", hoverinfo="skip",
    ))
    fig_fan.add_trace(go.Scatter(
        x=x_days, y=mc["band_p50"], mode="lines",
        line=dict(color="#1D1D1F", width=2.6),
        name="Mediana (P50)", hovertemplate="Día %{x}<br>P50: " + symbol + "%{y:,.2f}<extra></extra>",
    ))
    fig_fan.add_hline(
        y=mc["s0"], line_dash="dot", line_color="rgba(0,0,0,0.28)", line_width=1.2,
    )
    fig_fan.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, SF Pro Display, Inter, sans-serif",
                  color="#86868B", size=11),
        height=360, margin=dict(l=10, r=10, t=12, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(size=11, color="#6E6E73")),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="rgba(0,0,0,0.08)",
                        font=dict(color="#1D1D1F", family="Inter", size=12)),
        xaxis=dict(title="Sesiones de mercado", showgrid=False, zeroline=False,
                   showticklabels=True, tickfont=dict(color="#86868B", size=11)),
        yaxis=dict(tickprefix=symbol, showgrid=True, gridcolor="rgba(0,0,0,0.05)",
                   zeroline=False, showticklabels=True,
                   tickfont=dict(color="#86868B", size=11)),
    )
    st.plotly_chart(fig_fan, use_container_width=True, config={"displayModeBar": False})

    section_title("Distribución de retornos finales (%)")
    up_rets = final_ret_pct[final_ret_pct >= 0]
    dn_rets = final_ret_pct[final_ret_pct < 0]
    fig_hist = go.Figure()
    if len(dn_rets) > 0:
        fig_hist.add_trace(go.Histogram(
            x=dn_rets, nbinsx=28, name="Escenarios < 0%",
            marker_color="rgba(255,59,48,0.68)",
            hovertemplate="Retorno %{x:.1f}%<br>Frecuencia: %{y}<extra></extra>",
        ))
    if len(up_rets) > 0:
        fig_hist.add_trace(go.Histogram(
            x=up_rets, nbinsx=35, name="Escenarios ≥ 0%",
            marker_color="rgba(52,199,89,0.75)",
            hovertemplate="Retorno %{x:.1f}%<br>Frecuencia: %{y}<extra></extra>",
        ))
    fig_hist.add_vline(x=0, line_dash="dot", line_color="#1D1D1F", line_width=1.4)
    fig_hist.add_vline(
        x=mc["median_ret_pct"], line_dash="dash", line_color="#007AFF", line_width=1.6,
    )
    fig_hist.update_layout(
        barmode="overlay",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, SF Pro Display, Inter, sans-serif",
                  color="#86868B", size=11),
        height=270, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(size=11, color="#6E6E73")),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="rgba(0,0,0,0.08)",
                        font=dict(color="#1D1D1F", family="Inter", size=12)),
        xaxis=dict(title="Retorno al vencimiento (%)", ticksuffix="%",
                   showgrid=False, zeroline=False, showticklabels=True,
                   tickfont=dict(color="#86868B", size=11)),
        yaxis=dict(title="Simulaciones", showgrid=True, gridcolor="rgba(0,0,0,0.05)",
                   zeroline=False, showticklabels=True,
                   tickfont=dict(color="#86868B", size=11)),
    )
    st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})

    section_title("Parámetros del modelo GBM")
    params_items = [
        ("Deriva anual (μ)", f'{mc["ann_drift_pct"]:+.1f}%', "#1D1D1F"),
        ("Volatilidad anual (σ)", f'{mc["ann_vol_pct"]:.1f}%', "#1D1D1F"),
        ("Retorno medio sim.", f'{mc["mean_ret_pct"]:+.1f}%',
         "#1B7A2C" if mc["mean_ret_pct"] >= 0 else "#C7211F"),
        ("Muestra histórica", f'{mc["history_bars"]} días', "#6E6E73"),
    ]
    cells = "".join([
        f'<div class="aq-ta-cell">'
        f'<div class="aq-ta-label">{lbl}</div>'
        f'<div class="aq-ta-val" style="color:{col};">{val}</div>'
        f'</div>'
        for lbl, val, col in params_items
    ])
    st.markdown(f'<div class="aq-ta-grid">{cells}</div>', unsafe_allow_html=True)
    st.caption(
        "Movimiento Browniano Geométrico (GBM) calibrado con retornos logarítmicos diarios históricos. "
        "Asume volatilidad constante y distribución log-normal; no constituye predicción garantizada."
    )


def _fmt_cf_compact(val, symbol="$"):
    if val is None or pd.isna(val):
        return "N/D"
    v = float(val)
    sign = "-" if v < 0 else ""
    av = abs(v)
    if av >= 1e9:
        return f"{sign}{symbol}{av / 1e9:,.2f}B"
    if av >= 1e6:
        return f"{sign}{symbol}{av / 1e6:,.2f}M"
    if av >= 1e3:
        return f"{sign}{symbol}{av / 1e3:,.1f}K"
    return f"{sign}{symbol}{av:,.0f}"


def _fmt_pct_cell(val, signed=True):
    if val is None or pd.isna(val):
        return "N/D"
    return f"{float(val):+.1f}%" if signed else f"{float(val):.1f}%"


def _style_pct_dataframe(df_num, signed=True):
    fmt_df = df_num.copy().astype(object)
    for r in df_num.index:
        for c in df_num.columns:
            fmt_df.loc[r, c] = _fmt_pct_cell(df_num.loc[r, c], signed=signed)

    def _cell_style(col):
        styles = []
        for idx in col.index:
            raw = df_num.loc[idx, col.name]
            if pd.isna(raw):
                styles.append("color: #86868B;")
            elif raw > 0:
                styles.append("background-color: rgba(52,199,89,0.10); color: #1B7A2C; font-weight: 600;")
            elif raw < 0:
                styles.append("background-color: rgba(255,59,48,0.09); color: #C7211F; font-weight: 600;")
            else:
                styles.append("color: #1D1D1F;")
        return styles

    return fmt_df.style.apply(_cell_style, axis=0)


def render_cashflow(res):
    section_title(t("cf_title", LANG))
    cf_res = cached_cashflow(res["Ticker"])
    if not cf_res or not cf_res.get("available"):
        if cf_res and cf_res.get("reason") == "etf_or_fund":
            st.info(t("cf_etf_notice", LANG))
        else:
            st.info(t("cf_empty_notice", LANG))
        return

    symbol = cf_res.get("symbol", "$")
    currency = cf_res.get("currency", "USD")

    c1, c2, c3 = st.columns([1.3, 1.4, 1.1])
    with c1:
        gran_lbl = st.radio(
            t("cf_granularity", LANG),
            [t("cf_annual", LANG), t("cf_quarterly", LANG)],
            horizontal=True,
            key=f"cf_gran_{res['Ticker']}",
        )
    with c2:
        mode_lbl = st.radio(
            t("cf_view_mode", LANG),
            [t("cf_abs", LANG), t("cf_pct", LANG)],
            horizontal=True,
            key=f"cf_mode_{res['Ticker']}",
        )
    is_quarterly = gran_lbl == t("cf_quarterly", LANG)
    is_pct_mode = mode_lbl == t("cf_pct", LANG)

    pct_type = "YoY"
    with c3:
        if is_quarterly and is_pct_mode:
            pct_type = st.radio(
                "Tipo variación", ["YoY (%)", "QoQ (%)"],
                horizontal=True, key=f"cf_pct_type_{res['Ticker']}",
            )

    block = cf_res.get("quarterly") if is_quarterly else cf_res.get("annual")
    if block is None or block["values_df"].empty:
        st.info(f"Sin datos {'trimestrales' if is_quarterly else 'anuales'} de Cash Flow disponibles.")
        return

    val_df = block["values_df"]
    ttm_fcf = val_df.loc["Free Cash Flow (FCF)", "TTM"] if block["has_ttm"] else np.nan
    cagr_val = block.get("fcf_cagr_pct")
    kpi_items = [
        ("Último FCF", _fmt_cf_compact(block.get("latest_fcf"), symbol),
         "#1B7A2C" if (block.get("latest_fcf") or 0) > 0 else "#C7211F"),
        ("Margen FCF", _fmt_pct_cell(block.get("latest_fcf_margin_pct"), signed=False), "#1D1D1F"),
        ("CAGR FCF", f"{cagr_val:+.1f}%" if cagr_val is not None else "N/D",
         "#1B7A2C" if (cagr_val or 0) > 0 else ("#C7211F" if cagr_val is not None else "#86868B")),
        ("FCF TTM" if is_quarterly else "Divisa",
         _fmt_cf_compact(ttm_fcf, symbol) if is_quarterly else currency,
         "#1D1D1F"),
    ]
    cells = "".join([
        f'<div class="aq-ta-cell">'
        f'<div class="aq-ta-label">{lbl}</div>'
        f'<div class="aq-ta-val" style="color:{col};">{val}</div>'
        f'</div>'
        for lbl, val, col in kpi_items
    ])
    st.markdown(f'<div class="aq-ta-grid">{cells}</div>', unsafe_allow_html=True)

    # Table display
    if not is_pct_mode:
        disp_df = val_df.copy().astype(object)
        for r in val_df.index:
            for c in val_df.columns:
                if r == "Margen FCF (%)":
                    disp_df.loc[r, c] = _fmt_pct_cell(val_df.loc[r, c], signed=False)
                else:
                    disp_df.loc[r, c] = _fmt_cf_compact(val_df.loc[r, c], symbol)
        st.dataframe(disp_df, use_container_width=True)
        csv_source = val_df
    else:
        pct_df = block["qoq_df"] if (is_quarterly and "QoQ" in pct_type) else block["yoy_df"]
        if pct_df is None or pct_df.empty:
            st.info("No hay suficientes periodos consecutivos para calcular variaciones porcentuales.")
            csv_source = val_df
        else:
            st.dataframe(_style_pct_dataframe(pct_df, signed=True), use_container_width=True)
            csv_source = pct_df

    st.download_button(
        t("cf_download_csv", LANG),
        data=csv_source.to_csv(index=True).encode("utf-8"),
        file_name=f"{res['Ticker']}_cashflow_{'quarterly' if is_quarterly else 'annual'}.csv",
        mime="text/csv",
        key=f"dl_cf_csv_{res['Ticker']}_{gran_lbl}_{mode_lbl}",
    )

    # Complementary Plotly chart (exclude TTM from time-series bar plot)
    plot_cols = [c for c in val_df.columns if c != "TTM"]
    if plot_cols:
        section_title("CFO · CapEx · Free Cash Flow y Margen FCF (%)")
        cfo_vals = val_df.loc["CFO (Flujo Operativo)", plot_cols] / 1e6
        capex_vals = val_df.loc["CapEx", plot_cols] / 1e6
        fcf_vals = val_df.loc["Free Cash Flow (FCF)", plot_cols] / 1e6
        margin_vals = val_df.loc["Margen FCF (%)", plot_cols]
        has_margin = margin_vals.notna().any()

        fig_cf = make_subplots(specs=[[{"secondary_y": True}]])
        fig_cf.add_trace(
            go.Bar(
                x=plot_cols, y=cfo_vals, name="CFO",
                marker_color="#007AFF",
                hovertemplate="%{x}<br>CFO: " + symbol + "%{y:,.1f}M<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_cf.add_trace(
            go.Bar(
                x=plot_cols, y=capex_vals, name="CapEx (salida)",
                marker_color="#FF9500",
                hovertemplate="%{x}<br>CapEx: " + symbol + "%{y:,.1f}M<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_cf.add_trace(
            go.Bar(
                x=plot_cols, y=fcf_vals, name="FCF",
                marker_color="#34C759",
                hovertemplate="%{x}<br>FCF: " + symbol + "%{y:,.1f}M<extra></extra>",
            ),
            secondary_y=False,
        )
        if has_margin:
            fig_cf.add_trace(
                go.Scatter(
                    x=plot_cols, y=margin_vals, name="Margen FCF (%)",
                    mode="lines+markers",
                    line=dict(color="#1D1D1F", width=2.2),
                    marker=dict(size=6, color="#1D1D1F"),
                    hovertemplate="%{x}<br>Margen FCF: %{y:.1f}%<extra></extra>",
                ),
                secondary_y=True,
            )

        fig_cf.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="-apple-system, SF Pro Display, Inter, sans-serif",
                      color="#86868B", size=11),
            height=370, margin=dict(l=8, r=8, t=12, b=8),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                        font=dict(size=11, color="#6E6E73")),
            hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="rgba(0,0,0,0.08)",
                            font=dict(color="#1D1D1F", family="Inter", size=12)),
        )
        fig_cf.update_xaxes(showgrid=False, tickfont=dict(color="#86868B", size=11))
        fig_cf.update_yaxes(
            title_text=f"Millones ({currency})",
            tickprefix=symbol, showgrid=True, gridcolor="rgba(0,0,0,0.05)",
            zeroline=True, zerolinecolor="rgba(0,0,0,0.15)",
            tickfont=dict(color="#86868B", size=11), secondary_y=False,
        )
        if has_margin:
            fig_cf.update_yaxes(
                title_text="Margen FCF (%)", ticksuffix="%",
                showgrid=False, zeroline=False,
                tickfont=dict(color="#1D1D1F", size=11), secondary_y=True,
            )
        st.plotly_chart(fig_cf, use_container_width=True, config={"displayModeBar": False})

    st.caption(
        f"Convención de signos ({currency}): CapEx, Dividendos Pagados y Recompra de Acciones "
        "se muestran como magnitudes positivas de salida de caja (FCF = CFO − CapEx). "
        "Los datos ausentes del proveedor figuran como N/D."
    )


def render_regime_ml(res):
    section_title("Régimen de Mercado (HMM) · ML Fuera de Muestra · Confluencia")
    st.warning(f"⚠ {t('rml_disclaimer', LANG)}")

    caps = get_backend_capabilities()
    if not caps["lightgbm"] or not caps["xgboost"]:
        st.info(
            "ℹ `LightGBM` / `XGBoost` nativos no pudieron cargarse en este Mac "
            "(`libomp.dylib` no disponible). Se activa automáticamente el fallback equivalente "
            "`HistGradientBoosting` de `scikit-learn`. " + caps["recommended_python_note"]
        )

    ticker = res["Ticker"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        benchmark = st.selectbox(
            "Benchmark", ["SPY", "^GSPC", "QQQ", "^IBEX", "EFA"],
            index=0, key=f"rml_bm_{ticker}",
        )
    with c2:
        window = st.selectbox(
            "Ventana histórica", ["3y", "5y", "10y", "max"],
            index=1, key=f"rml_win_{ticker}",
        )
    with c3:
        n_states = st.selectbox(
            "Estados HMM", [2, 3, 4], index=1, key=f"rml_st_{ticker}",
        )
    with c4:
        horizon = st.selectbox(
            "Horizonte H (sesiones)", [5, 20, 60], index=1, key=f"rml_h_{ticker}",
        )

    c5, c6, c7 = st.columns(3)
    with c5:
        model_choice = st.selectbox(
            "Modelo ML",
            ["Comparativa", "LightGBM", "XGBoost", "HistGradientBoosting (sklearn)"],
            index=0, key=f"rml_mod_{ticker}",
        )
    with c6:
        task_lbl = st.selectbox(
            "Objetivo predictivo",
            ["Dirección (> 0%)", "Exceso vs Benchmark", "Retorno esperado (Regresión)"],
            index=0, key=f"rml_task_{ticker}",
        )
    with c7:
        cost_bps = st.number_input(
            "Costes / Slippage (bps)", min_value=0.0, max_value=100.0,
            value=10.0, step=2.5, key=f"rml_cost_{ticker}",
        )

    task_map = {
        "Dirección (> 0%)": "direction",
        "Exceso vs Benchmark": "excess_benchmark",
        "Retorno esperado (Regresión)": "regression",
    }
    task_type = task_map[task_lbl]

    with st.expander("Pesos de Confluencia (ajustables en tiempo real)", expanded=False):
        wc1, wc2, wc3, wc4 = st.columns(4)
        w_hmm = wc1.slider("Régimen HMM", 0.0, 1.0, 0.25, 0.05, key=f"rml_wh_{ticker}")
        w_ml = wc2.slider("Predicción ML OOS", 0.0, 1.0, 0.30, 0.05, key=f"rml_wm_{ticker}")
        w_fund = wc3.slider("Fundamentales", 0.0, 1.0, 0.25, 0.05, key=f"rml_wf_{ticker}")
        w_cf = wc4.slider("Cash Flow / FCF", 0.0, 1.0, 0.20, 0.05, key=f"rml_wc_{ticker}")
    weights = {"hmm": w_hmm, "ml": w_ml, "fundamental": w_fund, "cashflow": w_cf}

    state_key = f"rml_output_{ticker}"
    run_btn = st.button(
        t("rml_run_btn", LANG), type="primary", key=f"btn_rml_{ticker}",
    )

    if run_btn:
        hist_5d = cached_history(ticker, "5d")
        fresh = data_freshness(hist_5d)
        last_bar_date = (fresh.get("last_bar") or "")[:10]
        pbar = st.progress(0.0, text="Inicializando pipeline HMM + ML...")
        status_txt = st.empty()

        def _on_prog(pct, msg):
            pbar.progress(min(max(float(pct), 0.0), 1.0), text=msg)
            status_txt.caption(msg)

        out = cached_regime_ml(
            ticker=ticker,
            benchmark=benchmark,
            window=window,
            n_states=int(n_states),
            model_choice=model_choice,
            task_type=task_type,
            horizon=int(horizon),
            cost_bps=float(cost_bps),
            last_bar_date=last_bar_date,
            rf_rounded=round(RF, 4),
            _progress_cb=_on_prog,
        )
        pbar.empty()
        status_txt.empty()
        st.session_state[state_key] = out

    out = st.session_state.get(state_key)
    if out is None:
        empty_state(
            "🧠",
            "Análisis HMM + ML bajo demanda",
            "Configura los parámetros y pulsa «Ejecutar / Reentrenar análisis HMM + ML» "
            "para detectar regímenes sin sesgo futuro y validar modelos fuera de muestra.",
        )
        return

    if "error" in out:
        st.warning(f"⚠ {out['error']}")
        return

    hmm_res = out["hmm"]
    ml_res = out["ml"]
    # Live re-evaluation of Confluence when user moves weight sliders
    conf = compute_confluence(
        ticker=out["ticker"],
        is_etf_or_fund=out["is_etf_or_fund"],
        hmm_res=hmm_res,
        ml_res=ml_res,
        bench_hmm_res=out.get("bench_hmm"),
        rf=RF,
        weights=weights,
    )

    # 1. Confluence Hero & Audit Matrix
    section_title("Matriz de Confluencia Multi-Pilar")
    c_color = STATUS_COLORS.get(conf["status"], "#1D1D1F")
    st.markdown(
        f'<div class="aq-mc-hero">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:20px;flex-wrap:wrap;">'
        f'<div>'
        f'<div class="aq-mc-kicker">Confluencia Estadística + Fundamental</div>'
        f'<div class="aq-mc-prob" style="color:{c_color};font-size:34px;">{conf["classification"]}</div>'
        f'<div class="aq-mc-sub">Score compuesto ponderado: <b>{conf["composite_score"]:.1f} / 100</b> · '
        f'Última barra: {out["last_date"]} · Benchmark: {out["benchmark"]}</div>'
        f'</div>'
        f'<div style="font-size:38px;font-weight:800;color:{c_color};font-feature-settings:\'tnum\' 1;">'
        f'{conf["composite_score"]:.0f}<span style="font-size:16px;color:#86868B;">/100</span></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )
    st.dataframe(conf["matrix_df"], use_container_width=True, hide_index=True)

    # 2. HMM Block
    section_title("Bloque HMM · Régimen de Mercado")
    hmm_mode = st.radio(
        "Modo de decodificación HMM",
        ["Causal filtrado (sin look-ahead)", "Suavizado histórico completo (solo descriptivo)"],
        horizontal=True,
        key=f"hmm_view_mode_{ticker}",
    )
    use_smoothed = "Suavizado" in hmm_mode
    states_s = hmm_res["smoothed_states"] if use_smoothed else hmm_res["causal_states"]
    probs_df = hmm_res["smoothed_probs"] if use_smoothed else hmm_res["causal_probs"]

    prob_pills = " · ".join([f"{k}: {v:.1f}%" for k, v in hmm_res["current_probs"].items()])
    curr_reg_color = REGIME_COLORS.get(hmm_res["current_label"], "#1D1D1F")
    st.markdown(
        f'<div style="background:#FBFBFD;border:1px solid rgba(0,0,0,0.06);'
        f'border-left:3px solid {curr_reg_color};border-radius:14px;padding:14px 18px;margin-bottom:12px;">'
        f'<div style="font-size:13px;font-weight:700;color:{curr_reg_color};">'
        f'Régimen causal actual: {hmm_res["current_label"]} ({hmm_res["confidence_pct"]:.1f}% confianza)</div>'
        f'<div style="font-size:12px;color:#6E6E73;margin-top:4px;">{prob_pills}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Price colored by regime (contiguous background segments)
    fig_reg = go.Figure()
    close_s = hmm_res["close"]
    valid_st = states_s[states_s >= 0]
    if not valid_st.empty:
        # Group contiguous regime intervals to keep vrects fast and clean
        vals = valid_st.values
        dates = valid_st.index
        seg_start = 0
        for i in range(1, len(vals) + 1):
            if i == len(vals) or vals[i] != vals[seg_start]:
                st_id = int(vals[seg_start])
                lbl = hmm_res["labels"][st_id]
                col = REGIME_COLORS.get(lbl, "#86868B")
                x0 = dates[seg_start]
                x1 = dates[min(i, len(vals) - 1)]
                fig_reg.add_vrect(
                    x0=x0, x1=x1, fillcolor=col, opacity=0.14, line_width=0,
                )
                seg_start = i

    fig_reg.add_trace(go.Scatter(
        x=close_s.index, y=close_s.values, mode="lines",
        line=dict(color="#1D1D1F", width=1.8), name=ticker,
        hovertemplate="<b>%{x|%d %b %Y}</b><br>Precio: %{y:,.2f}<extra></extra>",
    ))
    fig_reg.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, SF Pro Display, Inter, sans-serif", color="#86868B", size=11),
        height=320, margin=dict(l=8, r=8, t=10, b=8), showlegend=False,
        xaxis=dict(showgrid=False, tickfont=dict(color="#86868B", size=11)),
        yaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.05)",
                   tickfont=dict(color="#86868B", size=11)),
    )
    st.plotly_chart(fig_reg, use_container_width=True, config={"displayModeBar": False})

    # State probabilities evolution
    fig_prob = go.Figure()
    for lbl in probs_df.columns:
        s_p = probs_df[lbl].dropna() * 100.0
        fig_prob.add_trace(go.Scatter(
            x=s_p.index, y=s_p.values, mode="lines", name=lbl,
            stackgroup="one",
            line=dict(width=0.8, color=REGIME_COLORS.get(lbl, "#86868B")),
            hovertemplate=f"{lbl}: %{{y:.1f}}%<extra></extra>",
        ))
    fig_prob.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, SF Pro Display, Inter, sans-serif", color="#86868B", size=11),
        height=230, margin=dict(l=8, r=8, t=10, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(size=10, color="#6E6E73")),
        xaxis=dict(showgrid=False, tickfont=dict(color="#86868B", size=11)),
        yaxis=dict(range=[0, 100], ticksuffix="%", showgrid=True,
                   gridcolor="rgba(0,0,0,0.05)", tickfont=dict(color="#86868B", size=11)),
    )
    st.plotly_chart(fig_prob, use_container_width=True, config={"displayModeBar": False})

    hc1, hc2 = st.columns([1.3, 1.0])
    with hc1:
        st.caption("Estadísticas por régimen (estados causales)")
        st.dataframe(hmm_res["regime_stats"], use_container_width=True, hide_index=True)
    with hc2:
        st.caption("Matriz de transición causal")
        st.dataframe(hmm_res["transition_matrix"].round(3), use_container_width=True)

    # 3. ML Block
    section_title("Bloque Predictivo · Validación Walk-Forward con Purging & Embargo")
    live_txt = (
        f"Probabilidad positiva (H={ml_res['horizon']}d): <b>{ml_res['live_prob_up']:.1f}%</b>"
        if ml_res.get("live_prob_up") is not None
        else f"Retorno esperado (H={ml_res['horizon']}d): <b>{ml_res['live_expected_ret_pct']:+.2f}%</b>"
    )
    st.markdown(
        f'<div style="background:#FBFBFD;border:1px solid rgba(0,0,0,0.06);'
        f'border-radius:14px;padding:14px 18px;margin-bottom:12px;">'
        f'<div style="font-size:14px;color:#1D1D1F;">Modelo principal: <b>{ml_res["model_label"]}</b> · '
        f'{live_txt}</div>'
        f'<div style="font-size:12px;color:#6E6E73;margin-top:4px;">'
        f'Folds temporales: {ml_res["n_splits"]} · Muestras OOS: {ml_res["oos_samples"]} · '
        f'Aporte variables HMM: <b>{ml_res["hmm_importance_share_pct"]:.1f}%</b></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    m_cells = "".join([
        f'<div class="aq-ta-cell">'
        f'<div class="aq-ta-label">{k}</div>'
        f'<div class="aq-ta-val">{v if v is not None else "N/D"}</div>'
        f'</div>'
        for k, v in ml_res["metrics"].items()
    ])
    st.markdown(f'<div class="aq-ta-grid">{m_cells}</div>', unsafe_allow_html=True)

    if out.get("comparison_df") is not None and not out["comparison_df"].empty:
        st.caption("Comparativa de modelos fuera de muestra")
        st.dataframe(out["comparison_df"], use_container_width=True, hide_index=True)

    mc1, mc2 = st.columns([1.4, 1.0])
    with mc1:
        st.caption(
            f"Backtest orientativo OOS por tramos vs Buy & Hold "
            f"(Estrategia: {ml_res['oos_total_return_pct']:+.1f}% vs B&H: {ml_res['bh_total_return_pct']:+.1f}%)"
        )
        bt_df = ml_res["backtest"]
        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(
            x=bt_df.index, y=bt_df["Estrategia OOS"], mode="lines",
            name="Estrategia ML OOS", line=dict(color="#34C759", width=2.2),
        ))
        fig_bt.add_trace(go.Scatter(
            x=bt_df.index, y=bt_df["Buy & Hold"], mode="lines",
            name="Buy & Hold", line=dict(color="#86868B", width=1.6, dash="dash"),
        ))
        fig_bt.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="-apple-system, SF Pro Display, Inter, sans-serif", color="#86868B", size=11),
            height=290, margin=dict(l=8, r=8, t=10, b=8),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(showgrid=False),
            yaxis=dict(ticksuffix="%", showgrid=True, gridcolor="rgba(0,0,0,0.05)"),
        )
        st.plotly_chart(fig_bt, use_container_width=True, config={"displayModeBar": False})

    with mc2:
        st.caption("Importancia de features (Top 12)")
        imp_top = ml_res["feature_importance"].head(12).iloc[::-1]
        bar_cols = ["#5856D6" if g == "HMM Causal" else "#007AFF" for g in imp_top["Grupo"]]
        fig_imp = go.Figure(go.Bar(
            x=imp_top["Importancia (%)"], y=imp_top["Feature"], orientation="h",
            marker_color=bar_cols,
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        ))
        fig_imp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="-apple-system, SF Pro Display, Inter, sans-serif", color="#86868B", size=11),
            height=290, margin=dict(l=8, r=8, t=10, b=8),
            xaxis=dict(ticksuffix="%", showgrid=True, gridcolor="rgba(0,0,0,0.05)"),
            yaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_imp, use_container_width=True, config={"displayModeBar": False})

    if ml_res.get("confusion_matrix") is not None:
        cm = ml_res["confusion_matrix"]
        st.caption(
            f"Matriz de confusión OOS — TN: {cm[0, 0]} · FP: {cm[0, 1]} · "
            f"FN: {cm[1, 0]} · TP: {cm[1, 1]}"
        )


# ---------- TOP BAR ----------
c1, c3 = st.columns([9, 2], vertical_alignment="center")
with c1:
    st.markdown(
        '<div class="aq-logo">'
        '<div class="aq-logo-mark">'
        '<svg viewBox="0 0 44 44" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="aqObsidian" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#252529"/>'
        '<stop offset="55%" stop-color="#121215"/>'
        '<stop offset="100%" stop-color="#050507"/>'
        '</linearGradient>'
        '<linearGradient id="aqBorder" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.22"/>'
        '<stop offset="100%" stop-color="#FFFFFF" stop-opacity="0.04"/>'
        '</linearGradient>'
        '<linearGradient id="aqSheen" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.08"/>'
        '<stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>'
        '</linearGradient>'
        '<linearGradient id="aqPlatinum" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#FFFFFF"/>'
        '<stop offset="100%" stop-color="#D1D1D6"/>'
        '</linearGradient>'
        '<linearGradient id="aqEmerald" x1="0" y1="1" x2="1" y2="0">'
        '<stop offset="0%" stop-color="#10B981"/>'
        '<stop offset="100%" stop-color="#34C759"/>'
        '</linearGradient>'
        '<radialGradient id="aqGlow" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#34C759" stop-opacity="0.55"/>'
        '<stop offset="100%" stop-color="#34C759" stop-opacity="0"/>'
        '</radialGradient>'
        '</defs>'
        '<rect x="0.5" y="0.5" width="43" height="43" rx="12" fill="url(#aqObsidian)" stroke="url(#aqBorder)" stroke-width="1"/>'
        '<path d="M 12 1 L 32 1 C 38 1 43 6 43 12 L 43 16 C 32 19 12 19 1 16 L 1 12 C 1 6 6 1 12 1 Z" fill="url(#aqSheen)"/>'
        '<circle cx="22" cy="22" r="13.5" fill="none" stroke="rgba(255,255,255,0.14)" stroke-width="1.2" stroke-dasharray="66 20" stroke-dashoffset="-7" stroke-linecap="round"/>'
        '<path d="M 13.5 31.5 L 21.5 12 L 29.5 31.5" fill="none" stroke="url(#aqPlatinum)" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M 11.5 25.5 L 18.5 22 L 23.2 24.4 L 32.5 14" fill="none" stroke="url(#aqEmerald)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="32.5" cy="14" r="4.8" fill="url(#aqGlow)"/>'
        '<circle cx="32.5" cy="14" r="2.1" fill="#34C759" stroke="#09090B" stroke-width="0.9"/>'
        '</svg>'
        '</div>'
        '<div class="aq-logo-text">'
        '<span class="aq-logo-name">Alpha Quant</span>'
        '<span class="aq-logo-tag">AUTONOMOUS SINGULARITY</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    lang_sel = st.selectbox("Lang", ["ES", "EN"],
                            index=0 if LANG == "es" else 1,
                            label_visibility="collapsed",
                            key="lang_sel")
    if lang_sel.lower() != LANG:
        st.session_state.lang = lang_sel.lower()
        st.rerun()


NAV_ITEMS = [
    ("individual", "Análisis", "Analysis"),
    ("scanner", "Escáner", "Scanner"),
    ("etf", "ETFs", "ETFs"),
    ("compare", "Comparar", "Compare"),
    ("portfolio", "Cartera", "Portfolio"),
    ("favorites", "Favoritos", "Favorites"),
    ("alerts", "Alertas", "Alerts"),
]
nav_labels = [item[1] if LANG == "es" else item[2] for item in NAV_ITEMS]
selected_label = st.radio(
    "nav", nav_labels, horizontal=True,
    label_visibility="collapsed", key="main_nav",
)
selected_key = next(
    (item[0] for item in NAV_ITEMS
     if (item[1] if LANG == "es" else item[2]) == selected_label),
    "individual",
)


def _navigate_to_analysis(tk):
    st.session_state["main_nav"] = "Análisis" if st.session_state.get("lang", "es") == "es" else "Analysis"
    st.session_state["ticker_input"] = tk
    st.session_state["auto_analyze_ticker"] = tk


def page_individual():
    page_title(t("nav_individual", LANG))
    fav_warn = store.get_favorites_warning()
    if fav_warn:
        st.warning(fav_warn)
        store.clear_favorites_warning()

    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        ticker = st.text_input(
            "Ticker", value="NVDA",
            placeholder="AAPL, MSFT, SPY, ITX.MC...",
            label_visibility="collapsed", key="ticker_input",
        ).strip().upper()
    with c2:
        run = st.button("Analizar", type="primary",
                        use_container_width=True, key="btn_analizar")

    auto_tk = st.session_state.pop("auto_analyze_ticker", None)
    if auto_tk:
        ticker = auto_tk
        run = True

    if not run and "last_result" not in st.session_state:
        empty_state("🔍", "Empieza tu análisis",
                    "Introduce un ticker y pulsa Analizar. Acepta acciones "
                    "de cualquier bolsa (sufijos .MC, .DE, .L) y ETFs.")
        return

    if run:
        if not ticker:
            st.warning("Introduce un ticker antes de analizar.")
            return
        with st.spinner("Sincronizando telemetría institucional..."):
            res = cached_analyze(ticker, round(RF, 4))
            bres = cached_buffett(ticker, round(RF, 4))
        st.session_state["last_result"] = res
        st.session_state["last_buffett"] = bres
    else:
        res = st.session_state["last_result"]
        bres = st.session_state.get("last_buffett")

    if "error" in res:
        st.error(f"⚠ {res['error']}")
        st.info("Verifica el ticker. Ejemplos: `AAPL`, `SAN.MC`, `SPY`, `VWCE.DE`.")
        return

    cf_top1, cf_top2 = st.columns([4, 1.5], vertical_alignment="center")
    with cf_top1:
        show_freshness(res["Ticker"])
    with cf_top2:
        is_fav = store.is_favorite(res["Ticker"])
        fav_btn_lbl = t("fav_remove", LANG) if is_fav else t("fav_add", LANG)
        if st.button(fav_btn_lbl, use_container_width=True, key=f"fav_btn_{res['Ticker']}"):
            if is_fav:
                store.remove_favorite(res["Ticker"])
                st.toast(f"{res['Ticker']} eliminado de Favoritos")
            else:
                asset_t = "etf" if res["Type"] == "ETF" else "stock"
                store.add_favorite(
                    ticker=res["Ticker"],
                    name=res.get("Name") or res["Ticker"],
                    asset_type=asset_t,
                    category="Seguimiento",
                    reference_price=res.get("Price"),
                )
                st.toast(f"★ {res['Ticker']} guardado en Favoritos")
            st.rerun()

    render_hero(res, bres)

    is_stock = res["Type"] == "STOCK"
    if is_stock:
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            t("tab_fundamentals", LANG),
            t("tab_buffett", LANG),
            t("tab_technical", LANG),
            t("tab_cashflow", LANG),
            t("tab_montecarlo", LANG),
            t("tab_regime_ml", LANG),
        ])
    else:
        tab1, tab3, tab4, tab5, tab6 = st.tabs([
            t("tab_fundamentals", LANG),
            t("tab_technical", LANG),
            t("tab_cashflow", LANG),
            t("tab_montecarlo", LANG),
            t("tab_regime_ml", LANG),
        ])
        tab2 = None

    with tab1:
        section_title("Puntuación QVM por factor")
        render_subscore_breakdown(res)
        section_title("Fundamentales")
        render_widgets(res["Details"])
        if not is_stock:
            extras = res.get("FundExtras") or {}
            sectors = extras.get("sectors") or {}
            holdings = extras.get("holdings") or []
            if sectors or holdings:
                section_title("Composición")
                ec1, ec2 = st.columns(2)
                with ec1:
                    if sectors:
                        fig = px.pie(values=list(sectors.values()),
                                     names=list(sectors.keys()),
                                     color_discrete_sequence=px.colors.sequential.Emrld)
                        fig.update_traces(textposition="inside", textinfo="percent",
                                          marker=dict(line=dict(color="#FFFFFF", width=2)))
                        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                          plot_bgcolor="rgba(0,0,0,0)",
                                          font=dict(family="Inter", color="#6E6E73"),
                                          height=340,
                                          margin=dict(l=0, r=0, t=0, b=0),
                                          legend=dict(font=dict(color="#6E6E73", size=11)))
                        st.plotly_chart(fig, use_container_width=True,
                                        config={"displayModeBar": False})
                with ec2:
                    if holdings:
                        st.dataframe(pd.DataFrame(holdings).head(15),
                                     use_container_width=True, hide_index=True)
        render_conclusion(res)

    if is_stock and tab2 is not None:
        with tab2:
            render_buffett(bres)

    with tab3:
        section_title("Técnico")
        render_ta(res.get("TA"))
        section_title("Evolución de precio y RSI (14)")
        period_options = ["1S", "1M", "3M", "6M", "1A", "2A", "5A", "10A"]
        period_lbl = st.radio(
            "Period", period_options, index=4,
            horizontal=True, label_visibility="collapsed",
            key=f"period_{res['Ticker']}",
        )
        render_price_chart(res["Ticker"], period_lbl, res.get("Symbol", "$"))

    with tab4:
        render_cashflow(res)

    with tab5:
        render_montecarlo(res["Ticker"], res.get("Price"), res.get("Symbol", "$"), RF)

    with tab6:
        render_regime_ml(res)

    if CONFIG.FEATURE_EXPORT:
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.download_button(
            t("btn_export", LANG),
            data=json.dumps({"qvm": res, "buffett": bres},
                            indent=2, ensure_ascii=False, default=str),
            file_name=f"{res['Ticker']}_analysis.json",
            mime="application/json", key="dl_analysis",
        )


def page_scanner():
    page_title(t("nav_scanner", LANG))
    universes = {
        "IBEX 35": ["SAN.MC", "BBVA.MC", "ITX.MC", "IBE.MC", "REP.MC",
                    "TEF.MC", "AENA.MC", "CLNX.MC", "IDR.MC", "FER.MC"],
        "Nasdaq 100": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
                       "META", "TSLA", "AVGO", "COST", "NFLX"],
        "Aristócratas": ["KO", "JNJ", "PG", "O", "MCD", "WMT", "PEP", "ABBV", "CVX"],
        "ETFs": ["SPY", "QQQ", "VOO", "VTI", "IWM", "VEA", "VWO", "AGG", "GLD", "SCHD"],
    }
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c1:
        univ = st.selectbox("Universo", list(universes.keys()),
                            label_visibility="collapsed", key="scanner_univ")
    with c2:
        run = st.button("Escanear", type="primary",
                        use_container_width=True, key="btn_escanear")

    if not run:
        empty_state("🏦", "Escáner institucional",
                    "Selecciona un universo y pulsa Escanear.")
        return

    lista = universes[univ]
    progress = st.progress(0, text="Preparando...")
    status = st.empty()
    results = []
    for i, tk in enumerate(lista):
        status.caption(f"Analizando **{tk}** ({i+1}/{len(lista)})...")
        r = cached_analyze(tk, round(RF, 4))
        if "error" not in r:
            results.append(r)
        progress.progress((i + 1) / len(lista))
        time.sleep(CONFIG.SCAN_DELAY_SECONDS)
    status.empty()
    progress.empty()

    if not results:
        st.warning("No se pudo analizar ningún activo.")
        return

    results.sort(key=lambda x: x["Score"], reverse=True)
    section_title("Resultados")
    for r in results:
        color = STATUS_COLORS[r["Status"]]
        st.markdown(
            f'<div class="aq-scan-item" style="border-left-color:{color};">'
            f'<div>'
            f'<span class="aq-scan-ticker">{r["Ticker"]}</span>'
            f'<span class="aq-scan-name">{r["Name"][:35]}</span>'
            f'</div>'
            f'<div style="display:flex;align-items:center;gap:14px;">'
            f'<span class="aq-scan-score" style="color:{color};">'
            f'{r["Score"]}<span style="font-size:12px;color:#86868B;'
            f'font-weight:500;">/100</span></span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    if CONFIG.FEATURE_EXPORT:
        df = pd.DataFrame([{
            "Ticker": r["Ticker"], "Name": r["Name"], "Type": r["Type"],
            "Score": r["Score"], "Verdict": r["Verdict"], "Price": r["Price"],
        } for r in results])
        st.download_button(
            t("btn_export", LANG),
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"scanner_{univ.replace(' ', '_')}.csv",
            mime="text/csv", key="dl_scanner",
        )


def page_etf():
    page_title(t("nav_etf", LANG))
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c1:
        ticker = st.text_input(
            "Ticker ETF", value="SPY",
            placeholder="SPY, QQQ, VWCE.DE...",
            label_visibility="collapsed", key="etf_ticker_input",
        ).strip().upper()
    with c2:
        run = st.button("Analizar", type="primary",
                        use_container_width=True, key="btn_etf")
    if not run:
        empty_state("📊", "Motor de ETFs y fondos",
                    "Introduce el ticker de un ETF y pulsa Analizar.")
        return

    with st.spinner("Sincronizando composición..."):
        res = cached_analyze(ticker, round(RF, 4))
    if "error" in res:
        st.error(f"⚠ {res['error']}")
        return
    if res["Type"] != "ETF":
        st.warning(f"**{ticker}** no es un ETF (tipo: {res['Type']}). "
                   f"Usa Análisis Individual.")
        return

    show_freshness(ticker)
    render_hero(res)
    section_title("Puntuación por factor")
    render_subscore_breakdown(res)
    section_title("Fundamentales")
    render_widgets(res["Details"])
    extras = res.get("FundExtras") or {}
    sectors = extras.get("sectors") or {}
    holdings = extras.get("holdings") or []
    if sectors or holdings:
        section_title("Composición")
        c1, c2 = st.columns(2)
        with c1:
            if sectors:
                fig = px.pie(values=list(sectors.values()),
                             names=list(sectors.keys()),
                             color_discrete_sequence=px.colors.sequential.Emrld)
                fig.update_traces(textposition="inside", textinfo="percent",
                                  marker=dict(line=dict(color="#FFFFFF", width=2)))
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)",
                                  font=dict(family="Inter", color="#6E6E73"),
                                  height=340,
                                  margin=dict(l=0, r=0, t=0, b=0),
                                  legend=dict(font=dict(color="#6E6E73", size=11)))
                st.plotly_chart(fig, use_container_width=True,
                                config={"displayModeBar": False})
        with c2:
            if holdings:
                section_title("Top holdings")
                st.dataframe(pd.DataFrame(holdings).head(15),
                             use_container_width=True, hide_index=True)
    section_title("Evolución de precio y RSI (14)")
    etf_periods = ["1S", "1M", "3M", "6M", "1A", "2A", "5A", "10A"]
    etf_period_lbl = st.radio(
        "Period ETF", etf_periods, index=4,
        horizontal=True, label_visibility="collapsed",
        key=f"etf_period_{ticker}",
    )
    render_price_chart(ticker, etf_period_lbl, res.get("Symbol", "$"))
    render_conclusion(res)


def page_compare():
    page_title(t("nav_compare", LANG))
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        tk_str = st.text_input("Tickers", value="AAPL,MSFT,SPY,QQQ",
                               label_visibility="collapsed", key="compare_input")
    with c2:
        run = st.button("Comparar", type="primary",
                        use_container_width=True, key="btn_compare")

    tickers = [x.strip().upper() for x in tk_str.split(",") if x.strip()][:5]
    if not run or not tickers:
        empty_state("⚖️", "Comparador de activos",
                    "Introduce hasta 5 tickers separados por coma.")
        return

    results = []
    progress = st.progress(0, text="Analizando...")
    for i, tk in enumerate(tickers):
        r = cached_analyze(tk, round(RF, 4))
        if "error" not in r:
            results.append(r)
        progress.progress((i + 1) / len(tickers))
        time.sleep(CONFIG.SCAN_DELAY_SECONDS)
    progress.empty()

    if not results:
        st.warning("No se pudo analizar ningún activo.")
        return

    section_title("Comparativa")
    df = pd.DataFrame([{
        "Ticker": r["Ticker"], "Tipo": r["Type"],
        "Score": r["Score"], "Veredicto": r["Verdict"],
        "Precio": r["Price"],
        "Tendencia": (r.get("TA") or {}).get("Trend", "N/D"),
        "RSI": (r.get("TA") or {}).get("RSI", 0),
        "Sharpe": (r.get("TA") or {}).get("Sharpe", 0),
    } for r in results])
    st.dataframe(df, use_container_width=True, hide_index=True)


def page_portfolio():
    page_title(t("nav_portfolio", LANG))
    portfolio = store.get("portfolio", {})

    with st.form("add_position", clear_on_submit=True):
        c1, c2, c3 = st.columns([3, 1, 1], vertical_alignment="bottom")
        with c1:
            tk = st.text_input("Ticker", placeholder="AAPL",
                               label_visibility="collapsed",
                               key="port_tk").strip().upper()
        with c2:
            w = st.number_input("Peso %", 0.0, 100.0, 10.0, step=1.0,
                                label_visibility="collapsed", key="port_w")
        with c3:
            add = st.form_submit_button("Añadir", use_container_width=True,
                                        type="primary")
        if add and tk:
            portfolio[tk] = {"weight": w / 100.0}
            store.set("portfolio", portfolio)
            st.rerun()

    if portfolio:
        section_title("Posiciones")
        for tk in list(portfolio.keys()):
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            with c1:
                st.markdown(
                    f'<div class="aq-list-item">'
                    f'<span class="aq-list-label">{tk}</span>'
                    f'<span style="color:#1B7A2C;font-weight:600;font-size:15px;">'
                    f'{portfolio[tk]["weight"]*100:.1f}%</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with c2:
                if st.button("🗑", key=f"del_{tk}", use_container_width=True):
                    del portfolio[tk]
                    store.set("portfolio", portfolio)
                    st.rerun()
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Vaciar cartera", use_container_width=True,
                         key="btn_clear_port"):
                store.delete("portfolio")
                st.rerun()
        with c2:
            if CONFIG.FEATURE_EXPORT:
                st.download_button(
                    t("btn_export", LANG),
                    data=store.export_portfolio(portfolio),
                    file_name="portfolio.json", mime="application/json",
                    use_container_width=True, key="dl_portfolio",
                )

    if not portfolio:
        empty_state("💼", "Cartera vacía",
                    "Añade posiciones para simular tu cartera.")
        return

    tickers = list(portfolio.keys())
    with st.spinner("Descargando históricos..."):
        price_data = {}
        for tk in tickers:
            h = cached_history(tk, "1y")
            if not h.empty:
                price_data[tk] = h["Close"]

    if not price_data:
        st.error("No se pudo descargar histórico.")
        return
    df = pd.DataFrame(price_data).dropna()
    if len(df) < 20:
        st.error("Histórico insuficiente.")
        return

    returns = df.pct_change().dropna()
    pesos = np.array([portfolio[t]["weight"] for t in df.columns])
    pesos = pesos / pesos.sum() if pesos.sum() > 0 else np.ones(len(df.columns)) / len(df.columns)
    port_ret = returns.dot(pesos)
    equity = (1 + port_ret).cumprod()
    cum_ret = equity - 1
    ann_ret = port_ret.mean() * 252
    ann_vol = port_ret.std() * np.sqrt(252)
    sharpe = (ann_ret - RF) / ann_vol if ann_vol > 0 else 0
    downside = port_ret[port_ret < 0]
    sortino = (ann_ret - RF) / (downside.std() * np.sqrt(252)) if len(downside) > 5 and downside.std() > 0 else 0
    roll_max = equity.cummax()
    dd = (equity - roll_max) / roll_max
    max_dd = dd.min()

    section_title("Métricas de cartera")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Retorno", f"{ann_ret*100:.2f}%")
    c2.metric("Volatilidad", f"{ann_vol*100:.2f}%")
    c3.metric("Sharpe", f"{sharpe:.2f}")
    c4.metric("Sortino", f"{sortino:.2f}")
    c5.metric("Max DD", f"{max_dd*100:.2f}%")

    section_title("Rendimiento acumulado")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cum_ret.index, y=cum_ret * 100, mode="lines",
        line=dict(color="#34C759", width=2.5, shape="spline", smoothing=0.4),
        fill="tozeroy", fillcolor="rgba(52,199,89,0.08)",
        hovertemplate="<b>%{x|%d %b %Y}</b><br>%{y:.2f}%<extra></extra>",
    ))
    apply_plotly_style(fig, height=340)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def page_favorites():
    page_title(t("nav_favorites", LANG))
    fav_warn = store.get_favorites_warning()
    if fav_warn:
        st.warning(fav_warn)
        store.clear_favorites_warning()

    favorites = store.load_favorites()

    with st.form("add_favorite_form", clear_on_submit=True):
        fc1, fc2, fc3, fc4, fc5 = st.columns([1.4, 1.0, 1.3, 2.2, 1.1], vertical_alignment="bottom")
        with fc1:
            new_tk = st.text_input("Ticker", placeholder="AAPL, SPY...", key="fav_add_tk").strip().upper()
        with fc2:
            new_type = st.selectbox("Tipo", ["stock", "etf", "fund", "other"], key="fav_add_type")
        with fc3:
            new_cat = st.selectbox("Categoría", store.FAVORITE_CATEGORIES, index=4, key="fav_add_cat")
        with fc4:
            new_note = st.text_input("Nota (opcional)", placeholder="Tesis, precio objetivo...", key="fav_add_note")
        with fc5:
            submitted = st.form_submit_button("Añadir", type="primary", use_container_width=True)

        if submitted and new_tk:
            if store.is_favorite(new_tk):
                st.info(f"**{new_tk}** ya está en Favoritos.")
            else:
                info = fetch_info_raw(new_tk)
                qt = str(info.get("quoteType", "")).upper()
                inferred_type = (
                    "etf" if qt == "ETF" else ("fund" if qt in ("MUTUALFUND", "MUTUAL FUND") else new_type)
                )
                snap = cached_quote_snapshot(new_tk)
                name = info.get("shortName") or info.get("longName") or new_tk
                store.add_favorite(
                    ticker=new_tk,
                    name=name,
                    asset_type=inferred_type,
                    category=new_cat,
                    note=new_note,
                    reference_price=snap.get("price"),
                )
                st.rerun()

    if not favorites:
        empty_state("⭐", t("fav_empty_title", LANG), t("fav_empty_desc", LANG))
    else:
        sc1, sc2, sc3 = st.columns([2.2, 1.2, 1.2])
        with sc1:
            q_search = st.text_input(
                t("fav_search", LANG), placeholder="NVDA, Apple, SPY...",
                key="fav_search_input",
            ).strip().lower()
        with sc2:
            f_type = st.selectbox(
                t("fav_filter_type", LANG), ["Todos", "stock", "etf", "fund", "other"],
                key="fav_filter_type_sel",
            )
        with sc3:
            cats = sorted({item.get("category", "Seguimiento") for item in favorites})
            f_cat = st.selectbox(
                t("fav_filter_cat", LANG), ["Todas"] + cats,
                key="fav_filter_cat_sel",
            )

        filtered = [
            item for item in favorites
            if (not q_search or q_search in item["ticker"].lower() or q_search in item.get("name", "").lower())
            and (f_type == "Todos" or item.get("asset_type") == f_type)
            and (f_cat == "Todas" or item.get("category") == f_cat)
        ]

        section_title(f"Activos guardados ({len(filtered)} / {len(favorites)})")
        if not filtered:
            st.info("Ningún favorito coincide con los filtros actuales.")
        else:
            for item in filtered:
                tk = item["ticker"]
                snap = cached_quote_snapshot(tk)
                cur_p = snap.get("price")
                chg_1d = snap.get("daily_change_pct")
                ref_p = item.get("reference_price")
                since_ref = (
                    ((cur_p / ref_p) - 1.0) * 100.0
                    if (cur_p is not None and ref_p is not None and ref_p > 0)
                    else None
                )

                p_txt = f"${cur_p:,.2f}" if cur_p is not None else "N/D"
                chg_col = "#1B7A2C" if (chg_1d or 0) >= 0 else "#C7211F"
                chg_txt = f"{chg_1d:+.2f}% hoy" if chg_1d is not None else "N/D"
                ref_txt = f" · {since_ref:+.2f}% desde guardado" if since_ref is not None else ""
                added_txt = str(item.get("added_at", ""))[:10]

                row_c1, row_c2, row_c3, row_c4, row_c5 = st.columns(
                    [2.2, 1.75, 1.85, 1.35, 0.7], vertical_alignment="center"
                )
                with row_c1:
                    st.markdown(
                        f'<div style="padding:6px 0;">'
                        f'<span style="font-size:16px;font-weight:700;color:#1D1D1F;">{tk}</span> '
                        f'<span style="font-size:11px;color:#6E6E73;background:#F5F5F7;'
                        f'padding:2px 8px;border-radius:100px;text-transform:uppercase;">'
                        f'{item.get("asset_type", "stock")}</span><br>'
                        f'<span style="font-size:12px;color:#6E6E73;">{item.get("name", tk)[:34]}</span><br>'
                        f'<span style="font-size:12px;font-weight:600;color:#1D1D1F;">{p_txt}</span> '
                        f'<span style="font-size:12px;font-weight:600;color:{chg_col};">{chg_txt}</span>'
                        f'<span style="font-size:11px;color:#86868B;">{ref_txt} · {added_txt}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with row_c2:
                    cat_opts = list(dict.fromkeys(store.FAVORITE_CATEGORIES + [item.get("category", "Seguimiento")]))
                    cur_cat = item.get("category", "Seguimiento")
                    new_c = st.selectbox(
                        "Categoría", cat_opts,
                        index=cat_opts.index(cur_cat),
                        label_visibility="collapsed",
                        key=f"fav_cat_{tk}",
                    )
                with row_c3:
                    new_n = st.text_input(
                        "Nota", value=item.get("note", ""),
                        placeholder="Añadir nota...",
                        label_visibility="collapsed",
                        key=f"fav_note_{tk}",
                    )
                if new_c != cur_cat or new_n != item.get("note", ""):
                    store.update_favorite(tk, category=new_c, note=new_n)

                with row_c4:
                    st.button(
                        t("fav_analyze", LANG),
                        key=f"fav_go_{tk}",
                        type="primary",
                        use_container_width=True,
                        on_click=_navigate_to_analysis,
                        args=(tk,),
                    )
                with row_c5:
                    if st.button("🗑", key=f"fav_del_{tk}", use_container_width=True):
                        store.remove_favorite(tk)
                        st.rerun()
                st.markdown("<hr style='margin:6px 0;border:none;border-top:1px solid rgba(0,0,0,0.05);'>",
                            unsafe_allow_html=True)

    section_title("Respaldo local (JSON)")
    bc1, bc2 = st.columns(2)
    with bc1:
        st.download_button(
            t("fav_export_json", LANG),
            data=store.export_favorites_json(),
            file_name="alpha_quant_favorites.json",
            mime="application/json",
            use_container_width=True,
            key="dl_fav_json",
        )
    with bc2:
        up = st.file_uploader(
            t("fav_import_json", LANG), type=["json"],
            label_visibility="collapsed", key="up_fav_json",
        )
        if up is not None:
            merge_opt = st.checkbox("Fusionar sin duplicar", value=True, key="fav_import_merge")
            if st.button("Importar archivo", key="btn_import_fav", use_container_width=True):
                added, updated, err = store.import_favorites_json(up.getvalue(), merge=merge_opt)
                if err:
                    st.error(err)
                else:
                    st.success(f"Importación completada: {added} añadidos, {updated} actualizados.")
                    st.rerun()


def page_alerts():
    page_title(t("nav_alerts", LANG))
    alerts = store.get("alerts", {})

    with st.form("add_alert", clear_on_submit=True):
        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        with c1:
            tk = st.text_input("Añadir ticker", placeholder="AAPL",
                               label_visibility="collapsed",
                               key="alert_tk").strip().upper()
        with c2:
            add = st.form_submit_button("Registrar", use_container_width=True,
                                        type="primary")
        if add and tk and tk not in alerts:
            alerts[tk] = {"added": datetime.now().strftime("%Y-%m-%d")}
            store.set("alerts", alerts)
            st.rerun()

    if alerts:
        section_title("Lista de vigilancia")
        for tk in list(alerts.keys()):
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            with c1:
                st.markdown(
                    f'<div class="aq-list-item">'
                    f'<span class="aq-list-label">{tk}</span>'
                    f'<span class="aq-list-meta">desde {alerts[tk]["added"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with c2:
                if st.button("🗑", key=f"aldel_{tk}", use_container_width=True):
                    del alerts[tk]
                    store.set("alerts", alerts)
                    st.rerun()
    else:
        empty_state("🔔", "Sin activos en vigilancia",
                    "Añade tickers para monitorizarlos.")

    if alerts and st.button("Ejecutar escaneo", type="primary",
                            key="btn_run_alerts"):
        found = False
        for tk in alerts.keys():
            with st.spinner(f"Analizando {tk}..."):
                r = cached_analyze(tk, round(RF, 4))
            if "error" in r:
                st.warning(f"{tk}: {r['error']}")
                continue
            if r["Status"] == "GREEN":
                found = True
                st.success(f"**{tk}** — STRONG BUY ({r['Score']}/100)")
            else:
                st.info(f"**{tk}** — {r['Verdict']} ({r['Score']}/100)")
        if not found:
            st.caption("Sin oportunidades verdes ahora mismo.")


ROUTES = {
    "individual": page_individual, "scanner": page_scanner,
    "etf": page_etf, "compare": page_compare,
    "portfolio": page_portfolio, "favorites": page_favorites,
    "alerts": page_alerts,
}
with st.container(key=f"aq_route_{selected_key}"):
    ROUTES[selected_key]()

st.markdown("<div style='height:32px;'></div>", unsafe_allow_html=True)
st.caption(t("disclaimer", LANG))