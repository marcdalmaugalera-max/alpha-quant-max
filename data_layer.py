import time
import math
from datetime import datetime, timezone
import pandas as pd
import yfinance as yf
from config import CONFIG


def safe_float(val, default=0.0):
    if val is None:
        return default
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def normalize_dividend_yield(info, price):
    div_rate = safe_float(info.get("dividendRate"))
    if div_rate > 0 and price > 0:
        y = div_rate / price
        if 0 < y < CONFIG.DIV_YIELD_MAX_REASONABLE:
            return y
    raw = safe_float(info.get("dividendYield"))
    if raw <= 0:
        return 0.0
    y = raw / 100.0 if raw > 1.0 else raw
    return y if 0 < y < CONFIG.DIV_YIELD_MAX_REASONABLE else 0.0


def normalize_ter(info):
    for key in ("annualReportExpenseRatio", "netExpenseRatio"):
        raw = info.get(key)
        if raw is None:
            continue
        try:
            f = float(raw)
            if f <= 0 or math.isnan(f) or math.isinf(f):
                continue
            if f < 0.05:
                return f
            elif f < 5.0:
                return f / 100.0
        except (TypeError, ValueError):
            continue
    return None


def normalize_price(info, hist):
    for key in ("currentPrice", "navPrice", "regularMarketPrice",
                "previousClose", "regularMarketPreviousClose"):
        p = safe_float(info.get(key))
        if p > 0:
            return p
    if not hist.empty:
        return safe_float(hist["Close"].iloc[-1])
    return 0.0


def _with_retry(fn, *args, **kwargs):
    last = None
    for attempt in range(CONFIG.MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last = e
            if attempt < CONFIG.MAX_RETRIES:
                time.sleep(CONFIG.RETRY_BACKOFF * (2 ** attempt))
    raise last


def fetch_info_raw(ticker):
    try:
        return _with_retry(lambda: yf.Ticker(ticker).info) or {}
    except Exception:
        return {}


def fetch_history_raw(ticker, period="1y", interval="1d"):
    try:
        h = _with_retry(
            lambda: yf.Ticker(ticker).history(period=period, interval=interval)
        )
        return h if isinstance(h, pd.DataFrame) and not h.empty else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def fetch_cashflow_raw(ticker):
    try:
        cf = _with_retry(lambda: yf.Ticker(ticker).cashflow)
        return cf if isinstance(cf, pd.DataFrame) and not cf.empty else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


CURRENCY_SYMBOLS = {
    "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥",
    "CHF": "CHF ", "CAD": "C$", "AUD": "A$", "HKD": "HK$",
}


def normalize_statement_df(df):
    """Normalize financial statement rows and sort date columns chronologically."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    clean = df.copy()
    clean.index = [str(idx).strip() for idx in clean.index]
    parsed_cols = pd.to_datetime(clean.columns, errors="coerce")
    valid_mask = ~pd.isna(parsed_cols)
    if not valid_mask.any():
        return pd.DataFrame()
    clean = clean.loc[:, valid_mask]
    clean.columns = pd.DatetimeIndex(parsed_cols[valid_mask]).tz_localize(None)
    clean = clean.loc[:, ~clean.columns.duplicated(keep="first")]
    clean = clean.sort_index(axis=1, ascending=True)
    for col in clean.columns:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    return clean.dropna(how="all", axis=1)


def _safe_stmt_fetch(fn):
    try:
        df = _with_retry(fn)
        return normalize_statement_df(df)
    except Exception:
        return pd.DataFrame()


def fetch_cashflow_statements_raw(ticker, info=None):
    """
    Fetch normalized annual and quarterly cash flow + income statements for a ticker.
    Returns a controlled dictionary for ETFs/funds or network/empty data failures.
    """
    tk_clean = str(ticker or "").strip().upper()
    if not tk_clean:
        return {
            "available": False, "reason": "empty", "currency": "USD", "symbol": "$",
            "annual_cf": pd.DataFrame(), "quarterly_cf": pd.DataFrame(),
            "annual_inc": pd.DataFrame(), "quarterly_inc": pd.DataFrame(),
        }

    meta = info if isinstance(info, dict) and info else fetch_info_raw(tk_clean)
    currency = meta.get("financialCurrency") or meta.get("currency") or "USD"
    symbol = CURRENCY_SYMBOLS.get(currency, f"{currency} ")
    qt = str(meta.get("quoteType", "")).upper()
    if qt in ("ETF", "MUTUALFUND", "MUTUAL FUND"):
        return {
            "available": False, "reason": "etf_or_fund",
            "currency": currency, "symbol": symbol,
            "annual_cf": pd.DataFrame(), "quarterly_cf": pd.DataFrame(),
            "annual_inc": pd.DataFrame(), "quarterly_inc": pd.DataFrame(),
        }

    try:
        tk_obj = yf.Ticker(tk_clean)
        annual_cf = _safe_stmt_fetch(lambda: tk_obj.cashflow)
        quarterly_cf = _safe_stmt_fetch(lambda: tk_obj.quarterly_cashflow)
        annual_inc = _safe_stmt_fetch(lambda: tk_obj.income_stmt)
        if annual_inc.empty:
            annual_inc = _safe_stmt_fetch(lambda: tk_obj.financials)
        quarterly_inc = _safe_stmt_fetch(lambda: tk_obj.quarterly_income_stmt)
        if quarterly_inc.empty:
            quarterly_inc = _safe_stmt_fetch(lambda: tk_obj.quarterly_financials)
    except Exception:
        return {
            "available": False, "reason": "error",
            "currency": currency, "symbol": symbol,
            "annual_cf": pd.DataFrame(), "quarterly_cf": pd.DataFrame(),
            "annual_inc": pd.DataFrame(), "quarterly_inc": pd.DataFrame(),
        }

    if annual_cf.empty and quarterly_cf.empty:
        return {
            "available": False, "reason": "empty",
            "currency": currency, "symbol": symbol,
            "annual_cf": annual_cf, "quarterly_cf": quarterly_cf,
            "annual_inc": annual_inc, "quarterly_inc": quarterly_inc,
        }

    return {
        "available": True, "reason": "ok",
        "currency": currency, "symbol": symbol,
        "annual_cf": annual_cf, "quarterly_cf": quarterly_cf,
        "annual_inc": annual_inc, "quarterly_inc": quarterly_inc,
    }


def fetch_fund_extras_raw(ticker):
    out = {"holdings": [], "sectors": {}, "overview": {}, "as_of": None}
    try:
        t = yf.Ticker(ticker)
        fd = getattr(t, "funds_data", None)
        if fd is None:
            return out
        th = getattr(fd, "top_holdings", None)
        if isinstance(th, pd.DataFrame) and not th.empty:
            out["holdings"] = th.reset_index().to_dict(orient="records")
        sw = getattr(fd, "sector_weightings", None)
        if isinstance(sw, dict):
            out["sectors"] = {str(k): float(v) for k, v in sw.items()
                              if v is not None}
        ov = getattr(fd, "fund_overview", None)
        if isinstance(ov, dict):
            out["overview"] = {str(k): v for k, v in ov.items()}
    except Exception:
        pass
    return out


def fetch_risk_free_rate():
    try:
        h = yf.Ticker("^TNX").history(period="5d")
        if h.empty:
            return 0.042
        return max(0.02, min(float(h["Close"].iloc[-1]) / 100.0, 0.08))
    except Exception:
        return 0.042


def data_freshness(hist):
    if hist.empty:
        return {"last_bar": None, "age_hours": None, "stale": True}
    last = hist.index[-1]
    if hasattr(last, "to_pydatetime"):
        last = last.to_pydatetime()
    try:
        now = datetime.now(timezone.utc)
        last_dt = last.replace(tzinfo=timezone.utc) if last.tzinfo is None else last
        age_h = (now - last_dt).total_seconds() / 3600
    except Exception:
        age_h = None
    return {
        "last_bar": last.isoformat() if hasattr(last, "isoformat") else str(last),
        "age_hours": round(age_h, 1) if age_h is not None else None,
        "stale": age_h is not None and age_h > 96,
    }


def fetch_quote_snapshot(ticker):
    """Fetch lightweight latest price and 1-day percentage change from 5d history."""
    hist = fetch_history_raw(ticker, "5d")
    if hist.empty or "Close" not in hist.columns:
        return {"price": None, "daily_change_pct": None}
    closes = hist["Close"].dropna()
    if closes.empty:
        return {"price": None, "daily_change_pct": None}
    price = safe_float(closes.iloc[-1], default=None)
    chg = None
    if len(closes) >= 2:
        prev = safe_float(closes.iloc[-2], default=None)
        if price is not None and prev is not None and prev > 0:
            chg = ((price / prev) - 1.0) * 100.0
    return {"price": price, "daily_change_pct": chg}