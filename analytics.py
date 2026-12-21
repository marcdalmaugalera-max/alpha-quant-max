import re
import zlib
import numpy as np
import pandas as pd
from data_layer import (
    safe_float, normalize_dividend_yield, normalize_ter, normalize_price,
    fetch_history_raw, fetch_cashflow_raw, fetch_info_raw, fetch_fund_extras_raw,
    fetch_cashflow_statements_raw,
)
from config import CONFIG


def calculate_wacc(beta, rf):
    b = max(CONFIG.BETA_MIN, min(beta if beta else 1.1, CONFIG.BETA_MAX))
    return rf + (b * CONFIG.ERP)


def get_fcf_smoothed(ticker):
    cf = fetch_cashflow_raw(ticker)
    if cf.empty or "Free Cash Flow" not in cf.index:
        return 0.0
    fcfs = cf.loc["Free Cash Flow"].dropna()
    if len(fcfs) < 1:
        return 0.0
    return safe_float(fcfs.head(3).mean())


def technical_momentum(ticker):
    hist = fetch_history_raw(ticker, "1y")
    if hist.empty or len(hist) < 200:
        return None
    try:
        close = hist["Close"]
        price = close.iloc[-1]
        sma50 = close.rolling(50).mean().iloc[-1]
        sma200 = close.rolling(200).mean().iloc[-1]

        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi_s = 100 - (100 / (1 + rs))
        rsi = float(rsi_s.iloc[-1]) if not pd.isna(rsi_s.iloc[-1]) else 50.0

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        macd_bull = bool(macd.iloc[-1] > signal.iloc[-1])

        if price > sma200 and sma50 > sma200:
            trend = "UPTREND"
        elif price < sma200 and sma50 < sma200:
            trend = "DOWNTREND"
        else:
            trend = "LATERAL"

        high_52 = close.max()
        drawdown = float(((price - high_52) / high_52) * 100) if high_52 > 0 else 0.0

        returns = close.pct_change().dropna()
        vol = float(returns.std() * np.sqrt(252)) if len(returns) > 20 else 0.0
        downside = returns[returns < 0]
        downside_vol = float(downside.std() * np.sqrt(252)) if len(downside) > 10 else vol
        ann_ret = float(returns.mean() * 252)
        excess = returns - (0.04 / 252)
        sharpe = float(excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else 0.0
        sortino = float(excess.mean() / downside.std() * np.sqrt(252)) if len(downside) > 5 and downside.std() > 0 else 0.0
        var_95 = float(np.percentile(returns, 5)) if len(returns) > 30 else 0.0

        return {
            "Trend": trend, "RSI": round(rsi, 1),
            "MACD": "Bullish Cross" if macd_bull else "Bearish Cross",
            "Drawdown": round(drawdown, 2),
            "Volatility": round(vol, 4),
            "DownsideVol": round(downside_vol, 4),
            "AnnReturn": round(ann_ret, 4),
            "Sharpe": round(sharpe, 2),
            "Sortino": round(sortino, 2),
            "VaR95": round(var_95, 4),
            "SMA50": round(float(sma50), 2),
            "SMA200": round(float(sma200), 2),
        }
    except Exception:
        return None


def analyze_stock(ticker, info, rf):
    try:
        sym = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}.get(
            info.get("currency", "USD"), "")
        name = info.get("shortName") or info.get("longName") or ticker
        sector = info.get("sector") or "Standard"

        hist = fetch_history_raw(ticker, "5d")
        price = normalize_price(info, hist)
        if price == 0:
            return {"error": f"Sin precio disponible para {ticker}"}

        mc = safe_float(info.get("marketCap"), 1.0) or 1.0
        ni = safe_float(info.get("netIncomeToCommon"))
        fcf = get_fcf_smoothed(ticker)
        beta = safe_float(info.get("beta"), 1.0)
        wacc = calculate_wacc(beta, rf)
        roe = safe_float(info.get("returnOnEquity"))
        pe = safe_float(info.get("trailingPE"))
        pb = safe_float(info.get("priceToBook"))
        div_yield = normalize_dividend_yield(info, price)
        ebitda = safe_float(info.get("ebitda"))
        total_debt = safe_float(info.get("totalDebt"))
        profit_margin = safe_float(info.get("profitMargins"))

        ta = technical_momentum(ticker)
        is_bank = sector == "Financial Services"
        details = []

        # QUALITY
        q_score = 0
        eva = roe - wacc
        if eva > 0.08:
            q_score += 20
            details.append(("EVA Spread", f"+{(eva*100):.1f}%", "val-good",
                            "Crea valor por encima del coste de capital."))
        elif eva > 0.02:
            q_score += 10
            details.append(("EVA Spread", f"+{(eva*100):.1f}%", "val-warn",
                            "Crea valor moderado."))
        else:
            details.append(("EVA Spread", f"{(eva*100):.1f}%", "val-bad",
                            "Destruye valor económico."))

        if is_bank:
            if 0 < pb < 1.0:
                q_score += 20
                details.append(("P/B", f"{pb:.2f}x", "val-good",
                                "Cotiza bajo valor contable."))
            elif 0 < pb < 1.5:
                q_score += 10
                details.append(("P/B", f"{pb:.2f}x", "val-warn",
                                "Valoración patrimonial justa."))
            else:
                details.append(("P/B", f"{pb:.2f}x" if pb > 0 else "N/D",
                                "val-bad", "Prima patrimonial elevada."))
        else:
            if ebitda > 0:
                dy = total_debt / ebitda
                if dy < 2.5:
                    q_score += 20
                    details.append(("Deuda/EBITDA", f"{dy:.1f} Años", "val-good",
                                    "Deuda muy baja."))
                elif dy < 4.5:
                    q_score += 10
                    details.append(("Deuda/EBITDA", f"{dy:.1f} Años", "val-warn",
                                    "Apalancamiento manejable."))
                else:
                    details.append(("Deuda/EBITDA", f"{dy:.1f} Años", "val-bad",
                                    "Riesgo de solvencia."))
            else:
                details.append(("Deuda/EBITDA", "N/D", "val-bad", "EBITDA negativo."))

        # VALUE
        v_score = 0
        fcf_yield = (fcf / mc) if (fcf > 0 and mc > 0) else 0.0
        if is_bank:
            ey = (ni / mc) if (ni > 0 and mc > 0) else 0.0
            total_yield = div_yield + ey
        else:
            total_yield = fcf_yield + div_yield

        if total_yield > 0.08:
            v_score += 15
            details.append(("Shareholder Yield", f"{(total_yield*100):.2f}%",
                            "val-good", "Retorno masivo al accionista."))
        elif total_yield > 0.04:
            v_score += 8
            details.append(("Shareholder Yield", f"{(total_yield*100):.2f}%",
                            "val-warn", "Retorno moderado."))
        else:
            details.append(("Shareholder Yield", f"{(total_yield*100):.2f}%",
                            "val-bad", "Retorno bajo."))

        if pe > 0:
            if pe < 15:
                v_score += 15
                details.append(("PER", f"{pe:.1f}x", "val-good", "Descuento."))
            elif pe < 28:
                v_score += 8
                details.append(("PER", f"{pe:.1f}x", "val-warn", "Exigente."))
            else:
                details.append(("PER", f"{pe:.1f}x", "val-bad", "Muy alto."))
        else:
            details.append(("PER", "N/D", "val-bad", "Beneficios no disponibles."))

        # MOMENTUM
        m_score = 0
        if ta:
            if ta["Trend"] == "UPTREND":
                m_score += 15
            if ta["MACD"] == "Bullish Cross" and ta["RSI"] < 70:
                m_score += 15
            elif ta["MACD"] == "Bullish Cross" or (30 < ta["RSI"] < 70):
                m_score += 5
            if ta["Volatility"] > CONFIG.VOL_PENALTY_THRESHOLD:
                m_score = max(0, m_score - 5)

        total = q_score + v_score + m_score
        uptrend = ta and ta["Trend"] == "UPTREND"

        if total >= 75 and uptrend:
            verdict, badge, status = "STRONG BUY (CONVICTION)", "badge-buy", "GREEN"
            desc = "Alineación QVM perfecta. Crea valor y el flujo institucional es alcista."
        elif total >= 60 and uptrend:
            verdict, badge, status = "ACCUMULATE (MOMENTUM)", "badge-hold", "BLUE"
            desc = "Calidad robusta con inercia positiva."
        elif total >= 65 and not uptrend:
            verdict, badge, status = "VALUE PLAY (WATCH)", "badge-warn", "YELLOW"
            desc = "Fundamentales sólidos en corrección técnica."
        elif total < 45:
            verdict, badge, status = "AVOID (TOXIC ASSET)", "badge-sell", "RED"
            desc = "Destrucción de valor o momentum roto."
        else:
            verdict, badge, status = "NEUTRAL (NO EDGE)", "badge-warn", "YELLOW"
            desc = "Asimetría estadística neutra."

        return {
            "Type": "STOCK", "Ticker": ticker, "Name": name, "Sector": sector,
            "Score": total, "Status": status, "Verdict": verdict,
            "Badge": badge, "Desc": desc, "Details": details,
            "TA": ta, "Price": price, "Symbol": sym,
            "SubScores": {"Quality": q_score, "Value": v_score, "Momentum": m_score},
            "RawInfo": {
                "beta": round(beta, 2), "pe": round(pe, 2), "pb": round(pb, 2),
                "div_yield": round(div_yield * 100, 2),
                "wacc": round(wacc * 100, 2),
                "roe": round(roe * 100, 2), "market_cap": mc,
                "profit_margin": round(profit_margin * 100, 2) if profit_margin else None,
            },
            "FundExtras": None,
        }
    except Exception as e:
        return {"error": f"Motor acciones: {e}"}


def analyze_etf(ticker, info, rf):
    try:
        sym = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}.get(
            info.get("currency", "USD"), "")
        name = info.get("longName") or info.get("shortName") or ticker
        category = info.get("category") or "ETF"
        hist = fetch_history_raw(ticker, "5d")
        price = normalize_price(info, hist)
        ter = normalize_ter(info)
        details = []

        if ter is None:
            cost_score = 10
            details.append(("TER", "N/D", "val-warn",
                            "No se pudo obtener el coste."))
        elif ter < 0.0010:
            cost_score = 30
            details.append(("TER", f"{ter*100:.2f}%", "val-good",
                            "Coste ultra-bajo."))
        elif ter < 0.0025:
            cost_score = 20
            details.append(("TER", f"{ter*100:.2f}%", "val-good",
                            "Muy competitivo."))
        elif ter < 0.0050:
            cost_score = 12
            details.append(("TER", f"{ter*100:.2f}%", "val-warn", "Moderado."))
        else:
            cost_score = 0
            details.append(("TER", f"{ter*100:.2f}%", "val-bad", "Elevado."))

        ta = technical_momentum(ticker)
        mom_score = 0
        if ta:
            if ta["Trend"] == "UPTREND":
                mom_score += 15
            if ta["MACD"] == "Bullish Cross" and ta["RSI"] < 70:
                mom_score += 15
            elif ta["MACD"] == "Bullish Cross" or (30 < ta["RSI"] < 70):
                mom_score += 8
            details.append(("Tendencia", ta["Trend"],
                            "val-good" if ta["Trend"] == "UPTREND" else "val-bad",
                            "Estructura de mercado."))
            details.append(("Volatilidad", f"{ta['Volatility']*100:.1f}%",
                            "val-bad" if ta["Volatility"] > 0.30 else "val-good",
                            "Desviación estándar anualizada."))

        extras = fetch_fund_extras_raw(ticker)
        sectors = extras.get("sectors") or {}
        div_score = 0
        if sectors:
            n = sum(1 for v in sectors.values() if safe_float(v) > 0.05)
            if n >= 8:
                div_score = 20
                details.append(("Diversificación", f"{n} sectores", "val-good",
                                "Amplia diversificación."))
            elif n >= 4:
                div_score = 12
                details.append(("Diversificación", f"{n} sectores", "val-warn",
                                "Diversificación moderada."))
            else:
                div_score = 5
                details.append(("Diversificación", f"{n} sectores", "val-bad",
                                "Concentración sectorial."))
        else:
            div_score = 10
            details.append(("Diversificación", "N/D", "val-warn", "Sin datos."))

        cat_l = category.lower()
        if any(k in cat_l for k in ["large blend", "total market", "s&p 500", "broad"]):
            cat_score = 20
            details.append(("Categoría", category, "val-good", "Núcleo de cartera."))
        elif any(k in cat_l for k in ["large growth", "large value", "dividend", "quality"]):
            cat_score = 15
            details.append(("Categoría", category, "val-good", "Factores sólidos."))
        elif any(k in cat_l for k in ["small", "mid", "sector", "thematic", "leveraged"]):
            cat_score = 8
            details.append(("Categoría", category, "val-warn", "Mayor riesgo."))
        else:
            cat_score = 12
            details.append(("Categoría", category, "val-warn", "Categoría general."))

        total = cost_score + mom_score + div_score + cat_score

        if total >= 80:
            verdict, badge, status = "ETF EXCELENTE (NÚCLEO)", "badge-buy", "GREEN"
            desc = "Fondo de bajo coste, diversificado y con momentum favorable."
        elif total >= 60:
            verdict, badge, status = "ETF SÓLIDO", "badge-hold", "BLUE"
            desc = "Fondo adecuado para complementar cartera."
        elif total >= 40:
            verdict, badge, status = "ETF ACEPTABLE", "badge-warn", "YELLOW"
            desc = "Revisar alternativas con menor coste."
        else:
            verdict, badge, status = "ETF POCO EFICIENTE", "badge-sell", "RED"
            desc = "Coste elevado o estructura poco atractiva."

        return {
            "Type": "ETF", "Ticker": ticker, "Name": name, "Sector": category,
            "Score": total, "Status": status, "Verdict": verdict,
            "Badge": badge, "Desc": desc, "Details": details,
            "TA": ta, "Price": price, "Symbol": sym,
            "SubScores": {"Cost": cost_score, "Momentum": mom_score,
                          "Diversification": div_score, "Category": cat_score},
            "RawInfo": {"ter": round(ter * 100, 3) if ter is not None else None,
                        "category": category},
            "FundExtras": extras,
        }
    except Exception as e:
        return {"error": f"Motor ETF: {e}"}


def analyze_asset(ticker, rf):
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return {"error": "Ticker vacío"}
    info = fetch_info_raw(ticker)
    if not info or len(info) < 3:
        return {"error": f"Información insuficiente para {ticker}"}
    qt = str(info.get("quoteType", "")).upper()
    if qt in ("ETF", "MUTUALFUND", "MUTUAL FUND"):
        return analyze_etf(ticker, info, rf)
    return analyze_stock(ticker, info, rf)


def monte_carlo_simulation(
    ticker,
    current_price=None,
    days=252,
    n_sims=5000,
    drift_mode="historical",
    rf=0.042,
):
    """Run a Geometric Brownian Motion (GBM) Monte Carlo price simulation."""
    hist = fetch_history_raw(ticker, "2y")
    if hist.empty or len(hist) < 40:
        hist = fetch_history_raw(ticker, "1y")
    if hist.empty or len(hist) < 30:
        return {"error": "Histórico insuficiente para ejecutar la simulación Montecarlo."}

    close = hist["Close"].dropna()
    if len(close) < 30:
        return {"error": "Histórico insuficiente para ejecutar la simulación Montecarlo."}

    s0 = safe_float(current_price)
    if s0 <= 0:
        s0 = safe_float(close.iloc[-1])
    if s0 <= 0:
        return {"error": f"Precio inicial no válido para {ticker}."}

    log_ret = np.log(close / close.shift(1)).dropna()
    if len(log_ret) < 25:
        return {"error": "Retornos históricos insuficientes para calibrar volatilidad."}

    vol_d = float(log_ret.std(ddof=1))
    if np.isnan(vol_d) or vol_d <= 0:
        return {"error": "Volatilidad histórica nula o no válida."}

    drift_hist_d = float(log_ret.mean())
    if drift_mode == "conservative":
        drift_d = (rf / 252.0) - 0.5 * (vol_d ** 2)
    else:
        drift_d = drift_hist_d

    seed = zlib.crc32(f"{ticker}:{int(days)}:{int(n_sims)}:{drift_mode}".encode("utf-8"))
    rng = np.random.default_rng(seed)

    z = rng.standard_normal((int(days), int(n_sims)))
    step_log = drift_d + vol_d * z
    cum_log = np.vstack([np.zeros((1, int(n_sims))), np.cumsum(step_log, axis=0)])
    paths = s0 * np.exp(cum_log)

    final_prices = paths[-1]
    final_ret_pct = (final_prices / s0 - 1.0) * 100.0

    prob_up = float(np.mean(final_ret_pct > 0.0) * 100.0)
    prob_down = 100.0 - prob_up

    upside_thresholds = [5, 10, 20, 30, 50]
    upside_ladder = [
        {
            "pct": thr,
            "prob": float(np.mean(final_ret_pct >= thr) * 100.0),
            "target_price": float(s0 * (1.0 + thr / 100.0)),
        }
        for thr in upside_thresholds
    ]

    downside_thresholds = [-10, -20, -30]
    downside_ladder = [
        {
            "pct": thr,
            "prob": float(np.mean(final_ret_pct <= thr) * 100.0),
            "target_price": float(s0 * (1.0 + thr / 100.0)),
        }
        for thr in downside_thresholds
    ]

    sample_count = min(50, int(n_sims))
    return {
        "ticker": ticker,
        "s0": float(s0),
        "days": int(days),
        "n_sims": int(n_sims),
        "drift_mode": drift_mode,
        "history_bars": int(len(close)),
        "ann_drift_pct": float((np.exp((drift_d + 0.5 * vol_d ** 2) * 252) - 1.0) * 100.0),
        "ann_cagr_pct": float((np.exp(drift_d * 252) - 1.0) * 100.0),
        "ann_vol_pct": float(vol_d * np.sqrt(252) * 100.0),
        "prob_up": prob_up,
        "prob_down": prob_down,
        "upside_ladder": upside_ladder,
        "downside_ladder": downside_ladder,
        "mean_final_price": float(np.mean(final_prices)),
        "median_final_price": float(np.percentile(final_prices, 50)),
        "p10_price": float(np.percentile(final_prices, 10)),
        "p25_price": float(np.percentile(final_prices, 25)),
        "p75_price": float(np.percentile(final_prices, 75)),
        "p90_price": float(np.percentile(final_prices, 90)),
        "mean_ret_pct": float(np.mean(final_ret_pct)),
        "median_ret_pct": float(np.percentile(final_ret_pct, 50)),
        "p10_ret_pct": float(np.percentile(final_ret_pct, 10)),
        "p90_ret_pct": float(np.percentile(final_ret_pct, 90)),
        "band_p10": np.percentile(paths, 10, axis=1),
        "band_p25": np.percentile(paths, 25, axis=1),
        "band_p50": np.percentile(paths, 50, axis=1),
        "band_p75": np.percentile(paths, 75, axis=1),
        "band_p90": np.percentile(paths, 90, axis=1),
        "sample_paths": paths[:, :sample_count],
        "final_ret_pct": final_ret_pct,
    }


def _norm_label(label):
    return re.sub(r"[^a-z0-9]", "", str(label).lower())


def _extract_statement_series(df, candidate_names, target_cols):
    """Extract a numeric series aligned to target_cols using normalized row labels."""
    out = pd.Series(np.nan, index=target_cols, dtype="float64")
    if df is None or df.empty or len(target_cols) == 0:
        return out
    index_map = {}
    for idx in df.index:
        key = _norm_label(idx)
        if key not in index_map:
            index_map[key] = idx

    matched_row = None
    for cand in candidate_names:
        key = _norm_label(cand)
        if key in index_map:
            matched_row = index_map[key]
            break
    if matched_row is None:
        return out

    row = df.loc[matched_row]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    for col in target_cols:
        if col in row.index:
            val = pd.to_numeric(row[col], errors="coerce")
            out[col] = float(val) if pd.notna(val) else np.nan
        else:
            # Match within +/- 7 days for slight fiscal-calendar alignment differences
            diffs = np.abs((pd.DatetimeIndex(row.index) - col).days)
            if len(diffs) > 0 and diffs.min() <= 7:
                nearest = row.index[int(np.argmin(diffs))]
                val = pd.to_numeric(row[nearest], errors="coerce")
                out[col] = float(val) if pd.notna(val) else np.nan
    return out


def compute_fcf_cagr(fcf_values, periods_per_year=1.0):
    """
    Compute FCF CAGR (%) strictly when initial and final values are > 0
    and at least 2 valid periods exist. Returns None otherwise (never complex/NaN).
    """
    if fcf_values is None:
        return None
    s = pd.Series(fcf_values, dtype="float64").dropna()
    if len(s) < 2:
        return None
    initial = float(s.iloc[0])
    final = float(s.iloc[-1])
    if initial <= 0.0 or final <= 0.0 or periods_per_year <= 0.0:
        return None
    years = (len(s) - 1) / float(periods_per_year)
    if years <= 0.0:
        return None
    return float(((final / initial) ** (1.0 / years) - 1.0) * 100.0)


def _format_period_labels(cols, frequency):
    labels = []
    seen = {}
    for dt in cols:
        if frequency == "quarterly":
            q = ((dt.month - 1) // 3) + 1
            base = f"{dt.year}-Q{q}"
        else:
            base = f"{dt.year}"
        if base in seen:
            base = dt.strftime("%Y-%m-%d")
        seen[base] = True
        labels.append(base)
    return labels


def _pct_change_safe(curr, prev):
    if pd.isna(curr) or pd.isna(prev) or prev == 0.0:
        return np.nan
    return float(((curr - prev) / abs(prev)) * 100.0)


def build_cashflow_table(cf_df, inc_df=None, frequency="annual"):
    """
    Build normalized Cash Flow metrics, YoY/QoQ % changes, TTM (if >=4 consecutive quarters),
    and FCF CAGR from normalized chronological statement DataFrames.

    Sign conventions:
    - CFO: signed operating cash flow
    - CapEx: positive outflow magnitude (abs(raw CapEx)), so FCF = CFO - CapEx
    - Dividends Paid & Share Buybacks: positive outflow magnitudes
    - Net Debt Issuance: signed net cash inflow (+) / repayment (-)
    """
    if cf_df is None or cf_df.empty:
        return None

    cols = list(cf_df.columns)
    if not cols:
        return None

    cfo = _extract_statement_series(
        cf_df,
        ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities",
         "Total Cash From Operating Activities"],
        cols,
    )
    capex_raw = _extract_statement_series(
        cf_df,
        ["Capital Expenditure", "Capital Expenditures", "Purchase Of PPE"],
        cols,
    )
    capex = capex_raw.abs()
    fcf_provider = _extract_statement_series(cf_df, ["Free Cash Flow"], cols)
    fcf = pd.Series(np.nan, index=cols, dtype="float64")
    for c in cols:
        if pd.notna(cfo[c]) and pd.notna(capex[c]):
            fcf[c] = float(cfo[c] - capex[c])
        elif pd.notna(fcf_provider[c]):
            fcf[c] = float(fcf_provider[c])

    sbc = _extract_statement_series(
        cf_df, ["Stock Based Compensation", "Stock-Based Compensation"], cols
    )
    fcf_adj = pd.Series(
        [float(fcf[c] - sbc[c]) if (pd.notna(fcf[c]) and pd.notna(sbc[c])) else np.nan
         for c in cols],
        index=cols, dtype="float64",
    )

    dividends = _extract_statement_series(
        cf_df,
        ["Cash Dividends Paid", "Common Stock Dividend Paid", "Dividends Paid"],
        cols,
    ).abs()
    buybacks = _extract_statement_series(
        cf_df,
        ["Repurchase Of Capital Stock", "Common Stock Payments", "Repurchase Of Stock"],
        cols,
    ).abs()

    net_debt = _extract_statement_series(
        cf_df, ["Net Issuance Payments Of Debt", "Net Borrowings"], cols
    )
    if net_debt.isna().all():
        debt_iss = _extract_statement_series(cf_df, ["Issuance Of Debt", "Long Term Debt Issuance"], cols)
        debt_rep = _extract_statement_series(cf_df, ["Repayment Of Debt", "Long Term Debt Payments"], cols)
        for c in cols:
            if pd.notna(debt_iss[c]) or pd.notna(debt_rep[c]):
                net_debt[c] = float((debt_iss[c] if pd.notna(debt_iss[c]) else 0.0)
                                    + (debt_rep[c] if pd.notna(debt_rep[c]) else 0.0))

    revenue = _extract_statement_series(
        inc_df, ["Total Revenue", "Operating Revenue", "Revenue"], cols
    )
    fcf_margin = pd.Series(
        [float((fcf[c] / revenue[c]) * 100.0)
         if (pd.notna(fcf[c]) and pd.notna(revenue[c]) and revenue[c] > 0) else np.nan
         for c in cols],
        index=cols, dtype="float64",
    )

    labels = _format_period_labels(cols, frequency)
    metric_rows = [
        ("CFO (Flujo Operativo)", cfo),
        ("CapEx", capex),
        ("Free Cash Flow (FCF)", fcf),
        ("Stock-Based Comp. (SBC)", sbc),
        ("FCF Ajustado (FCF - SBC)", fcf_adj),
        ("Dividendos Pagados", dividends),
        ("Recompra de Acciones", buybacks),
        ("Deuda Neta (Emisión/Amort.)", net_debt),
        ("Ingresos", revenue),
        ("Margen FCF (%)", fcf_margin),
    ]

    values_df = pd.DataFrame(
        {lbl: [series.iloc[i] for _, series in metric_rows] for i, lbl in enumerate(labels)},
        index=[name for name, _ in metric_rows],
    )

    # YoY (%)
    yoy_data = {}
    step_yoy = 1 if frequency == "annual" else 4
    for i, lbl in enumerate(labels):
        col_vals = []
        for _, series in metric_rows:
            if i >= step_yoy:
                valid_gap = True
                if frequency == "quarterly":
                    days_gap = (cols[i] - cols[i - 4]).days
                    valid_gap = 270 <= days_gap <= 460
                val = _pct_change_safe(series.iloc[i], series.iloc[i - step_yoy]) if valid_gap else np.nan
            else:
                val = np.nan
            col_vals.append(val)
        yoy_data[lbl] = col_vals
    yoy_df = pd.DataFrame(yoy_data, index=[name for name, _ in metric_rows])

    # QoQ (%) for quarterly
    qoq_df = None
    if frequency == "quarterly":
        qoq_data = {}
        for i, lbl in enumerate(labels):
            col_vals = []
            for _, series in metric_rows:
                if i >= 1 and (cols[i] - cols[i - 1]).days <= 135:
                    val = _pct_change_safe(series.iloc[i], series.iloc[i - 1])
                else:
                    val = np.nan
                col_vals.append(val)
            qoq_data[lbl] = col_vals
        qoq_df = pd.DataFrame(qoq_data, index=[name for name, _ in metric_rows])

    # TTM column when >= 4 consecutive quarters exist
    has_ttm = False
    if frequency == "quarterly" and len(cols) >= 4:
        last4 = cols[-4:]
        gaps = [(last4[k] - last4[k - 1]).days for k in range(1, 4)]
        if all(45 <= g <= 135 for g in gaps):
            has_ttm = True
            ttm_col = []
            ttm_fcf = np.nan
            ttm_rev = np.nan
            for name, series in metric_rows:
                if name == "Margen FCF (%)":
                    val = float((ttm_fcf / ttm_rev) * 100.0) if (
                        pd.notna(ttm_fcf) and pd.notna(ttm_rev) and ttm_rev > 0
                    ) else np.nan
                else:
                    tail4 = series.iloc[-4:]
                    val = float(tail4.sum()) if tail4.notna().all() else np.nan
                    if name == "Free Cash Flow (FCF)":
                        ttm_fcf = val
                    elif name == "Ingresos":
                        ttm_rev = val
                ttm_col.append(val)
            values_df["TTM"] = ttm_col

    periods_per_year = 4.0 if frequency == "quarterly" else 1.0
    fcf_cagr = compute_fcf_cagr(fcf.values, periods_per_year=periods_per_year)

    valid_fcf = fcf.dropna()
    latest_fcf = float(valid_fcf.iloc[-1]) if not valid_fcf.empty else None
    prev_fcf = float(valid_fcf.iloc[-2]) if len(valid_fcf) >= 2 else None
    fcf_trend_positive = (
        (latest_fcf is not None and latest_fcf > 0 and (prev_fcf is None or latest_fcf >= prev_fcf * 0.95))
    )
    valid_margin = fcf_margin.dropna()
    latest_margin = float(valid_margin.iloc[-1]) if not valid_margin.empty else None

    return {
        "frequency": frequency,
        "periods": list(values_df.columns),
        "raw_periods": labels,
        "values_df": values_df,
        "yoy_df": yoy_df,
        "qoq_df": qoq_df,
        "has_ttm": has_ttm,
        "fcf_cagr_pct": fcf_cagr,
        "latest_fcf": latest_fcf,
        "latest_fcf_margin_pct": latest_margin,
        "fcf_trend_positive": fcf_trend_positive,
    }


def analyze_cashflow(ticker, info=None):
    """Fetch and compute full annual and quarterly Cash Flow analysis for a ticker."""
    raw = fetch_cashflow_statements_raw(ticker, info=info)
    if not raw.get("available"):
        return {
            "available": False,
            "reason": raw.get("reason", "empty"),
            "currency": raw.get("currency", "USD"),
            "symbol": raw.get("symbol", "$"),
            "annual": None,
            "quarterly": None,
        }

    annual = build_cashflow_table(
        raw.get("annual_cf"), raw.get("annual_inc"), frequency="annual"
    )
    quarterly = build_cashflow_table(
        raw.get("quarterly_cf"), raw.get("quarterly_inc"), frequency="quarterly"
    )
    if annual is None and quarterly is None:
        return {
            "available": False,
            "reason": "empty",
            "currency": raw.get("currency", "USD"),
            "symbol": raw.get("symbol", "$"),
            "annual": None,
            "quarterly": None,
        }

    return {
        "available": True,
        "reason": "ok",
        "currency": raw.get("currency", "USD"),
        "symbol": raw.get("symbol", "$"),
        "annual": annual,
        "quarterly": quarterly,
    }