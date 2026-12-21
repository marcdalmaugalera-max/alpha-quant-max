import os


class Config:
    CACHE_INFO_TTL = 3600
    CACHE_HISTORY_TTL = 3600
    CACHE_ANALYSIS_TTL = 1800
    CACHE_FUND_TTL = 21600
    ERP = 0.055
    BETA_MIN = 0.6
    BETA_MAX = 2.5
    VOL_PENALTY_THRESHOLD = 0.60
    DIV_YIELD_MAX_REASONABLE = 0.30
    MAX_RETRIES = 2
    RETRY_BACKOFF = 0.4
    SCAN_DELAY_SECONDS = 0.15
    ENABLE_FALLBACK = False
    ALPHAVANTAGE_KEY = ""
    PERSISTENCE_BACKEND = "json"
    FAVORITES_FILE = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "favorites.json"
    )
    FEATURE_BENCHMARK_COMPARISON = True
    FEATURE_RISK_ANALYTICS = True
    FEATURE_EXPORT = True
    FEATURE_I18N = True


CONFIG = Config()