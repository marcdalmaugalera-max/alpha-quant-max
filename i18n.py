TRANSLATIONS = {
    "app_title": {"es": "Alpha Quant MAX: Autonomous Singularity",
                  "en": "Alpha Quant MAX: Autonomous Singularity"},
    "nav_individual": {"es": "Análisis Individual", "en": "Single Analysis"},
    "nav_scanner": {"es": "Escáner Institucional", "en": "Institutional Scanner"},
    "nav_etf": {"es": "ETF & Fondos", "en": "ETFs & Funds"},
    "nav_compare": {"es": "Comparador", "en": "Comparator"},
    "nav_portfolio": {"es": "Cartera Virtual", "en": "Virtual Portfolio"},
    "nav_favorites": {"es": "Favoritos", "en": "Favorites"},
    "nav_alerts": {"es": "Alertas Diarias", "en": "Daily Alerts"},
    "btn_refresh": {"es": "Refrescar datos", "en": "Refresh data"},
    "disclaimer": {
        "es": "Herramienta de análisis cuantitativo. No es asesoramiento financiero. Datos vía Yahoo Finance.",
        "en": "Quantitative analysis tool. Not financial advice. Data via Yahoo Finance.",
    },
    "data_stale": {"es": "Datos con >4 días de antigüedad",
                   "en": "Data older than 4 days"},
    "btn_export": {"es": "Exportar", "en": "Export"},
    "no_data": {"es": "Sin datos disponibles", "en": "No data available"},

    # Tabs
    "tab_fundamentals": {"es": "Fundamentales", "en": "Fundamentals"},
    "tab_buffett": {"es": "🎩 Buffett", "en": "🎩 Buffett"},
    "tab_technical": {"es": "Técnico", "en": "Technical"},
    "tab_cashflow": {"es": "Evolución de Cash Flow", "en": "Cash Flow Evolution"},
    "tab_montecarlo": {"es": "Montecarlo", "en": "Monte Carlo"},
    "tab_regime_ml": {"es": "Régimen HMM & ML", "en": "HMM Regime & ML"},

    # Cash Flow
    "cf_title": {"es": "Evolución de Cash Flow", "en": "Cash Flow Evolution"},
    "cf_granularity": {"es": "Granularidad", "en": "Granularity"},
    "cf_annual": {"es": "Anual", "en": "Annual"},
    "cf_quarterly": {"es": "Trimestral", "en": "Quarterly"},
    "cf_view_mode": {"es": "Visualización", "en": "Display mode"},
    "cf_abs": {"es": "Valores absolutos", "en": "Absolute values"},
    "cf_pct": {"es": "Variación %", "en": "% Change"},
    "cf_download_csv": {"es": "Descargar CSV", "en": "Download CSV"},
    "cf_etf_notice": {
        "es": "Este activo es un ETF o fondo de inversión y no publica estado de flujo de caja corporativo.",
        "en": "This asset is an ETF or mutual fund and does not report a corporate cash flow statement.",
    },
    "cf_empty_notice": {
        "es": "No hay estados de flujo de caja disponibles para este ticker en el proveedor actual.",
        "en": "No cash flow statements are available for this ticker from the current provider.",
    },

    # Favorites
    "fav_add": {"es": "☆ Añadir a favoritos", "en": "☆ Add to favorites"},
    "fav_remove": {"es": "★ En favoritos", "en": "★ In favorites"},
    "fav_search": {"es": "Buscar por ticker o nombre", "en": "Search by ticker or name"},
    "fav_filter_type": {"es": "Tipo de activo", "en": "Asset type"},
    "fav_filter_cat": {"es": "Categoría", "en": "Category"},
    "fav_analyze": {"es": "Analizar", "en": "Analyze"},
    "fav_empty_title": {"es": "Sin favoritos guardados", "en": "No saved favorites"},
    "fav_empty_desc": {
        "es": "Guarda acciones, ETFs o fondos desde Análisis Individual o añádelos manualmente aquí.",
        "en": "Save stocks, ETFs or funds from Single Analysis or add them manually here.",
    },
    "fav_export_json": {"es": "Exportar favoritos JSON", "en": "Export favorites JSON"},
    "fav_import_json": {"es": "Importar favoritos JSON", "en": "Import favorites JSON"},

    # HMM & ML
    "rml_run_btn": {
        "es": "Ejecutar / Reentrenar análisis HMM + ML",
        "en": "Run / Retrain HMM + ML Analysis",
    },
    "rml_disclaimer": {
        "es": "Módulo experimental de estadística cuantitativa y machine learning fuera de muestra. No constituye asesoramiento financiero.",
        "en": "Experimental quantitative statistics and out-of-sample machine learning module. Not financial advice.",
    },
}


def t(key, lang="es"):
    entry = TRANSLATIONS.get(key)
    if not entry:
        return key
    return entry.get(lang, entry.get("es", key))
