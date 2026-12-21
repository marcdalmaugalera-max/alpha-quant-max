import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
import streamlit as st
from config import CONFIG


FAVORITE_CATEGORIES = ["Core", "Dividendos", "Growth", "Value", "Seguimiento"]
VALID_ASSET_TYPES = {"stock", "etf", "fund", "other"}

_LAST_FAVORITES_WARNING = None


def _key(name):
    return f"_session_{name}"


def get(name, default=None):
    default = default or {}
    if _key(name) not in st.session_state:
        st.session_state[_key(name)] = dict(default)
    return st.session_state[_key(name)]


def set(name, data):
    st.session_state[_key(name)] = data


def delete(name):
    if _key(name) in st.session_state:
        del st.session_state[_key(name)]


def export_portfolio(portfolio):
    return json.dumps(portfolio, indent=2, ensure_ascii=False)


def export_watchlist(watchlist):
    return json.dumps(watchlist, indent=2, ensure_ascii=False)


# ---------- PERSISTENT FAVORITES (ATOMIC LOCAL JSON) ----------

def _resolve_fav_path(filepath=None):
    return os.path.abspath(filepath or CONFIG.FAVORITES_FILE)


def get_favorites_warning():
    """Return any recovery warning produced during the last favorites load."""
    return _LAST_FAVORITES_WARNING


def clear_favorites_warning():
    """Clear the stored recovery warning."""
    global _LAST_FAVORITES_WARNING
    _LAST_FAVORITES_WARNING = None


def normalize_asset_type(raw_type):
    val = str(raw_type or "stock").strip().lower()
    if val in ("etf",):
        return "etf"
    if val in ("fund", "mutualfund", "mutual fund", "fondo"):
        return "fund"
    if val in ("stock", "equity", "acción", "accion"):
        return "stock"
    return val if val in VALID_ASSET_TYPES else "other"


def _normalize_record(item):
    if not isinstance(item, dict):
        return None
    ticker = str(item.get("ticker", "")).strip().upper()
    if not ticker:
        return None
    ref_price = item.get("reference_price")
    try:
        ref_price = (
            round(float(ref_price), 4)
            if ref_price is not None and ref_price != ""
            else None
        )
    except (TypeError, ValueError):
        ref_price = None
    added_at = item.get("added_at") or datetime.now(timezone.utc).isoformat()
    return {
        "ticker": ticker,
        "name": str(item.get("name") or ticker).strip(),
        "asset_type": normalize_asset_type(item.get("asset_type")),
        "category": str(item.get("category") or "Seguimiento").strip() or "Seguimiento",
        "note": str(item.get("note") or "").strip(),
        "reference_price": ref_price,
        "added_at": str(added_at),
    }


def _atomic_write_json(path, payload):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".fav_", suffix=".tmp", dir=parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def load_favorites(filepath=None):
    """Load persisted favorites from local JSON, recovering cleanly if missing or corrupt."""
    global _LAST_FAVORITES_WARNING
    path = _resolve_fav_path(filepath)

    if not os.path.exists(path):
        try:
            _atomic_write_json(path, [])
        except OSError:
            pass
        return []

    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict) and "favorites" in raw:
            raw = raw["favorites"]
        if not isinstance(raw, list):
            raise ValueError("El archivo de favoritos no contiene una lista JSON válida.")
        cleaned = []
        seen = {}
        for entry in raw:
            norm = _normalize_record(entry)
            if norm and norm["ticker"] not in seen:
                seen[norm["ticker"]] = True
                cleaned.append(norm)
        return cleaned
    except Exception as exc:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bak_path = f"{path}.bak.{ts}"
        try:
            shutil.copy2(path, bak_path)
        except OSError:
            bak_path = None
        try:
            _atomic_write_json(path, [])
        except OSError:
            pass
        _LAST_FAVORITES_WARNING = (
            f"Archivo de favoritos corrupto ({exc}). Se restauró limpio"
            + (f" y se guardó respaldo en {os.path.basename(bak_path)}." if bak_path else ".")
        )
        return []


def save_favorites(items, filepath=None):
    """Deduplicate and atomically persist the favorites list."""
    path = _resolve_fav_path(filepath)
    deduped = []
    seen = {}
    for entry in items or []:
        norm = _normalize_record(entry)
        if norm and norm["ticker"] not in seen:
            seen[norm["ticker"]] = True
            deduped.append(norm)
    _atomic_write_json(path, deduped)
    return deduped


def is_favorite(ticker, filepath=None):
    tk = str(ticker or "").strip().upper()
    if not tk:
        return False
    return any(item["ticker"] == tk for item in load_favorites(filepath=filepath))


def add_favorite(
    ticker,
    name="",
    asset_type="stock",
    category="Seguimiento",
    note="",
    reference_price=None,
    filepath=None,
):
    """Add a favorite if absent (no duplicates). Returns (items, added_bool)."""
    tk = str(ticker or "").strip().upper()
    if not tk:
        return load_favorites(filepath=filepath), False
    items = load_favorites(filepath=filepath)
    if any(item["ticker"] == tk for item in items):
        return items, False
    record = _normalize_record({
        "ticker": tk,
        "name": name or tk,
        "asset_type": asset_type,
        "category": category,
        "note": note,
        "reference_price": reference_price,
        "added_at": datetime.now(timezone.utc).isoformat(),
    })
    items.append(record)
    saved = save_favorites(items, filepath=filepath)
    return saved, True


def remove_favorite(ticker, filepath=None):
    """Remove a favorite by ticker. Returns (items, removed_bool)."""
    tk = str(ticker or "").strip().upper()
    items = load_favorites(filepath=filepath)
    filtered = [item for item in items if item["ticker"] != tk]
    if len(filtered) == len(items):
        return items, False
    saved = save_favorites(filtered, filepath=filepath)
    return saved, True


def update_favorite(
    ticker,
    category=None,
    note=None,
    name=None,
    asset_type=None,
    filepath=None,
):
    """Update editable fields on an existing favorite. Returns (items, updated_bool)."""
    tk = str(ticker or "").strip().upper()
    items = load_favorites(filepath=filepath)
    updated = False
    for item in items:
        if item["ticker"] == tk:
            if category is not None:
                item["category"] = str(category).strip() or "Seguimiento"
            if note is not None:
                item["note"] = str(note).strip()
            if name is not None and str(name).strip():
                item["name"] = str(name).strip()
            if asset_type is not None:
                item["asset_type"] = normalize_asset_type(asset_type)
            updated = True
            break
    if updated:
        items = save_favorites(items, filepath=filepath)
    return items, updated


def export_favorites_json(filepath=None):
    """Serialize persisted favorites to formatted JSON."""
    items = load_favorites(filepath=filepath)
    return json.dumps(items, indent=2, ensure_ascii=False)


def import_favorites_json(raw_json, merge=True, filepath=None):
    """Import favorites from JSON string/bytes, deduplicating by ticker."""
    if isinstance(raw_json, (bytes, bytearray)):
        raw_json = raw_json.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(raw_json)
    except Exception as exc:
        return 0, 0, f"JSON inválido: {exc}"

    if isinstance(parsed, dict) and "favorites" in parsed:
        parsed = parsed["favorites"]
    if not isinstance(parsed, list):
        return 0, 0, "El archivo importado debe ser una lista JSON de favoritos."

    incoming = []
    for entry in parsed:
        norm = _normalize_record(entry)
        if norm:
            incoming.append(norm)
    if not incoming:
        return 0, 0, "No se encontraron registros válidos en el JSON."

    existing = load_favorites(filepath=filepath) if merge else []
    by_ticker = {item["ticker"]: item for item in existing}
    added, updated = 0, 0
    for rec in incoming:
        tk = rec["ticker"]
        if tk in by_ticker:
            by_ticker[tk].update({
                "name": rec["name"] or by_ticker[tk]["name"],
                "asset_type": rec["asset_type"],
                "category": rec["category"],
                "note": rec["note"],
            })
            updated += 1
        else:
            by_ticker[tk] = rec
            added += 1

    save_favorites(list(by_ticker.values()), filepath=filepath)
    return added, updated, None


def sync_favorites_to_sentinel(favorites=None, alerts_file=None):
    """
    Hook desacoplado para sincronizar favoritos con `sentinel_alerts.py` en el futuro.
    No altera la lógica actual de `alertas_configuradas.json` salvo llamada explícita.
    """
    favs = favorites if favorites is not None else load_favorites()
    target = alerts_file or "alertas_configuradas.json"
    existing = {}
    if os.path.exists(target):
        try:
            with open(target, "r", encoding="utf-8") as fh:
                existing = json.load(fh) or {}
        except Exception:
            existing = {}
    for item in favs:
        tk = item["ticker"]
        if tk not in existing:
            existing[tk] = {
                "added": item.get("added_at", "")[:10],
                "source": "favorites",
                "category": item.get("category", "Seguimiento"),
            }
    _atomic_write_json(target, existing)
    return existing
