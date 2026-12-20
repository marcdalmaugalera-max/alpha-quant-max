import math
from dataclasses import dataclass
from typing import Optional, Dict, Any

# ==============================================================================
# 1. BASE DE CONSTANTES GRAHAM SECTORIALES (K_s = 22.5 * W_s = PER_def * PVC_def)
# ==============================================================================

PER_BASE_GRAHAM = 15.0
PVC_BASE_GRAHAM = 1.5
K_BASE_GRAHAM = PER_BASE_GRAHAM * PVC_BASE_GRAHAM  # 22.5


@dataclass(frozen=True)
class ConfigSectorGraham:
    nombre_es: str
    per_def: float
    pvc_def: float
    usa_ffo: bool = False  # True para REITs / SOCIMIs

    @property
    def w_s(self) -> float:
        """Factor de ponderación sectorial W_s."""
        return (self.per_def / PER_BASE_GRAHAM) * (self.pvc_def / PVC_BASE_GRAHAM)

    @property
    def k_s(self) -> float:
        """Constante de Graham Sectorial K_s = 22.5 * W_s = PER_def * PVC_def."""
        return round(self.per_def * self.pvc_def, 2)


TABLA_GRAHAM_SECTORIAL: Dict[str, ConfigSectorGraham] = {
    "banca_seguros": ConfigSectorGraham("Banca y Seguros", per_def=11.0, pvc_def=1.1),
    "energia_materiales": ConfigSectorGraham("Energía y Materiales", per_def=12.0, pvc_def=1.3),
    "utilities": ConfigSectorGraham("Utilities (Servicios Públicos)", per_def=14.0, pvc_def=1.4),
    "inmobiliario": ConfigSectorGraham("Inmobiliario (REITs / SOCIMIs)", per_def=15.0, pvc_def=1.5, usa_ffo=True),
    "industria": ConfigSectorGraham("Industria y Manufactura", per_def=15.0, pvc_def=1.6),
    "consumo_discrecional": ConfigSectorGraham("Consumo Discrecional", per_def=16.0, pvc_def=2.0),
    "consumo_basico": ConfigSectorGraham("Consumo Básico", per_def=17.0, pvc_def=2.2),
    "salud": ConfigSectorGraham("Salud y Farmacéutica", per_def=18.0, pvc_def=2.5),
    "comunicacion": ConfigSectorGraham("Servicios de Comunicación", per_def=18.0, pvc_def=2.8),
    "tecnologia": ConfigSectorGraham("Tecnología y Software", per_def=20.0, pvc_def=3.5),
}

# Mapeo automático desde Yahoo Finance / FMP / GICS (Inglés y Español)
ALIAS_SECTORES: Dict[str, str] = {
    # Banca y Seguros
    "financial services": "banca_seguros",
    "financials": "banca_seguros",
    "financial": "banca_seguros",
    "banca": "banca_seguros",
    "banca y seguros": "banca_seguros",
    "financiero": "banca_seguros",
    # Energía y Materiales
    "energy": "energia_materiales",
    "basic materials": "energia_materiales",
    "materials": "energia_materiales",
    "energia": "energia_materiales",
    "energía": "energia_materiales",
    "materiales": "energia_materiales",
    "energia y materiales": "energia_materiales",
    "energía y materiales": "energia_materiales",
    # Utilities
    "utilities": "utilities",
    "servicios publicos": "utilities",
    "servicios públicos": "utilities",
    # Inmobiliario
    "real estate": "inmobiliario",
    "inmobiliario": "inmobiliario",
    "reit": "inmobiliario",
    "socimi": "inmobiliario",
    # Industria
    "industrials": "industria",
    "industrial": "industria",
    "industria": "industria",
    "industria y manufactura": "industria",
    # Consumo Discrecional
    "consumer cyclical": "consumo_discrecional",
    "consumer discretionary": "consumo_discrecional",
    "consumo discrecional": "consumo_discrecional",
    "consumo ciclico": "consumo_discrecional",
    "consumo cíclico": "consumo_discrecional",
    # Consumo Básico
    "consumer defensive": "consumo_basico",
    "consumer staples": "consumo_basico",
    "consumo basico": "consumo_basico",
    "consumo básico": "consumo_basico",
    # Salud
    "healthcare": "salud",
    "health care": "salud",
    "salud": "salud",
    "salud y farmaceutica": "salud",
    "salud y farmacéutica": "salud",
    # Comunicación
    "communication services": "comunicacion",
    "telecommunications": "comunicacion",
    "comunicacion": "comunicacion",
    "comunicación": "comunicacion",
    "servicios de comunicacion": "comunicacion",
    "servicios de comunicación": "comunicacion",
    # Tecnología
    "technology": "tecnologia",
    "information technology": "tecnologia",
    "tech": "tecnologia",
    "tecnologia": "tecnologia",
    "tecnología": "tecnologia",
    "tecnologia y software": "tecnologia",
    "tecnología y software": "tecnologia",
}


def obtener_config_sector(sector_raw: Optional[str]) -> ConfigSectorGraham:
    """Devuelve la configuración sectorial calibrada (por defecto: Industria 24.0)."""
    if not sector_raw:
        return TABLA_GRAHAM_SECTORIAL["industria"]
    clave = ALIAS_SECTORES.get(sector_raw.strip().lower(), "industria")
    return TABLA_GRAHAM_SECTORIAL[clave]


# ==============================================================================
# 2. CÁLCULO DE VALORACIÓN GRAHAM SECTORIAL Y CHECKLIST BUFFETT
# ==============================================================================

def calcular_graham_sectorial(
    precio_actual: float,
    eps: float,
    bvps: float,
    sector: str,
    crecimiento_g: float = 10.0,
    yield_bono_aaa: float = 6.0,
    roe_pct: float = 0.0,
    roa_pct: float = 0.0,
    deuda_equity: float = 0.0,
    current_ratio: float = 0.0,
    beneficio_neto: float = 0.0,
    fcf: float = 0.0,
    ffo_por_accion: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Calcula el Número de Graham Sectorial, Fórmula 1974, Checklist de Buffett
    y Puntuación de Valoración (/25) usando K_s = 22.5 * W_s.
    """
    cfg = obtener_config_sector(sector)
    k_s = cfg.k_s
    w_s = round(cfg.w_s, 2)

    # En REITs / Inmobiliario, si se aporta FFO/acción se sustituye al BPA contable
    beneficio_base = ffo_por_accion if (cfg.usa_ffo and ffo_por_accion and ffo_por_accion > 0) else eps

    # 1. Número de Graham Sectorial: sqrt(K_s * BPA * VCA)
    if beneficio_base > 0 and bvps > 0:
        graham_number = math.sqrt(k_s * beneficio_base * bvps)
    else:
        graham_number = 0.0

    # 2. Coeficiente Graham actual: PER * P/VC
    if beneficio_base > 0 and bvps > 0 and precio_actual > 0:
        per_actual = precio_actual / beneficio_base
        pvc_actual = precio_actual / bvps
        coef_graham = per_actual * pvc_actual
    else:
        per_actual = 0.0
        pvc_actual = 0.0
        coef_graham = float("inf")

    # 3. Fórmula Revisada de Graham (1974): BPA * (8.5 + 2g) * 4.4 / Y
    if beneficio_base > 0 and yield_bono_aaa > 0:
        valor_intrinseco_1974 = (beneficio_base * (8.5 + 2.0 * crecimiento_g) * 4.4) / yield_bono_aaa
    else:
        valor_intrinseco_1974 = 0.0

    # 4. Márgenes de seguridad (misma convención que tu screener: (VI - Precio) / VI)
    margen_gn = ((graham_number - precio_actual) / graham_number * 100.0) if graham_number > 0 else -100.0
    margen_1974 = ((valor_intrinseco_1974 - precio_actual) / valor_intrinseco_1974 * 100.0) if valor_intrinseco_1974 > 0 else -100.0

    # Margen compuesto (60% flujo/crecimiento 1974 + 40% suelo patrimonial sectorial K_s)
    # Evita castigar falsamente a negocios asset-light con ROE > 40%
    if graham_number > 0 and valor_intrinseco_1974 > 0:
        valor_razonable_compuesto = 0.60 * valor_intrinseco_1974 + 0.40 * graham_number
        margen_compuesto = ((valor_razonable_compuesto - precio_actual) / valor_razonable_compuesto) * 100.0
    else:
        valor_razonable_compuesto = max(graham_number, valor_intrinseco_1974)
        margen_compuesto = max(margen_gn, margen_1974)

    # 5. Checklist Clásico de Buffett (10 criterios calibrados por sector)
    criterios = {
        "ROE > 15%": roe_pct > 15.0,
        "ROA > 10%": roa_pct > 10.0,
        "Deuda/Equity < 0.5": deuda_equity < 0.5,
        "Liquidez Graham (Current Ratio >= 1.5x)": current_ratio >= 1.5,
        "Beneficio neto positivo": beneficio_neto > 0,
        "FCF positivo": fcf > 0,
        f"Coeficiente Graham (PER x P/B <= {k_s:.1f})": coef_graham <= k_s,
        "Precio < Valor Intrínseco Graham (1974)": precio_actual < valor_intrinseco_1974,
        f"Precio < Graham Number Sectorial ({k_s:.1f})": precio_actual < graham_number,
        "Margen seguridad Graham > 25%": max(margen_gn, margen_compuesto) > 25.0,
    }
    criterios_superados = sum(1 for ok in criterios.values() if ok)

    # 6. Puntuación del bloque Valoración (sobre 25 puntos)
    puntos_valoracion = 0
    if coef_graham <= k_s:
        puntos_valoracion += 7
    elif coef_graham <= k_s * 1.5:
        puntos_valoracion += 4
    elif coef_graham <= k_s * 2.5:
        puntos_valoracion += 2

    if margen_1974 >= 25.0:
        puntos_valoracion += 8
    elif margen_1974 > 0:
        puntos_valoracion += 5

    if 0 < per_actual <= cfg.per_def:
        puntos_valoracion += 5
    elif 0 < per_actual <= cfg.per_def * 1.35:
        puntos_valoracion += 3

    if margen_gn >= 0:
        puntos_valoracion += 5
    elif margen_gn >= -60.0:
        puntos_valoracion += 2

    return {
        "sector_normalizado": cfg.nombre_es,
        "per_def_sector": cfg.per_def,
        "pvc_def_sector": cfg.pvc_def,
        "factor_w_s": w_s,
        "constante_k_s": k_s,
        "graham_number": round(graham_number, 2),
        "valor_intrinseco_1974": round(valor_intrinseco_1974, 2),
        "valor_razonable_compuesto": round(valor_razonable_compuesto, 2),
        "coeficiente_graham": round(coef_graham, 1),
        "margen_graham_number_pct": round(margen_gn, 1),
        "margen_1974_pct": round(margen_1974, 1),
        "margen_compuesto_pct": round(margen_compuesto, 1),
        "criterios_superados": f"{criterios_superados} / {len(criterios)}",
        "checklist": criterios,
        "puntos_valoracion": f"{min(puntos_valoracion, 25)}/25",
    }


# ==============================================================================
# 3. VERIFICACIÓN CON TUS DOS CASOS (EJEMPLO SALUD + NVIDIA)
# ==============================================================================
if __name__ == "__main__":
    # Caso A: Ejemplo Salud de tu metodología (BPA = 4 €, VCA = 15 €, Precio = 52 €)
    res_salud = calcular_graham_sectorial(
        precio_actual=52.0,
        eps=4.0,
        bvps=15.0,
        sector="Salud y Farmacéutica",
    )
    print(f"[SALUD] K_s={res_salud['constante_k_s']} | Graham Number = {res_salud['graham_number']} € (esperado: 51.96 €)")

    # Caso B: Nvidia con los datos de tu screener (Precio = $130.87, EPS*BVPS = 103.00)
    res_nvda = calcular_graham_sectorial(
        precio_actual=130.87,
        eps=9.307,
        bvps=11.067,
        sector="Technology",
        crecimiento_g=15.0,
        yield_bono_aaa=6.0,
        roe_pct=117.4,
        roa_pct=56.0,
        deuda_equity=0.14,
        current_ratio=4.08,
        beneficio_neto=226.3e9,
        fcf=99.2e9,
    )
    print(f"[NVDA]  Sector={res_nvda['sector_normalizado']} | W_s={res_nvda['factor_w_s']} | K_s={res_nvda['constante_k_s']}")
    print(f"        Graham Number Sectorial: ${res_nvda['graham_number']} (Margen: {res_nvda['margen_graham_number_pct']}%)")
    print(f"        Valor Intrínseco 1974:   ${res_nvda['valor_intrinseco_1974']} (Margen: {res_nvda['margen_1974_pct']}%)")
    print(f"        Checklist: {res_nvda['criterios_superados']} | Valoración: {res_nvda['puntos_valoracion']}")