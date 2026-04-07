# ─────────────────────────────────────────────
#  Configuración del pipeline de forecasting
# ─────────────────────────────────────────────

# ── Activo ────────────────────────────────────
TICKER = "GGAL"

# ── Períodos de datos ─────────────────────────
TRAIN_START = "2020-01-01"
TRAIN_END   = "2024-12-31"
TEST_START  = "2025-01-01"

# ── Horizonte de predicción ───────────────────
FORECAST_START = "2025-01-01"
FORECAST_END   = "2025-10-31"
BLOCK_HORIZON  = 90    # máximo de pasos por llamada al modelo
MAX_CONTEXT    = 160   # ventana de contexto máxima

# ── Hiperparámetros TimesFM ───────────────────
FORECAST_CONFIG = dict(
    max_context             = MAX_CONTEXT,
    max_horizon             = BLOCK_HORIZON,
    normalize_inputs        = True,
    use_continuous_quantile_head = True,
    force_flip_invariance   = False,
    infer_is_positive       = True,
    fix_quantile_crossing   = True,
)

# ── EMA ───────────────────────────────────────
EMA_SPAN = 200
