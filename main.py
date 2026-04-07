from config import (
    TICKER, TRAIN_START, TRAIN_END, TEST_START,
    FORECAST_START, FORECAST_END, BLOCK_HORIZON, MAX_CONTEXT,
    FORECAST_CONFIG, EMA_SPAN,
)
from data_loader import descargar_datos, descargar_serie_completa
from forecaster import cargar_modelo, forecast_encadenado
from visualization import plot_forecast


def main():
    # 1. Datos
    print(f"📡 Descargando datos de {TICKER}...")
    df_train, df_test, train_series = descargar_datos(
        TICKER, TRAIN_START, TRAIN_END, TEST_START
    )
    df_ema = descargar_serie_completa(TICKER, TRAIN_START, "2025-12-31", EMA_SPAN)
    print(f"   Train: {len(df_train)} filas | Test: {len(df_test)} filas")

    # 2. Modelo
    print("\n🤖 Cargando TimesFM...")
    model = cargar_modelo(FORECAST_CONFIG)

    # 3. Forecast encadenado
    print(f"\n🔮 Generando predicción ({FORECAST_START} → {FORECAST_END})...")
    forecast_series = forecast_encadenado(
        model, train_series,
        FORECAST_START, FORECAST_END,
        BLOCK_HORIZON, MAX_CONTEXT,
    )
    print(f"   {len(forecast_series)} días hábiles predichos.")

    # 4. Visualización
    plot_forecast(TICKER, df_train, df_test, forecast_series, df_ema, EMA_SPAN)


if __name__ == "__main__":
    main()
