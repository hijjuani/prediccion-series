import pandas as pd
import matplotlib.pyplot as plt


def plot_forecast(
    ticker: str,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    forecast_series: pd.Series,
    df_ema: pd.DataFrame,
    ema_span: int,
) -> None:
    """
    Grafica la serie histórica, los datos de test, la predicción
    del modelo y la EMA sobre un mismo eje.
    """
    plt.figure(figsize=(14, 6))

    # Histórico de entrenamiento
    plt.plot(
        df_train["Date"], df_train["Close"],
        label="Train Data", color="black", linewidth=1.2
    )

    # Datos reales del período de test (si existen)
    if not df_test.empty:
        plt.plot(
            df_test["Date"], df_test["Close"],
            label="Test Data", color="gray", linestyle="--"
        )

    # Predicción TimesFM
    plt.plot(
        forecast_series.index, forecast_series.values,
        label="Predicción TimesFM 2025", color="tab:orange"
    )

    # EMA
    plt.plot(
        df_ema["Date"], df_ema[f"EMA{ema_span}"],
        label=f"EMA {ema_span}", color="blue", linewidth=1
    )

    # Línea y sombreado del inicio de predicción
    pred_start = pd.Timestamp("2025-01-01")
    plt.axvline(pred_start, color="red", linestyle="--", linewidth=0.6, label="Inicio Predicción")
    plt.axvspan(pred_start, forecast_series.index[-1], color="red", alpha=0.05)

    plt.title(f"Predicción 2025 – {ticker} con TimesFM")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
