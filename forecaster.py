import numpy as np
import pandas as pd
import torch
import timesfm


def cargar_modelo(forecast_config: dict) -> timesfm.TimesFM_2p5_200M_torch:
    """
    Carga el modelo TimesFM 2.5 200M desde HuggingFace y lo compila
    con la configuración de hiperparámetros indicada.
    """
    torch.set_float32_matmul_precision("high")

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch"
    )
    model.compile(timesfm.ForecastConfig(**forecast_config))
    return model


def forecast_encadenado(
    model,
    train_series: np.ndarray,
    forecast_start: str,
    forecast_end: str,
    block_horizon: int,
    max_context: int,
) -> pd.Series:
    """
    Genera una predicción de largo plazo mediante bloques encadenados.

    El modelo tiene un límite de `block_horizon` pasos por llamada.
    Para superar ese límite, cada bloque de predicción se agrega al
    contexto y se usa como entrada del siguiente bloque (rolling forecast).

    Parámetros:
        model          : modelo TimesFM ya compilado
        train_series   : serie histórica de entrenamiento (float32)
        forecast_start : primer día hábil de la predicción (str)
        forecast_end   : último día hábil de la predicción (str)
        block_horizon  : pasos máximos por llamada al modelo
        max_context    : tamaño de la ventana de contexto

    Devuelve:
        pd.Series con índice de días hábiles y valores predichos
    """
    future_idx  = pd.bdate_range(forecast_start, forecast_end)
    target_days = len(future_idx)

    context   = train_series.tolist()
    remaining = target_days
    all_preds = []

    with torch.no_grad():
        while remaining > 0:
            horizon = min(remaining, block_horizon)
            input_segment = np.array(context[-max_context:], dtype=np.float32)
            pf, _ = model.forecast(horizon=horizon, inputs=[input_segment])
            pred_chunk = np.asarray(pf)[0]
            all_preds.extend(pred_chunk.tolist())
            context.extend(pred_chunk.tolist())
            remaining -= horizon

    return pd.Series(all_preds, index=future_idx)
