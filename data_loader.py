import numpy as np
import pandas as pd
import yfinance as yf


def descargar_datos(ticker: str, train_start: str, train_end: str, test_start: str):
    """
    Descarga datos históricos desde Yahoo Finance.

    Devuelve:
        df_train      : DataFrame con columnas [Date, Close] hasta train_end
        df_test       : DataFrame con columnas [Date, Close] desde test_start
        train_series  : array float32 con los cierres de entrenamiento
    """
    asset = yf.Ticker(ticker)

    train_raw = asset.history(start=train_start, end=train_end)
    test_raw  = asset.history(start=test_start)

    df_train = train_raw.reset_index()[["Date", "Close"]]
    df_test  = test_raw.reset_index()[["Date", "Close"]]

    train_series = df_train["Close"].values.astype(np.float32)

    return df_train, df_test, train_series


def descargar_serie_completa(ticker: str, start: str, end: str, ema_span: int) -> pd.DataFrame:
    """
    Descarga la serie completa y calcula la EMA.

    Devuelve un DataFrame con columnas [Date, Close, EMA{ema_span}].
    """
    asset = yf.Ticker(ticker)
    raw   = asset.history(start=start, end=end).reset_index()[["Date", "Close"]]
    raw["Close"] = raw["Close"].values.astype(np.float32)
    raw[f"EMA{ema_span}"] = raw["Close"].ewm(span=ema_span, adjust=False).mean()
    return raw
