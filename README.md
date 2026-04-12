# 🔮 Forecasting de Series Temporales con TimesFM 2.5

Pipeline de predicción bursátil usando **TimesFM 2.5**, el modelo de fundación para series temporales de Google DeepMind. Descarga datos históricos desde Yahoo Finance, genera una predicción encadenada para horizontes largos y visualiza el resultado junto con la EMA 200.

---

## 📊 ¿Qué hace este proyecto?

1. Descarga el histórico de precios de cierre de cualquier activo de Yahoo Finance.
2. Carga el modelo **TimesFM 2.5 (200M parámetros)** desde HuggingFace.
3. Genera una predicción de largo plazo usando un **loop de forecast encadenado** que supera el límite de horizonte por bloque.
4. Grafica el histórico, los datos reales del período de test, la predicción y la EMA 200.

![image alt](https://github.com/hijjuani/prediccion-series/blob/d937958acca60fef1e7796fe394a42a5fe8c8812/Example.png)

---

## 🧠 Teoría

### ¿Qué es TimesFM?

**TimesFM** (*Time Series Foundation Model*) es un modelo de fundación para series temporales desarrollado por Google DeepMind y presentado en 2024. Fue preentrenado sobre un corpus de más de 100.000 millones de puntos temporales reales y sintéticos, lo que le permite hacer **forecasting zero-shot** — predecir series que nunca vio durante el entrenamiento — con rendimiento comparable a modelos entrenados específicamente para cada dominio.

A diferencia de modelos clásicos como ARIMA o Prophet, TimesFM no requiere ajuste (*fine-tuning*) para funcionar: basta con pasarle el contexto histórico y el horizonte deseado.

### Arquitectura

TimesFM usa una arquitectura tipo **decoder-only Transformer**, similar a los LLMs, pero diseñada para datos numéricos continuos en lugar de tokens de texto. Cada "token" es un parche (*patch*) de la serie temporal. La versión usada en este proyecto es **TimesFM 2.5 con 200M de parámetros**, que incorpora mejoras en la cabeza de cuantiles y normalización de entradas respecto a la versión 1.0.

### Forecast encadenado (*chained forecasting*)

El modelo tiene un límite de **90 pasos por llamada**. Para predecir horizontes más largos (ej. ~252 días hábiles), se usa un loop donde cada bloque de predicción se agrega al contexto y sirve de entrada al siguiente bloque:

```
contexto_0 = histórico[-160:]
pred_1     = modelo(contexto_0, horizon=90)  →  días 1–90

contexto_1 = contexto_0 + pred_1
pred_2     = modelo(contexto_1[-160:], horizon=90)  →  días 91–180

contexto_2 = contexto_1 + pred_2
pred_3     = modelo(contexto_2[-160:], horizon=72)  →  días 181–252
```

El costo de este enfoque es que el error se acumula bloque a bloque. Para horizontes muy largos, la predicción converge hacia tendencias suavizadas.

### Hiperparámetros clave

| Parámetro                    | Efecto                                                                 |
|------------------------------|------------------------------------------------------------------------|
| `max_context`                | Cuántos puntos históricos recientes usa el modelo. Más contexto = más memoria de tendencia |
| `max_horizon`                | Máximo de pasos por llamada (tope del modelo: 90)                      |
| `normalize_inputs`           | Normaliza la entrada antes de pasarla al modelo, mejora estabilidad    |
| `use_continuous_quantile_head` | Interpola entre cuantiles para predicciones más suaves               |
| `infer_is_positive`          | Fuerza predicciones positivas si la serie lo es (útil para precios)    |
| `fix_quantile_crossing`      | Corrige el cruce de cuantiles en la salida probabilística              |

### EMA 200

La **Media Móvil Exponencial de 200 períodos** es un indicador técnico de tendencia de largo plazo. Se calcula con mayor ponderación sobre los puntos recientes:

```
EMA(t) = Precio(t) × k + EMA(t-1) × (1 - k)
         donde k = 2 / (200 + 1) ≈ 0.00995
```

Se incluye como referencia de tendencia estructural para comparar contra la predicción del modelo.

---

## 🗂️ Estructura del proyecto

```
timesfm-forecast/
│
├── config.py           # Todos los parámetros: ticker, fechas, hiperparámetros
├── data_loader.py      # Descarga de datos desde Yahoo Finance
├── forecaster.py       # Carga del modelo y loop de forecast encadenado
├── visualization.py    # Gráfico de la predicción
├── main.py             # Punto de entrada
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Instalación

> ⚠️ **TimesFM no está disponible en PyPI.** Debe instalarse desde su repositorio oficial de GitHub dentro de un entorno virtual.

### 1. Crear entorno virtual

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 2. Instalar TimesFM desde GitHub

```bash
git clone https://github.com/google-research/timesfm.git
cd timesfm
pip install -e ".[torch]"
cd ..
```

### 3. Instalar el resto de dependencias

```bash
pip install -r requirements.txt
```

---

## ▶️ Uso

### 1. Configurar en `config.py`

```python
TICKER         = "GGAL"          # Cualquier ticker de Yahoo Finance
TRAIN_START    = "2020-01-01"
TRAIN_END      = "2024-12-31"
FORECAST_END   = "2025-10-31"    # Hasta dónde predecir
```

### 2. Ejecutar

```bash
python main.py
```

---

## 📚 Referencias

- Das, A. et al. (2024). *A decoder-only foundation model for time-series forecasting.* Google DeepMind. [arXiv:2310.10688](https://arxiv.org/abs/2310.10688)
- [Repositorio oficial TimesFM – Google Research](https://github.com/google-research/timesfm)
- [HuggingFace – google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch)

---

## 📝 Licencia

MIT License. Libre para usar, modificar y distribuir.
