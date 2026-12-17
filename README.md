# Alerta temprana de churn de hosts de Airbnb · Buenos Aires

Trabajo Fin de Máster. Predice qué anfitriones (hosts) de Airbnb en Buenos Aires dejarán la plataforma
o quedarán inactivos en los ~9 meses siguientes, a partir de 4 fotos (snapshots) públicas de Inside Airbnb
(2025-12-29, 2026-03-30, 2026-06-29 y 2026-09-23).

## Resultado principal
Modelo final: **Random Forest con 14 variables** (sin variables de reseñas, que no aportaban).

| Evaluación | ROC-AUC | PR-AUC | Lift top 20 % |
|---|---|---|---|
| Holdout, hosts en alerta temprana | 0,811 | 0,574 | 3,29 |
| Fuera de tiempo (corte abril) | 0,860 | 0,665 | 3,29 |
| Validación externa: Ciudad de México | 0,804 | – | 3,60 |

## Estructura
| Carpeta | Contenido |
|---|---|
| `airbnb_v3/notebooks/master_completo_v4.ipynb` | **Notebook final**, de punta a punta (incluye la eliminación hacia atrás de variables, paso 6b) |
| `airbnb_v3/notebooks/00_…07_*.ipynb` | Pipeline por etapas: datos, EDA, features, modelo, validación temporal, baseline, experimentos, interpretabilidad |
| `airbnb_v3/notebooks/master_completo_v3.ipynb` | Versión anterior con 20 variables (incluye reseñas), para comparar |
| `airbnb_v3/docs/` | Metodología de reseñas |
| `airbnb_v3/reports/figuras/` | SHAP y perfiles de churn |
| `airbnb_v3/README.md` | Diseño, supuestos y bitácora de versiones |
| `ciudad_de_mexico/` | Validación externa en otra ciudad |

## Cómo reproducir
1. `pip install -r requirements.txt`
2. Descargar los snapshots de [Inside Airbnb](https://insideairbnb.com/get-the-data/) (no se suben por tamaño).
3. Ejecutar `airbnb_v3/notebooks/00_datos.ipynb` primero y luego `master_completo_v4.ipynb`.

La aplicación que usa este modelo (plataforma de alerta temprana) está en el repositorio `early-warning-system`.
