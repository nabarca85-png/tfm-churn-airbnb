# airbnb_v3 · Churn de hosts Airbnb Buenos Aires con los 4 snapshots limpios

Misma lógica que `airbnb_ba` (corte único, horizonte ~9 meses, churn = salió o silencioso, alerta temprana,
selección por AUC + redundancia, bloques, holdout 25 %, logística/RF/HGB, bootstrap, baselines, Platt),
pero con los snapshots limpios de `Desktop/datasets/data/interim/<fecha>/listings_limpio.parquet`.
`airbnb_ba` no se tocó.

## Orden de ejecución
| Notebook | Sale |
|---|---|
| 00_datos | data/interim/listings_all.parquet (~70 MB; **correr primero**, no se copió por tamaño) y reviews_<fecha>.parquet |
| 01_eda | data/interim/hosts_label.parquet |
| 02_features | data/processed/hosts_features.parquet, variables.json (incluye columna `conjunto` train/holdout) |
| 03_modelo | models/modelo.joblib, data/processed/hosts_scores.parquet, metricas_holdout.csv, modelo_elegido.json |
| 04_validacion_temporal | data/processed/metricas_fuera_de_tiempo.csv |
| 05_baseline | data/processed/baselines_holdout.csv, models/calibracion.json |
| 06_experimentos | data/processed/experimentos.csv (comparación de mejoras, ~20 min) |
| 07_interpretabilidad | reports/figuras/*.png (SHAP, perfiles), perfiles_churn.csv, perfiles_barrio.csv, niveles_riesgo.csv; requiere `pip install shap` |
| **master_completo_v2** | Versión simple para el tribunal: 10 pasos, Random Forest con las 20 variables finales, código mínimo. Solo necesita los snapshots limpios y `data/interim/reviews_*.parquet` (~3 min) |
| **master_completo_v4** | Igual que v3 pero con el modelo final de **14 variables** (sin las 6 de reseñas, que no aportan: paso 9b). RF alerta: ROC 0,811, PR-AUC 0,574, lift 3,29; abril ROC 0,860, PR-AUC 0,665, lift 3,29. **Versión final.** Paso 6b: eliminación hacia atrás desde 48 candidatas (solo train, CV 3) |
| **master_completo_v3** | Igual que v2 más un paso 5 de EDA: reparto del churn, boxplots por grupo, correlación con el churn y matriz de correlaciones. Incluye la sección 4.1 con la metodología de reseñas y sus chequeos |
| **master_completo** | Los 8 anteriores en un solo notebook, de punta a punta (~45 min) |

`notebooks/airbnb_v3_lib.py`: población, etiqueta y variables (incluidas las de reseñas). `notebooks/airbnb_v3_modelo.py`: el pipeline de selección y modelado que usa 06 para comparar variantes con el mismo procedimiento.
Los notebooks ya vienen ejecutados (salidas visibles). Se ejecutaron con pandas 3.0 y scikit-learn 1.10:
si tu versión es distinta, `modelo.joblib` puede no cargar; volvé a correr 03.

## Diseño
- Corte S0 = carpeta 2025-12-29, **c0 = máx. last_scraped = 2026-01-05**. Final SF = carpeta 2026-09-23 (real 2026-09-27). Horizonte 265 días.
- Las fechas reales salen de `last_scraped`, no del nombre de la carpeta.

## Supuestos / adaptaciones
1. Sin tabla de reseñas: "silencioso" = sigue en SF y ningún anuncio suyo en snapshots posteriores tiene `last_review > c0`.
2. Dinámica desde agregados: `dias_ultima` (c0 − última last_review), `tendencia` = (12·l30d − ltm)/(ltm+1),
   `aceleracion` = log1p(ltm) − log1p(promedio anual previo), `pct_anuncios_con_resena_12m`. Se pierden
   meses_con_resenas, huespedes_unicos, diversidad_huespedes.
3. `number_of_reviews_ly` es el año calendario anterior (cambia de significado según el corte): no se usa.
4. Fricción reducida: superhost, foto, identidad, bio, ubicación, antigüedad como usuario (respuesta, aceptación,
   reserva instantánea y verificaciones vienen vacías).
5. Antigüedad = hosts_time_as_host_years·12 + months (equivale a host_since).
6. Sin precio ni ingreso (vacíos en 2025-12-29). `bathrooms_num` en lugar de `bathrooms`.
7. Nueva variable `anuncios_totales` (host_listings_count, anuncios del host en toda la plataforma).

## Correcciones respecto de airbnb_ba
- Holdout separado en 02, **antes** de la selección de variables.
- Validación fuera de tiempo (04): entrena corte 2026-01-05 → 2026-07-02, evalúa corte 2026-04-06 → 2026-09-27 (~6 meses ambos).
- Métricas separadas para salió y silencioso (PR-AUC, ROC-AUC y captura @20 %).
- Rutas consistentes: interim = intermedios, processed = tablas de modelado, models = artefactos, todo dentro de airbnb_v3.

## v2 (14-12-2026): reseñas individuales y experimentos
- Se suman los `reviews.csv` de `Desktop/Nueva carpeta (2)/2025-12-29` y `2026-03-30`, **solo para variables** (reseñas con fecha ≤ corte, asignadas al dueño del anuncio en ese snapshot). La etiqueta no cambia. No hay crudo de 2026-09-23 y el de 2025-09-27 no se usa.
- Nuevo bloque "reseñas" (12 variables) y gradient boosting ajustado en 03 (búsqueda aleatoria solo en train).
- Modelo v2 (03): gradient boosting ajustado, 10 variables. Holdout alerta: PR-AUC 0,618 (IC 0,581–0,657), ROC-AUC 0,790, lift 2,75. Fuera de tiempo: PR-AUC 0,614, ROC-AUC 0,838.
- 06_experimentos: reseñas, tuning y texto suben poco (+0,002 a +0,008 en PR-AUC, dentro del ruido). Lo que más mueve es el target sin transferencias (ROC 0,797, lift 2,88; fuera de tiempo PR-AUC 0,659, lift 3,25). Deltas y apilado de cortes no suben.

## v3 (14-12-2026): target principal sin transferencias
- Decisión del usuario: reportar ambos targets, con **sin transferencias como principal** y el anterior como comparación, comparando por lift (la tasa de churn cambia).
- `EXCLUIR_TRANSFERIDOS = True` en la celda de configuración de cada notebook (False reproduce el target anterior). Se excluyen 869 hosts con algún anuncio que sigue en SF bajo otro host_id. Población 10.473, churn 30,9 %, alerta 22,1 %.
- Modelo principal: gradient boosting ajustado, 20 variables (7 de reseñas). Holdout alerta: PR-AUC 0,564 (azar 0,221; 2,55× azar), ROC 0,804, lift 3,17, ROC total 0,859. Fuera de tiempo: PR-AUC 0,656 (2,78× azar), ROC 0,859, lift 3,21.
- Comparación (target con transferencias): `data/processed/con_transferencias/` y `data/processed/comparacion_targets.csv` (sección 4 de 05_baseline).

## 07 · Interpretabilidad (14-12-2026)
- SHAP del modelo principal sobre el holdout de alerta temprana, perfiles de abandono, niveles de riesgo (alto 10 % = 32 % de los abandonos, churn 70 %) y conclusiones de negocio.

## Metodología de reseñas (15-12-2026)

- `docs/metodologia_resenas.md`: fuentes y cobertura de reviews.csv, unión anuncio→host, regla anti-fuga (solo reseñas con fecha ≤ corte), fórmulas y justificación de las 6 variables, chequeos y limitaciones.
- `docs/muestra_quejas_revisada.csv`: 160 reseñas revisadas a mano (100 marcadas como queja, 60 no marcadas) para estimar la precisión del léxico.
- Chequeos: 0 reseñas posteriores al corte, 0 duplicadas, 100 % de las reseñas pertenecen a anuncios del snapshot, conteo y última reseña coinciden con el snapshot en el 100 % de los anuncios. Léxico de quejas: precisión 80 % (falsos positivos sobre todo por negaciones como "sin ruido"), sensibilidad estimada ~50 %.
- El modelo no cambió.

## ¿Aportan las variables de reseñas? (16-12-2026)

Sección 9b de master_completo_v3: RF con 20 variables vs 14 sin las 6 de reseñas, IC95 por bootstrap (500).
- Holdout alerta: ROC 0,812 vs 0,811; PR-AUC 0,573 vs 0,574 (dif. −0,001, IC −0,014 a +0,012); lift 3,21 vs 3,29.
- Abril (fuera de tiempo): PR-AUC 0,657 vs 0,665 (dif. −0,008, IC −0,013 a −0,003); ROC 0,859 vs 0,860.
- HGB y 5 particiones distintas: igual conclusión. Las reseñas no mejoran la predicción; la foto ya trae lo esencial (días desde la última reseña, reseñas 12 m y 30 d). El modelo no se cambió.
