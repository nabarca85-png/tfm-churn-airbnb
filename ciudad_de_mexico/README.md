# Ciudad de México · validación externa del modelo de churn de Buenos Aires

Crudos de Inside Airbnb (CC BY 4.0), bajados el 14-12-2026 desde https://insideairbnb.com/get-the-data/ (show archived data):

| Carpeta raw | listings.csv.gz | reviews.csv.gz | Fecha real (máx. last_scraped) |
|---|---|---|---|
| 2025-12-29 | sí | sí (ya no hace falta con el modelo de 14 variables) | 2026-01-05 |
| 2026-03-30 | sí | no (no hace falta) | 2026-04-03 |
| 2026-06-15 | sí | no | 2026-07-06 |
| 2026-09-23 | sí | no | 2026-09-26 |

Notebook: `casos/airbnb_v3/notebooks/08_otra_ciudad.ipynb` (usa `airbnb_v3_lib.py` y `otra_ciudad_lib.py`).
Genera `data/interim/` (snapshots limpios y reseñas sin texto) y `data/processed/` (métricas, importancias, perfiles, scores).
La carpeta `data/raw/2025-12-29/_partes` quedó con archivos vacíos de la copia: se puede borrar.

Resultado con el modelo final de 14 variables (master_completo_v4), alerta temprana, 6.499 anfitriones activos: modelo de BA sin reentrenar ROC-AUC 0,804, PR-AUC 0,512 (azar 0,168), lift 3,56; calibración 17,0 % predicho vs 16,8 % real.
Reentrenado en CDMX (holdout): ROC 0,818 vs 0,817 del modelo de BA en el mismo holdout (diferencia dentro del ruido). Versión anterior (modelo de 20 variables) en `resguardo/`.
