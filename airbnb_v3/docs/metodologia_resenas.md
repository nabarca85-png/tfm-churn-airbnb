# Metodología de las variables de reseñas (caso airbnb_v3)

Documento de respaldo para la defensa del TFM. Describe de dónde salen las reseñas individuales, cómo se asignan a cada anfitrión, cómo se evita la fuga de información, cómo se define cada variable, qué se verificó y cuáles son las limitaciones.

**Dónde está en el código**
- Extracción: `notebooks/00_datos.ipynb`, sección 2.
- Cálculo: `notebooks/airbnb_v3_lib.py`, función `variables_resenas`.
- Uso: `02_features` (bloque "reseñas") y paso 4 de `master_completo_v3`.
- Chequeos: sección 4.1 de `master_completo_v3`.

---

## 1. Fuentes y cobertura

| Archivo | Uso | Reseñas | Rango de fechas | Corte al que alimenta |
|---|---|---|---|---|
| `Desktop/Nueva carpeta (2)/2025-12-29/reviews.csv` | Modelo principal | 1.026.047 | 19-05-2010 a 31-12-2025 | c0 = 05-01-2026 |
| `Desktop/Nueva carpeta (2)/2026-03-30/reviews.csv` | Solo validación fuera de tiempo | 1.109.541 | 19-05-2010 a 06-04-2026 | c1 = 06-04-2026 |

- No hay `reviews.csv` para 2026-09-23. Tampoco hace falta: la etiqueta no usa reseñas individuales.
- El de 2025-09-27 **no se usa**, por decisión del proyecto (solo los 4 snapshots limpios).
- Cada `reviews.csv` es acumulativo: trae todas las reseñas históricas de los anuncios publicados en esa foto.

**Extracción.** Con DuckDB se lee cada CSV y se guarda una fila por reseña con `listing_id`, `id`, `date` y `reviewer_id`, más dos datos derivados del comentario: `largo` (caracteres) y `negativa` (sí/no, ver §4). **No se guarda el texto.** Salida: `data/interim/reviews_<fecha>.parquet`.

## 2. Unión reseña → anuncio → anfitrión

Cada reseña se asigna al **anfitrión dueño del anuncio en la foto del corte** (`host_id` del `listings_limpio` de esa fecha).

*Justificación:* es lo que se sabía ese día. Si un anuncio cambia de dueño después, su historial queda con quien lo tenía en el corte, no con el dueño futuro.

## 3. Regla anti-fuga

1. **Fecha de corte real:** c0 es el **máximo `last_scraped`** de la foto, no el nombre de la carpeta. Para 2025-12-29, c0 = 05-01-2026.
2. **Solo reseñas con `date ≤ c0`.** En la práctica el archivo de 2025-12-29 termina el 31-12-2025, así que no hay ninguna posterior a c0. Verificado: 0 reseñas.
3. **Cada corte usa su propio archivo:** enero con el de 2025-12-29 y abril con el de 2026-03-30. Nunca se mira un archivo publicado después del corte.
4. **La etiqueta no usa `reviews.csv`.** "Salió" sale de la presencia del anfitrión en la última foto. "Silencioso" sale de que ningún anuncio suyo tenga `last_review > c0` en las fotos posteriores. Las variables usan solo lo que pasó **hasta** c0 y la etiqueta solo lo que pasó **después**, así que no hay superposición temporal.

## 4. Variables (ventana: los 365 días previos a c0)

Notación: para un anfitrión, *n₁₂* = reseñas en los últimos 365 días; *h₁* = reseñas de los últimos 182 días; *h₂* = reseñas entre 182 y 365 días atrás.

| Variable | Fórmula | Qué mide | Por qué |
|---|---|---|---|
| `tendencia_6m` | (h₁ − h₂) / (h₁ + h₂ + 1) | Si la actividad sube (+1) o cae (−1) | Un anfitrión que se apaga suele venir en caída. El +1 evita dividir por 0 y suaviza los casos con pocas reseñas |
| `gap_medio_dias` | Promedio de días entre reseñas consecutivas en la ventana | Ritmo habitual del anfitrión | Sin esto, 60 días sin reseñas significan lo mismo para todos. Con esto, se compara cada uno con su propio ritmo |
| `atraso_relativo` | (días desde la última reseña) / máx(gap_medio_dias, 1) | Cuántas veces su ritmo habitual lleva sin reseñas | Normaliza la recencia por anfitrión. Un valor de 5 indica una pausa anormalmente larga |
| `pct_negativas_12m` | Reseñas con queja / n₁₂ | Proporción de reseñas con alguna queja | Huéspedes insatisfechos pueden anticipar el abandono |
| `largo_medio_12m` | Promedio de caracteres de los comentarios | Qué tan detalladas son las reseñas | Aproxima el compromiso de los huéspedes (comentarios largos suelen ser más elogiosos o más críticos) |
| `diversidad_huespedes` | Huéspedes distintos / n₁₂ | Cerca de 1: casi nadie repite | Clientela recurrente es una base estable |

- **Quedan sin valor (NaN)** `gap_medio_dias` y `atraso_relativo` si el anfitrión tuvo menos de 2 reseñas en la ventana; las demás, si tuvo 0. El modelo imputa la mediana y agrega una marca de "faltaba".
- **La recencia (`dias_ultima`) no sale de este archivo**, sino de `last_review` de la foto limpia. Los dos coinciden al 100 % (ver §5).

**Detección de quejas (`negativa`).** Un comentario se marca como queja si, en minúsculas, contiene alguna de estas expresiones:
`sucio, sucia, suciedad, dirty, filthy, cucaracha, cockroach, ruido, noisy, noise, no funciona, not working, broken, roto, rota, terrible, horrible, pésim/pesim, decepci, disappoint, no recomiendo, not recommend, estafa, scam, mal olor, smell, humedad, mold, moho`
(español, inglés y portugués). Es un léxico, no un modelo de sentimiento. Su precisión se midió con una muestra revisada a mano (§5).

## 5. Verificaciones (sección 4.1 de master_completo_v3)

| Chequeo | Resultado |
|---|---|
| Reseñas con fecha > c0 | **0** |
| Reseñas con fecha posterior al `last_scraped` de su anuncio | **0** |
| Ids de reseña duplicados / fechas nulas | 0 / 0 |
| Reseñas cuyo anuncio está en la foto del corte | **100 %**: el archivo trae solo anuncios publicados en esa foto |
| Conteo de reseñas por anuncio: CSV vs `number_of_reviews` de la foto | **Coincide en el 100 %** de los 27.015 anuncios (1.026.047 en ambos) |
| Última reseña por anuncio: CSV vs `last_review` de la foto | **Coincide en el 100 %** de los 23.968 anuncios con reseñas |
| Reseñas de los últimos 12 meses: CSV vs `number_of_reviews_ltm` | 82 % idénticas y 97 % a ±1. La diferencia es que Airbnb cuenta desde su fecha de captura (30–31/12) y nosotros desde c0 (05/01) |
| Anfitriones de la población con reseñas en el CSV | 100 % (10.473) |
| Activos al corte sin `gap_medio_dias` (menos de 2 reseñas en 12 m) | 8,7 % |

**Precisión del léxico de quejas.** Muestra aleatoria (semilla 42) de reseñas de los últimos 12 meses, revisada a mano. Archivo: `docs/muestra_quejas_revisada.csv`.

| | Muestra | Con queja real | Lectura |
|---|---|---|---|
| Marcadas como queja | 100 | 80 | **Precisión ≈ 80 %** (IC 95 % aprox. 71–87 %) |
| No marcadas | 60 | 2 | ≈ 3 % son quejas no detectadas |

- Tasa de marcadas: 4,4 % de las reseñas de los últimos 12 meses.
- Con esos números, el léxico detecta aproximadamente **la mitad de las quejas** (recall ≈ 50 %, con mucha incertidumbre por el tamaño de la muestra).
- **Causa principal de los falsos positivos (16 de 20): negaciones con "ruido"**, como "sin ruido", "aislado del ruido" o "noise-free". Hay además casos sueltos: "smell good", "no había olor a humedad" y "rota" dentro de "rotation".

## 6. Limitaciones

1. **Léxico de quejas simple.** Precisión ≈ 80 % y recall ≈ 50 %, y no entiende negaciones. Por eso `pct_negativas_12m` es una señal ruidosa. En el modelo su peso es bajo: ~1,5 % de la importancia SHAP en `07` e importancia ~0 en el Random Forest del master v2/v3. Una mejora posible es un modelo de sentimiento multilingüe.
2. **Historial incompleto de anuncios dados de baja.** El `reviews.csv` solo trae anuncios publicados en esa foto. Si un anfitrión tuvo antes otro anuncio que ya no está publicado, esas reseñas no se ven. Afecta igual a `hist_pre` (que sale de la foto), así que es coherente entre fuentes, pero subestima el historial de algunos anfitriones.
3. **Hueco del 31-12 al 05-01.** La captura terminó el 30–31/12 y c0 es el 05/01 (unos pocos anuncios se capturaron ese día). Las reseñas de esos días no entran en las variables (no se veían) ni en la etiqueta (que solo cuenta fechas > c0). El efecto es marginal y conservador: no introduce fuga.
4. **Recencia y "silencioso" están ligadas por construcción.** Quien lleva mucho sin reseñas tiene más probabilidad de seguir sin reseñas. **No es fuga**, porque las variables usan fechas ≤ c0 y la etiqueta fechas > c0, pero explica por qué la recencia es la variable más fuerte. Por eso el modelo siempre se compara contra la regla "días desde la última reseña": ROC 0,750 contra 0,812 del Random Forest.
5. **Asignación al dueño en el corte.** Si un anuncio cambió de dueño antes del corte, sus reseñas anteriores quedan con el dueño actual. Es una limitación menor: solo 1.569 anuncios cambiaron de dueño en algún momento entre las 4 fotos.
6. **Reseña ≠ estadía.** No todos los huéspedes dejan reseña, así que las variables miden actividad *observada*, que es una aproximación a la ocupación real.
