# Determinantes Macroeconómicos y Topológicos del Crecimiento Económico

![Estado](https://img.shields.io/badge/Estado-Completado-brightgreen)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Econometr%C3%ADa-blueviolet)
![SHAP](https://img.shields.io/badge/SHAP-Explicabilidad-red)

Comparación empírica del desempeño explicativo y predictivo entre **modelos lineales clásicos (OLS y Efectos Fijos)**, **regresión regularizada (Elastic Net)** y **aprendizaje automático no lineal (Random Forest)** en el modelado del crecimiento del Producto Interno Bruto (PIB), integrando indicadores macroeconómicos, institucionales, demográficos y métricas topológicas de la red de comercio internacional.

> 📄 **Documento completo:** Puedes consultar el informe técnico final con el marco teórico, análisis detallado y referencias en [`Analisis/Analisis.pdf`](./Analisis/Analisis.pdf).

---

## Tabla de Contenidos
1. [Descripción del Proyecto](#descripción-del-proyecto)
2. [Estructura del Repositorio](#estructura-del-repositorio)
3. [Metodología y Pipeline](#metodología-y-pipeline)
4. [Resultados Principales](#resultados-principales)
5. [Interpretabilidad (SHAP)](#interpretabilidad-shap)
6. [Requisitos e Instalación](#requisitos-e-instalación)
7. [Autor](#autor)

---

## Descripción del Proyecto

El modelado del crecimiento del PIB suele enfrentarse a colinealidad severa entre indicadores macroeconómicos, heterocedasticidad estructural, observaciones atípicas derivadas de crisis extremas y relaciones no lineales. Este proyecto somete a prueba los supuestos del modelo lineal clásico sobre un panel internacional desbalanceado de **2,802 observaciones país-año** y evalúa si la regularización o los ensambles de árboles ofrecen mayor capacidad de generalización fuera de muestra, así como el aporte real de las métricas topológicas agregadas de la red de comercio internacional.

---

## Estructura del Repositorio

```text
MOD_PREDICTIVO/
├── Analisis/
│   ├── Analisis.pdf                              # Artículo/informe final compilado
│   ├── Analisis.tex                              # Código fuente en LaTeX
│   └── referencias.bib                           # Bibliografía del proyecto
├── Data_bases/
│   ├── Panel_desbalanceado.csv                   # Panel original (2,802 obs. x 32 predictores)
│   ├── Panel_preprocesado.csv                    # Panel depurado, estandarizado e imputado (28 predictores)
│   ├── parametros_ols.csv                        # Coeficientes, errores clusterizados e IC 95% (OLS)
│   ├── observaciones_influyentes_cook.csv        # Registro de observaciones con D_Cook > 4/n
│   ├── parametros_elastic_net.csv                # Coeficientes y variables seleccionadas (Elastic Net)
│   └── importancias_rf.csv                       # Importancia de variables basada en MSE (Random Forest)
├── Graficos/
│   ├── comparacion_metricas_paper.png            # Comparativa de 4 funciones de pérdida (versión informe)
│   ├── comparacion_metricas.png                  # Comparativa general de métricas
│   ├── importancia_random_forest.png             # Importancia de variables (Random Forest)
│   ├── shap_ols.png                              # Explicabilidad SHAP (OLS)
│   ├── shap_elastic_net.png                      # Explicabilidad SHAP (Elastic Net)
│   └── shap_random_forest.png                    # Explicabilidad SHAP (Random Forest)
├── Preprocesamiento/
│   └── Data_prep.ipynb                           # Limpieza, colinealidad, escalamiento e imputación
├── Modelo/
│   └── Modelo.ipynb                              # Estimaciones, diagnósticos, ML y análisis SHAP
└── README.md
```

---

## Metodología y Pipeline

1. **Preprocesamiento Estadístico (`Preprocesamiento/Data_prep.ipynb`):**
   - **Filtrado iterativo de colinealidad extrema ($\vert{}r\vert{} > 0.90$):** Se redujo el conjunto inicial de 32 a **28 predictores**, eliminando `pagerank_export`, `fuerza_entrada`, `control_corrupcion` y `calidad_regulatoria`.
   - **Verificación de varianza casi nula (NZV):** 0 variables eliminadas (`freq_ratio` máximo de 51.50 < 100).
   - **Estandarización e Imputación:** Escalamiento con `StandardScaler` e imputación `KNNImputer` ($k = 5$) sobre 1,863 celdas faltantes (2.37% del panel), dejando la base sin valores ausentes.

2. **Inferencia y Diagnósticos Econométricos (`Modelo/Modelo.ipynb`):**
   - Estimación **OLS con errores estándar agrupados (clusterizados) por país** (`iso3`).
   - Pruebas formales: Multicolinealidad (**VIF**), Puntos Influyentes (**Distancia de Cook**, umbral $4/n = 0.0018$), Heterocedasticidad (**Breusch-Pagan** y **White**), Significancia conjunta de variables de red (**Test de Wald**) y Forma Funcional (**Ramsey RESET**).
   - Comparación de 5 especificaciones anidadas (**M1–M5**) evaluadas mediante $R^2$, $R^2_{adj}$, **AIC** y **BIC**.

3. **Aprendizaje Automático y Validación Robusta (`Modelo/Modelo.ipynb`):**
   - **Elastic Net:** Calibrado dentro de un `Pipeline` con reescalamiento interno mediante validación cruzada de 10 pliegues.
   - **Random Forest:** Optimizado por `GridSearchCV` (5 pliegues) minimizando el MSE.
   - **Evaluación fuera de muestra:** Comparación sobre partición fija 80/20 y esquema repetido de **20 particiones aleatorias (`ShuffleSplit` 80/20)** usando cuatro funciones de pérdida: **Huber Loss** ($\delta = 1.0$), **MAE**, **RMSE** y **SMAPE**.

---

## Resultados Principales

### 1. Diagnósticos Econométricos (OLS)
Los diagnósticos confirman la inadecuación del modelo lineal clásico sobre el panel global:
- **Heterocedasticidad severa:** Breusch-Pagan ($p = 1.26 \times 10^{-31}$) y White ($p = 6.29 \times 10^{-185}$).
- **Multicolinealidad persistente:** $VIF_{\max} = 13.96$ (`pagerank_import`).
- **Alta sensibilidad a outliers:** 84 observaciones influyentes (3.75% de entrenamiento), encabezadas por **Venezuela 2019** ($D_{\text{Cook}} = 72.19$).
- **No linealidad:** El test **Ramsey RESET** rechaza la forma funcional lineal ($F = 7.7436, \; p = 0.0004$).
- **Variables de red agregadas:** Sin significancia lineal conjunta (**Test de Wald** $= 2.1126, \; p = 0.5494$).

### 2. Especificaciones Lineales Anidadas (M1–M5, $N = 2802$)

| Especificación | Parámetros ($k$) | $R^2$ | $R^2_{adj}$ | AIC | BIC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M1:** Solo AR ($t-1, t-2$) | 3 | 0.0355 | 0.0348 | 7855.69 | 7873.50 |
| **M2:** Macro e Institucional sin Red | 26 | 0.1029 | 0.0948 | 7698.66 | 7853.05 |
| **M3:** Completo (Pooled OLS) | 29 | 0.1035 | 0.0945 | 7702.72 | 7874.93 |
| **M4:** Efectos Fijos de Año | 42 | 0.2416 | 0.2304 | 7259.89 | **7509.29** |
| **M5:** Efectos Fijos de País + Año | 230 | **0.3891** | **0.3347** | **7030.17** | 8395.93 |

### 3. Desempeño Predictivo Fuera de Muestra

| Modelo | $R^2_{\text{Test}}$ (80/20) | Huber Loss (20 splits) | MAE (20 splits) | RMSE (20 splits) | SMAPE (20 splits) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OLS (Regresión Lineal)** | -3.8758 | $0.3549 \pm 0.1961$ | $0.6263 \pm 0.1938$ | $2.9014 \pm 4.1967$ | $128.19 \pm 2.56$ |
| **Elastic Net** | -3.2088 | $0.3453 \pm 0.1868$ | $0.6127 \pm 0.1841$ | $2.7865 \pm 3.9941$ | $129.82 \pm 2.56$ |
| **Random Forest** | **0.4140** | **$0.1874 \pm 0.0237$** | **$0.4205 \pm 0.0275$** | **$0.8176 \pm 0.1254$** | **$105.40 \pm 3.52$** |

**Conclusión clave:** Mientras OLS y Elastic Net colapsan ante observaciones extremas al extrapolar sin cota, **Random Forest** domina sistemáticamente en todas las métricas, reduciendo el RMSE medio en **71.8%** y su desviación estándar de $\pm 4.20$ a $\pm 0.13$.

---

## Interpretabilidad (SHAP)

- **Random Forest (`TreeExplainer`):** Captura la dinámica cíclica y temporal, liderada por la inercia del crecimiento del PIB en $t-1$, los choques anuales (`anio`), la formación bruta de capital y la inflación del deflactor.
- **Modelos Lineales (`LinearExplainer`):** Priorizan variables de nivel estructural e institucional (servicios, calidad regulatoria, banda ancha, inflación).
- **Rol de la Red Comercial:** Ninguna de las métricas topológicas agregadas (`pagerank_import`, `fuerza_salida`, `agrupamiento`) ingresa al Top 10 SHAP, sugiriendo que el poder predictivo de la topología comercial depende de su desagregación sectorial (secciones HS) y se diluye al agregarse sobre el comercio total.

---

## Requisitos e Instalación

### Dependencias principales
- `numpy`
- `pandas`
- `matplotlib`
- `statsmodels`
- `scikit-learn`
- `shap`

### Ejecución
1. Clona el repositorio:
   ```bash
   git clone <URL-del-repositorio>
   cd MOD_PREDICTIVO
   ```
2. Instala las dependencias:
   ```bash
   pip install numpy pandas matplotlib statsmodels scikit-learn shap jupyter
   ```
3. Ejecuta los notebooks en orden:
   - Primero `Preprocesamiento/Data_prep.ipynb` para generar `Data_bases/Panel_preprocesado.csv`.
   - Luego `Modelo/Modelo.ipynb` para reproducir los modelos, métricas y gráficos.

---

## Autor

**Juan Jose Herrada**  
Universidad Nacional de Colombia — Sede Bogotá  
Diciembre de 2026