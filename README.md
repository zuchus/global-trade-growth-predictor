# Predicción de Crecimiento Económico y Redes de Comercio

> **Estado del proyecto:** 🚧 **En proceso** — Fase de preprocesamiento completada; actualmente en desarrollo el entrenamiento de modelos, interpretabilidad mediante valores SHAP y contrastes econométricos.

## Descripción y antecedentes

Este proyecto adapta el enfoque metodológico de Silva et al. (2024) para predecir el crecimiento económico ($t+1$) a partir de un panel desbalanceado (2010–2024) que combina indicadores macroeconómicos, variables institucionales y métricas topológicas de las redes de comercio internacional.

Asimismo, este repositorio constituye la **continuación de un proyecto previo (también disponible en este perfil de GitHub)** dedicado al **análisis de redes complejas aplicado al comercio internacional de productos químicos**, ampliando ese enfoque estructural hacia la modelación predictiva y econométrica del desempeño macroeconómico agregado.

## Flujo metodológico

1. **Preprocesamiento (`Preprocesamiento.ipynb`):** Construcción del panel desbalanceado, filtrado de variables por multicolinealidad ($\vert{}r\vert{} > 0.90$) y varianza casi nula, estandarización de predictores numéricos e imputación de valores faltantes mediante `k-NN`.
2. **Modelado y evaluación (`Modelos.ipynb`):** Entrenamiento y comparación fuera de muestra entre **OLS** (con errores estándar agrupados por país), **Elastic Net** y **Random Forest**, complementado con análisis de interpretabilidad (**SHAP**), pruebas de significancia conjunta sobre las métricas de red y evaluación de efectos de interacción.

## Estructura del proyecto

```text
├── Data_bases/
│   ├── Panel_completo.csv            # Base inicial consolidada
│   ├── Panel_desbalanceado.csv       # Filtro de países por umbral de datos faltantes
│   ├── Panel_sin_colinealidad.csv    # Tras filtro de correlación (|r| > 0.90)
│   ├── Panel_sin_nzv.csv             # Tras filtro de varianza casi nula
│   └── Panel_preprocesado.csv        # Base final estandarizada e imputada con k-NN
├── src/                              # Scripts y funciones auxiliares
├── Preprocesamiento.ipynb            # Limpieza, filtros, escalado e imputación k-NN
├── Modelos.ipynb                     # OLS, Elastic Net, Random Forest, SHAP y tests
├── pyproject.toml                    # Configuración y dependencias del proyecto
└── uv.lock                           # Versiones exactas fijadas por uv