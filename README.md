# PulsoCompra · Grupo 15

**Análisis del comportamiento de compra**

Shopper Analytics fue el nombre anterior de PulsoCompra.

Dashboard de Introducción a la Ciencia de Datos, Universidad San Sebastián. Explora el test oficial de 1.972 sesiones y clasifica una sesión completa con el Random Forest congelado del grupo 15. No requiere credenciales para ejecutar localmente.

## Ejecutar localmente

Usa Python 3.12. Se probó con Python 3.12.16. El archivo `requirements.txt` fija las versiones de ejecución comprobadas en Linux, incluido scikit-learn 1.9.1.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Abre [PulsoCompra local](http://127.0.0.1:8501). En **Resumen**, revisa el criterio y la comparación oficial. En **Exploración**, cruza mes y tipo de visitante y restablece la vista cuando lo necesites. En **Clasificar sesión**, completa los 14 campos y envía el formulario. **Metodología** documenta procedencia y límites.

## Paquete de despliegue

| Ruta | Propósito |
|---|---|
| `app/`, `src/` | Interfaz Streamlit, gráficos Plotly, utilidades y clases requeridas por el joblib. |
| `artifacts/model/` | Random Forest de 150 árboles, profundidad 12, hoja mínima 10, sin ponderación y semilla 15. Umbral fijo **0.16976059737306026**. |
| `artifacts/evaluation_group15/` | Manifiesto y proyección de las predicciones oficiales con mes, tipo de visitante, clase observada y score y clase de los tres modelos. También incluye métricas, matrices, esquema e importancias. |
| `artifacts/split_indices/` | Manifiestos de muestra y particiones. |
| `artifacts/tables/` | Criterio de éxito y evidencia cuantitativa del hallazgo. |
| `.streamlit/config.toml` y `requirements.txt` | Configuración y dependencias de ejecución. |

La proyección conserva los valores oficiales necesarios para explorar y auditar la comparación. Se retiraron el índice original y la pertenencia histórica por fila, y se cambió el orden del archivo. La app no requiere el dataset completo. Los cuadernos, pruebas completas y evidencias académicas se conservan por separado.

## Fuente, licencia y alcance

[C. Sakar y Y. Kastro (2018), Online Shoppers Purchasing Intention Dataset, UCI](https://doi.org/10.24432/C5F88Q). Los datos de origen se distribuyen bajo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Este repositorio incluye artefactos derivados del conjunto, calculados para el grupo 15. Los resultados reflejan sesiones agregadas y un corpus desbalanceado de un contexto comercial limitado. No acreditan clasificación antes de la compra ni calibración de los scores. El recall oficial fue 199/305, inferior al criterio 0,70. Hay exposición histórica de 1.254 filas y semejanza residual entre particiones oficiales.

## Streamlit Community Cloud

Entrada: `app/streamlit_app.py`. Seleccionar Python 3.12 en las opciones avanzadas. No hay secretos de aplicación. Dashboard público con acceso anónimo [PulsoCompra · Grupo 15](https://shopper-analytics-grupo15.streamlit.app/). [Instrucciones de despliegue](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
