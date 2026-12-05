"""Punto de entrada de Shopper Analytics."""
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Shopper Analytics · Grupo 15", layout="wide")

try:
    from app.artifacts import ArtifactError, REPORT_FILES, DashboardData, file_versions, load_data, load_model, model_paths
    from app.form import show_form
    from app.views import explore, hero, methodology, summary
except (ImportError, OSError) as error:
    st.error("No se pudo iniciar el dashboard. Instala las dependencias de requirements.txt con Python 3.12.")
    st.code(f"{type(error).__name__}: {error}")
    st.stop()


@st.cache_data(show_spinner=False)
def cached_data(root: Path, revisions: tuple) -> DashboardData:
    return load_data(root)


@st.cache_resource(show_spinner=False)
def cached_model(root: Path, revisions: tuple, _data: DashboardData):
    return load_model(root, _data)


def main():
    st.html(f"<style>{(ROOT / 'app/style.css').read_text(encoding='utf-8')}</style>")
    try:
        data = cached_data(ROOT, file_versions(ROOT, REPORT_FILES))
    except ArtifactError as error:
        st.error("No se pueden mostrar los resultados oficiales.")
        st.markdown("Verifica que estén los artefactos del grupo 15. El README indica los archivos necesarios.")
        st.code(str(error))
        return
    hero(data)
    overview, segments, registration, method = st.tabs(
        ["Resumen", "Exploración", "Clasificar sesión", "Metodología"],
    )
    with overview:
        summary(data)
    with segments:
        explore(data)
    with registration:
        try:
            paths = model_paths(data.manifest)
            revisions = file_versions(ROOT, paths) + (data.manifest["model_sha256"], data.manifest["threshold_sha256"])
            model = cached_model(ROOT, revisions, data)
        except ArtifactError as error:
            model = None
            st.error("Clasificación no disponible. Revisa el pipeline congelado y las versiones del README.")
            st.code(str(error))
        show_form(data, model)
    with method:
        methodology(data)


if __name__ == "__main__":
    main()
