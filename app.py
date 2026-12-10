"""GridLens India - entry point.  Builds the hidden multipage router and the custom shell.

Run:  streamlit run app.py
"""
import streamlit as st

from src import ui

st.set_page_config(page_title="GridLens India", page_icon=":material/bolt:", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()

pages = {slug: st.Page(path, title=title, icon=icon, url_path=slug, default=(slug == "overview"))
         for path, title, icon, slug in ui.PAGES}
router = st.navigation(list(pages.values()), position="hidden")  # custom sidebar replaces the default nav
ui.render_sidebar(pages)
router.run()
