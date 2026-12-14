import streamlit as st


APP_CSS = """
<style>

    /* Main application layout */

    .block-container {
        max-width: 1400px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    /* Typography */

    h1, h2, h3 {
        letter-spacing: -0.025em;
    }

    /* Metric cards */

    [data-testid="stMetric"] {
        background-color: #1A1E29;
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 16px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 650;
    }

    /* Buttons */

    .stButton button,
    .stDownloadButton button {
        border-radius: 8px;
        font-weight: 500;
        min-height: 42px;
        transition: border-color 0.15s ease;
    }

    .stButton button:hover {
        border-color: #818CF8;
    }

    /* Sidebar */

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }

    /* Expanders */

    [data-testid="stExpander"] {
        border-radius: 10px;
    }

    /* Application branding */

    .lg-brand {
        font-size: 2.1rem;
        font-weight: 750;
        color: #F1F5F9;
        letter-spacing: -0.04em;
        margin-bottom: 4px;
    }

    .lg-brand-accent {
        color: #818CF8;
    }

    .lg-subtitle {
        color: #A1A9BA;
        font-size: 0.95rem;
        margin-bottom: 12px;
    }

    /* Responsive layout */

    @media (max-width: 768px) {

        .block-container {
            padding-top: 2rem;
        }

        .lg-brand {
            font-size: 1.7rem;
        }

        [data-testid="stMetricValue"] {
            font-size: 1.4rem;
        }

    }

</style>
"""


def apply_global_styles():

    st.markdown(
        APP_CSS,
        unsafe_allow_html=True
    )


def render_app_header():

    st.markdown(
        """
        <div class="lg-brand">
            LearnGraph<span class="lg-brand-accent"> AI</span>
        </div>

        <div class="lg-subtitle">
            Multi-Source Agentic RAG Learning Assistant
        </div>
        """,
        unsafe_allow_html=True
    )