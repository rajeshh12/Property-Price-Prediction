import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import xgboost as xgb
import html
import json
import time
from pathlib import Path

st.set_page_config(
    page_title="EstateIQ | Property Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "property_price_xgboost.json"

DATASET_PATHS = [
    BASE_DIR / "Processed_data.csv",
    BASE_DIR / "Processed_data(10).csv"
]

PROPERTY_TYPE_MAP = {
    "House": "Independent House",
    "Independent House": "Independent House",
    "Commercial Space": "Commercial",
    "Commercial": "Commercial",
    "Plot": "Residential Plot",
    "Residential Plot": "Residential Plot",
    "Apartment": "Apartment",
    "Duplex": "Duplex",
    "Villa": "Villa"
}

CONDITION_MAP = {
    "New/Plot": "New",
    "New": "New",
    "Average": "Average",
    "Excellent": "Excellent",
    "Fair": "Fair",
    "Good": "Good",
    "Needs Renovation": "Needs Renovation",
    "Unknown": "Unknown"
}

FURNISHED_MAP = {
    "Fully Furnished": "Furnished",
    "Furnished": "Furnished",
    "Semi Furnished": "Semi-Furnished",
    "Semi-Furnished": "Semi-Furnished",
    "Unfurnished": "Unfurnished",
    "Not Applicable": "Not Applicable",
    "Unknown": "Unknown"
}

NUMERIC_FEATURES = [
    "Area_sqft",
    "Bedrooms",
    "Bathrooms",
    "Age_of_Property_Years",
    "Floor",
    "Total_Floors",
    "Parking_Spaces",
    "Distance_to_City_Center_km",
    "Distance_to_Main_Road_km"
]

CATEGORY_PREFIXES = [
    "Property_Type",
    "City",
    "Area_Locality",
    "Property_Condition",
    "Furnished_Status"
]

defaults = {
    "theme_mode": "Dark",
    "intro_seen": False,
    "form_generation": 0,
    "scroll_to_form": False,
    "scroll_to_result": False,
    "welcome_auto_scrolled": False,
    "last_prediction": None,
    "last_prediction_valid": False,
    "last_model_input": None,
    "last_numeric_values": None,
    "last_selected_categories": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

if "estateiq_dark_default_v2" not in st.session_state:
    st.session_state.theme_mode = "Dark"
    st.session_state.estateiq_dark_default_v2 = True

if st.session_state.theme_mode == "Dark":
    colors = """
    --page: #0b1220;
    --surface: #111c2e;
    --surface-soft: #17243a;
    --surface-hover: #1c2d46;
    --text: #edf4ff;
    --muted: #bdc9d9;
    --caption: #aebed2;
    --accent: #55c8dc;
    --accent-dark: #168ca8;
    --line: #34465e;
    --input: #17243a;
    --shadow: rgba(0,0,0,.28);
    --expander-header: #17243a;
    --sidebar-arrow: #edf4ff;
    --input-text: #edf4ff;
    """
else:
    colors = """
    --page: #f4f7fb;
    --surface: #ffffff;
    --surface-soft: #edf3f8;
    --surface-hover: #e6f1f6;
    --text: #172b43;
    --muted: #354c64;
    --caption: #52677e;
    --accent: #168ca8;
    --accent-dark: #126d88;
    --line: #dce6ef;
    --input: #ffffff;
    --shadow: rgba(29,58,87,.08);
    --expander-header: #edf3f8;
    --sidebar-arrow: #172b43;
    --input-text: #172b43;
    """

st.markdown(f"""
<style>
@import url(
'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap'
);

:root {{
    {colors}
}}

html {{
    scroll-behavior: smooth;
}}

html, body,
[data-testid="stAppViewContainer"],
.stApp {{
    background: var(--page) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}}

[data-testid="stHeader"] {{
    background: transparent !important;
}}

.block-container {{
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}}

h1, h2, h3, h4, h5, h6 {{
    color: var(--text) !important;
    font-family: 'Manrope', sans-serif !important;
}}

p, li, label,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong {{
    color: var(--text);
}}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
.stCaption {{
    color: var(--caption) !important;
    opacity: 1 !important;
}}

small {{
    color: var(--caption) !important;
}}

.stMarkdown p {{
    color: var(--text);
}}

[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p {{
    color: var(--text) !important;
    font-weight: 600 !important;
}}

[data-testid="stSidebar"] {{
    background: var(--surface) !important;
    border-right: 1px solid var(--line) !important;
}}

[data-testid="stSidebar"] > div {{
    background: var(--surface) !important;
}}

[data-testid="stSidebar"] * {{
    color: var(--text);
}}

[data-testid="stSidebar"] p {{
    color: var(--caption) !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    border-radius: 12px;
    padding: 9px 12px;
    transition: .2s ease;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    background: var(--surface-hover) !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {{
    color: var(--text) !important;
    font-weight: 700;
}}

[data-testid="stSidebar"] hr {{
    border-color: var(--line) !important;
}}

button[data-testid="stSidebarCollapsedControl"],
button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebar"] button[kind="header"],
[data-testid="stSidebar"] button[kind="headerNoPadding"] {{
    background: var(--surface) !important;
    color: var(--sidebar-arrow) !important;
    border-color: var(--line) !important;
    opacity: 1 !important;
    visibility: visible !important;
}}

button[data-testid="stSidebarCollapsedControl"],
button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebar"] button[kind="header"],
[data-testid="stSidebar"] button[kind="headerNoPadding"] {{
    background: var(--surface) !important;
    color: var(--sidebar-arrow) !important;
    opacity: 1 !important;
    visibility: visible !important;
}}

[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebar"] button[kind="header"] svg,
[data-testid="stSidebar"] button[kind="headerNoPadding"] svg {{
    color: var(--sidebar-arrow) !important;
    stroke: var(--sidebar-arrow) !important;
    fill: none !important;
    opacity: 1 !important;
    visibility: visible !important;
}}

[data-testid="stSidebarCollapsedControl"] svg path,
[data-testid="stSidebarCollapseButton"] svg path,
[data-testid="stSidebar"] button[kind="header"] svg path,
[data-testid="stSidebar"] button[kind="headerNoPadding"] svg path {{
    stroke: var(--sidebar-arrow) !important;
    fill: none !important;
    opacity: 1 !important;
}}

[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="stSidebarCollapseButton"]:hover,
[data-testid="stSidebar"] button[kind="header"]:hover {{
    background: var(--surface-hover) !important;
}}

.theme-label {{
    color: var(--caption) !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 8px;
}}

.theme-selector div[role="radiogroup"] {{
    display: flex;
    flex-direction: row;
    gap: 8px;
    width: fit-content;
    padding: 5px;
    border-radius: 40px;
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    box-shadow: 0 5px 20px var(--shadow);
}}

.theme-selector div[role="radiogroup"] label {{
    border-radius: 30px;
    padding: 9px 17px;
    background: transparent !important;
    color: var(--text) !important;
    font-weight: 700;
    transition: all .25s ease;
}}

.theme-selector div[role="radiogroup"] label p,
.theme-selector div[role="radiogroup"] label span {{
    color: var(--text) !important;
}}

.theme-selector div[role="radiogroup"] label:has(input:checked) {{
    background: linear-gradient(120deg, #167f9c, #42b9c8) !important;
    color: #ffffff !important;
    box-shadow: 0 4px 14px rgba(22,140,168,.22);
}}

.theme-selector div[role="radiogroup"] label:has(input:checked) p,
.theme-selector div[role="radiogroup"] label:has(input:checked) span {{
    color: #ffffff !important;
}}

.hero {{
    position: relative;
    overflow: hidden;
    padding: 48px 46px;
    border-radius: 26px;
    background:
        radial-gradient(
            circle at 85% 15%,
            rgba(100,224,225,.27),
            transparent 28%
        ),
        radial-gradient(
            circle at 10% 100%,
            rgba(65,140,190,.24),
            transparent 35%
        ),
        linear-gradient(
            118deg,
            #10243c 0%,
            #164b68 55%,
            #168ca8 100%
        );
    box-shadow: 0 18px 45px rgba(16,54,82,.18);
    margin: 12px 0 32px;
    animation: heroReveal .75s ease both;
}}

.hero::after {{
    content: "";
    position: absolute;
    width: 260px;
    height: 260px;
    right: -80px;
    bottom: -150px;
    border: 1px solid rgba(255,255,255,.2);
    border-radius: 50%;
    box-shadow:
        0 0 0 28px rgba(255,255,255,.035),
        0 0 0 58px rgba(255,255,255,.025);
    pointer-events: none;
}}

.hero-kicker {{
    color: #a9eaf0 !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.8px;
    text-transform: uppercase;
}}

.hero h1 {{
    color: #ffffff !important;
    font-size: clamp(30px, 4vw, 46px);
    font-weight: 800;
    line-height: 1.18;
    margin: 17px 0 13px;
    max-width: 900px;
}}

.hero p {{
    color: #e0edf5 !important;
    font-size: 16px;
    line-height: 1.85;
    max-width: 850px;
    margin-bottom: 0;
}}

.section-head {{
    color: var(--accent) !important;
    font-family: 'Manrope', sans-serif;
    font-size: 21px;
    font-weight: 800;
    margin: 32px 0 17px;
    padding-left: 13px;
    border-left: 4px solid var(--accent);
    line-height: 1.4;
}}

.glass-card {{
    background: var(--surface) !important;
    border: 1px solid var(--line);
    border-radius: 19px;
    padding: 25px;
    box-shadow: 0 8px 26px var(--shadow);
    transition: transform .25s ease, box-shadow .25s ease;
}}

.glass-card:hover {{
    transform: translateY(-4px);
    box-shadow: 0 14px 32px var(--shadow);
}}

.glass-card h2,
.glass-card h3 {{
    color: var(--accent) !important;
}}

.glass-card p {{
    color: var(--muted) !important;
    line-height: 1.9;
}}

.welcome-hero {{
    position: relative;
    overflow: hidden;
    min-height: 440px;
    border-radius: 26px;
    padding: 55px 48px;
    background:
        linear-gradient(
            90deg,
            rgba(7,20,34,.93),
            rgba(7,20,34,.65),
            rgba(7,20,34,.18)
        ),
        url("https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?auto=format&fit=crop&w=1800&q=85");
    background-size: cover;
    background-position: center;
    box-shadow: 0 20px 55px rgba(10,30,50,.20);
    animation: heroReveal 1s ease both;
}}

.welcome-brand {{
    color: white !important;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -.8px;
}}

.welcome-brand span {{
    color: #70d8e5 !important;
}}

.welcome-tag {{
    color: #a9eaf0 !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-top: 28px;
}}

.welcome-title {{
    color: white !important;
    font-size: clamp(38px, 5.2vw, 65px);
    line-height: 1.1;
    font-weight: 800;
    margin: 20px 0;
    max-width: 650px;
    letter-spacing: -2px;
}}

.welcome-title span {{
    color: #79dce7 !important;
}}

.welcome-description {{
    color: rgba(255,255,255,.94) !important;
    font-size: 15px;
    line-height: 1.9;
    max-width: 490px;
}}

.welcome-footer {{
    position: absolute;
    left: 48px;
    right: 48px;
    bottom: 25px;
    padding-top: 15px;
    border-top: 1px solid rgba(255,255,255,.28);
    color: white !important;
    font-size: 10px;
    letter-spacing: 1.3px;
    display: flex;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
}}

.welcome-feature {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 8px 25px var(--shadow);
    min-height: 145px;
    animation: cardReveal .7s ease both;
    transition: transform .25s ease;
}}

.welcome-feature:hover {{
    transform: translateY(-5px);
}}

.welcome-feature .feature-icon {{
    font-size: 28px;
    margin-bottom: 12px;
}}

.welcome-feature h3 {{
    color: var(--accent) !important;
    font-size: 16px;
    margin-bottom: 8px;
}}

.welcome-feature p {{
    color: var(--muted) !important;
    font-size: 13px;
    line-height: 1.7;
}}

.welcome-mini {{
    background: linear-gradient(120deg, #12324d, #167f9d);
    color: white !important;
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 10px 25px rgba(22,140,168,.16);
    animation: cardReveal .9s ease both;
}}

.welcome-mini h3,
.welcome-mini p {{
    color: white !important;
}}

div[data-testid="stMetric"] {{
    background: var(--surface) !important;
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 7px 22px var(--shadow);
    transition: transform .2s ease;
}}

div[data-testid="stMetric"]:hover {{
    transform: translateY(-3px);
}}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {{
    color: var(--caption) !important;
}}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {{
    color: var(--accent) !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {{
    color: var(--text) !important;
    font-weight: 700;
    font-size: 13px;
}}

div[data-baseweb="select"] > div {{
    background: var(--input) !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    color: var(--input-text) !important;
    min-height: 45px;
}}

div[data-baseweb="select"] span {{
    color: var(--input-text) !important;
}}

div[data-testid="stNumberInput"] input {{
    background: var(--input) !important;
    color: var(--input-text) !important;
    border: 1px solid var(--line) !important;
    border-radius: 11px !important;
    min-height: 43px;
}}

div[data-testid="stNumberInput"] button {{
    background: var(--surface-soft) !important;
    color: var(--text) !important;
    border: 1px solid var(--line) !important;
}}

[data-baseweb="popover"],
[data-baseweb="menu"] {{
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
}}

[data-baseweb="menu"] *,
[data-baseweb="popover"] * {{
    color: var(--text) !important;
}}

[role="option"] {{
    background: var(--surface) !important;
    color: var(--text) !important;
}}

[role="option"]:hover {{
    background: var(--surface-hover) !important;
}}

.stButton button {{
    background: linear-gradient(115deg, #147f9d, #36b2c2) !important;
    color: #ffffff !important;
    border: 1px solid transparent !important;
    border-radius: 13px !important;
    min-height: 48px;
    font-weight: 800 !important;
    letter-spacing: .2px;
    box-shadow: 0 7px 18px rgba(22,140,168,.18);
    transition: all .25s ease !important;
}}

.stButton button p,
.stButton button span {{
    color: #ffffff !important;
}}

.stButton button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 11px 25px rgba(22,140,168,.27);
    filter: brightness(1.06);
}}

.stButton button:active {{
    transform: scale(.98);
}}

[data-testid="stExpander"] {{
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: 14px !important;
    overflow: hidden;
}}

[data-testid="stExpander"] summary {{
    background: var(--expander-header) !important;
    color: var(--text) !important;
    font-weight: 700;
}}

[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary svg {{
    color: var(--text) !important;
    fill: var(--text) !important;
}}

[data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
    background: var(--surface) !important;
    color: var(--text) !important;
}}

[data-testid="stExpander"] [data-testid="stExpanderDetails"] * {{
    color: var(--text) !important;
}}

[data-testid="stJson"] {{
    background: var(--surface-soft) !important;
    color: var(--text) !important;
    border: 1px solid var(--line) !important;
    border-radius: 10px;
    padding: 10px;
    overflow-x: auto;
}}

[data-testid="stJson"] *,
[data-testid="stJson"] span,
[data-testid="stJson"] div {{
    color: var(--text) !important;
    text-shadow: none !important;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
}}

.result-card {{
    background: linear-gradient(
        125deg,
        #102b43,
        #145d79,
        #168ca8
    );
    color: white !important;
    border-radius: 22px;
    padding: 32px;
    box-shadow: 0 18px 42px rgba(22,100,130,.20);
    animation: resultReveal .75s ease both;
}}

.result-card * {{
    color: white !important;
}}

.result-label {{
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2.5px;
    opacity: .88;
}}

.result-price {{
    font-family: 'Manrope', sans-serif;
    font-size: clamp(34px, 5vw, 52px);
    font-weight: 800;
    margin: 12px 0;
}}

.result-note {{
    font-size: 13px;
    line-height: 1.8;
    opacity: .9;
}}

.result-summary {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 24px;
    box-shadow: 0 8px 25px var(--shadow);
    animation: cardReveal .8s ease both;
}}

.result-summary h3 {{
    color: var(--accent) !important;
}}

.result-summary p {{
    color: var(--text) !important;
}}

.footer {{
    text-align: center;
    color: var(--caption) !important;
    font-size: 12px;
    line-height: 1.8;
    padding: 25px 0 5px;
    border-top: 1px solid var(--line);
    margin-top: 38px;
}}

.footer p {{
    color: var(--caption) !important;
}}

@keyframes heroReveal {{
    from {{
        opacity: 0;
        transform: translateY(18px);
    }}
    to {{
        opacity: 1;
        transform: translateY(0);
    }}
}}

@keyframes cardReveal {{
    from {{
        opacity: 0;
        transform: translateY(20px);
    }}
    to {{
        opacity: 1;
        transform: translateY(0);
    }}
}}

@keyframes resultReveal {{
    from {{
        opacity: 0;
        transform: translateY(30px) scale(.98);
    }}
    to {{
        opacity: 1;
        transform: translateY(0) scale(1);
    }}
}}

@media (max-width: 768px) {{
    .block-container {{
        padding-left: 1rem;
        padding-right: 1rem;
    }}
    .hero {{
        padding: 32px 24px;
        border-radius: 20px;
    }}
    .hero h1 {{
        font-size: 30px;
    }}
    .hero p {{
        font-size: 14px;
    }}
    .welcome-hero {{
        padding: 32px 24px;
        min-height: 480px;
        background-position: 62% center;
    }}
    .welcome-title {{
        font-size: 39px;
    }}
    .welcome-footer {{
        left: 24px;
        right: 24px;
        font-size: 8px;
    }}
    .section-head {{
        font-size: 18px;
    }}
    .result-card {{
        padding: 24px;
    }}
}}

@media (prefers-reduced-motion: reduce) {{
    *,
    *::before,
    *::after {{
        animation-duration: .01ms !important;
        transition-duration: .01ms !important;
        scroll-behavior: auto !important;
    }}
}}

button[data-testid="stSidebarCollapsedControl"] svg,
button[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapsedControl"] button svg,
[data-testid="stSidebarCollapseButton"] button svg {{
    color: var(--sidebar-arrow) !important;
    stroke: var(--sidebar-arrow) !important;
    opacity: 1 !important;
    visibility: visible !important;
}}

button[data-testid="stSidebarCollapsedControl"] svg path,
button[data-testid="stSidebarCollapseButton"] svg path,
[data-testid="stSidebarCollapsedControl"] button svg path,
[data-testid="stSidebarCollapseButton"] button svg path {{
    stroke: var(--sidebar-arrow) !important;
    fill: none !important;
}}

.stMarkdown code, code {{
    color: var(--text) !important;
    background: var(--surface-soft) !important;
    border: 1px solid var(--line) !important;
    border-radius: 5px !important;
    padding: 2px 5px !important;
}}

html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {{
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: hidden !important;
}}

.block-container {{
    width: 100% !important;
    max-width: 1450px !important;
    box-sizing: border-box !important;
    padding-left: clamp(14px, 3vw, 42px) !important;
    padding-right: clamp(14px, 3vw, 42px) !important;
}}

.theme-label {{
    text-align: right !important;
    white-space: nowrap !important;
}}

.theme-selector,
[data-testid="stRadio"] {{
    max-width: 100% !important;
}}

.theme-selector div[role="radiogroup"] {{
    width: fit-content !important;
    max-width: 100% !important;
    margin-left: auto !important;
    justify-content: flex-end !important;
    flex-wrap: wrap !important;
    box-sizing: border-box !important;
}}

[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"],
button[data-testid="stSidebarCollapsedControl"],
button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebar"] button[kind="header"],
[data-testid="stSidebar"] button[kind="headerNoPadding"] {{
    opacity: 1 !important;
    visibility: visible !important;
    display: flex !important;
    background: var(--surface) !important;
    color: var(--sidebar-arrow) !important;
    border: 1px solid var(--line) !important;
    border-radius: 9px !important;
    box-shadow: 0 2px 10px var(--shadow) !important;
    z-index: 999999 !important;
}}

[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebar"] button[kind="header"] svg,
[data-testid="stSidebar"] button[kind="headerNoPadding"] svg {{
    opacity: 1 !important;
    visibility: visible !important;
    color: var(--sidebar-arrow) !important;
    stroke: var(--sidebar-arrow) !important;
    fill: none !important;
}}

[data-testid="stSidebarCollapsedControl"] svg path,
[data-testid="stSidebarCollapseButton"] svg path,
[data-testid="stSidebar"] button[kind="header"] svg path,
[data-testid="stSidebar"] button[kind="headerNoPadding"] svg path {{
    stroke: var(--sidebar-arrow) !important;
    fill: none !important;
    opacity: 1 !important;
}}

[data-testid="stSidebar"] {{
    min-width: 245px !important;
    border-right: 1px solid var(--line) !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    width: 100% !important;
    box-sizing: border-box !important;
    margin: 4px 0 !important;
    padding: 10px 12px !important;
    border: 1px solid transparent !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    border-color: var(--line) !important;
}}

[data-testid="stJson"],
[data-testid="stJson"] > div,
[data-testid="stJson"] pre,
[data-testid="stJson"] code,
[data-testid="stJson"] span,
[data-testid="stJson"] div {{
    background: var(--surface-soft) !important;
    color: var(--text) !important;
    text-shadow: none !important;
    opacity: 1 !important;
}}

[data-testid="stJson"] {{
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    padding: 12px !important;
}}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
.stCaption, .stCaption *,
[data-testid="stToolbar"],
[data-testid="stToolbar"] *,
[data-testid="stStatusWidget"],
[data-testid="stStatusWidget"] *,
[data-testid="stHeader"] button,
[data-testid="stHeader"] button svg {{
    color: var(--caption) !important;
    opacity: 1 !important;
}}

[data-testid="stToolbar"] button,
[data-testid="stHeader"] button {{
    background: var(--surface) !important;
    border-color: var(--line) !important;
}}

[data-baseweb="select"] svg,
[data-testid="stExpander"] svg,
[data-testid="stSelectbox"] svg {{
    color: var(--text) !important;
    fill: var(--text) !important;
    opacity: 1 !important;
}}

.welcome-hero {{
    min-height: 390px !important;
    padding: 42px !important;
    border-radius: 22px !important;
    margin-bottom: 20px !important;
}}

.welcome-feature {{
    min-height: 125px !important;
    padding: 18px !important;
    border-radius: 15px !important;
    box-shadow: 0 5px 18px var(--shadow) !important;
}}

.welcome-feature:hover {{
    transform: translateY(-2px) !important;
}}

.welcome-feature .feature-icon {{
    font-size: 23px !important;
    margin-bottom: 7px !important;
}}

.welcome-mini {{
    padding: 18px 20px !important;
    border-radius: 15px !important;
}}

@media (max-width: 900px) {{
    .theme-label {{ text-align: left !important; }}
    .theme-selector div[role="radiogroup"] {{
        margin-left: 0 !important;
        justify-content: flex-start !important;
    }}
}}

@media (max-width: 640px) {{
    .welcome-hero {{
        min-height: 420px !important;
        padding: 28px 22px !important;
    }}
    .welcome-footer {{
        left: 22px !important;
        right: 22px !important;
        bottom: 18px !important;
    }}
    .theme-selector div[role="radiogroup"] label {{
        padding: 7px 10px !important;
    }}
}}
</style>
""", unsafe_allow_html=True)

st.markdown("""<style>
section.main [data-testid="stRadio"] {
    width: 100% !important;
    display: flex !important;
    justify-content: flex-end !important;
}
section.main [data-testid="stRadio"] > label {
    display: none !important;
}
section.main [data-testid="stRadio"] div[role="radiogroup"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    justify-content: flex-end !important;
    gap: 8px !important;
    padding: 6px 9px !important;
    border-radius: 40px !important;
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    box-shadow: 0 5px 20px var(--shadow) !important;
    width: fit-content !important;
    max-width: 100% !important;
    margin-left: auto !important;
    box-sizing: border-box !important;
}
section.main [data-testid="stRadio"] div[role="radiogroup"] label {
    color: var(--text) !important;
    opacity: 1 !important;
    white-space: nowrap !important;
    border-radius: 28px !important;
    padding: 7px 12px !important;
}
section.main [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(120deg, #167f9c, #42b9c8) !important;
    color: #ffffff !important;
}
section.main [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p,
section.main [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) span {
    color: #ffffff !important;
}
section.main [data-testid="stRadio"] div[role="radiogroup"] label p,
section.main [data-testid="stRadio"] div[role="radiogroup"] label span {
    color: var(--text) !important;
    opacity: 1 !important;
}
@media (max-width: 900px) {
    section.main [data-testid="stRadio"] div[role="radiogroup"] {
        justify-content: flex-start !important;
        margin-left: 0 !important;
    }
}
</style>""", unsafe_allow_html=True)

# =========================================================
# FINAL UI FIXES: COLLAPSED SIDEBAR, MENU READABILITY,
# WELCOME LOADING ANIMATION
# =========================================================

st.markdown("""
<style>
/* Keep the sidebar full-size when expanded. */
[data-testid="stSidebar"][aria-expanded="true"] {
    width: 245px !important;
    min-width: 245px !important;
    flex: 0 0 245px !important;
}

/* Remove the empty sidebar column when collapsed. */
[data-testid="stSidebar"][aria-expanded="false"] {
    width: 0 !important;
    min-width: 0 !important;
    max-width: 0 !important;
    flex: 0 0 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    border: 0 !important;
    overflow: hidden !important;
}

/* Keep both sidebar arrows visible and easy to identify. */
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"],
button[data-testid="stSidebarCollapsedControl"],
button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebar"] button[kind="header"],
[data-testid="stSidebar"] button[kind="headerNoPadding"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    z-index: 1000000 !important;
    background: var(--surface) !important;
    color: var(--sidebar-arrow) !important;
    border: 1px solid var(--line) !important;
    border-radius: 9px !important;
    box-shadow: 0 2px 10px var(--shadow) !important;
}

[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebar"] button[kind="header"] svg,
[data-testid="stSidebar"] button[kind="headerNoPadding"] svg {
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
    color: var(--sidebar-arrow) !important;
    stroke: var(--sidebar-arrow) !important;
    fill: none !important;
}

/* Make the Deploy / three-dot dropdown readable in both themes. */
div[role="menu"],
ul[role="menu"],
div[data-baseweb="menu"],
div[data-baseweb="popover"],
div[data-baseweb="popover"] div[role="menu"],
div[data-baseweb="popover"] ul[role="menu"] {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--line) !important;
    opacity: 1 !important;
}

div[role="menu"] *,
ul[role="menu"] *,
div[data-baseweb="menu"] *,
div[data-baseweb="popover"] *,
div[role="menuitem"],
li[role="menuitem"] {
    color: var(--text) !important;
    opacity: 1 !important;
    text-shadow: none !important;
}

div[role="menuitem"]:hover,
li[role="menuitem"]:hover,
div[data-baseweb="menu"] [role="option"]:hover {
    background: var(--surface-hover) !important;
    color: var(--text) !important;
}

</style>
""", unsafe_allow_html=True)


def scroll_to_element(element_id):
    safe_id = html.escape(element_id, quote=True)

    components.html(
        f"""
        <script>
        const targetId = "{safe_id}";

        function scrollToTarget() {{
            try {{
                const parentDoc = window.parent.document;
                const target = parentDoc.getElementById(targetId);

                if (target) {{
                    target.scrollIntoView({{
                        behavior: "smooth",
                        block: "start"
                    }});
                    return true;
                }}
            }} catch (error) {{
                console.log("Scroll target not found yet");
            }}
            return false;
        }}

        let attempts = 0;
        const timer = setInterval(() => {{
            attempts++;
            if (scrollToTarget() || attempts >= 40) {{
                clearInterval(timer);
            }}
        }}, 150);
        </script>
        """,
        height=0
    )

theme_col = st.container()

with theme_col:


    selected_theme = st.radio(
        "Appearance",
        ["Light", "Dark"],
        horizontal=True,
        index=(
            0 if st.session_state.theme_mode == "Light"
            else 1
        ),
        format_func=lambda x: (
            "☀️ Light" if x == "Light"
            else "🌙 Dark"
        ),
        label_visibility="collapsed",
        key="estateiq_theme_selector"
    )

    if selected_theme != st.session_state.theme_mode:
        st.session_state.theme_mode = selected_theme
        st.rerun()

@st.cache_resource
def load_model(model_path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    loaded_model = xgb.XGBRegressor()
    loaded_model.load_model(str(model_path))
    return loaded_model

@st.cache_data
def load_dataset():
    data = None

    for path in DATASET_PATHS:
        if path.exists():
            data = pd.read_csv(path)
            break

    if data is None:
        raise FileNotFoundError(
            "Processed_data.csv or "
            "Processed_data(10).csv not found."
        )

    required_columns = [
        "Property_Type",
        "City",
        "Area_Locality",
        "Area_sqft",
        "Bedrooms",
        "Bathrooms",
        "Age_of_Property_Years",
        "Floor",
        "Total_Floors",
        "Parking_Spaces",
        "Property_Condition",
        "Furnished_Status",
        "Distance_to_City_Center_km",
        "Distance_to_Main_Road_km",
        "Listed_Price_Lakhs"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    for col in CATEGORY_PREFIXES:
        data[col] = (
            data[col]
            .astype("string")
            .str.strip()
        )

    data["Property_Type_Normalized"] = (
        data["Property_Type"]
        .map(PROPERTY_TYPE_MAP)
        .fillna(data["Property_Type"])
    )

    data["Property_Condition_Normalized"] = (
        data["Property_Condition"]
        .map(CONDITION_MAP)
        .fillna(data["Property_Condition"])
    )

    data["Furnished_Status_Normalized"] = (
        data["Furnished_Status"]
        .map(FURNISHED_MAP)
        .fillna(data["Furnished_Status"])
    )

    for col in NUMERIC_FEATURES + ["Listed_Price_Lakhs"]:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(
        subset=[
            "City",
            "Area_Locality",
            "Property_Type_Normalized"
        ]
    )

    return data

if not st.session_state.intro_seen:
    st.html("""
    <div class="welcome-hero">
        <div class="welcome-brand">
           Property Price Prediction
        </div>

        <div class="welcome-tag">
            PROPERTY INTELLIGENCE REIMAGINED
        </div>

        <div class="welcome-title">
            Find a place.<br>
            Discover its <span>value.</span>
        </div>

        <div class="welcome-description">
            A smarter way to understand property value.
            Explore locations, enter property details and
            discover an estimated price powered by
            machine learning.
        </div>

        <div class="welcome-footer">
            <span>
                THOUGHTFUL SPACES · SMARTER DECISIONS
            </span>
            <span>
                POWERED BY XGBOOST REGRESSION
            </span>
        </div>
    </div>
    """)

    # On first display, gently move the page to the welcome information
    # and Explore button below the hero image.
    st.html("""
    <div id="welcome-content-start" style="height:1px;"></div>
    """)

    st.markdown("")

    st.html("""
        <div style="
            text-align:center;
            padding: 8px 10px 16px;
        ">
            <div style="
                font-size:11px;
                font-weight:800;
                letter-spacing:3px;
                color:var(--accent);
            ">
                WELCOME TO YOUR PROPERTY PRICE PREDICIONS
            </div>


            <p style="
                color:var(--caption);
                max-width:650px;
                margin:auto;
                line-height:1.8;
            ">
                Explore properties with confidence.
                Get intelligent price estimates through
                data-driven property insights.
            </p>
        </div>
        """)

    c1, c2, c3 = st.columns(3)

    welcome_items = [
        ("🏡", "Property details", "Area, rooms, condition and building information."),
        ("📍", "Location insights", "Choose a city and locality for the estimate."),
        ("📊", "Smart valuation", "An estimated listing price from the trained XGBoost model."),
    ]

    for column, item in zip((c1, c2, c3), welcome_items):
        icon, title, description = item
        with column:
            st.html(f"""
            <div class="welcome-feature">
                <div class="feature-icon">{icon}</div>
                <h3>{html.escape(title)}</h3>
                <p>{html.escape(description)}</p>
            </div>
            """)

    st.markdown("")

    left, middle, right = st.columns([1, 2, 1])

    with middle:
        st.html("""
        <div class="welcome-mini">
            <h3>Discover property value with data.</h3>
            <p>
                Your property details are transformed into
                model inputs to generate an estimated price.
            </p>
        </div>
        """)

        st.markdown("")

        if st.button(
            "Explore Property Price Prediction  →",
            width="stretch",
            key="welcome_explore"
        ):
            with st.spinner("✨ Opening EstateIQ... please wait"):
                time.sleep(0.7)

            st.session_state.intro_seen = True
            st.session_state.scroll_to_form = True
            st.rerun()

    st.markdown("")

    st.caption(
        "PROPERTY VALUATION · REAL ESTATE"
    )

    # Run the scroll only after the complete welcome page, including
    # the feature cards and Explore button, has been rendered.
    if not st.session_state.welcome_auto_scrolled:
        scroll_to_element("welcome-content-start")
        st.session_state.welcome_auto_scrolled = True

    st.stop()

try:
    with st.spinner("✨ Opening EstateIQ — preparing your property workspace..."):
        model = load_model(MODEL_PATH)
        df = load_dataset()

except Exception as error:
    st.error(f"Application loading error: {error}")
    st.info(
        "Keep app.py, property_price_xgboost.json "
        "and Processed_data.csv in the same folder."
    )
    st.stop()

feature_names = list(model.feature_names_in_)

if len(feature_names) != 212:
    st.error(
        f"Expected 212 model features. "
        f"Found {len(feature_names)}."
    )
    st.stop()

for col in NUMERIC_FEATURES:
    if col not in feature_names:
        st.error(f"Model feature missing: {col}")
        st.stop()

for prefix in CATEGORY_PREFIXES:
    group = [
        col for col in feature_names
        if col.startswith(prefix + "_")
    ]

    if not group:
        st.error(
            f"Model categorical group missing: {prefix}"
        )
        st.stop()

def page_header(kicker, title, description):
    st.html(f"""
    <div class="hero">
        <div class="hero-kicker">
            {html.escape(kicker)}
        </div>
        <h1>{html.escape(title)}</h1>
        <p>{html.escape(description)}</p>
    </div>
    """)

def section_heading(title):
    st.html(f"""
    <div class="section-head">
        {title}
    </div>
    """)

def footer():
    st.html("""
    <div class="footer">
        ESTATEIQ · PROPERTY PRICE PREDICTION · XGBOOST REGRESSION
        <br>
        Academic project demonstration — estimates are not formal valuations.
    </div>
    """)

def render_readable_json(value):
    formatted = html.escape(
        json.dumps(value, indent=2, ensure_ascii=False, default=str)
    )

    st.html(f"""
    <pre style="
        white-space:pre-wrap;
        overflow-wrap:anywhere;
        background:var(--surface-soft);
        color:var(--text);
        border:1px solid var(--line);
        border-radius:12px;
        padding:15px 17px;
        font-size:13px;
        line-height:1.75;
        font-family:ui-monospace, SFMono-Regular, Consolas, monospace;
        opacity:1;
    ">{formatted}</pre>
    """)

def reset_form():
    st.session_state.form_generation += 1
    st.session_state.last_prediction = None
    st.session_state.last_prediction_valid = False
    st.session_state.last_model_input = None
    st.session_state.last_numeric_values = None
    st.session_state.last_selected_categories = None
    st.session_state.scroll_to_result = False

def get_integer_options(series):
    values = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    return sorted(
        values.astype(int).unique().tolist()
    )

def build_model_input(numeric_values, selected_categories):
    row = {
        col: 0
        for col in feature_names
    }

    for col, value in numeric_values.items():
        if col not in row:
            raise ValueError(
                f"Missing model feature: {col}"
            )
        row[col] = value

    for prefix, value in selected_categories.items():
        column = f"{prefix}_{value}"

        if column not in row:
            raise ValueError(
                f"Category missing from model: {column}"
            )
        row[column] = 1

    model_input = pd.DataFrame(
        [row],
        columns=feature_names
    )

    if model_input.shape[1] != 212:
        raise ValueError(
            "Input feature count mismatch."
        )

    if list(model_input.columns) != feature_names:
        raise ValueError(
            "Input feature order mismatch."
        )

    for prefix in CATEGORY_PREFIXES:
        group = [
            col for col in feature_names
            if col.startswith(prefix + "_")
        ]

        active = int(
            model_input[group].iloc[0].sum()
        )

        if active != 1:
            raise ValueError(
                f"{prefix} must have exactly one selected category."
            )

    return model_input

with st.sidebar:
    st.markdown("## 🏡 Property Price Prediction")
    st.caption("SMART PROPERTY VALUATION")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Predict Price",
            "📊 Project Overview",
            "✨ About Application"
        ],
        key="estateiq_navigation"
    )

    st.markdown("---")


if page == "🏠 Predict Price":
    st.html("""
    <div id="prediction-form-start"
         style="height:1px;">
    </div>
    """)

    page_header(
        "PROPERTY VALUATION",
        "Find the value behind every address.",
        "Enter the property details below to receive an estimated price from the trained machine-learning model."
    )

    if st.session_state.scroll_to_form:
        scroll_to_element("prediction-form-start")
        st.session_state.scroll_to_form = False

    generation = st.session_state.form_generation

    section_heading("📍 Location details")

    cities = sorted(
        df["City"].dropna().unique().tolist()
    )

    if not cities:
        st.error("No cities found in dataset.")
        st.stop()

    default_city = (
        cities.index("Nandyal")
        if "Nandyal" in cities
        else 0
    )

    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox(
            "City",
            cities,
            index=default_city,
            key=f"city_{generation}"
        )

    localities = sorted(
        df.loc[
            df["City"] == city,
            "Area_Locality"
        ].dropna().unique().tolist()
    )

    with col2:
        if not localities:
            st.error("No localities available.")
            st.stop()

        locality = st.selectbox(
            "Area / Locality",
            localities,
            key=f"locality_{city}_{generation}"
        )

    st.caption(
        f"{len(localities)} localities available in {city}."
    )

    section_heading("🏠 Property details")

    property_types = sorted(
        df["Property_Type_Normalized"]
        .dropna()
        .unique()
        .tolist()
    )

    conditions = sorted(
        df["Property_Condition_Normalized"]
        .dropna()
        .unique()
        .tolist()
    )

    furnished_options = sorted(
        df["Furnished_Status_Normalized"]
        .dropna()
        .unique()
        .tolist()
    )

    col1, col2 = st.columns(2)

    with col1:
        property_type = st.selectbox(
            "Property type",
            property_types,
            key=f"type_{generation}"
        )

        area_sqft = st.number_input(
            "Built-up area (sq. ft.)",
            min_value=1,
            max_value=100000,
            value=max(
                1,
                int(df["Area_sqft"].median())
            ),
            step=50,
            key=f"area_{generation}"
        )

        bedrooms = st.number_input(
            "Bedrooms (BHK)",
            min_value=0,
            max_value=20,
            value=max(
                0,
                int(df["Bedrooms"].median())
            ),
            step=1,
            key=f"bedrooms_{generation}"
        )

        bathrooms = st.number_input(
            "Bathrooms",
            min_value=0,
            max_value=20,
            value=max(
                0,
                int(df["Bathrooms"].median())
            ),
            step=1,
            key=f"bathrooms_{generation}"
        )

        age = st.number_input(
            "Property age (years)",
            min_value=0,
            max_value=200,
            value=max(
                0,
                int(df["Age_of_Property_Years"].median())
            ),
            step=1,
            key=f"age_{generation}"
        )

    with col2:
        condition = st.selectbox(
            "Property condition",
            conditions,
            key=f"condition_{generation}"
        )

        furnished = st.selectbox(
            "Furnished status",
            furnished_options,
            key=f"furnished_{generation}"
        )

        parking = st.number_input(
            "Parking spaces",
            min_value=0,
            max_value=20,
            value=max(
                0,
                int(df["Parking_Spaces"].median())
            ),
            step=1,
            key=f"parking_{generation}"
        )

    section_heading("🏢 Building & connectivity")

    type_data = df[
        df["Property_Type_Normalized"] == property_type
    ]

    total_floor_values = [
        value
        for value in get_integer_options(
            type_data["Total_Floors"]
        )
        if value >= 1
    ]

    if not total_floor_values:
        st.error("No valid total-floor values found.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        total_floors = st.selectbox(
            "Total floors in building",
            total_floor_values,
            key=f"total_{property_type}_{generation}"
        )

    matching_floor_data = type_data[
        pd.to_numeric(
            type_data["Total_Floors"],
            errors="coerce"
        ) == total_floors
    ]

    floor_values = get_integer_options(
        matching_floor_data["Floor"]
    )

    floor_values = [
        x for x in floor_values
        if 0 <= x <= total_floors
    ]

    if not floor_values:
        floor_values = list(
            range(total_floors + 1)
        )

    with col2:
        floor = st.selectbox(
            "Property floor",
            floor_values,
            key=f"floor_{property_type}_{total_floors}_{generation}"
        )

    col1, col2 = st.columns(2)

    with col1:
        distance_center = st.number_input(
            "Distance to city center (km)",
            min_value=0.0,
            max_value=500.0,
            value=float(
                df["Distance_to_City_Center_km"].median()
            ),
            step=0.1,
            key=f"center_{generation}"
        )

    with col2:
        distance_road = st.number_input(
            "Distance to main road (km)",
            min_value=0.0,
            max_value=500.0,
            value=float(
                df["Distance_to_Main_Road_km"].median()
            ),
            step=0.1,
            key=f"road_{generation}"
        )

    st.markdown("---")

    col1, col2 = st.columns([3, 1])

    with col1:
        predict_button = st.button(
            "🚀 Estimate property price",
            width="stretch",
            key=f"predict_{generation}"
        )

    with col2:
        st.button(
            "↺ Reset",
            width="stretch",
            key=f"reset_{generation}",
            on_click=reset_form
        )

    if predict_button:
        st.session_state.scroll_to_result = True

        if floor > total_floors:
            st.error(
                "Property floor cannot exceed total building floors."
            )
            st.stop()

        numeric_values = {
            "Area_sqft": area_sqft,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Age_of_Property_Years": age,
            "Floor": floor,
            "Total_Floors": total_floors,
            "Parking_Spaces": parking,
            "Distance_to_City_Center_km": distance_center,
            "Distance_to_Main_Road_km": distance_road
        }

        selected_categories = {
            "Property_Type": property_type,
            "City": city,
            "Area_Locality": locality,
            "Property_Condition": condition,
            "Furnished_Status": furnished
        }

        try:
            model_input = build_model_input(
                numeric_values,
                selected_categories
            )

            st.session_state.last_model_input = model_input.copy()
            st.session_state.last_numeric_values = numeric_values.copy()
            st.session_state.last_selected_categories = selected_categories.copy()

            with st.spinner(
                "Analysing your property details..."
            ):
                raw_prediction = float(
                    model.predict(model_input)[0]
                )

            st.session_state.last_prediction = raw_prediction

            st.session_state.last_prediction_valid = (
                np.isfinite(raw_prediction)
                and raw_prediction > 0
            )

        except Exception as error:
            st.session_state.last_prediction = None
            st.session_state.last_prediction_valid = False

            st.error(
                f"Prediction failed: {error}"
            )

            st.exception(error)

    if st.session_state.last_prediction is not None:
        st.markdown("---")

        st.html("""
        <div id="prediction-result"
             style="height:1px;">
        </div>
        """)

        if st.session_state.last_prediction_valid:
            raw_prediction = st.session_state.last_prediction

            section_heading(
                "✨ Your estimated property value"
            )

            st.html(f"""
            <div class="result-card">
                <div class="result-label">
                    ESTIMATED PROPERTY PRICE
                </div>

                <div class="result-price">
                    ₹ {raw_prediction:,.2f} Lakhs
                </div>

                <div class="result-note">
                    Prediction completed using the trained
                    XGBoost regression model.
                    <br>
                    This is an estimate, not a guaranteed market price.
                </div>
            </div>
            """)

            st.markdown("")

            st.success(
                "Your property price estimate is ready!"
            )

            st.html("""
            <div class="result-summary">
                <h3>🏡 Property summary</h3>
            </div>
            """)

            a, b, c = st.columns(3)

            with a:
                st.markdown("**City**")
                st.write(city)
                st.markdown("**Locality**")
                st.write(locality)

            with b:
                st.markdown("**Property type**")
                st.write(property_type)
                st.markdown("**Built-up area**")
                st.write(f"{area_sqft:,} sq. ft.")

            with c:
                st.markdown("**Bedrooms**")
                st.write(bedrooms)
                st.markdown("**Bathrooms**")
                st.write(bathrooms)

            with st.expander("View complete property details"):
                detail_col1, detail_col2 = st.columns(2)

                with detail_col1:
                    st.markdown(f"**Property condition:** {condition}")
                    st.markdown(f"**Furnished status:** {furnished}")
                    st.markdown(f"**Property age:** {age} years")
                    st.markdown(f"**Parking spaces:** {parking}")

                with detail_col2:
                    st.markdown(f"**Property floor:** {floor}")
                    st.markdown(f"**Total floors:** {total_floors}")
                    st.markdown(
                        f"**Distance to city center:** {distance_center:.2f} km"
                    )
                    st.markdown(
                        f"**Distance to main road:** {distance_road:.2f} km"
                    )

            with st.expander("Technical model information"):
                saved_model_input = st.session_state.last_model_input
                saved_numeric_values = st.session_state.last_numeric_values or {}
                saved_categories = st.session_state.last_selected_categories or {}

                st.write(
                    "Model feature count:",
                    len(feature_names)
                )

                if saved_model_input is not None:
                    st.write(
                        "Input feature count:",
                        saved_model_input.shape[1]
                    )

                    st.write(
                        "Feature order matching:",
                        list(saved_model_input.columns) == feature_names
                    )
                else:
                    st.warning("Model input details are not available for this run.")

                st.write("Numeric inputs:")
                render_readable_json(saved_numeric_values)

                st.write("Selected categories:")
                render_readable_json(saved_categories)

                st.caption(
                    "The input is prepared in the exact feature "
                    "order expected by the trained XGBoost model."
                )

        else:
            st.error(
                "The model returned a non-positive or invalid prediction."
            )

            st.warning(
                f"Raw model output: "
                f"{st.session_state.last_prediction:.4f} Lakhs"
            )

            st.info(
                "This is not a valid property price. "
                "The prediction is not artificially corrected."
            )

        if st.session_state.scroll_to_result:
            scroll_to_element("prediction-result")
            st.session_state.scroll_to_result = False

    footer()

elif page == "📊 Project Overview":
    page_header(
        "THE PROJECT",
        "Property Price Prediction",
        "An academic machine-learning project that estimates property prices using property and location characteristics."
    )

    section_heading("📈 Dataset at a glance")

    a, b, c, d = st.columns(4)

    a.metric(
        "Dataset records",
        f"{len(df):,}"
    )

    b.metric(
        "Cities",
        f"{df['City'].nunique():,}"
    )

    c.metric(
        "Localities",
        f"{df['Area_Locality'].nunique():,}"
    )

    d.metric(
        "Model features",
        f"{len(feature_names):,}"
    )

    section_heading("🎯 Project objective")

    st.html("""
    <div class="glass-card">
        <h3>Estimate property listing prices</h3>
        <p>
            The system uses property characteristics such as area,
            bedrooms, bathrooms, age, floor, parking, property
            condition, furnishing status and location to estimate
            a property's listed price in lakhs.
        </p>
    </div>
    """)

    section_heading("🧠 Machine-learning approach")

    col1, col2 = st.columns(2)

    with col1:
        st.html("""
        <div class="glass-card">
            <div style="
                font-size:12px;
                color:var(--caption);
                font-weight:800;
            ">
                ALGORITHM
            </div>
            <h2>XGBoost Regressor</h2>
            <p>
                A gradient-boosted decision-tree regression model
                used to predict continuous numerical values.
            </p>
        </div>
        """)

    with col2:
        st.html("""
        <div class="glass-card">
            <div style="
                font-size:12px;
                color:var(--caption);
                font-weight:800;
            ">
                PREDICTION TARGET
            </div>
            <h2>Listed_Price_Lakhs</h2>
            <p>
                The model estimates property listing price,
                expressed in lakhs.
            </p>
        </div>
        """)

    section_heading("🗺️ Cities in the dataset")

    city_counts = (
        df["City"]
        .value_counts()
        .rename_axis("City")
        .reset_index(name="Records")
    )

    st.dataframe(
        city_counts,
        width="stretch",
        hide_index=True
    )

    footer()

else:
    page_header(
        "ABOUT ESTATEIQ",
        "A clearer view of property value.",
        "A simple interactive interface connecting a trained regression model with property details."
    )

    section_heading("💎 What this application does")

    st.html("""
    <div class="glass-card">
        <h3>From property details to an estimate</h3>
        <p>
            EstateIQ accepts a property's location and physical
            characteristics, prepares the model input in the
            feature order expected by the trained XGBoost model,
            and displays its estimated listed price.
        </p>
    </div>
    """)

    section_heading("⚙️ How to use")

    steps = [
        (
            "01",
            "Choose a city",
            "Select the city where the property is located."
        ),
        (
            "02",
            "Choose a locality",
            "The locality list updates according to the selected city."
        ),
        (
            "03",
            "Enter property details",
            "Provide area, rooms, age, condition, furnishing, floors and distances."
        ),
        (
            "04",
            "Estimate price",
            "Click Estimate property price to view the model output."
        )
    ]

    for number, title, description in steps:
        st.html(f"""
        <div class="glass-card"
             style="
                margin-bottom:12px;
                display:flex;
                gap:20px;
                align-items:center;
             ">
            <div style="
                font-size:27px;
                font-weight:800;
                color:var(--accent);
            ">
                {number}
            </div>

            <div>
                <b>{html.escape(title)}</b>
                <div style="
                    color:var(--muted);
                    margin-top:5px;
                ">
                    {html.escape(description)}
                </div>
            </div>
        </div>
        """)

    section_heading("⚠️ Important note")

    st.warning(
        "Predictions are estimates based on the available dataset "
        "and trained model. They are not official valuations, "
        "sale offers, or guarantees of market price."
    )

    footer()