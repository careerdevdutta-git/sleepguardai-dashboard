import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

STAGE_ORDER = ["Wake", "N1", "N2", "N3", "REM"]
STAGE_TO_NUM = {s: i for i, s in enumerate(STAGE_ORDER)}

BAND_PALETTE = {
    "Delta": "#2563EB",
    "Theta": "#16A34A",
    "Alpha": "#7C3AED",
    "Sigma": "#EA580C",
    "Beta": "#0891B2",
}


def inject_custom_css() -> None:
    """Apply clean MedTech visual styling using safe custom classes."""
    css = (
        "<style>"
        ".block-container {padding-top: 3rem; padding-bottom: 1.8rem; max-width: 1320px;}"
        "[data-testid='stHeaderActionElements'] {display: none !important;}"
        "section[data-testid='stSidebar'] [data-testid='stSidebarContent'] {padding-top: 1.1rem;}"
        "section[data-testid='stSidebar'] [data-testid='stVerticalBlock'] {gap: 0.35rem !important;}"
        "section[data-testid='stSidebar'] .stButton,"
        "section[data-testid='stSidebar'] [data-testid='stButton'] {width: 100% !important; margin: 0 !important;}"
        "section[data-testid='stSidebar'] .stButton button,"
        "section[data-testid='stSidebar'] [data-testid='stButton'] button {"
        "display: flex !important; justify-content: flex-start !important;"
        "align-items: center !important; text-align: left !important; width: 100% !important;"
        "padding: 0.5rem 0.75rem !important; border-radius: 10px !important;"
        "font-size: 0.92rem !important; gap: 0.55rem !important;"
        "transition: background-color 0.15s ease, color 0.15s ease !important;}"
        "section[data-testid='stSidebar'] .stButton button > div,"
        "section[data-testid='stSidebar'] [data-testid='stButton'] button > div {"
        "display: flex !important; justify-content: flex-start !important;"
        "align-items: center !important; text-align: left !important;}"
        "section[data-testid='stSidebar'] .stButton button[kind='tertiary'],"
        "section[data-testid='stSidebar'] button[data-testid='stBaseButton-tertiary'],"
        "section[data-testid='stSidebar'] button[data-testid='baseButton-tertiary'] {"
        "color: #CBD5E1 !important; background-color: transparent !important;"
        "border: 1px solid transparent !important; box-shadow: none !important;}"
        "section[data-testid='stSidebar'] .stButton button[kind='tertiary']:hover,"
        "section[data-testid='stSidebar'] button[data-testid='stBaseButton-tertiary']:hover,"
        "section[data-testid='stSidebar'] button[data-testid='baseButton-tertiary']:hover {"
        "color: #FFFFFF !important; background-color: rgba(255, 255, 255, 0.08) !important;}"
        "section[data-testid='stSidebar'] .stButton button[kind='primary'],"
        "section[data-testid='stSidebar'] button[data-testid='stBaseButton-primary'],"
        "section[data-testid='stSidebar'] button[data-testid='baseButton-primary'] {"
        "color: #FFFFFF !important; background-color: rgba(20, 184, 166, 0.18) !important;"
        "border: 1px solid rgba(45, 212, 191, 0.45) !important; font-weight: 600 !important;"
        "box-shadow: none !important;}"
        "section[data-testid='stSidebar'] .stButton button[kind='primary'] span[data-testid='stIconMaterial'],"
        "section[data-testid='stSidebar'] button[data-testid='stBaseButton-primary'] span[data-testid='stIconMaterial'],"
        "section[data-testid='stSidebar'] button[data-testid='baseButton-primary'] span[data-testid='stIconMaterial'] {"
        "color: #2DD4BF !important;}"
        ".sg-sb-brand {padding: 0.75rem 0.85rem; margin-bottom: 0.75rem; border-radius: 0.65rem;"
        "background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(255, 255, 255, 0.10);}"
        ".sg-sb-title {color: #FFFFFF; font-size: 1.18rem; font-weight: 700; letter-spacing: 0.01em; margin: 0;}"
        ".sg-sb-sub {color: #99F6E4; font-size: 0.75rem; margin: 0.15rem 0 0 0;}"
        ".sg-sb-foot {padding: 0.75rem 0.8rem; margin-top: 0.75rem; border-radius: 0.6rem;"
        "background: rgba(255, 255, 255, 0.05); border: 1px solid rgba(255, 255, 255, 0.10);"
        "color: #CBD5E1; font-size: 0.78rem; line-height: 1.45;}"
        ".sg-header {display: flex !important; flex-direction: row !important; flex-wrap: nowrap !important;"
        "align-items: center !important; justify-content: space-between !important; gap: 1rem;"
        "background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 5px solid #0B2545;"
        "border-radius: 0.75rem; padding: 0.9rem 1.25rem; margin-bottom: 0.9rem;"
        "box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05); width: 100%;}"
        ".sg-header-left {flex: 1 1 auto !important; width: auto !important; min-width: 0 !important;}"
        ".sg-header-title {margin: 0; font-size: 1.5rem; font-weight: 700; color: #0B2545; line-height: 1.2;}"
        ".sg-header-sub {margin: 0.2rem 0 0 0; font-size: 0.83rem; color: #475569;}"
        ".sg-pill {display: inline-block; flex: 0 0 auto !important; width: auto !important;"
        "margin-left: auto !important; padding: 0.34rem 0.85rem; border-radius: 999px;"
        "font-size: 0.75rem; font-weight: 700; letter-spacing: 0.04em; white-space: nowrap;}"
        ".sg-pill-demo {background: #CCFBF1; color: #0F766E; border: 1px solid #5EEAD4;}"
        ".sg-pill-research {background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD;}"
        ".sg-pill-warn {background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D;}"
        "@media (max-width: 900px) {.sg-header {flex-wrap: wrap !important;} .sg-pill {margin-left: 0 !important;}}"
        ".sg-kpi {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 0.75rem;"
        "padding: 0.88rem 1rem 0.82rem 1rem; min-height: 118px; margin-bottom: 0.65rem;"
        "display: flex; flex-direction: column; justify-content: space-between;"
        "box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);}"
        ".sg-kpi-label {font-size: 0.79rem; font-weight: 600; color: #475569; margin: 0 0 0.3rem 0;"
        "white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}"
        ".sg-kpi-value {font-size: 1.48rem; font-weight: 700; color: #0F172A; line-height: 1.2; margin: 0 0 0.45rem 0;}"
        ".sg-kpi-sub {display: inline-block; align-self: flex-start; max-width: 100%;"
        "padding: 0.18rem 0.55rem; border-radius: 999px; font-size: 0.73rem; font-weight: 600;"
        "white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}"
        ".sg-prov {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 0.65rem;"
        "padding: 0.62rem 0.95rem; margin-bottom: 0.8rem; display: flex; flex-wrap: wrap;"
        "gap: 0.5rem 1.25rem; align-items: center; font-size: 0.8rem; color: #334155;"
        "box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);}"
        ".sg-prov code {background: #F1F5F9; padding: 0.1rem 0.35rem; border-radius: 0.25rem; font-size: 0.76rem;}"
        ".sg-section-title {font-size: 1rem; font-weight: 700; color: #0B2545; margin: 0 0 0.5rem 0;}"
        ".sg-row {display: flex; align-items: center; justify-content: space-between;"
        "padding: 0.42rem 0; border-bottom: 1px solid #F1F5F9; font-size: 0.87rem; color: #1E293B;}"
        ".sg-row:last-child {border-bottom: none;}"
        ".sg-chip {background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0; border-radius: 999px;"
        "padding: 0.14rem 0.6rem; font-size: 0.73rem; font-weight: 600; white-space: nowrap;}"
        ".sg-disclaimer {background: #EFF6FF; border: 1px solid #BFDBFE; color: #1E3A8A;"
        "border-radius: 0.6rem; padding: 0.6rem 0.95rem; font-size: 0.83rem; font-weight: 500;"
        "text-align: center; margin-top: 1rem;}"
        "</style>"
    )
    st.markdown(css, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render clean navy-sidebar brand card."""
    brand_html = (
        "<div class='sg-sb-brand'>"
        "<p class='sg-sb-title'>&#129504; SleepGuardAI</p>"
        "<p class='sg-sb-sub'>Research Dashboard &middot; KIIT-DU</p>"
        "</div>"
    )
    st.sidebar.markdown(brand_html, unsafe_allow_html=True)


def render_sidebar_footer() -> None:
    """Render compact scope note at bottom of sidebar."""
    foot_html = (
        "<div class='sg-sb-foot'>"
        "<strong style='color:#FFFFFF;'>COIR (MedTech) &middot; KIIT-DU</strong><br>"
        "Displays pre-computed outputs from separate EEG pipelines. No datasets are merged and no clinical claims are made."
        "</div>"
    )
    st.sidebar.markdown(foot_html, unsafe_allow_html=True)


def render_app_header(status_label: str) -> None:
    """Render single-line top title banner with crisp right-aligned status pill."""
    s_lower = status_label.lower()
    if "demo" in s_lower:
        pill_cls = "sg-pill-demo"
    elif "research" in s_lower:
        pill_cls = "sg-pill-research"
    else:
        pill_cls = "sg-pill-warn"

    safe_status = html.escape(status_label.upper())
    header_html = (
        "<div class='sg-header'>"
        "<div class='sg-header-left'>"
        "<p class='sg-header-title'>SleepGuardAI &nbsp;|&nbsp; Research Dashboard</p>"
        "<p class='sg-header-sub'>Research prototype only. Not for diagnosis, treatment decisions or emergency use.</p>"
        "</div>"
        f"<span class='sg-pill {pill_cls}'>{safe_status} &middot; RESEARCH ONLY</span>"
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    subtext: str,
    accent: str = "#0F766E",
    sub_bg: str = "#F1F5F9",
    sub_color: str = "#475569",
) -> None:
    """Render a crisp top-accent KPI card with equal height and no clipping."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtext)
    card_html = (
        f"<div class='sg-kpi' style='border-top: 4px solid {accent};'>"
        f"<p class='sg-kpi-label' title='{safe_label}'>{safe_label}</p>"
        f"<p class='sg-kpi-value'>{safe_value}</p>"
        f"<span class='sg-kpi-sub' style='background:{sub_bg}; color:{sub_color};' title='{safe_sub}'>{safe_sub}</span>"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_footer_disclaimer() -> None:
    """Render persistent non-diagnostic notice bar matching Figure 1."""
    footer_html = (
        "<div class='sg-disclaimer'>"
        "&#9432;&nbsp; Research prototype &mdash; not a medical diagnosis or clinical risk score."
        "</div>"
    )
    st.markdown(footer_html, unsafe_allow_html=True)


def style_plotly_fig(fig: go.Figure, height: int = 340, show_legend: bool = True) -> go.Figure:
    """Apply consistent clean MedTech typography, spacing, and grid styling to Plotly figures."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="sans-serif", color="#0F172A", size=12),
        title=dict(font=dict(size=14, color="#0B2545"), x=0.0, xanchor="left"),
        margin=dict(l=48, r=16, t=44, b=48),
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", linecolor="#CBD5E1")
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", linecolor="#CBD5E1")
    return fig


def build_hypnogram_fig(
    df: pd.DataFrame,
    title: str,
    stage_col: str = "stage",
    line_color: str = "#1E3A8A",
    height: int = 320,
) -> go.Figure:
    """Build a crisp stair-step hypnogram with Wake/NREM/REM background bands."""
    plot_df = df.dropna(subset=[stage_col]).copy()
    plot_df["stage_num"] = plot_df[stage_col].astype(str).map(STAGE_TO_NUM)
    plot_df = plot_df.dropna(subset=["stage_num"])

    fig = go.Figure()

    # Pastel background bands matching Figure 1 (Wake / NREM / REM)
    fig.add_hrect(y0=-0.5, y1=0.5, fillcolor="rgba(245, 158, 11, 0.13)", line_width=0, layer="below")
    fig.add_hrect(y0=0.5, y1=3.5, fillcolor="rgba(59, 130, 246, 0.09)", line_width=0, layer="below")
    fig.add_hrect(y0=3.5, y1=4.5, fillcolor="rgba(139, 92, 246, 0.13)", line_width=0, layer="below")

    custom_cols = [stage_col, "epoch"]
    if "quality_score" in plot_df.columns:
        custom_cols.append("quality_score")
        hover_tpl = (
            "<b>Stage:</b> %{customdata[0]}<br>"
            "<b>Time:</b> %{x:.2f} hrs (Epoch %{customdata[1]})<br>"
            "<b>Quality:</b> %{customdata[2]:.3f}<extra></extra>"
        )
    else:
        hover_tpl = (
            "<b>Stage:</b> %{customdata[0]}<br>"
            "<b>Time:</b> %{x:.2f} hrs (Epoch %{customdata[1]})<extra></extra>"
        )

    fig.add_trace(
        go.Scatter(
            x=plot_df["time_hours"],
            y=plot_df["stage_num"],
            mode="lines",
            line=dict(shape="hv", color=line_color, width=2.0),
            name=stage_col.replace("_", " ").title(),
            showlegend=False,
            customdata=plot_df[custom_cols].values,
            hovertemplate=hover_tpl,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=10, color="rgba(245, 158, 11, 0.55)", symbol="square"),
            name="Wake",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=10, color="rgba(59, 130, 246, 0.45)", symbol="square"),
            name="NREM (N1-N3)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=10, color="rgba(139, 92, 246, 0.55)", symbol="square"),
            name="REM",
        )
    )

    fig.update_yaxes(
        tickmode="array",
        tickvals=[0, 1, 2, 3, 4],
        ticktext=STAGE_ORDER,
        range=[-0.5, 4.5],
        title="Sleep Stage",
    )
    fig.update_xaxes(title="Time from Recording Start (Hours)")
    fig.update_layout(title=title)

    fig = style_plotly_fig(fig, height=height, show_legend=True)
    # Place 3-item zone legend cleanly below the X-axis so it stays clear of the title
    fig.update_layout(
        margin=dict(l=52, r=16, t=42, b=82),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.30,
            xanchor="center",
            x=0.5,
        ),
    )
    return fig
