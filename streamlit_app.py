from __future__ import annotations

from functools import partial
import json
import os
import signal
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dband_core import (
    build_publication_plot,
    build_cohp_plot,
    build_spin_resolved_plot,
    calculate_icohp,
    calculate_dband_center,
    calculate_spin_dband_centers,
    discover_candidate_files,
    export_bundle,
    figure_bytes,
    first_curve_from_source,
    interpretation_text,
    load_dos_source,
    manuscript_sentence,
    origin_ready_plot_table,
    prepare_curve,
    prepare_signed_xy_curve,
    prepare_spin_resolved_curves,
    sanitize_label,
)


st.set_page_config(page_title="d-Band Studio", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; max-width: 1320px;}
    div[data-testid="stMetric"] {
        background: rgba(247, 248, 250, 0.96);
        border: 1px solid #E6E8EB;
        padding: 12px 14px;
        border-radius: 8px;
        color: #15181C;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] p,
    div[data-testid="stMetric"] div {color: #15181C;}
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def read_uploaded_files(files) -> dict[str, pd.DataFrame]:
    curves = {}
    for uploaded in files:
        loaded = load_dos_source(uploaded.getvalue(), uploaded.name)
        curves.update(loaded)
    return curves


def read_folder_files(folder: str, limit: int) -> dict[str, pd.DataFrame]:
    curves = {}
    for path in discover_candidate_files(folder, max_files=limit):
        try:
            loaded = load_dos_source(path)
        except Exception:
            continue
        for label, frame in loaded.items():
            curves[f"{path.name} | {label}"] = frame
    return curves


st.title("d-Band Studio")
download_button = partial(st.download_button, on_click="ignore")

with st.sidebar:
    if os.environ.get("DBAND_DESKTOP") == "1" and st.button("Quit d-Band Studio"):
        os.kill(os.getpid(), signal.SIGTERM)
    st.header("Import")
    analysis_mode = st.radio("Analysis mode", ["Single DOS / PDOS", "Spin-resolved up/down files", "pCOHP / -ICOHP"], index=0)
    uploaded_files = st.file_uploader(
        "Upload DOS, PDOS, .xy, .csv, .dat, CASTEP-style text, or VASP DOSCAR",
        accept_multiple_files=True,
    )
    spin_up_file = None
    spin_down_file = None
    if analysis_mode == "Spin-resolved up/down files":
        spin_up_file = st.file_uploader("Spin-up DOS TXT/CSV/XY", key="spin_up_file")
        spin_down_file = st.file_uploader("Spin-down DOS TXT/CSV/XY", key="spin_down_file")
    folder = st.text_input("Calculation folder", value=str(Path.cwd()))
    scan_limit = st.slider("Maximum files to scan", 5, 200, 40, step=5)
    scan_folder = st.button("Auto-import from folder", use_container_width=True)

    st.header("Analysis")
    fermi_level = st.number_input("Fermi level (eV)", value=0.0, step=0.05, format="%.4f")
    energy_shift = st.radio("Energy axis", ["Set E_F to 0 eV", "Use absolute energies"], index=0)
    normalize = st.checkbox("Normalize DOS area", value=False)
    smooth_window = st.slider("Smoothing window", 1, 51, 1, step=2)

    st.header("Plot")
    title = st.text_input("Plot title", "")
    font_family = st.selectbox("Font", ["Times New Roman", "Arial", "Helvetica", "DejaVu Sans"])
    font_size = st.slider("Font size", 5, 24, 7)
    title_font_size = st.slider("Title font size", 6, 30, 8)
    axis_label_size = st.slider("Axis label font size", 6, 28, 7)
    tick_label_size = st.slider("Tick label font size", 5, 24, 6)
    math_fontset = st.selectbox("Math font", ["stix", "dejavusans", "cm", "dejavuserif"])
    line_color = st.color_picker("DOS line", "#005BBB")
    fill_color = st.color_picker("DOS fill", "#8BC6EC")
    fill_top_color = st.color_picker("Gradient top", "#005BBB")
    center_color = st.color_picker("d-band center", "#D1495B")
    show_occupied = st.checkbox("Shade occupied states", value=True)
    show_unoccupied = st.checkbox("Shade unoccupied states", value=False)

if analysis_mode == "Spin-resolved up/down files":
    try:
        if spin_up_file and spin_down_file:
            up_label_raw, up_raw = first_curve_from_source(spin_up_file.getvalue(), spin_up_file.name)
            down_label_raw, down_raw = first_curve_from_source(spin_down_file.getvalue(), spin_down_file.name)
        else:
            combined_file = spin_up_file or (uploaded_files[0] if uploaded_files and len(uploaded_files) == 1 else None)
            if combined_file is None:
                st.info("Upload either two files (spin-up and spin-down) or one combined 4-column file: E_up DOS_up E_down DOS_down.")
                st.stop()
            combined_curves = load_dos_source(combined_file.getvalue(), combined_file.name)
            up_key = next((key for key in combined_curves if "spin_up" in key.lower()), None)
            down_key = next((key for key in combined_curves if "spin_down" in key.lower()), None)
            if not up_key or not down_key:
                st.info("The combined file was read, but it did not look like E_up DOS_up E_down DOS_down. Upload separate spin-up and spin-down files instead.")
                st.stop()
            up_label_raw, down_label_raw = up_key, down_key
            up_raw, down_raw = combined_curves[up_key], combined_curves[down_key]
        spin_curve, effective_fermi = prepare_spin_resolved_curves(up_raw, down_raw, fermi_level, energy_shift, normalize, smooth_window)
    except Exception as exc:
        st.error(f"Spin-resolved import failed: {exc}")
        st.stop()

    left, right = st.columns([0.28, 0.72], gap="large")
    with left:
        material = st.text_input("Material or active site label", "spin_resolved_dos")
        spin_default_min = float(spin_curve["Energy_eV"].min())
        spin_default_max = float(spin_curve["Energy_eV"].max())
        st.subheader("d-band integration range")
        use_spin_integration_range = st.checkbox("Use these min/max values for d-band center", value=True, key="spin_use_dband_range")
        spin_dband_min = st.number_input("d-band range minimum (eV)", value=spin_default_min, step=0.1, format="%.4f", disabled=not use_spin_integration_range, key="spin_dband_min")
        spin_dband_max = st.number_input("d-band range maximum (eV)", value=spin_default_max, step=0.1, format="%.4f", disabled=not use_spin_integration_range, key="spin_dband_max")
        st.caption("Put any range you want, for example -10 to +2 eV. This changes the d-band center calculation, not only the plot view.")
        spin_integration_min = spin_dband_min if use_spin_integration_range else None
        spin_integration_max = spin_dband_max if use_spin_integration_range else None
        try:
            spin_results = calculate_spin_dband_centers(spin_curve, effective_fermi, spin_integration_min, spin_integration_max)
        except Exception as exc:
            st.error(f"Spin d-band center calculation failed: {exc}")
            st.stop()
        st.metric("Spin-up d-band center", f"{spin_results['spin_up'].trapz_center:.3f} eV")
        st.metric("Spin-down d-band center", f"{spin_results['spin_down'].trapz_center:.3f} eV")
        st.metric("Spin-summed center", f"{spin_results['spin_summed'].trapz_center:.3f} eV")
        st.metric("Magnetic DOS moment", f"{(spin_results['spin_up'].filling - spin_results['spin_down'].filling):.3f}")

        default_x_label = "$E - E_F$ (eV)" if energy_shift == "Set E_F to 0 eV" else "Energy (eV)"
        with st.expander("Spin plot labels", expanded=True):
            x_label = st.text_input("X-axis label", default_x_label)
            y_label = st.text_input("Y-axis label", "Spin-resolved DOS (states eV$^{-1}$)")
            up_legend_label = st.text_input("Spin-up legend label", "$d$-DOS spin $\\uparrow$")
            down_legend_label = st.text_input("Spin-down legend label", "$d$-DOS spin $\\downarrow$")
            total_legend_label = st.text_input("Spin-summed legend label", "$d$-DOS total")
            show_total_spin = st.checkbox("Show spin-summed DOS", value=True)
            legend_location = st.selectbox("Legend position", ["Best", "Upper right", "Upper left", "Lower left", "Lower right", "Outside right", "Manual"], key="spin_legend_loc")
            if legend_location == "Manual":
                legend_x = st.slider("Legend X", 0.0, 1.2, 0.98, 0.01, key="spin_lx")
                legend_y = st.slider("Legend Y", 0.0, 1.2, 0.98, 0.01, key="spin_ly")
            else:
                legend_x, legend_y = 0.98, 0.98
            legend_frame = st.checkbox("Legend frame", value=False, key="spin_legend_frame")
            legend_columns = st.slider("Legend columns", 1, 4, 1, key="spin_legend_cols")
            legend_font_size = st.slider("Legend font size", 6, 24, max(font_size - 1, 6), key="spin_legend_size")

        default_x_min = float(spin_curve["Energy_eV"].min())
        default_x_max = float(spin_curve["Energy_eV"].max())
        default_y_abs = float(max(spin_curve["DOS_up"].max(), spin_curve["DOS_down"].max(), spin_curve["DOS_total"].max()) * 1.16)
        with st.expander("Spin plot axes", expanded=False):
            use_x_limits = st.checkbox("Manual X limits", value=False, key="spin_use_x")
            x_min = st.number_input("X minimum", value=default_x_min, step=0.1, format="%.4f", disabled=not use_x_limits, key="spin_xmin")
            x_max = st.number_input("X maximum", value=default_x_max, step=0.1, format="%.4f", disabled=not use_x_limits, key="spin_xmax")
            use_y_limits = st.checkbox("Manual Y limits", value=False, key="spin_use_y")
            y_min = st.number_input("Y minimum", value=-default_y_abs, step=0.1, format="%.4f", disabled=not use_y_limits, key="spin_ymin")
            y_max = st.number_input("Y maximum", value=default_y_abs, step=0.1, format="%.4f", disabled=not use_y_limits, key="spin_ymax")
            x_tick_step = st.number_input("X major tick spacing, 0 = auto", min_value=0.0, value=0.0, step=0.1, format="%.4f", key="spin_xtick")
            y_tick_step = st.number_input("Y major tick spacing, 0 = auto", min_value=0.0, value=0.0, step=0.1, format="%.4f", key="spin_ytick")
            grid_mode = st.selectbox("Grid", ["No grid", "Major grid", "Major + minor grid"], key="spin_grid")
            tick_direction = st.selectbox("Tick direction", ["out", "in", "inout"], key="spin_tickdir")

        with st.expander("Spin figure and export", expanded=False):
            figure_width_cm = st.number_input("Figure width (cm)", min_value=4.0, max_value=40.0, value=6.0, step=0.5, key="spin_w")
            figure_height_cm = st.number_input("Figure height (cm)", min_value=4.0, max_value=40.0, value=4.5, step=0.5, key="spin_h")
            export_dpi = st.slider("Image export DPI", 150, 1200, 600, step=50, key="spin_dpi")
            background = st.selectbox("Background", ["White", "Transparent"], key="spin_bg")

    x_limits = (x_min, x_max) if use_x_limits and x_min < x_max else None
    y_limits = (y_min, y_max) if use_y_limits and y_min < y_max else None
    with right:
        fig = build_spin_resolved_plot(
            spin_curve,
            spin_results,
            title=title,
            up_label=up_legend_label,
            down_label=down_legend_label,
            total_label=total_legend_label,
            font_family=font_family,
            font_size=font_size,
            title_font_size=title_font_size,
            axis_label_size=axis_label_size,
            tick_label_size=tick_label_size,
            math_fontset=math_fontset,
            up_color=line_color,
            down_color=center_color,
            total_color="#222222",
            fill_alpha=0.28,
            show_total=show_total_spin,
            x_label=x_label,
            y_label=y_label,
            figure_width_cm=figure_width_cm,
            figure_height_cm=figure_height_cm,
            x_limits=x_limits,
            y_limits=y_limits,
            x_tick_step=x_tick_step if x_tick_step > 0 else None,
            y_tick_step=y_tick_step if y_tick_step > 0 else None,
            grid_mode=grid_mode,
            tick_direction=tick_direction,
            legend_location=legend_location,
            legend_anchor=(legend_x, legend_y),
            legend_frame=legend_frame,
            legend_columns=legend_columns,
            legend_font_size=legend_font_size,
            background=background,
        )
        st.pyplot(fig, clear_figure=False)

    tabs = st.tabs(["Spin Data", "Spin Results", "Export"])
    with tabs[0]:
        st.dataframe(spin_curve, use_container_width=True, height=320)
    with tabs[1]:
        spin_frame = pd.DataFrame(
            [
                {
                    "channel": "spin_up",
                    "d_band_center_eV": spin_results["spin_up"].trapz_center,
                    "occupied_center_eV": spin_results["spin_up"].occupied_center,
                    "integrated_dos": spin_results["spin_up"].filling,
                    "integration_min_eV": spin_results["spin_up"].energy_min,
                    "integration_max_eV": spin_results["spin_up"].energy_max,
                },
                {
                    "channel": "spin_down",
                    "d_band_center_eV": spin_results["spin_down"].trapz_center,
                    "occupied_center_eV": spin_results["spin_down"].occupied_center,
                    "integrated_dos": spin_results["spin_down"].filling,
                    "integration_min_eV": spin_results["spin_down"].energy_min,
                    "integration_max_eV": spin_results["spin_down"].energy_max,
                },
                {
                    "channel": "spin_summed",
                    "d_band_center_eV": spin_results["spin_summed"].trapz_center,
                    "occupied_center_eV": spin_results["spin_summed"].occupied_center,
                    "integrated_dos": spin_results["spin_summed"].filling,
                    "integration_min_eV": spin_results["spin_summed"].energy_min,
                    "integration_max_eV": spin_results["spin_summed"].energy_max,
                },
            ]
        )
        st.dataframe(spin_frame, use_container_width=True, key=f"spin_results_{spin_results['spin_summed'].energy_min:.4f}_{spin_results['spin_summed'].energy_max:.4f}_{spin_results['spin_summed'].trapz_center:.6f}")
    with tabs[2]:
        label = sanitize_label(material or "spin_resolved_dos")
        transparent = background == "Transparent"
        facecolor = "none" if transparent else "white"
        download_button("Download spin-resolved plotted data CSV", spin_curve.to_csv(index=False), f"{label}_spin_resolved_data.csv", "text/csv")
        download_button("Download spin d-band centers CSV", spin_frame.to_csv(index=False), f"{label}_spin_dband_centers.csv", "text/csv")
        download_button(f"Download PNG ({export_dpi} DPI)", figure_bytes(fig, "png", export_dpi, transparent, facecolor), f"{label}_spin_resolved_plot.png", "image/png")
        download_button("Download PDF", figure_bytes(fig, "pdf", export_dpi, transparent, facecolor), f"{label}_spin_resolved_plot.pdf", "application/pdf")
        download_button("Download SVG", figure_bytes(fig, "svg", export_dpi, transparent, facecolor), f"{label}_spin_resolved_plot.svg", "image/svg+xml")
    plt.close(fig)
    st.stop()

if analysis_mode == "pCOHP / -ICOHP":
    if not uploaded_files:
        st.info("Upload a pCOHP or -pCOHP XY file. Supported simple formats include E pCOHP or E pCOHP1 pCOHP2 ...")
        st.stop()
    try:
        cohp_curves = read_uploaded_files(uploaded_files)
    except Exception as exc:
        st.error(f"pCOHP import failed: {exc}")
        st.stop()
    if not cohp_curves:
        st.error("No readable pCOHP curves were found.")
        st.stop()

    left, right = st.columns([0.28, 0.72], gap="large")
    with left:
        cohp_selected = st.selectbox("pCOHP curve", list(cohp_curves.keys()))
        material = st.text_input("Bond / material label", sanitize_label(cohp_selected))
        raw_cohp = cohp_curves[cohp_selected].rename(columns={"DOS": "COHP"})
        cohp_value_column = "COHP"
        cohp_curve = prepare_signed_xy_curve(raw_cohp[["Energy_eV", cohp_value_column]], cohp_value_column, fermi_level, energy_shift, smooth_window, "COHP")
        effective_fermi = cohp_curve.attrs.get("effective_fermi", fermi_level)

        default_min = float(cohp_curve["Energy_eV"].min())
        default_max = float(effective_fermi)
        with st.expander("-ICOHP calculation", expanded=True):
            input_convention = st.selectbox(
                "Input data convention",
                ["pCOHP / COHP input: bonding negative", "-pCOHP / -COHP input: bonding positive"],
                help="For publication plots, the app displays -pCOHP so bonding contributions are positive and antibonding contributions are negative.",
            )
            integration_min = st.number_input("-ICOHP integration minimum (eV)", value=default_min, step=0.1, format="%.4f")
            integration_max = st.number_input("-ICOHP integration maximum (eV)", value=default_max, step=0.1, format="%.4f")
            show_integration_window = st.checkbox("Shade -ICOHP window", value=True)

        if input_convention.startswith("pCOHP"):
            cohp_curve["COHP"] = -cohp_curve["COHP"]
            source_note = "Input pCOHP values were multiplied by -1 for the displayed -pCOHP plot."
        else:
            source_note = "Input values were treated as already being -pCOHP."
        cohp_curve = cohp_curve.rename(columns={"COHP": "-pCOHP"})
        cohp_curve["COHP"] = cohp_curve["-pCOHP"]
        convention = "-pCOHP plot: bonding is positive"
        try:
            icohp = calculate_icohp(
                cohp_curve["Energy_eV"].to_numpy(),
                cohp_curve["COHP"].to_numpy(),
                integration_min,
                integration_max,
                convention,
            )
        except Exception as exc:
            st.error(f"ICOHP calculation failed: {exc}")
            st.stop()

        st.metric("-ICOHP", f"{icohp['minus_icohp']:.4f}")
        st.metric("Raw integral ∫(-pCOHP)dE", f"{icohp['icohp_raw_integral']:.4f}")
        st.metric("-pCOHP at upper limit", f"{icohp['cohp_at_fermi']:.4f}")
        st.caption(source_note)

        default_x_label = "$E - E_F$ (eV)" if energy_shift == "Set E_F to 0 eV" else "Energy (eV)"
        with st.expander("pCOHP labels and legend", expanded=True):
            x_label = st.text_input("X-axis label", default_x_label, key="cohp_xlab")
            y_label = st.text_input("Y-axis label", "$-pCOHP$", key="cohp_ylab")
            cohp_legend_label = st.text_input("-pCOHP legend label", cohp_selected, key="cohp_leg_label")
            bonding_label = st.text_input("Bonding region legend", "Bonding orbitals (-pCOHP > 0)", key="cohp_bond_label")
            antibonding_label = st.text_input("Antibonding region legend", "Antibonding orbitals (-pCOHP < 0)", key="cohp_antibond_label")
            icohp_label = st.text_input("Integrated area legend", "$-ICOHP$", key="cohp_icohp_label")
            legend_title = st.text_input("Legend title", "", key="cohp_leg_title")
            legend_font_family = st.selectbox("Legend font", ["Same as plot", "Arial", "Helvetica", "DejaVu Sans", "Times New Roman"], index=0, key="cohp_leg_font")
            legend_font_size = st.slider("Legend font size", 6, 24, max(font_size - 1, 6), key="cohp_leg_size")
            legend_location = st.selectbox("Legend position", ["Best", "Upper right", "Upper left", "Lower left", "Lower right", "Outside right", "Manual"], key="cohp_leg_loc")
            if legend_location == "Manual":
                legend_x = st.slider("Legend X", 0.0, 1.2, 0.98, 0.01, key="cohp_lx")
                legend_y = st.slider("Legend Y", 0.0, 1.2, 0.98, 0.01, key="cohp_ly")
            else:
                legend_x, legend_y = 0.98, 0.98
            legend_frame = st.checkbox("Legend frame", value=False, key="cohp_leg_frame")
            legend_columns = st.slider("Legend columns", 1, 4, 1, key="cohp_leg_cols")

        default_x_min = float(cohp_curve["Energy_eV"].min())
        default_x_max = float(cohp_curve["Energy_eV"].max())
        default_y_min = float(cohp_curve["COHP"].min() * 1.12)
        default_y_max = float(cohp_curve["COHP"].max() * 1.12)
        with st.expander("pCOHP axes and grid", expanded=False):
            use_x_limits = st.checkbox("Manual X limits", value=False, key="cohp_use_x")
            x_min = st.number_input("X minimum", value=default_x_min, step=0.1, format="%.4f", disabled=not use_x_limits, key="cohp_xmin")
            x_max = st.number_input("X maximum", value=default_x_max, step=0.1, format="%.4f", disabled=not use_x_limits, key="cohp_xmax")
            use_y_limits = st.checkbox("Manual Y limits", value=False, key="cohp_use_y")
            y_min = st.number_input("Y minimum", value=default_y_min, step=0.1, format="%.4f", disabled=not use_y_limits, key="cohp_ymin")
            y_max = st.number_input("Y maximum", value=default_y_max, step=0.1, format="%.4f", disabled=not use_y_limits, key="cohp_ymax")
            x_tick_step = st.number_input("X major tick spacing, 0 = auto", min_value=0.0, value=0.0, step=0.1, format="%.4f", key="cohp_xtick")
            y_tick_step = st.number_input("Y major tick spacing, 0 = auto", min_value=0.0, value=0.0, step=0.1, format="%.4f", key="cohp_ytick")
            minor_ticks = st.checkbox("Minor ticks", value=False, key="cohp_minor")
            grid_mode = st.selectbox("Grid", ["No grid", "Major grid", "Major + minor grid"], key="cohp_grid")
            tick_direction = st.selectbox("Tick direction", ["out", "in", "inout"], key="cohp_tickdir")
            axis_line_width = st.slider("Axis line width", 0.4, 3.0, 1.2, 0.1, key="cohp_axis_lw")
            boxed_axes = st.checkbox("Four-side frame", value=True, key="cohp_box")
            ticks_on_all_sides = st.checkbox("Ticks on all sides", value=False, key="cohp_all_ticks")
            tick_length = st.slider("Major tick length", 1.0, 14.0, 5.0, 0.5, key="cohp_tick_len")
            minor_tick_length = st.slider("Minor tick length", 1.0, 10.0, 3.0, 0.5, key="cohp_min_tick_len")
            tick_width = st.slider("Major tick width", 0.3, 3.0, 1.2, 0.1, key="cohp_tick_w")
            minor_tick_width = st.slider("Minor tick width", 0.2, 2.5, 0.8, 0.1, key="cohp_min_tick_w")
            grid_line_width = st.slider("Grid line width", 0.1, 2.0, 0.75, 0.05, key="cohp_grid_w")
            grid_alpha = st.slider("Grid opacity", 0.0, 1.0, 0.8, 0.05, key="cohp_grid_alpha")

        with st.expander("pCOHP style, scaling, and export", expanded=False):
            bonding_fill_color = st.color_picker("Bonding fill", "#8BC6EC", key="cohp_bond_fill")
            antibonding_fill_color = st.color_picker("Antibonding fill", "#D1495B", key="cohp_antibond_fill")
            fill_alpha_cohp = st.slider("Fill opacity", 0.0, 1.0, 0.25, 0.02, key="cohp_fill_alpha")
            line_width_cohp = st.slider("-pCOHP line width", 0.5, 5.0, 2.2, 0.1, key="cohp_line_w")
            figure_width_cm = st.number_input("Figure width (cm)", min_value=4.0, max_value=40.0, value=6.0, step=0.5, key="cohp_w")
            figure_height_cm = st.number_input("Figure height (cm)", min_value=4.0, max_value=40.0, value=4.5, step=0.5, key="cohp_h")
            plot_scale = st.slider("Whole plot scaling factor", 0.5, 3.0, 1.0, 0.05, key="cohp_plot_scale")
            text_scale = st.slider("Text and legend scaling factor", 0.5, 2.0, 1.0, 0.05, key="cohp_text_scale")
            export_dpi = st.slider("Image export DPI", 150, 1200, 600, step=50, key="cohp_dpi")
            background = st.selectbox("Background", ["White", "Transparent"], key="cohp_bg")

    x_limits = (x_min, x_max) if use_x_limits and x_min < x_max else None
    y_limits = (y_min, y_max) if use_y_limits and y_min < y_max else None
    with right:
        fig = build_cohp_plot(
            cohp_curve,
            icohp,
            title=title,
            cohp_label=cohp_legend_label,
            font_family=font_family,
            font_size=max(6, round(font_size * text_scale)),
            title_font_size=max(6, round(title_font_size * text_scale)),
            axis_label_size=max(6, round(axis_label_size * text_scale)),
            tick_label_size=max(5, round(tick_label_size * text_scale)),
            math_fontset=math_fontset,
            line_color=line_color,
            bonding_fill_color=bonding_fill_color,
            antibonding_fill_color=antibonding_fill_color,
            icohp_color=center_color,
            fill_alpha=fill_alpha_cohp,
            show_integration_window=show_integration_window,
            x_label=x_label,
            y_label=y_label,
            figure_width_cm=figure_width_cm * plot_scale,
            figure_height_cm=figure_height_cm * plot_scale,
            x_limits=x_limits,
            y_limits=y_limits,
            x_tick_step=x_tick_step if x_tick_step > 0 else None,
            y_tick_step=y_tick_step if y_tick_step > 0 else None,
            minor_ticks=minor_ticks,
            grid_mode=grid_mode,
            tick_direction=tick_direction,
            axis_line_width=axis_line_width,
            boxed_axes=boxed_axes,
            ticks_on_all_sides=ticks_on_all_sides,
            tick_length=tick_length,
            minor_tick_length=minor_tick_length,
            tick_width=tick_width,
            minor_tick_width=minor_tick_width,
            grid_line_width=grid_line_width,
            grid_alpha=grid_alpha,
            line_width=line_width_cohp,
            bonding_positive=True,
            bonding_label=bonding_label,
            antibonding_label=antibonding_label,
            icohp_label=icohp_label,
            legend_location=legend_location,
            legend_anchor=(legend_x, legend_y),
            legend_frame=legend_frame,
            legend_columns=legend_columns,
            legend_font_family=None if legend_font_family == "Same as plot" else legend_font_family,
            legend_font_size=max(5, round(legend_font_size * text_scale)),
            legend_title=legend_title,
            background=background,
        )
        st.pyplot(fig, clear_figure=False)
        st.caption("Preview of the current -pCOHP / -ICOHP figure using the selected size, scaling, font, legend, axis, and grid settings.")

    tabs = st.tabs(["-pCOHP Data", "-ICOHP Results", "Export"])
    with tabs[0]:
        st.dataframe(cohp_curve, use_container_width=True, height=320)
    with tabs[1]:
        icohp_frame = pd.DataFrame([icohp])
        st.dataframe(icohp_frame, use_container_width=True)
        st.write(
            "-ICOHP is calculated by trapezoidal integration of the displayed -pCOHP over the selected energy window. "
            "Positive filled regions denote bonding orbital contributions; negative filled regions denote antibonding contributions."
        )
    with tabs[2]:
        label = sanitize_label(material or "pcohp_minus_icohp")
        transparent = background == "Transparent"
        facecolor = "none" if transparent else "white"
        download_button("Download -pCOHP plotted data CSV", cohp_curve[["Energy_eV", "-pCOHP"]].to_csv(index=False), f"{label}_minus_pcohp_data.csv", "text/csv")
        download_button("Download -ICOHP results CSV", icohp_frame.to_csv(index=False), f"{label}_minus_icohp_results.csv", "text/csv")
        download_button(f"Download PNG ({export_dpi} DPI)", figure_bytes(fig, "png", export_dpi, transparent, facecolor), f"{label}_minus_pcohp_plot.png", "image/png")
        download_button("Download PDF", figure_bytes(fig, "pdf", export_dpi, transparent, facecolor), f"{label}_minus_pcohp_plot.pdf", "application/pdf")
        download_button("Download SVG", figure_bytes(fig, "svg", export_dpi, transparent, facecolor), f"{label}_minus_pcohp_plot.svg", "image/svg+xml")
    plt.close(fig)
    st.stop()

curves: dict[str, pd.DataFrame] = {}
if uploaded_files:
    try:
        curves.update(read_uploaded_files(uploaded_files))
    except Exception as exc:
        st.error(f"Upload import failed: {exc}")

if scan_folder:
    with st.spinner("Scanning calculation folder for DOS-like files..."):
        folder_curves = read_folder_files(folder, scan_limit)
    if folder_curves:
        st.session_state["folder_import"] = (folder, folder_curves)
        st.success(f"Imported {len(folder_curves)} curves from {folder}.")
    else:
        st.session_state.pop("folder_import", None)
        st.warning("No readable DOS-like files were found in that folder.")

if st.session_state.get("folder_import", (None,))[0] == folder:
    curves.update(st.session_state["folder_import"][1])

if not curves:
    demo_energy = pd.Series([x / 20 for x in range(-120, 81)], name="Energy_eV")
    demo_dos = (
        1.8 * pd.Series([2.718281828 ** (-((e + 2.1) ** 2) / 1.8) for e in demo_energy])
        + 0.55 * pd.Series([2.718281828 ** (-((e - 0.7) ** 2) / 0.5) for e in demo_energy])
    )
    curves["demo d-PDOS"] = pd.DataFrame({"Energy_eV": demo_energy, "DOS": demo_dos})
    st.info("Using a built-in demo curve. Upload a file or auto-import a calculation folder to analyze your data.")

left, right = st.columns([0.28, 0.72], gap="large")

with left:
    selected = st.selectbox("Curve", list(curves.keys()))
    material = st.text_input("Material or active site label", sanitize_label(selected))
    raw = curves[selected]
    numeric_columns = [c for c in raw.columns if c != "Energy_eV"]
    if "DOS" in raw.columns:
        dos_column = "DOS"
    else:
        dos_column = st.selectbox("DOS column", numeric_columns)
        raw = raw.rename(columns={dos_column: "DOS"})

    curve = prepare_curve(raw[["Energy_eV", "DOS"]], fermi_level, energy_shift, normalize, smooth_window)
    effective_fermi = curve.attrs.get("effective_fermi", fermi_level)

    default_calc_min = float(curve["Energy_eV"].min())
    default_calc_max = float(curve["Energy_eV"].max())
    st.subheader("d-band integration range")
    use_dband_integration_range = st.checkbox("Use these min/max values for d-band center", value=True)
    dband_integration_min = st.number_input(
        "d-band range minimum (eV)",
        value=default_calc_min,
        step=0.1,
        format="%.4f",
        disabled=not use_dband_integration_range,
    )
    dband_integration_max = st.number_input(
        "d-band range maximum (eV)",
        value=default_calc_max,
        step=0.1,
        format="%.4f",
        disabled=not use_dband_integration_range,
    )
    st.caption("Put any range you want, for example -10 to +2 eV. This changes the d-band center calculation, not only the plot view.")
    try:
        result = calculate_dband_center(
            curve["Energy_eV"].to_numpy(),
            curve["DOS"].to_numpy(),
            effective_fermi,
            dband_integration_min if use_dband_integration_range else None,
            dband_integration_max if use_dband_integration_range else None,
        )
    except Exception as exc:
        st.error(f"d-band center calculation failed: {exc}")
        st.stop()

    st.metric("d-band center", f"{result.trapz_center:.3f} eV")
    st.metric("Occupied center", f"{result.occupied_center:.3f} eV")
    st.metric("Band width", f"{result.band_width_second_moment:.3f} eV")
    st.metric("Integrated DOS", f"{result.filling:.3f}")

    default_x_label = "$E - E_F$ (eV)" if energy_shift == "Set E_F to 0 eV" else "Energy (eV)"
    with st.expander("Labels and legend", expanded=True):
        x_label = st.text_input("X-axis label", default_x_label)
        y_label = st.text_input("Y-axis label", "Density of states (states eV$^{-1}$)")
        dos_legend_label = st.text_input("DOS legend label", selected)
        occupied_legend_label = st.text_input("Occupied legend label", "$E \\leq E_F$")
        unoccupied_legend_label = st.text_input("Unoccupied legend label", "$E \\geq E_F$")
        fermi_legend_label = st.text_input("Fermi legend label", f"$E_F$ = {effective_fermi:.2f} eV")
        center_legend_label = st.text_input("d-band center legend label", f"$\\varepsilon_d$ = {result.trapz_center:.3f} eV")
        legend_title = st.text_input("Legend title", "")
        legend_font_family = st.selectbox("Legend font", ["Same as plot", "Arial", "Helvetica", "DejaVu Sans", "Times New Roman"], index=0)
        legend_font_size = st.slider("Legend font size", 6, 24, max(font_size - 1, 6))
        legend_location = st.selectbox(
            "Legend position",
            [
                "Best",
                "Upper right",
                "Upper left",
                "Lower left",
                "Lower right",
                "Center right",
                "Center left",
                "Upper center",
                "Lower center",
                "Center",
                "Outside right",
                "Manual",
            ],
        )
        if legend_location == "Manual":
            legend_x = st.slider("Legend X", 0.0, 1.2, 0.98, 0.01)
            legend_y = st.slider("Legend Y", 0.0, 1.2, 0.98, 0.01)
        else:
            legend_x, legend_y = 0.98, 0.98
        legend_frame = st.checkbox("Legend frame", value=False)
        legend_columns = st.slider("Legend columns", 1, 4, 1)

    default_x_min = float(curve["Energy_eV"].min())
    default_x_max = float(curve["Energy_eV"].max())
    default_y_max = float(curve["DOS"].max() * 1.16) if float(curve["DOS"].max()) > 0 else 1.0
    with st.expander("Axes and divisions", expanded=False):
        use_x_limits = st.checkbox("Manual X limits", value=False)
        x_min = st.number_input("X minimum", value=default_x_min, step=0.1, format="%.4f", disabled=not use_x_limits)
        x_max = st.number_input("X maximum", value=default_x_max, step=0.1, format="%.4f", disabled=not use_x_limits)
        use_y_limits = st.checkbox("Manual Y limits", value=False)
        y_min = st.number_input("Y minimum", value=0.0, step=0.1, format="%.4f", disabled=not use_y_limits)
        y_max = st.number_input("Y maximum", value=default_y_max, step=0.1, format="%.4f", disabled=not use_y_limits)
        x_tick_step = st.number_input("X major tick spacing, 0 = auto", min_value=0.0, value=0.0, step=0.1, format="%.4f")
        y_tick_step = st.number_input("Y major tick spacing, 0 = auto", min_value=0.0, value=0.0, step=0.1, format="%.4f")
        minor_ticks = st.checkbox("Minor ticks", value=False)
        grid_mode = st.selectbox("Grid", ["No grid", "Major grid", "Major + minor grid"])
        tick_direction = st.selectbox("Tick direction", ["out", "in", "inout"])
        axis_line_width = st.slider("Axis line width", 0.4, 3.0, 1.2, 0.1)
        boxed_axes = st.checkbox("Four-side frame", value=True)
        ticks_on_all_sides = st.checkbox("Ticks on all sides", value=False)
        tick_length = st.slider("Major tick length", 1.0, 14.0, 5.0, 0.5)
        minor_tick_length = st.slider("Minor tick length", 1.0, 10.0, 3.0, 0.5)
        tick_width = st.slider("Major tick width", 0.3, 3.0, 1.2, 0.1)
        minor_tick_width = st.slider("Minor tick width", 0.2, 2.5, 0.8, 0.1)
        grid_line_width = st.slider("Grid line width", 0.1, 2.0, 0.75, 0.05)
        grid_alpha = st.slider("Grid opacity", 0.0, 1.0, 0.8, 0.05)

    with st.expander("Fill and line style", expanded=False):
        fill_mode = st.selectbox("Fill type", ["Solid fill", "Soft vertical gradient", "Top-down two-color gradient", "No fill"])
        fill_region = st.selectbox("Fill region", ["Full curve", "Occupied only", "Unoccupied only"])
        fill_alpha = st.slider("Fill opacity", 0.0, 1.0, 0.48, 0.02)
        line_width = st.slider("DOS line width", 0.5, 5.0, 2.2, 0.1)
        center_line_width = st.slider("d-band/Fermi line width", 0.5, 5.0, 2.3, 0.1)

    with st.expander("Figure and export", expanded=False):
        figure_width_cm = st.number_input("Figure width (cm)", min_value=4.0, max_value=40.0, value=6.0, step=0.5)
        figure_height_cm = st.number_input("Figure height (cm)", min_value=4.0, max_value=40.0, value=4.5, step=0.5)
        export_dpi = st.slider("Image export DPI", 150, 1200, 600, step=50)
        background = st.selectbox("Background", ["White", "Transparent"])
        st.caption("Preview uses the same size and style. DPI is applied to exported raster images.")

    x_limits = (x_min, x_max) if use_x_limits and x_min < x_max else None
    y_limits = (y_min, y_max) if use_y_limits and y_min < y_max else None
    if use_x_limits and x_limits is None:
        st.warning("X minimum must be smaller than X maximum.")
    if use_y_limits and y_limits is None:
        st.warning("Y minimum must be smaller than Y maximum.")

with right:
    fig = build_publication_plot(
        curve,
        result,
        title=title,
        dos_label=dos_legend_label,
        font_family=font_family,
        font_size=font_size,
        title_font_size=title_font_size,
        axis_label_size=axis_label_size,
        tick_label_size=tick_label_size,
        math_fontset=math_fontset,
        line_color=line_color,
        fill_color=fill_color,
        fill_top_color=fill_top_color,
        center_color=center_color,
        fill_mode=fill_mode,
        fill_region=fill_region,
        fill_alpha=fill_alpha,
        show_occupied=show_occupied,
        show_unoccupied=show_unoccupied,
        x_label=x_label,
        y_label=y_label,
        figure_width_cm=figure_width_cm,
        figure_height_cm=figure_height_cm,
        x_limits=x_limits,
        y_limits=y_limits,
        x_tick_step=x_tick_step if x_tick_step > 0 else None,
        y_tick_step=y_tick_step if y_tick_step > 0 else None,
        minor_ticks=minor_ticks,
        grid_mode=grid_mode,
        tick_direction=tick_direction,
        axis_line_width=axis_line_width,
        boxed_axes=boxed_axes,
        ticks_on_all_sides=ticks_on_all_sides,
        tick_length=tick_length,
        minor_tick_length=minor_tick_length,
        tick_width=tick_width,
        minor_tick_width=minor_tick_width,
        grid_line_width=grid_line_width,
        grid_alpha=grid_alpha,
        line_width=line_width,
        center_line_width=center_line_width,
        legend_location=legend_location,
        legend_anchor=(legend_x, legend_y),
        legend_frame=legend_frame,
        legend_columns=legend_columns,
        legend_font_family=None if legend_font_family == "Same as plot" else legend_font_family,
        legend_font_size=legend_font_size,
        legend_title=legend_title,
        occupied_label=occupied_legend_label,
        unoccupied_label=unoccupied_legend_label,
        fermi_label=fermi_legend_label,
        center_label=center_legend_label,
        background=background,
    )
    st.pyplot(fig, clear_figure=False)

tabs = st.tabs(["Data", "Interpretation", "Export"])

with tabs[0]:
    st.dataframe(curve, use_container_width=True, height=300)
    results_frame = pd.DataFrame(
        [
            {
                "curve": selected,
                "d_band_center_trapz_eV": result.trapz_center,
                "d_band_center_simple_eV": result.simple_center,
                "occupied_center_eV": result.occupied_center,
                "unoccupied_center_eV": result.unoccupied_center,
                "integrated_dos": result.filling,
                "occupied_integrated_dos": result.occupied_filling,
                "band_width_second_moment_eV": result.band_width_second_moment,
                "peak_energy_eV": result.peak_energy,
                "integration_min_eV": result.energy_min,
                "integration_max_eV": result.energy_max,
                "n_points": result.n_points,
            }
        ]
    )
    st.dataframe(results_frame, use_container_width=True, key=f"results_{result.energy_min:.4f}_{result.energy_max:.4f}_{result.trapz_center:.6f}")

with tabs[1]:
    interp = interpretation_text(selected, result, material)
    sentence = manuscript_sentence(selected, result, material)
    st.subheader("Scientific Interpretation")
    st.write(interp)
    st.subheader("Manuscript-ready Sentence")
    st.text_area("Editable text", sentence, height=110)
    st.caption("Interpretation follows the d-band descriptor framework and should be checked against adsorption energetics for quantitative claims.")

with tabs[2]:
    label = sanitize_label(material or selected)
    transparent = background == "Transparent"
    facecolor = "none" if transparent else "white"
    plot_settings = {
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "font_family": font_family,
        "font_size": font_size,
        "title_font_size": title_font_size,
        "axis_label_size": axis_label_size,
        "tick_label_size": tick_label_size,
        "math_fontset": math_fontset,
        "figure_width_cm": figure_width_cm,
        "figure_height_cm": figure_height_cm,
        "export_dpi": export_dpi,
        "background": background,
        "line_color": line_color,
        "fill_color": fill_color,
        "fill_top_color": fill_top_color,
        "center_color": center_color,
        "fill_mode": fill_mode,
        "fill_region": fill_region,
        "fill_alpha": fill_alpha,
        "x_limits": x_limits,
        "y_limits": y_limits,
        "x_tick_step": x_tick_step if x_tick_step > 0 else None,
        "y_tick_step": y_tick_step if y_tick_step > 0 else None,
        "minor_ticks": minor_ticks,
        "grid_mode": grid_mode,
        "tick_direction": tick_direction,
        "axis_line_width": axis_line_width,
        "boxed_axes": boxed_axes,
        "ticks_on_all_sides": ticks_on_all_sides,
        "tick_length": tick_length,
        "minor_tick_length": minor_tick_length,
        "tick_width": tick_width,
        "minor_tick_width": minor_tick_width,
        "grid_line_width": grid_line_width,
        "grid_alpha": grid_alpha,
        "dos_legend_label": dos_legend_label,
        "occupied_legend_label": occupied_legend_label,
        "unoccupied_legend_label": unoccupied_legend_label,
        "fermi_legend_label": fermi_legend_label,
        "center_legend_label": center_legend_label,
        "legend_location": legend_location,
        "legend_anchor": [legend_x, legend_y],
        "legend_frame": legend_frame,
        "legend_columns": legend_columns,
        "legend_title": legend_title,
        "legend_font_family": legend_font_family,
        "legend_font_size": legend_font_size,
    }
    export_signature = json.dumps(
        {
            "label": label,
            "curve": selected,
            "center": result.trapz_center,
            "settings": plot_settings,
        },
        sort_keys=True,
    )
    if st.button("Prepare export files from current preview", use_container_width=True):
        with st.spinner("Preparing publication files..."):
            origin_csv = curve.to_csv(index=False)
            origin_dat = curve.to_csv(index=False, sep="\t")
            origin_plot = origin_ready_plot_table(curve, result, y_limits).to_csv(index=False)
            settings_json = json.dumps(plot_settings, indent=2)
            png_bytes = figure_bytes(fig, "png", export_dpi, transparent, facecolor)
            tiff_bytes = figure_bytes(fig, "tiff", export_dpi, transparent, facecolor)
            pdf_bytes = figure_bytes(fig, "pdf", export_dpi, transparent, facecolor)
            svg_bytes = figure_bytes(fig, "svg", export_dpi, transparent, facecolor)
            bundle = export_bundle(
                curve,
                result,
                interpretation_text(selected, result, material),
                fig,
                label,
                dpi=export_dpi,
                transparent=transparent,
                facecolor=facecolor,
                y_limits=y_limits,
                plot_settings=plot_settings,
            )
        st.session_state["prepared_export"] = {
            "signature": export_signature,
            "origin_csv": origin_csv,
            "origin_dat": origin_dat,
            "origin_plot": origin_plot,
            "settings_json": settings_json,
            "png": png_bytes,
            "tiff": tiff_bytes,
            "pdf": pdf_bytes,
            "svg": svg_bytes,
            "bundle": bundle,
        }

    prepared = st.session_state.get("prepared_export")
    if prepared and prepared.get("signature") == export_signature:
        download_button("Download plotted data CSV", prepared["origin_csv"], f"{label}_plotted_data.csv", "text/csv")
        download_button("Download Origin-ready DAT", prepared["origin_dat"], f"{label}_origin_ready.dat", "text/plain")
        download_button(
            "Download Origin plot-replica CSV",
            prepared["origin_plot"],
            f"{label}_origin_ready_plot_replica.csv",
            "text/csv",
        )
        download_button(
            "Download plot settings JSON",
            prepared["settings_json"],
            f"{label}_plot_settings.json",
            "application/json",
        )
        download_button(
            f"Download PNG ({export_dpi} DPI)",
            prepared["png"],
            f"{label}_publication_plot.png",
            "image/png",
        )
        download_button(
            f"Download TIFF ({export_dpi} DPI)",
            prepared["tiff"],
            f"{label}_publication_plot.tiff",
            "image/tiff",
        )
        download_button("Download PDF", prepared["pdf"], f"{label}_publication_plot.pdf", "application/pdf")
        download_button("Download SVG", prepared["svg"], f"{label}_publication_plot.svg", "image/svg+xml")
        download_button(
            "Download complete results ZIP",
            prepared["bundle"],
            f"{label}_dband_results.zip",
            "application/zip",
            use_container_width=True,
        )
    else:
        st.caption("Prepare export files after finalizing the preview settings.")

plt.close(fig)
