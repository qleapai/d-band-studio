from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.text import Text
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = {
    ".csv",
    ".dat",
    ".txt",
    ".xy",
    ".xmgr",
    ".dos",
    ".pdos",
    ".castep",
    ".out",
    "",
}


@dataclass
class DbandResult:
    simple_center: float
    trapz_center: float
    occupied_center: float
    unoccupied_center: float
    filling: float
    occupied_filling: float
    band_width_second_moment: float
    peak_energy: float
    energy_min: float
    energy_max: float
    n_points: int
    fermi_level: float
    method_note: str


def sanitize_label(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return clean.strip("_") or "dos"


def safe_tight_layout(fig: plt.Figure) -> None:
    try:
        fig.tight_layout()
    except ValueError:
        for text in fig.findobj(match=Text):
            if hasattr(text, "set_parse_math"):
                text.set_parse_math(False)
        fig.tight_layout()


def discover_candidate_files(folder: str | Path, max_files: int = 500) -> list[Path]:
    root = Path(folder).expanduser()
    if not root.exists():
        return []
    names = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        lowered = path.name.lower()
        if path.suffix.lower() in SUPPORTED_EXTENSIONS or lowered == "doscar":
            if any(skip in path.parts for skip in [".venv", "__pycache__", ".git"]):
                continue
            names.append(path)
            if len(names) >= max_files:
                break
    return sorted(names, key=lambda p: (len(p.parts), str(p).lower()))


def _decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def load_dos_source(source: str | Path | bytes, filename: str = "uploaded.dat") -> dict[str, pd.DataFrame]:
    if isinstance(source, bytes):
        text = _decode_bytes(source)
        name = filename
    else:
        path = Path(source)
        text = _decode_bytes(path.read_bytes())
        name = path.name

    if Path(name).name.lower() == "doscar":
        return parse_vasp_doscar(text)
    return parse_tabular_dos(text, name)


def first_curve_from_source(source: str | Path | bytes, filename: str = "uploaded.dat") -> tuple[str, pd.DataFrame]:
    curves = load_dos_source(source, filename)
    preferred = [name for name in curves if "summed" in name.lower() or "total" in name.lower()]
    label = preferred[0] if preferred else next(iter(curves))
    return label, curves[label]


def parse_tabular_dos(text: str, filename: str = "dos.dat") -> dict[str, pd.DataFrame]:
    lines = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith(("#", "!", "%", "@", ";")):
            continue
        lines.append(stripped.replace(",", " "))

    numeric_rows: list[list[float]] = []
    for line in lines:
        values = []
        for token in line.split():
            try:
                values.append(float(token))
            except ValueError:
                values = []
                break
        if len(values) >= 2:
            numeric_rows.append(values)

    if not numeric_rows:
        raise ValueError("No numeric DOS table was found. Use files with energy and at least one DOS column.")

    width = max(len(row) for row in numeric_rows)
    padded = [row + [np.nan] * (width - len(row)) for row in numeric_rows]
    data = np.asarray(padded, dtype=float)
    data = data[~np.isnan(data[:, 0])]
    data = data[np.argsort(data[:, 0])]

    columns = ["Energy_eV"] + [f"DOS_{i}" for i in range(1, data.shape[1])]
    df = pd.DataFrame(data, columns=columns)
    base = sanitize_label(Path(filename).stem)

    paired_curves = _parse_repeated_energy_dos_pairs(data, base)
    if paired_curves:
        return paired_curves

    curves = {f"{base}: {col}": df[["Energy_eV", col]].rename(columns={col: "DOS"}) for col in columns[1:]}
    if len(columns) > 2:
        total = df[columns[1:]].sum(axis=1, skipna=True)
        curves[f"{base}: summed DOS"] = pd.DataFrame({"Energy_eV": df["Energy_eV"], "DOS": total})
    return curves


def _parse_repeated_energy_dos_pairs(data: np.ndarray, base: str) -> dict[str, pd.DataFrame]:
    if data.shape[1] < 4 or data.shape[1] % 2 != 0:
        return {}

    pairs: list[pd.DataFrame] = []
    for idx in range(0, data.shape[1], 2):
        energy = data[:, idx]
        dos = data[:, idx + 1]
        valid = np.isfinite(energy) & np.isfinite(dos)
        energy = energy[valid]
        dos = dos[valid]
        if energy.size < 2:
            return {}
        diffs = np.diff(energy)
        monotonic = np.all(diffs >= 0) or np.all(diffs <= 0)
        has_span = float(np.nanmax(energy) - np.nanmin(energy)) > 1e-8
        mostly_nonnegative = np.mean(dos >= -1e-12) > 0.98
        if not (monotonic and has_span and mostly_nonnegative):
            return {}
        order = np.argsort(energy)
        pairs.append(pd.DataFrame({"Energy_eV": energy[order], "DOS": np.clip(dos[order], 0, None)}))

    if len(pairs) < 2:
        return {}

    curves: dict[str, pd.DataFrame] = {}
    spin_names = ["spin_up", "spin_down"]
    for i, frame in enumerate(pairs):
        label = spin_names[i] if len(pairs) == 2 and i < 2 else f"pair_{i + 1}"
        curves[f"{base}: {label}"] = frame

    if len(pairs) == 2:
        e_min = max(float(pairs[0]["Energy_eV"].min()), float(pairs[1]["Energy_eV"].min()))
        e_max = min(float(pairs[0]["Energy_eV"].max()), float(pairs[1]["Energy_eV"].max()))
        if e_min < e_max:
            n_points = max(len(pairs[0]), len(pairs[1]))
            energy = np.linspace(e_min, e_max, n_points)
            up = np.interp(energy, pairs[0]["Energy_eV"].to_numpy(), pairs[0]["DOS"].to_numpy())
            down = np.interp(energy, pairs[1]["Energy_eV"].to_numpy(), pairs[1]["DOS"].to_numpy())
            curves[f"{base}: spin_summed"] = pd.DataFrame({"Energy_eV": energy, "DOS": up + down})

    return curves


def parse_vasp_doscar(text: str) -> dict[str, pd.DataFrame]:
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(raw_lines) < 7:
        raise ValueError("DOSCAR is too short to contain a DOS header.")

    header = raw_lines[5].split()
    if len(header) < 4:
        raise ValueError("Could not read Emax, Emin, NEDOS, and Efermi from DOSCAR line 6.")

    nedos = int(float(header[2]))
    start = 6
    total_block = _numeric_block(raw_lines[start : start + nedos])
    if total_block.shape[0] != nedos or total_block.shape[1] < 2:
        raise ValueError("Could not parse the total DOS block in DOSCAR.")

    energy = total_block[:, 0]
    curves: dict[str, pd.DataFrame] = {}
    if total_block.shape[1] >= 3:
        curves["VASP total DOS"] = pd.DataFrame({"Energy_eV": energy, "DOS": total_block[:, 1] + total_block[:, 2]})
        curves["VASP total DOS up"] = pd.DataFrame({"Energy_eV": energy, "DOS": total_block[:, 1]})
        curves["VASP total DOS down"] = pd.DataFrame({"Energy_eV": energy, "DOS": total_block[:, 2]})
    else:
        curves["VASP total DOS"] = pd.DataFrame({"Energy_eV": energy, "DOS": total_block[:, 1]})

    cursor = start + nedos
    atom_index = 1
    projected_curves = []
    while cursor + nedos < len(raw_lines):
        cursor += 1
        block = _numeric_block(raw_lines[cursor : cursor + nedos])
        cursor += nedos
        if block.shape[0] != nedos or block.shape[1] < 6:
            atom_index += 1
            continue
        d_dos = extract_vasp_d_columns(block)
        if d_dos is not None:
            label = f"VASP atom {atom_index} d-PDOS"
            frame = pd.DataFrame({"Energy_eV": block[:, 0], "DOS": d_dos})
            curves[label] = frame
            projected_curves.append(frame["DOS"].to_numpy())
        atom_index += 1

    if projected_curves:
        curves["VASP summed d-PDOS"] = pd.DataFrame({"Energy_eV": energy, "DOS": np.sum(projected_curves, axis=0)})
    return curves


def _numeric_block(lines: Iterable[str]) -> np.ndarray:
    rows = []
    for line in lines:
        parts = []
        for token in line.split():
            try:
                parts.append(float(token))
            except ValueError:
                pass
        if parts:
            rows.append(parts)
    if not rows:
        return np.empty((0, 0))
    width = min(len(row) for row in rows)
    return np.asarray([row[:width] for row in rows], dtype=float)


def extract_vasp_d_columns(block: np.ndarray) -> np.ndarray | None:
    values = block[:, 1:]
    ncols = values.shape[1]
    if ncols >= 18:
        return values[:, 8:18].sum(axis=1)
    if ncols >= 9:
        return values[:, 4:9].sum(axis=1)
    if ncols >= 6:
        return values[:, -5:].sum(axis=1)
    return None


def prepare_curve(df: pd.DataFrame, fermi_level: float, energy_shift: str, normalize: bool, smooth_window: int) -> pd.DataFrame:
    curve = df.copy()
    curve = curve.replace([np.inf, -np.inf], np.nan).dropna(subset=["Energy_eV", "DOS"])
    curve = curve.sort_values("Energy_eV")
    curve["DOS"] = curve["DOS"].astype(float).clip(lower=0)
    if energy_shift == "Set E_F to 0 eV":
        curve["Energy_eV"] = curve["Energy_eV"].astype(float) - float(fermi_level)
        effective_fermi = 0.0
    else:
        curve["Energy_eV"] = curve["Energy_eV"].astype(float)
        effective_fermi = float(fermi_level)
    if smooth_window > 1:
        if smooth_window % 2 == 0:
            smooth_window += 1
        curve["DOS"] = curve["DOS"].rolling(smooth_window, center=True, min_periods=1).mean()
    if normalize:
        area = np.trapezoid(curve["DOS"].to_numpy(), curve["Energy_eV"].to_numpy())
        if area > 0:
            curve["DOS"] = curve["DOS"] / area
    curve.attrs["effective_fermi"] = effective_fermi
    return curve


def prepare_spin_resolved_curves(
    up_df: pd.DataFrame,
    down_df: pd.DataFrame,
    fermi_level: float,
    energy_shift: str,
    normalize: bool,
    smooth_window: int,
) -> tuple[pd.DataFrame, float]:
    up = prepare_curve(up_df[["Energy_eV", "DOS"]], fermi_level, energy_shift, False, smooth_window)
    down = prepare_curve(down_df[["Energy_eV", "DOS"]], fermi_level, energy_shift, False, smooth_window)
    effective_fermi = up.attrs.get("effective_fermi", fermi_level)

    e_min = max(float(up["Energy_eV"].min()), float(down["Energy_eV"].min()))
    e_max = min(float(up["Energy_eV"].max()), float(down["Energy_eV"].max()))
    if e_min >= e_max:
        raise ValueError("Spin-up and spin-down energy ranges do not overlap.")

    up_in = up[(up["Energy_eV"] >= e_min) & (up["Energy_eV"] <= e_max)]
    down_in = down[(down["Energy_eV"] >= e_min) & (down["Energy_eV"] <= e_max)]
    n_points = max(len(up_in), len(down_in), 2)
    energy = np.linspace(e_min, e_max, n_points)
    up_dos = np.interp(energy, up["Energy_eV"].to_numpy(), up["DOS"].to_numpy())
    down_dos = np.interp(energy, down["Energy_eV"].to_numpy(), down["DOS"].to_numpy())

    spin = pd.DataFrame(
        {
            "Energy_eV": energy,
            "DOS_up": np.clip(up_dos, 0, None),
            "DOS_down": np.clip(down_dos, 0, None),
        }
    )
    if normalize:
        total_area = np.trapezoid(spin["DOS_up"].to_numpy() + spin["DOS_down"].to_numpy(), spin["Energy_eV"].to_numpy())
        if total_area > 0:
            spin["DOS_up"] = spin["DOS_up"] / total_area
            spin["DOS_down"] = spin["DOS_down"] / total_area
    spin["DOS_total"] = spin["DOS_up"] + spin["DOS_down"]
    spin["DOS_down_mirrored"] = -spin["DOS_down"]
    spin.attrs["effective_fermi"] = effective_fermi
    return spin, effective_fermi


def calculate_spin_dband_centers(
    spin_curve: pd.DataFrame,
    fermi: float,
    integration_min: float | None = None,
    integration_max: float | None = None,
) -> dict[str, DbandResult]:
    energy = spin_curve["Energy_eV"].to_numpy()
    return {
        "spin_up": calculate_dband_center(energy, spin_curve["DOS_up"].to_numpy(), fermi, integration_min, integration_max),
        "spin_down": calculate_dband_center(energy, spin_curve["DOS_down"].to_numpy(), fermi, integration_min, integration_max),
        "spin_summed": calculate_dband_center(energy, spin_curve["DOS_total"].to_numpy(), fermi, integration_min, integration_max),
    }


def prepare_signed_xy_curve(
    df: pd.DataFrame,
    value_column: str,
    fermi_level: float,
    energy_shift: str,
    smooth_window: int,
    output_column: str = "COHP",
) -> pd.DataFrame:
    curve = df[["Energy_eV", value_column]].rename(columns={value_column: output_column}).copy()
    curve = curve.replace([np.inf, -np.inf], np.nan).dropna(subset=["Energy_eV", output_column])
    curve = curve.sort_values("Energy_eV")
    if energy_shift == "Set E_F to 0 eV":
        curve["Energy_eV"] = curve["Energy_eV"].astype(float) - float(fermi_level)
        effective_fermi = 0.0
    else:
        curve["Energy_eV"] = curve["Energy_eV"].astype(float)
        effective_fermi = float(fermi_level)
    curve[output_column] = curve[output_column].astype(float)
    if smooth_window > 1:
        if smooth_window % 2 == 0:
            smooth_window += 1
        curve[output_column] = curve[output_column].rolling(smooth_window, center=True, min_periods=1).mean()
    curve.attrs["effective_fermi"] = effective_fermi
    return curve


def _window_xy_with_bounds(
    energy: np.ndarray,
    values: np.ndarray,
    integration_min: float | None = None,
    integration_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if energy.size < 2:
        raise ValueError("At least two points are required.")
    lo = float(np.min(energy)) if integration_min is None else float(integration_min)
    hi = float(np.max(energy)) if integration_max is None else float(integration_max)
    if lo >= hi:
        raise ValueError("Integration minimum must be smaller than integration maximum.")
    data_min = float(np.min(energy))
    data_max = float(np.max(energy))
    if hi < data_min or lo > data_max:
        raise ValueError("The selected integration range does not overlap the data energy range.")

    calc_lo = max(lo, data_min)
    calc_hi = min(hi, data_max)
    window = (energy >= calc_lo) & (energy <= calc_hi)
    e_win = energy[window]
    v_win = values[window]

    if e_win.size == 0 or not np.isclose(e_win[0], calc_lo):
        e_win = np.insert(e_win, 0, calc_lo)
        v_win = np.insert(v_win, 0, np.interp(calc_lo, energy, values))
    if not np.isclose(e_win[-1], calc_hi):
        e_win = np.append(e_win, calc_hi)
        v_win = np.append(v_win, np.interp(calc_hi, energy, values))

    order = np.argsort(e_win)
    e_win = e_win[order]
    v_win = v_win[order]
    unique_energy, unique_indices = np.unique(e_win, return_index=True)
    return unique_energy, v_win[unique_indices]


def calculate_icohp(
    energy: np.ndarray,
    cohp: np.ndarray,
    integration_min: float | None = None,
    integration_max: float = 0.0,
    convention: str = "COHP: bonding is negative",
) -> dict[str, float | str]:
    energy = np.asarray(energy, dtype=float)
    cohp = np.asarray(cohp, dtype=float)
    mask = np.isfinite(energy) & np.isfinite(cohp)
    energy = energy[mask]
    cohp = cohp[mask]
    order = np.argsort(energy)
    energy = energy[order]
    cohp = cohp[order]
    if energy.size < 2:
        raise ValueError("At least two COHP points are required.")
    lo = float(np.min(energy)) if integration_min is None else float(integration_min)
    hi = float(integration_max)
    if lo >= hi:
        raise ValueError("ICOHP integration minimum must be smaller than the integration maximum.")
    e_win, c_win = _window_xy_with_bounds(energy, cohp, lo, hi)
    if e_win.size < 2:
        raise ValueError("The ICOHP interval must overlap a nonzero energy range.")
    lo, hi = float(e_win[0]), float(e_win[-1])
    raw = float(np.trapezoid(c_win, e_win))
    if convention in {"-COHP: bonding is positive", "-pCOHP plot: bonding is positive"}:
        bonding_strength = raw
        plotted_quantity = "-pCOHP" if "pCOHP" in convention else "-COHP"
    else:
        bonding_strength = -raw
        plotted_quantity = "pCOHP" if "pCOHP" in convention else "COHP"
    return {
        "icohp_raw_integral": raw,
        "bonding_strength_icohp": float(bonding_strength),
        "minus_icohp": float(bonding_strength),
        "integration_min_eV": lo,
        "integration_max_eV": hi,
        "cohp_at_fermi": float(np.interp(hi, energy, cohp)),
        "convention": convention,
        "plotted_quantity": plotted_quantity,
        "n_points": int(e_win.size),
    }


def calculate_dband_center(
    energy: np.ndarray,
    dos: np.ndarray,
    fermi: float = 0.0,
    integration_min: float | None = None,
    integration_max: float | None = None,
) -> DbandResult:
    energy = np.asarray(energy, dtype=float)
    dos = np.asarray(dos, dtype=float)
    mask = np.isfinite(energy) & np.isfinite(dos)
    energy = energy[mask]
    dos = np.clip(dos[mask], 0, None)
    order = np.argsort(energy)
    energy = energy[order]
    dos = dos[order]
    if energy.size < 2:
        raise ValueError("At least two DOS points are required.")
    energy, dos = _window_xy_with_bounds(energy, dos, integration_min, integration_max)
    if energy.size < 2:
        raise ValueError("The selected d-band integration range contains fewer than two points.")

    filling = float(np.trapezoid(dos, energy))
    simple_den = float(np.sum(dos))
    simple_center = float(np.sum(energy * dos) / simple_den) if simple_den > 0 else np.nan
    trapz_center = float(np.trapezoid(energy * dos, energy) / filling) if filling > 0 else np.nan

    occ = energy <= fermi
    occupied_area = float(np.trapezoid(dos[occ], energy[occ])) if np.count_nonzero(occ) > 1 else np.nan
    occupied_center = (
        float(np.trapezoid((energy * dos)[occ], energy[occ]) / occupied_area)
        if np.isfinite(occupied_area) and occupied_area > 0
        else np.nan
    )

    unocc = energy >= fermi
    unoccupied_area = float(np.trapezoid(dos[unocc], energy[unocc])) if np.count_nonzero(unocc) > 1 else np.nan
    unoccupied_center = (
        float(np.trapezoid((energy * dos)[unocc], energy[unocc]) / unoccupied_area)
        if np.isfinite(unoccupied_area) and unoccupied_area > 0
        else np.nan
    )

    variance = float(np.trapezoid(((energy - trapz_center) ** 2) * dos, energy) / filling) if filling > 0 else np.nan
    width = float(np.sqrt(max(variance, 0))) if np.isfinite(variance) else np.nan
    peak_energy = float(energy[np.argmax(dos)])
    note = (
        "Center is first moment of the selected DOS over the chosen energy window: "
        "integral(E * DOS dE) / integral(DOS dE)."
    )
    return DbandResult(
        simple_center=simple_center,
        trapz_center=trapz_center,
        occupied_center=occupied_center,
        unoccupied_center=unoccupied_center,
        filling=filling,
        occupied_filling=occupied_area,
        band_width_second_moment=width,
        peak_energy=peak_energy,
        energy_min=float(np.min(energy)),
        energy_max=float(np.max(energy)),
        n_points=int(energy.size),
        fermi_level=float(fermi),
        method_note=note,
    )


def build_publication_plot(
    curve: pd.DataFrame,
    result: DbandResult,
    title: str,
    dos_label: str,
    font_family: str = "Arial",
    font_size: int = 13,
    title_font_size: int | None = None,
    axis_label_size: int | None = None,
    tick_label_size: int | None = None,
    math_fontset: str = "dejavusans",
    line_color: str = "#005BBB",
    fill_color: str = "#8BC6EC",
    fill_top_color: str = "#005BBB",
    center_color: str = "#D1495B",
    fermi_color: str = "#3A3A3A",
    fill_mode: str = "Solid fill",
    fill_region: str = "Full curve",
    fill_alpha: float = 0.48,
    show_occupied: bool = True,
    show_unoccupied: bool = False,
    x_label: str = "Energy relative to E_F (eV)",
    y_label: str = "Density of states (states/eV)",
    figure_width_cm: float = 18.0,
    figure_height_cm: float = 12.0,
    x_limits: tuple[float, float] | None = None,
    y_limits: tuple[float, float] | None = None,
    x_tick_step: float | None = None,
    y_tick_step: float | None = None,
    minor_ticks: bool = False,
    grid_mode: str = "Major grid",
    tick_direction: str = "out",
    axis_line_width: float = 1.2,
    boxed_axes: bool = True,
    ticks_on_all_sides: bool = False,
    tick_length: float = 5.0,
    minor_tick_length: float = 3.0,
    tick_width: float = 1.2,
    minor_tick_width: float = 0.8,
    grid_line_width: float = 0.75,
    grid_alpha: float = 0.8,
    line_width: float = 2.2,
    center_line_width: float = 2.3,
    legend_location: str = "Best",
    legend_anchor: tuple[float, float] = (0.98, 0.98),
    legend_frame: bool = False,
    legend_columns: int = 1,
    legend_font_family: str | None = None,
    legend_font_size: int | None = None,
    legend_title: str = "",
    occupied_label: str = "Occupied states",
    unoccupied_label: str = "Unoccupied states",
    fermi_label: str | None = None,
    center_label: str | None = None,
    background: str = "White",
    preview_dpi: int = 150,
) -> plt.Figure:
    width_in = max(float(figure_width_cm), 2.5) / 2.54
    height_in = max(float(figure_height_cm), 2.5) / 2.54
    transparent_bg = background == "Transparent"
    facecolor = "none" if transparent_bg else "white"
    with plt.rc_context(
        {
            "font.family": font_family,
            "font.size": font_size,
            "axes.labelsize": axis_label_size or font_size + 2,
            "axes.titlesize": title_font_size or font_size + 4,
            "xtick.labelsize": tick_label_size or font_size,
            "ytick.labelsize": tick_label_size or font_size,
            "legend.fontsize": legend_font_size or font_size - 1,
            "axes.linewidth": axis_line_width,
            "figure.dpi": preview_dpi,
            "savefig.dpi": preview_dpi,
            "mathtext.fontset": math_fontset,
        }
    ):
        fig, ax = plt.subplots(figsize=(width_in, height_in), facecolor=facecolor)
        ax.set_facecolor(facecolor)
        energy = curve["Energy_eV"].to_numpy()
        dos = curve["DOS"].to_numpy()
        ymax = float(np.nanmax(dos))
        y_upper = ymax * 1.16 if ymax > 0 else 1.0

        fill_energy, fill_dos = _select_fill_region(energy, dos, result.fermi_level, fill_region)
        _draw_dos_fill(ax, fill_energy, fill_dos, fill_mode, fill_color, fill_top_color, fill_alpha, y_upper)
        ax.plot(energy, dos, color=line_color, lw=line_width, label=dos_label)

        if show_occupied:
            occ = energy <= result.fermi_level
            ax.fill_between(energy[occ], dos[occ], color=line_color, alpha=0.18, linewidth=0, label=occupied_label)
        if show_unoccupied:
            unocc = energy >= result.fermi_level
            ax.fill_between(energy[unocc], dos[unocc], color="#F6C85F", alpha=0.25, linewidth=0, label=unoccupied_label)

        fermi_legend = fermi_label if fermi_label is not None else f"$E_F$ = {result.fermi_level:.2f} eV"
        ax.axvline(result.fermi_level, color=fermi_color, lw=1.6, ls=":", label=fermi_legend)
        if np.isfinite(result.trapz_center):
            center_legend = center_label if center_label is not None else f"$\\varepsilon_d$ = {result.trapz_center:.3f} eV"
            ax.axvline(result.trapz_center, color=center_color, lw=center_line_width, ls="--", label=center_legend)
            y_at = np.interp(result.trapz_center, energy, dos)
            ax.scatter([result.trapz_center], [y_at], s=62, color=center_color, zorder=5, edgecolor="white", linewidth=0.8)

        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_xlim(x_limits if x_limits else (float(np.min(energy)), float(np.max(energy))))
        ax.set_ylim(y_limits if y_limits else (0, y_upper))

        if x_tick_step and x_tick_step > 0:
            ax.xaxis.set_major_locator(MultipleLocator(x_tick_step))
        if y_tick_step and y_tick_step > 0:
            ax.yaxis.set_major_locator(MultipleLocator(y_tick_step))
        if minor_ticks:
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())

        for spine in ax.spines.values():
            spine.set_linewidth(axis_line_width)
        ax.spines["top"].set_visible(boxed_axes)
        ax.spines["right"].set_visible(boxed_axes)
        ax.tick_params(
            which="major",
            direction=tick_direction,
            width=tick_width,
            length=tick_length,
            top=ticks_on_all_sides,
            right=ticks_on_all_sides,
            labeltop=False,
            labelright=False,
        )
        ax.tick_params(
            which="minor",
            direction=tick_direction,
            width=minor_tick_width,
            length=minor_tick_length,
            top=ticks_on_all_sides,
            right=ticks_on_all_sides,
        )

        if grid_mode != "No grid":
            ax.grid(True, which="major", color="#D8DDE3", lw=grid_line_width, alpha=grid_alpha)
        if grid_mode == "Major + minor grid":
            ax.grid(True, which="minor", color="#E9EDF2", lw=max(grid_line_width * 0.6, 0.1), alpha=max(grid_alpha * 0.8, 0.1))

        legend_kwargs = _legend_kwargs(legend_location, legend_anchor)
        legend_prop = {
            "family": legend_font_family or font_family,
            "size": legend_font_size or font_size - 1,
        }
        legend = ax.legend(
            frameon=legend_frame,
            ncols=legend_columns,
            prop=legend_prop,
            title=legend_title or None,
            **legend_kwargs,
        )
        if legend and legend_title:
            legend.get_title().set_fontfamily(legend_font_family or font_family)
            legend.get_title().set_fontsize(legend_font_size or font_size - 1)
        safe_tight_layout(fig)
        return fig


def build_spin_resolved_plot(
    spin_curve: pd.DataFrame,
    spin_results: dict[str, DbandResult],
    title: str,
    up_label: str = "Spin up",
    down_label: str = "Spin down",
    total_label: str = "Spin-summed",
    font_family: str = "Arial",
    font_size: int = 13,
    title_font_size: int | None = None,
    axis_label_size: int | None = None,
    tick_label_size: int | None = None,
    math_fontset: str = "dejavusans",
    up_color: str = "#005BBB",
    down_color: str = "#D1495B",
    total_color: str = "#222222",
    center_color: str = "#7A3E9D",
    fermi_color: str = "#3A3A3A",
    fill_alpha: float = 0.28,
    show_total: bool = True,
    x_label: str = "$E - E_F$ (eV)",
    y_label: str = "Spin-resolved DOS (states eV$^{-1}$)",
    figure_width_cm: float = 18.0,
    figure_height_cm: float = 12.0,
    x_limits: tuple[float, float] | None = None,
    y_limits: tuple[float, float] | None = None,
    x_tick_step: float | None = None,
    y_tick_step: float | None = None,
    minor_ticks: bool = False,
    grid_mode: str = "Major grid",
    tick_direction: str = "out",
    axis_line_width: float = 1.2,
    boxed_axes: bool = True,
    ticks_on_all_sides: bool = False,
    tick_length: float = 5.0,
    minor_tick_length: float = 3.0,
    tick_width: float = 1.2,
    minor_tick_width: float = 0.8,
    grid_line_width: float = 0.75,
    grid_alpha: float = 0.8,
    line_width: float = 2.2,
    center_line_width: float = 2.0,
    legend_location: str = "Best",
    legend_anchor: tuple[float, float] = (0.98, 0.98),
    legend_frame: bool = False,
    legend_columns: int = 1,
    legend_font_family: str | None = None,
    legend_font_size: int | None = None,
    legend_title: str = "",
    background: str = "White",
    preview_dpi: int = 150,
) -> plt.Figure:
    width_in = max(float(figure_width_cm), 2.5) / 2.54
    height_in = max(float(figure_height_cm), 2.5) / 2.54
    transparent_bg = background == "Transparent"
    facecolor = "none" if transparent_bg else "white"
    with plt.rc_context(
        {
            "font.family": font_family,
            "font.size": font_size,
            "axes.labelsize": axis_label_size or font_size + 2,
            "axes.titlesize": title_font_size or font_size + 4,
            "xtick.labelsize": tick_label_size or font_size,
            "ytick.labelsize": tick_label_size or font_size,
            "legend.fontsize": legend_font_size or font_size - 1,
            "axes.linewidth": axis_line_width,
            "figure.dpi": preview_dpi,
            "savefig.dpi": preview_dpi,
            "mathtext.fontset": math_fontset,
        }
    ):
        fig, ax = plt.subplots(figsize=(width_in, height_in), facecolor=facecolor)
        ax.set_facecolor(facecolor)
        energy = spin_curve["Energy_eV"].to_numpy()
        up = spin_curve["DOS_up"].to_numpy()
        down = spin_curve["DOS_down"].to_numpy()
        down_mirror = -down
        total = spin_curve["DOS_total"].to_numpy()

        ax.axhline(0, color="#222222", lw=1.0, alpha=0.8)
        ax.fill_between(energy, up, 0, color=up_color, alpha=fill_alpha, linewidth=0)
        ax.fill_between(energy, down_mirror, 0, color=down_color, alpha=fill_alpha, linewidth=0)
        ax.plot(energy, up, color=up_color, lw=line_width, label=up_label)
        ax.plot(energy, down_mirror, color=down_color, lw=line_width, label=down_label)
        if show_total:
            ax.plot(energy, total, color=total_color, lw=max(line_width * 0.85, 0.8), ls=":", label=total_label)

        fermi = spin_results["spin_summed"].fermi_level
        ax.axvline(fermi, color=fermi_color, lw=1.6, ls=":", label="$E_F$")
        for key, label, color, ls in [
            ("spin_up", "$\\varepsilon_{d,\\uparrow}$", up_color, "--"),
            ("spin_down", "$\\varepsilon_{d,\\downarrow}$", down_color, "--"),
            ("spin_summed", "$\\varepsilon_{d,total}$", center_color, "-."),
        ]:
            center = spin_results[key].trapz_center
            if np.isfinite(center):
                ax.axvline(center, color=color, lw=center_line_width, ls=ls, label=f"{label} = {center:.3f} eV")

        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_xlim(x_limits if x_limits else (float(np.min(energy)), float(np.max(energy))))
        if y_limits:
            ax.set_ylim(y_limits)
        else:
            ymax = max(float(np.max(up)), float(np.max(down)), float(np.max(total)) if show_total else 0)
            ax.set_ylim(-1.16 * ymax, 1.16 * ymax)

        if x_tick_step and x_tick_step > 0:
            ax.xaxis.set_major_locator(MultipleLocator(x_tick_step))
        if y_tick_step and y_tick_step > 0:
            ax.yaxis.set_major_locator(MultipleLocator(y_tick_step))
        if minor_ticks:
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())

        for spine in ax.spines.values():
            spine.set_linewidth(axis_line_width)
        ax.spines["top"].set_visible(boxed_axes)
        ax.spines["right"].set_visible(boxed_axes)
        ax.tick_params(which="major", direction=tick_direction, width=tick_width, length=tick_length, top=ticks_on_all_sides, right=ticks_on_all_sides)
        ax.tick_params(which="minor", direction=tick_direction, width=minor_tick_width, length=minor_tick_length, top=ticks_on_all_sides, right=ticks_on_all_sides)

        if grid_mode != "No grid":
            ax.grid(True, which="major", color="#D8DDE3", lw=grid_line_width, alpha=grid_alpha)
        if grid_mode == "Major + minor grid":
            ax.grid(True, which="minor", color="#E9EDF2", lw=max(grid_line_width * 0.6, 0.1), alpha=max(grid_alpha * 0.8, 0.1))

        legend_prop = {"family": legend_font_family or font_family, "size": legend_font_size or font_size - 1}
        legend = ax.legend(
            frameon=legend_frame,
            ncols=legend_columns,
            prop=legend_prop,
            title=legend_title or None,
            **_legend_kwargs(legend_location, legend_anchor),
        )
        if legend and legend_title:
            legend.get_title().set_fontfamily(legend_font_family or font_family)
            legend.get_title().set_fontsize(legend_font_size or font_size - 1)
        safe_tight_layout(fig)
        return fig


def build_cohp_plot(
    curve: pd.DataFrame,
    icohp_result: dict[str, float | str],
    title: str,
    cohp_label: str = "COHP",
    font_family: str = "Arial",
    font_size: int = 13,
    title_font_size: int | None = None,
    axis_label_size: int | None = None,
    tick_label_size: int | None = None,
    math_fontset: str = "dejavusans",
    line_color: str = "#005BBB",
    bonding_fill_color: str = "#8BC6EC",
    antibonding_fill_color: str = "#D1495B",
    icohp_color: str = "#7A3E9D",
    fermi_color: str = "#3A3A3A",
    fill_alpha: float = 0.25,
    show_integration_window: bool = True,
    x_label: str = "$E - E_F$ (eV)",
    y_label: str = "COHP",
    figure_width_cm: float = 18.0,
    figure_height_cm: float = 12.0,
    x_limits: tuple[float, float] | None = None,
    y_limits: tuple[float, float] | None = None,
    x_tick_step: float | None = None,
    y_tick_step: float | None = None,
    minor_ticks: bool = False,
    grid_mode: str = "Major grid",
    tick_direction: str = "out",
    axis_line_width: float = 1.2,
    boxed_axes: bool = True,
    ticks_on_all_sides: bool = False,
    tick_length: float = 5.0,
    minor_tick_length: float = 3.0,
    tick_width: float = 1.2,
    minor_tick_width: float = 0.8,
    grid_line_width: float = 0.75,
    grid_alpha: float = 0.8,
    line_width: float = 2.2,
    bonding_positive: bool = False,
    bonding_label: str = "Bonding orbital contribution",
    antibonding_label: str = "Antibonding orbital contribution",
    icohp_label: str = "ICOHP",
    legend_location: str = "Best",
    legend_anchor: tuple[float, float] = (0.98, 0.98),
    legend_frame: bool = False,
    legend_columns: int = 1,
    legend_font_family: str | None = None,
    legend_font_size: int | None = None,
    legend_title: str = "",
    background: str = "White",
    preview_dpi: int = 150,
) -> plt.Figure:
    width_in = max(float(figure_width_cm), 2.5) / 2.54
    height_in = max(float(figure_height_cm), 2.5) / 2.54
    transparent_bg = background == "Transparent"
    facecolor = "none" if transparent_bg else "white"
    with plt.rc_context(
        {
            "font.family": font_family,
            "font.size": font_size,
            "axes.labelsize": axis_label_size or font_size + 2,
            "axes.titlesize": title_font_size or font_size + 4,
            "xtick.labelsize": tick_label_size or font_size,
            "ytick.labelsize": tick_label_size or font_size,
            "legend.fontsize": legend_font_size or font_size - 1,
            "axes.linewidth": axis_line_width,
            "figure.dpi": preview_dpi,
            "savefig.dpi": preview_dpi,
            "mathtext.fontset": math_fontset,
        }
    ):
        fig, ax = plt.subplots(figsize=(width_in, height_in), facecolor=facecolor)
        ax.set_facecolor(facecolor)
        energy = curve["Energy_eV"].to_numpy()
        cohp = curve["COHP"].to_numpy()

        ax.axhline(0, color="#222222", lw=1.0, alpha=0.8)
        ax.plot(energy, cohp, color=line_color, lw=line_width, label=cohp_label)
        bonding_mask = cohp >= 0 if bonding_positive else cohp <= 0
        antibonding_mask = cohp < 0 if bonding_positive else cohp > 0
        ax.fill_between(energy, cohp, 0, where=bonding_mask, color=bonding_fill_color, alpha=fill_alpha, linewidth=0, interpolate=True, label=bonding_label)
        ax.fill_between(energy, cohp, 0, where=antibonding_mask, color=antibonding_fill_color, alpha=fill_alpha, linewidth=0, interpolate=True, label=antibonding_label)

        lo = float(icohp_result["integration_min_eV"])
        hi = float(icohp_result["integration_max_eV"])
        ax.axvline(hi, color=fermi_color, lw=1.6, ls=":", label="$E_F$")
        if show_integration_window:
            ax.axvspan(lo, hi, color=icohp_color, alpha=0.10, label=f"{icohp_label} = {icohp_result['bonding_strength_icohp']:.3f}")
            ax.axvline(lo, color=icohp_color, lw=1.2, ls="--")

        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_xlim(x_limits if x_limits else (float(np.min(energy)), float(np.max(energy))))
        y_pad = max(float(np.nanmax(np.abs(cohp))) * 0.12, 1e-8)
        ax.set_ylim(y_limits if y_limits else (float(np.nanmin(cohp)) - y_pad, float(np.nanmax(cohp)) + y_pad))

        if x_tick_step and x_tick_step > 0:
            ax.xaxis.set_major_locator(MultipleLocator(x_tick_step))
        if y_tick_step and y_tick_step > 0:
            ax.yaxis.set_major_locator(MultipleLocator(y_tick_step))
        if minor_ticks:
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())

        for spine in ax.spines.values():
            spine.set_linewidth(axis_line_width)
        ax.spines["top"].set_visible(boxed_axes)
        ax.spines["right"].set_visible(boxed_axes)
        ax.tick_params(which="major", direction=tick_direction, width=tick_width, length=tick_length, top=ticks_on_all_sides, right=ticks_on_all_sides)
        ax.tick_params(which="minor", direction=tick_direction, width=minor_tick_width, length=minor_tick_length, top=ticks_on_all_sides, right=ticks_on_all_sides)

        if grid_mode != "No grid":
            ax.grid(True, which="major", color="#D8DDE3", lw=grid_line_width, alpha=grid_alpha)
        if grid_mode == "Major + minor grid":
            ax.grid(True, which="minor", color="#E9EDF2", lw=max(grid_line_width * 0.6, 0.1), alpha=max(grid_alpha * 0.8, 0.1))

        legend_prop = {"family": legend_font_family or font_family, "size": legend_font_size or font_size - 1}
        legend = ax.legend(
            frameon=legend_frame,
            ncols=legend_columns,
            prop=legend_prop,
            title=legend_title or None,
            **_legend_kwargs(legend_location, legend_anchor),
        )
        if legend and legend_title:
            legend.get_title().set_fontfamily(legend_font_family or font_family)
            legend.get_title().set_fontsize(legend_font_size or font_size - 1)
        safe_tight_layout(fig)
        return fig


def _select_fill_region(energy: np.ndarray, dos: np.ndarray, fermi: float, fill_region: str) -> tuple[np.ndarray, np.ndarray]:
    if fill_region == "Occupied only":
        mask = energy <= fermi
    elif fill_region == "Unoccupied only":
        mask = energy >= fermi
    else:
        mask = np.ones_like(energy, dtype=bool)
    return energy[mask], dos[mask]


def _draw_dos_fill(
    ax: plt.Axes,
    energy: np.ndarray,
    dos: np.ndarray,
    fill_mode: str,
    fill_color: str,
    fill_top_color: str,
    fill_alpha: float,
    y_upper: float,
) -> None:
    if fill_mode == "No fill" or energy.size < 2:
        return
    if fill_mode == "Solid fill":
        ax.fill_between(energy, dos, color=fill_color, alpha=fill_alpha, linewidth=0)
        return

    bottom = np.zeros_like(dos)
    vertices = np.column_stack([np.r_[energy, energy[::-1]], np.r_[dos, bottom[::-1]]])
    path = MplPath(vertices)
    patch = PathPatch(path, facecolor="none", edgecolor="none")
    ax.add_patch(patch)

    if fill_mode == "Top-down two-color gradient":
        lower = np.array(to_rgba(fill_color, fill_alpha))
        upper = np.array(to_rgba(fill_top_color, fill_alpha))
    else:
        lower = np.array(to_rgba(fill_color, 0.06))
        upper = np.array(to_rgba(fill_color, fill_alpha))

    blend = np.linspace(0, 1, 256).reshape(256, 1, 1)
    image = lower * (1 - blend) + upper * blend
    ax.imshow(
        image,
        aspect="auto",
        origin="lower",
        extent=[float(np.min(energy)), float(np.max(energy)), 0, y_upper],
        clip_path=patch,
        clip_on=True,
        zorder=0.5,
    )


def _legend_kwargs(legend_location: str, legend_anchor: tuple[float, float]) -> dict:
    locations = {
        "Best": {"loc": "best"},
        "Upper right": {"loc": "upper right"},
        "Upper left": {"loc": "upper left"},
        "Lower left": {"loc": "lower left"},
        "Lower right": {"loc": "lower right"},
        "Center right": {"loc": "center right"},
        "Center left": {"loc": "center left"},
        "Upper center": {"loc": "upper center"},
        "Lower center": {"loc": "lower center"},
        "Center": {"loc": "center"},
        "Outside right": {"loc": "center left", "bbox_to_anchor": (1.02, 0.5)},
        "Manual": {"loc": "center", "bbox_to_anchor": legend_anchor},
    }
    return locations.get(legend_location, {"loc": "best"})


def figure_bytes(
    fig: plt.Figure,
    fmt: str = "png",
    dpi: int = 600,
    transparent: bool = False,
    facecolor: str = "white",
) -> bytes:
    buffer = io.BytesIO()
    with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        fig.savefig(buffer, format=fmt, dpi=dpi, transparent=transparent, facecolor=facecolor)
    buffer.seek(0)
    return buffer.read()


def origin_ready_plot_table(curve: pd.DataFrame, result: DbandResult, y_limits: tuple[float, float] | None = None) -> pd.DataFrame:
    ymax = float(curve["DOS"].max())
    y_min, y_max = y_limits if y_limits else (0.0, ymax * 1.16 if ymax > 0 else 1.0)
    line_y = np.linspace(y_min, y_max, len(curve))
    return pd.DataFrame(
        {
            "Energy_eV": curve["Energy_eV"].to_numpy(),
            "DOS": curve["DOS"].to_numpy(),
            "Fill_baseline": np.zeros(len(curve)),
            "Fermi_x": np.full(len(curve), result.fermi_level),
            "Fermi_y": line_y,
            "D_band_center_x": np.full(len(curve), result.trapz_center),
            "D_band_center_y": line_y,
        }
    )


def export_bundle(
    curve: pd.DataFrame,
    result: DbandResult,
    manuscript_text: str,
    fig: plt.Figure,
    label: str,
    dpi: int = 600,
    transparent: bool = False,
    facecolor: str = "white",
    y_limits: tuple[float, float] | None = None,
    plot_settings: dict | None = None,
) -> bytes:
    stem = sanitize_label(label)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        csv_data = curve.to_csv(index=False).encode("utf-8")
        zf.writestr(f"{stem}_origin_ready.csv", csv_data)
        zf.writestr(f"{stem}_origin_ready.dat", curve.to_csv(index=False, sep="\t").encode("utf-8"))
        origin_plot = origin_ready_plot_table(curve, result, y_limits)
        zf.writestr(f"{stem}_origin_ready_plot_replica.csv", origin_plot.to_csv(index=False).encode("utf-8"))
        zf.writestr(f"{stem}_plot_settings.json", json.dumps(plot_settings or {}, indent=2).encode("utf-8"))
        zf.writestr(f"{stem}_results.json", json.dumps(asdict(result), indent=2).encode("utf-8"))
        zf.writestr(f"{stem}_interpretation.txt", manuscript_text.encode("utf-8"))
        for fmt in ("png", "pdf", "svg", "tiff"):
            zf.writestr(f"{stem}_publication_plot.{fmt}", figure_bytes(fig, fmt, dpi, transparent, facecolor))
    buffer.seek(0)
    return buffer.read()


def interpretation_text(label: str, result: DbandResult, material: str = "the catalyst") -> str:
    center = result.trapz_center
    occupied = result.occupied_center
    width = result.band_width_second_moment
    relation = "closer to" if np.isfinite(center) and center > -1.5 else "farther below"
    return (
        f"For {material}, the selected d-projected density of states ({label}) gives a trapezoidal "
        f"d-band center of {center:.3f} eV relative to the selected Fermi level. The occupied-state "
        f"center is {occupied:.3f} eV and the second-moment band width is {width:.3f} eV. In the "
        f"Hammer-Norskov d-band framework, a d-band center {relation} the Fermi level generally "
        "indicates stronger interaction between adsorbate frontier states and metal d states, while "
        "a deeper d-band center is commonly associated with weaker adsorbate binding. This descriptor "
        "should be interpreted together with adsorption energies, charge transfer, coordination, and "
        "surface stability because DOS-derived trends are qualitative unless benchmarked for the "
        "specific active site and reaction pathway."
    )


def manuscript_sentence(label: str, result: DbandResult, material: str = "the catalyst") -> str:
    return (
        f"The d-band center of {material} was evaluated from the first moment of the selected "
        f"d-projected DOS ({label}), yielding epsilon_d = {result.trapz_center:.3f} eV relative to "
        f"E_F; the occupied d-band center was {result.occupied_center:.3f} eV."
    )
