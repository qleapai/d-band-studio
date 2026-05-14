import numpy as np
import pandas as pd

from dband_core import build_publication_plot, calculate_dband_center, calculate_icohp, parse_tabular_dos, prepare_curve


def test_center_for_symmetric_gaussian_is_near_mean():
    energy = np.linspace(-6, 4, 1001)
    dos = np.exp(-((energy + 1.2) ** 2) / 0.8)
    result = calculate_dband_center(energy, dos, fermi=0.0)
    assert abs(result.trapz_center + 1.2) < 0.02


def test_dband_center_uses_selected_energy_range():
    energy = np.array([-10.0, -5.0, 0.0, 5.0])
    dos = np.array([1.0, 1.0, 1.0, 100.0])
    full = calculate_dband_center(energy, dos, fermi=0.0)
    windowed = calculate_dband_center(energy, dos, fermi=0.0, integration_min=-10.0, integration_max=0.0)
    assert full.trapz_center > 3.0
    assert abs(windowed.trapz_center + 5.0) < 1e-12
    assert windowed.energy_min == -10.0
    assert windowed.energy_max == 0.0


def test_tabular_parser_returns_individual_and_sum_curves():
    curves = parse_tabular_dos("-1 2 3\n0 4 5\n1 6 7\n", "sample.xy")
    assert "sample: DOS_1" in curves
    assert "sample: summed DOS" in curves
    assert curves["sample: summed DOS"]["DOS"].tolist() == [5.0, 9.0, 13.0]


def test_prepare_curve_shifts_fermi_to_zero():
    df = pd.DataFrame({"Energy_eV": [-1.0, 0.0, 1.0], "DOS": [1.0, 2.0, 1.0]})
    shifted = prepare_curve(df, fermi_level=0.5, energy_shift="Set E_F to 0 eV", normalize=False, smooth_window=1)
    assert shifted.attrs["effective_fermi"] == 0.0
    assert shifted["Energy_eV"].tolist() == [-1.5, -0.5, 0.5]


def test_repeated_energy_dos_pairs_are_read_as_spin_channels():
    text = "-2 0.1 -2 0.2\n-1 1.0 -1 0.8\n0 0.4 0 0.5\n"
    curves = parse_tabular_dos(text, "spin.txt")
    assert "spin: spin_up" in curves
    assert "spin: spin_down" in curves
    assert "spin: spin_summed" in curves
    assert curves["spin: spin_up"]["DOS"].tolist() == [0.1, 1.0, 0.4]
    assert curves["spin: spin_down"]["DOS"].tolist() == [0.2, 0.8, 0.5]


def test_icohp_respects_negative_bonding_convention():
    energy = np.array([-2.0, -1.0, 0.0])
    cohp = np.array([-1.0, -1.0, -1.0])
    result = calculate_icohp(energy, cohp, -2.0, 0.0, "COHP: bonding is negative")
    assert result["icohp_raw_integral"] == -2.0
    assert result["bonding_strength_icohp"] == 2.0


def test_minus_pcohp_reports_minus_icohp_directly():
    energy = np.array([-2.0, -1.0, 0.0])
    minus_pcohp = np.array([1.0, 1.0, 1.0])
    result = calculate_icohp(energy, minus_pcohp, -2.0, 0.0, "-pCOHP plot: bonding is positive")
    assert result["icohp_raw_integral"] == 2.0
    assert result["minus_icohp"] == 2.0
    assert result["plotted_quantity"] == "-pCOHP"


def test_plot_falls_back_for_invalid_mathtext_label():
    curve = pd.DataFrame({"Energy_eV": [-1.0, 0.0, 1.0], "DOS": [1.0, 2.0, 1.0]})
    result = calculate_dband_center(curve["Energy_eV"].to_numpy(), curve["DOS"].to_numpy())
    fig = build_publication_plot(curve, result, "test", "bad $ label", x_label="$E - E_F$ (eV)", y_label="$")
    fig.canvas.draw()
