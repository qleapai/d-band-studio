from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from dband_core import calculate_icohp, figure_bytes

APP = Path(__file__).with_name("streamlit_app.py")
XY = ("curve.xy", b"-3 1\n-2 2\n-1 3\n0 2\n1 1\n", "text/plain")


@pytest.mark.parametrize("mode", ["Single DOS / PDOS", "Spin-resolved up/down files", "pCOHP / -ICOHP"])
def test_uploaded_analysis(mode):
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    at.radio[0].set_value(mode).run()
    if mode.startswith("Spin"):
        at.file_uploader(key="spin_up_file").set_value(XY)
        at.file_uploader(key="spin_down_file").set_value(XY)
    else:
        at.file_uploader[0].set_value([XY])
    at.run()
    assert not at.exception and not at.error
    assert at.metric
    assert any("minimum (eV)" in widget.label for widget in at.number_input)
    if mode.startswith("Single"):
        next(b for b in at.button if "Prepare export" in b.label).click().run()
    assert not at.exception
    assert any("SVG" in b.label for b in at.get("download_button"))


def test_exact_canvas_and_vector_text():
    fig, ax = plt.subplots(figsize=(6 / 2.54, 4.5 / 2.54))
    ax.plot([0, 1], [1, 0])
    ax.set_xlabel("Energy")
    svg = ElementTree.fromstring(figure_bytes(fig, "svg"))
    assert float(svg.attrib["width"].removesuffix("pt")) == pytest.approx(6 / 2.54 * 72)
    assert svg.findall(".//{http://www.w3.org/2000/svg}text")
    image = Image.open(BytesIO(figure_bytes(fig, "png", 600)))
    assert image.size == (int(6 / 2.54 * 600), int(4.5 / 2.54 * 600))
    assert len(image.convert("L").getcolors(256)) > 2
    plt.close(fig)


def test_icohp_between_samples():
    result = calculate_icohp(np.array([-2., 0.]), np.array([-2., -2.]), -1.5, -0.5)
    assert result["minus_icohp"] == pytest.approx(2)
