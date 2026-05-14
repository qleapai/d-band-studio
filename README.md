# d-Band Studio

A local electronic-structure workbench for DOS, spin-resolved d-PDOS, and projected COHP. The desktop shortcut starts an offline Streamlit session in your default browser. Uploaded files stay on your machine when running locally. Select **Quit d-Band Studio** to stop the desktop session.

## Install

Download the installer for your platform from [Releases](https://github.com/qleapai/d-band-studio/releases). Windows: open the x64 Setup executable, then launch from the desktop or Start menu. macOS (Apple Silicon): open the pkg and launch from Applications. Debian/Ubuntu x86-64: open the deb in your package installer and launch from the applications menu. Packages include Python and the required libraries. These are unsigned builds. Times New Roman is used when installed and is not redistributed.

## Analyze

- **Single DOS / PDOS:** upload XY, CSV, numeric CASTEP text exports, or a supported VASP DOSCAR. Select an orbital-projected d curve for a d-band center. A total-DOS centroid is not a d-band center.
- **Spin-resolved:** provide separate up/down XY files or paired energy/DOS columns. Select the integration interval in eV independently of the visible plot range.
- **pCOHP / -ICOHP:** choose the sign convention of the input. Positive displayed -pCOHP denotes bonding; negative denotes antibonding. The integral is taken over the chosen window within data coverage. A bond-population integral is not a bond dissociation energy.
- Inspect the energy reference before shifting: do not subtract the Fermi energy twice. Smoothing changes the analyzed data. Origin CSV contains numeric curves, not an Origin project.
- Set figure size, typography, axes and legend before exporting. The default canvas is 6 x 4.5 cm; SVG retains editable text, and raster export defaults to 600 dpi.

## Development

Use Python 3.11. Install dependencies with `python -m pip install -r requirements.txt pytest`; run `python -m pytest -q`. Launch the source desktop entry with `python desktop.py`, or use `streamlit run streamlit_app.py`. Do not expose a server with local-folder import to untrusted users.

The package workflow runs tests on native OS runners and stages a private interpreter. Run it manually for downloadable build artifacts, or push a version tag for a release. Other Linux distributions and Intel Macs have not been qualified.
