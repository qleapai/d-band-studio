"""Launch a private, local Streamlit session with the bundled interpreter."""
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.request import urlopen


def main():
    if sys.stdout is None or sys.stderr is None:
        logfile = (Path.home() / ".d-band-studio.log").open("w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = logfile
    from streamlit.web import cli

    app = Path(__file__).resolve().with_name("streamlit_app.py")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    def open_when_ready():
        for _ in range(300):
            try:
                with urlopen(url + "/_stcore/health", timeout=1) as response:
                    if response.read() == b"ok":
                        webbrowser.open(url)
                        return
            except OSError:
                pass
            time.sleep(0.2)

    os.environ["DBAND_DESKTOP"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.chdir(Path.home())
    threading.Thread(target=open_when_ready, daemon=True).start()
    sys.argv = ["streamlit", "run", str(app), "--server.address=127.0.0.1",
                f"--server.port={port}", "--server.headless=true",
                "--server.fileWatcherType=none", "--browser.gatherUsageStats=false"]
    cli.main()


if __name__ == "__main__":
    main()
