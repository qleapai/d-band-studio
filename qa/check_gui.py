"""Inspect the browser opened by the installed product, never navigate to a guessed URL."""
import csv
import re
import time
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image
from playwright.sync_api import sync_playwright, expect

out = Path("evidence")
with sync_playwright() as pw:
    for attempt in range(120):
        try:
            browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9222", timeout=2000)
            break
        except Exception:
            if attempt == 119:
                raise
            time.sleep(1)
    context = browser.contexts[0]
    # This Chromium instance was opened by the desktop launcher, not Playwright.
    # Explicitly allow native downloads in its existing default browser context.
    downloads = (out / "browser-downloads").resolve()
    downloads.mkdir()
    cdp = browser.new_browser_cdp_session()
    cdp.send("Browser.setDownloadBehavior", {"behavior": "allow",
             "downloadPath": str(downloads), "eventsEnabled": True})
    for _ in range(60):
        matches = [p for p in context.pages if p.url.startswith("http://127.0.0.1:")]
        if matches:
            break
        time.sleep(0.5)
    assert matches, [p.url for p in context.pages]
    page = matches[0]
    page.set_default_timeout(60000)
    try:
        expect(page.locator("h1").filter(has_text="d-Band Studio")).to_be_visible(timeout=60000)
    except AssertionError:
        print(page.url, page.locator("body").inner_text()[:4000], flush=True)
        page.screenshot(path=str(out / "startup-error.png"))
        raise
    assert page.url.startswith("http://127.0.0.1:")
    for mode, label in [("dos", "Single DOS / PDOS"), ("spin", "Spin-resolved up/down files"), ("cohp", "pCOHP / -ICOHP")]:
        if mode != "dos":
            page.reload()
        page.get_by_text(label, exact=True).click()
        inputs = page.locator('input[type=file]')
        def upload(idx, name, values):
            inputs.nth(idx).set_input_files({"name": name + ".xy", "mimeType": "text/plain",
                "buffer": "".join(f"{x} {y}\n" for x, y in zip(range(-2, 3), values)).encode()})
        if mode == "spin":
            upload(1, "up", [1, 2, 3, 2, 1])
            upload(2, "down", [2, 4, 6, 4, 2])
        else:
            upload(0, mode, [-1, -1, -1, 1, 2] if mode == "cohp" else [1, 2, 3, 2, 1])
        metric = "2.0000" if mode == "cohp" else "0.000 eV"
        expect(page.get_by_test_id("stMetricValue").filter(has_text=metric).first).to_be_visible(timeout=60000)
        preview = page.locator('[data-testid="stImage"] img').first
        expect(preview).to_be_visible()
        preview.screenshot(path=str(out / f"{mode}-preview.png"))
        page.get_by_role("tab", name="Export", exact=True).click()
        if mode == "dos":
            page.get_by_text("Prepare export files from current preview", exact=True).click()
        for fmt, pattern in [("csv", "Download .*plotted data CSV"), ("svg", "Download SVG"),
                             ("png", "Download PNG"), ("pdf", "Download PDF")]:
            with page.expect_download() as dl:
                page.get_by_text(re.compile("^" + pattern)).first.click()
            path = out / f"{mode}.{fmt}"
            saved = downloads / Path(dl.value.suggested_filename).name
            for _ in range(300):
                if saved.is_file():
                    break
                time.sleep(0.1)
            assert saved.is_file(), (dl.value.url, dl.value.failure(), list(downloads.iterdir()))
            saved.replace(path)
            if fmt == "csv":
                rows = list(csv.reader(path.read_text().splitlines()))
                assert len(rows) == 6 and float(rows[1][0]) == -2, rows
                if mode == "cohp":
                    assert [float(row[1]) for row in rows[1:]] == [1, 1, 1, -1, -2]
            elif fmt == "svg":
                assert ElementTree.parse(path).findall(".//{http://www.w3.org/2000/svg}path")
            elif fmt == "pdf":
                assert path.read_bytes().startswith(b"%PDF-")
            else:
                img = Image.open(path).convert("L")
                assert img.width > 1000 and img.getextrema()[0] < 128
        print(mode, "preview, metric and four exported files verified", flush=True)
