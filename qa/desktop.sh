#!/usr/bin/env bash
set -euo pipefail
mkdir -p evidence
# Register a test browser so the page opened by the launcher can be inspected.
chrome=$(python -c 'from playwright.sync_api import sync_playwright; p=sync_playwright().start(); print(p.chromium.executable_path); p.stop()')
browser="$RUNNER_TEMP/dband-browser"
printf '#!/bin/bash\nexec "%s" --no-first-run --disable-search-engine-choice-screen --no-default-browser-check --no-sandbox --remote-debugging-port=9222 --user-data-dir="%s/profile" "$@" >>"%s/evidence/browser.log" 2>&1\n' "$chrome" "$RUNNER_TEMP" "$PWD" > "$browser"
chmod +x "$browser"
export BROWSER="$browser"
if [[ "$(uname)" == Darwin ]]; then
    launchctl setenv BROWSER "$BROWSER"
    open "/Applications/d-Band Studio.app"
else
    gio launch /usr/share/applications/d-band-studio.desktop
fi
python qa/check_gui.py
