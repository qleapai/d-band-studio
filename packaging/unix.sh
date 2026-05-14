#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
if [[ "$(uname -s)" == Darwin ]]; then
    app="build/mac/d-Band Studio.app/Contents"
    mkdir -p "$app/MacOS" "$app/Resources"
    cp -a build/payload/. "$app/Resources/"
    cp packaging/mac-launch "$app/MacOS/d-band-studio"
    chmod +x "$app/MacOS/d-band-studio"
    cp packaging/Info.plist "$app/"
    pkgbuild --root build/mac --install-location /Applications --identifier org.qleapai.dbandstudio --version 1.0.0 "dist/d-Band-Studio-macOS-$(uname -m).pkg"
else
    dest=build/deb
    mkdir -p "$dest"/{DEBIAN,opt/d-band-studio,usr/share/applications}
    cp -a build/payload/. "$dest/opt/d-band-studio/"
    cp packaging/control "$dest/DEBIAN/"
    cp packaging/d-band-studio.desktop "$dest/usr/share/applications/"
    dpkg-deb --root-owner-group --build "$dest" dist/d-band-studio-linux-amd64.deb
fi
