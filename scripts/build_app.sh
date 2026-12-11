#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Set GAZECONTEXT_SIGN_IDENTITY to your local "Apple Development: ..." certificate
# so macOS TCC preserves Screen Recording / Camera / Accessibility across rebuilds.
# Defaults to ad-hoc signing ("-") when unset.
SIGN_IDENTITY="${GAZECONTEXT_SIGN_IDENTITY:--}"
BUNDLE_ID="${GAZECONTEXT_BUNDLE_ID:-com.gazecontext.app}"
APP_PATH="$REPO_ROOT/dist/GazeContext.app"

pkill -f GazeContextApp || true
swift build --product GazeContextApp

mkdir -p "$APP_PATH/Contents/MacOS"
cp .build/arm64-apple-macosx/debug/GazeContextApp "$APP_PATH/Contents/MacOS/GazeContextApp"

if [ ! -f "$APP_PATH/Contents/Info.plist" ]; then
cat > "$APP_PATH/Contents/Info.plist" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>GazeContextApp</string>
    <key>CFBundleIdentifier</key>
    <string>$BUNDLE_ID</string>
    <key>CFBundleName</key>
    <string>GazeContext</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.1.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSCameraUsageDescription</key>
    <string>GazeContext uses your camera locally to estimate where on screen you are looking.</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>GazeContext records dictation locally.</string>
    <key>NSScreenCaptureUsageDescription</key>
    <string>GazeContext captures screen frames locally to detect and highlight text blocks you are reading.</string>
</dict>
</plist>
EOF
fi

codesign --force --deep --sign "$SIGN_IDENTITY" --identifier "$BUNDLE_ID" "$APP_PATH"
codesign -dv "$APP_PATH" 2>&1 | grep -E "Identifier=|TeamIdentifier=|Authority=" || true

open "$APP_PATH"
