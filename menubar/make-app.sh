#!/bin/sh
# Builds menubar/build/ElasticMenu.app: a release binary in an LSUIElement bundle, ad-hoc signed.
set -eu
cd "$(dirname "$0")"
swift build -c release
app=build/ElasticMenu.app
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp "$(swift build -c release --show-bin-path)/ElasticMenu" "$app/Contents/MacOS/ElasticMenu"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleIdentifier</key><string>dev.elastic.menubar</string>
	<key>CFBundleName</key><string>ElasticMenu</string>
	<key>CFBundleExecutable</key><string>ElasticMenu</string>
	<key>CFBundlePackageType</key><string>APPL</string>
	<key>CFBundleVersion</key><string>1</string>
	<key>CFBundleShortVersionString</key><string>0.1</string>
	<key>LSUIElement</key><true/>
</dict>
</plist>
PLIST
codesign --force --sign - "$app"
echo "$app"
