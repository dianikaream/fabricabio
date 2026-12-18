#!/usr/bin/env bash
# Install the CoLoMoTo logical-modeling toolchain (OpenJDK 25, GINsim/bioLQM,
# MaBoSS CLI, clingo, and Python bindings) on Linux / WSL2 without requiring conda.
#
# Usage:
#   bash scripts/setup_colomoto.sh [INSTALL_ROOT] [VENV_BIN]
#   Defaults: INSTALL_ROOT=/workspace/fabricabio-tools  VENV_BIN=.venv/bin
set -euo pipefail

INSTALL_ROOT="${1:-/workspace/fabricabio-tools}"
VENV_BIN="${2:-$(pwd)/.venv/bin}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$INSTALL_ROOT/jre25" "$INSTALL_ROOT/ginsim" "$INSTALL_ROOT/maboss"

echo "[1/4] Installing Eclipse Temurin OpenJDK 25 JRE..."
curl -fsSL "https://github.com/adoptium/temurin25-binaries/releases/download/jdk-25.0.5.1%2B2/OpenJDK25U-jre_x64_linux_hotspot_25.0.5.1_2.tar.gz" \
  | tar -xz --strip-components=1 -C "$INSTALL_ROOT/jre25"

echo "[2/4] Installing GINsim 3.1 + bioLQM JAR..."
curl -fsSL "https://conda.anaconda.org/colomoto/noarch/ginsim-3.1.post20261101-25.conda" -o "$TMP_DIR/ginsim.conda"
python3 -c "import zipfile; zipfile.ZipFile('$TMP_DIR/ginsim.conda').extractall('$TMP_DIR/ginsim')"
tar --zstd -xf "$TMP_DIR/ginsim"/pkg-*.tar.zst -C "$INSTALL_ROOT/ginsim"

cat > "$INSTALL_ROOT/ginsim/bin/GINsim" <<EOF
#!/bin/bash
exec "$INSTALL_ROOT/jre25/bin/java" -jar "$INSTALL_ROOT/ginsim/opt/GINsim.jar" "\$@"
EOF
cat > "$INSTALL_ROOT/ginsim/bin/bioLQM" <<EOF
#!/bin/bash
exec "$INSTALL_ROOT/jre25/bin/java" -cp "$INSTALL_ROOT/ginsim/opt/GINsim.jar" org.colomoto.biolqm.LQMLauncher "\$@"
EOF
chmod +x "$INSTALL_ROOT/ginsim/bin/GINsim" "$INSTALL_ROOT/ginsim/bin/bioLQM"

echo "[3/4] Installing MaBoSS 2.6.8 CLI + shared libraries..."
curl -fsSL "https://conda.anaconda.org/colomoto/linux-64/maboss-2.6.8-h82b5633_1.conda" -o "$TMP_DIR/maboss.conda"
python3 -c "import zipfile; zipfile.ZipFile('$TMP_DIR/maboss.conda').extractall('$TMP_DIR/maboss')"
tar --zstd -xf "$TMP_DIR/maboss"/pkg-*.tar.zst -C "$INSTALL_ROOT/maboss"

for pkg in libsbml libxml2-16 libiconv; do
  url=$(python3 -c "import urllib.request,json; d=json.loads(urllib.request.urlopen('https://api.anaconda.org/package/conda-forge/$pkg').read()); c=[f for f in d['files'] if 'linux-64' in (f.get('basename') or '') and f.get('download_url','').endswith('.conda')]; print('https:'+c[-1]['download_url'])")
  curl -fsSL "$url" -o "$TMP_DIR/$pkg.conda"
  python3 -c "import zipfile; zipfile.ZipFile('$TMP_DIR/$pkg.conda').extractall('$TMP_DIR/$pkg')"
  tar --zstd -xf "$TMP_DIR/$pkg"/pkg-*.tar.zst -C "$INSTALL_ROOT/maboss" lib/
done

echo "[4/4] Installing launchers into $VENV_BIN and Python extras..."
mkdir -p "$VENV_BIN"
ln -sf "$INSTALL_ROOT/jre25/bin/java" "$VENV_BIN/java"
ln -sf "$INSTALL_ROOT/ginsim/bin/GINsim" "$VENV_BIN/GINsim"
ln -sf "$INSTALL_ROOT/ginsim/bin/bioLQM" "$VENV_BIN/bioLQM"
for bin in "$INSTALL_ROOT/maboss/bin"/MaBoSS*; do
  name="$(basename "$bin")"
  cat > "$VENV_BIN/$name" <<EOF
#!/bin/bash
export LD_LIBRARY_PATH="$INSTALL_ROOT/maboss/lib:\$LD_LIBRARY_PATH"
exec "$bin" "\$@"
EOF
  chmod +x "$VENV_BIN/$name"
done

echo "Note: ensure clingo is installed (e.g. sudo apt-get install -y gringo) and install Python extras:"
echo "  pip install -e '.[logical]'"
