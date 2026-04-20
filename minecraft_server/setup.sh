#!/usr/bin/env bash
# Setup a local Minecraft 1.20.4 server for FPI agent testing.
#
# Usage:
#   cd minecraft_server
#   bash setup.sh          # Download + configure
#   java -jar server.jar   # Start the server
#
# Requirements: Java 17+ (check with: java -version)
#
# The bot connects with offline auth, so no Mojang/Microsoft account is needed.

set -euo pipefail

SERVER_DIR="$(cd "$(dirname "$0")" && pwd)"
MC_VERSION="1.20.4"
SERVER_JAR="server.jar"
SERVER_URL="https://piston-data.mojang.com/v1/objects/8dd1a28015f51b1803213892b50b7b4fc76e594d/server.jar"

cd "$SERVER_DIR"

echo "=== FPI Minecraft Server Setup (${MC_VERSION}) ==="

# Check Java
if ! command -v java &>/dev/null; then
    echo "ERROR: Java not found. Install Java 17+ first."
    echo "  macOS:   brew install openjdk@17"
    echo "  Ubuntu:  sudo apt install openjdk-17-jre-headless"
    exit 1
fi

JAVA_VER=$(java -version 2>&1 | head -1 | cut -d'"' -f2 | cut -d'.' -f1)
echo "Java version: $(java -version 2>&1 | head -1)"

# Download server jar
if [ ! -f "$SERVER_JAR" ]; then
    echo "Downloading Minecraft ${MC_VERSION} server..."
    curl -L -o "$SERVER_JAR" "$SERVER_URL"
    echo "Downloaded."
else
    echo "Server jar already exists."
fi

# Accept EULA
echo "eula=true" > eula.txt
echo "EULA accepted."

# Configure server.properties
cat > server.properties << 'EOF'
# FPI Minecraft Server Configuration
server-port=25565
online-mode=false
difficulty=normal
spawn-protection=0
pvp=true
gamemode=survival
max-players=2
view-distance=10
simulation-distance=6
motd=FPI Minecraft Agent Server
level-name=fpi_world
enable-command-block=true
spawn-monsters=true
spawn-animals=true
generate-structures=true
EOF
echo "Server configured (offline mode, normal difficulty, no spawn protection)."

# Generate ops.json to give FPI_Agent operator permissions.
# Required for curriculum setup (server commands like /fill, /summon, /give).
# Offline-mode UUID is derived from MD5("OfflinePlayer:FPI_Agent").
OFFLINE_UUID=$(python3 -c "
import hashlib, struct
m = hashlib.md5(b'OfflinePlayer:FPI_Agent').digest()
ba = bytearray(m)
ba[6] = (ba[6] & 0x0f) | 0x30  # UUID version 3
ba[8] = (ba[8] & 0x3f) | 0x80  # IETF variant
h = ba.hex()
print(f'{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}')
")

cat > ops.json << EOF
[
  {
    "uuid": "${OFFLINE_UUID}",
    "name": "FPI_Agent",
    "level": 4,
    "bypassesPlayerLimit": false
  }
]
EOF
echo "FPI_Agent auto-opped (UUID: ${OFFLINE_UUID})."

echo ""
echo "=== Setup complete! ==="
echo ""
echo "To start the server:"
echo "  cd $SERVER_DIR"
echo "  java -Xmx2G -Xms1G -jar server.jar nogui"
echo ""
echo "To start the bot (in another terminal):"
echo "  cd $(dirname "$SERVER_DIR")/minecraft_bot"
echo "  npm install"
echo "  node bot.js"
echo ""
echo "To start the FPI agent (in another terminal):"
echo "  cd $(dirname "$SERVER_DIR")"
echo "  python -m fpi.minecraft.runner"
