set -euo pipefail
URL="http://mattmahoney.net/dc/text8.zip"
ZIP="text8.zip"
OUT="data/text8"

if [ -f "$OUT" ]; then
  echo "text8 already present"
  exit 0
fi

curl -L "$URL" -o "$ZIP"
unzip -p "$ZIP" text8 > "$OUT"
rm -f "$ZIP"
echo "Saved $OUT (unzipped)"