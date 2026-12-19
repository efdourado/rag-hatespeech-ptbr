#!/usr/bin/env bash
# Gera docs/apresentacao/apresentacao.pdf a partir do HTML. Precisa de Chrome ou Chromium.
set -euo pipefail
cd "$(dirname "$0")/../docs/apresentacao"

CHROME="${CHROME:-$(command -v google-chrome chromium chromium-browser | head -1 || true)}"
[ -n "$CHROME" ] || { echo "Informe o navegador: CHROME=/caminho $0" >&2; exit 1; }
"$CHROME" --headless --no-sandbox --disable-gpu --no-pdf-header-footer \
  --virtual-time-budget=10000 --print-to-pdf=apresentacao.pdf "file://$PWD/apresentacao.html"
