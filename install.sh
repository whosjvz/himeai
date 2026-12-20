#!/usr/bin/env bash
# HimeAI installer: Python venv + dependencies + a private Ollama + a small local model.
# No sudo or system-wide changes are needed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv"
STAMP="$VENV/.himeai-requirements.sha256"
MODEL="${HIMEAI_MODEL:-qwen3:1.7b}"
HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"

info() { printf '\033[1;35m✦ %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m! %s\033[0m\n' "$*" >&2; }
fail() { printf '\033[1;31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------------ Python / venv
setup_python() {
  command -v python3 >/dev/null 2>&1 || fail "Python 3 isn't installed. Install python and python-virtualenv, then re-run ./install.sh."
  if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    fail "HimeAI needs Python 3.10 or newer (found $(python3 --version 2>&1))."
  fi

  if [ ! -x "$VENV/bin/python" ]; then
    info "Creating a virtual environment in .venv …"
    python3 -m venv "$VENV" || fail "Couldn't create a virtual environment. On CachyOS/Arch try: sudo pacman -S python-virtualenv"
  fi

  local wanted current
  wanted="$(sha256sum "$ROOT/requirements.txt" | awk '{print $1}')"
  current="$(cat "$STAMP" 2>/dev/null || true)"
  if [ "$wanted" != "$current" ] || ! "$VENV/bin/python" -c 'import textual, rich, requests' >/dev/null 2>&1; then
    info "Installing Python dependencies …"
    "$VENV/bin/python" -m pip install --quiet --upgrade pip >/dev/null 2>&1 || warn "Couldn't upgrade pip; using the bundled version."
    "$VENV/bin/python" -m pip install --quiet --disable-pip-version-check -r "$ROOT/requirements.txt" \
      || fail "Couldn't install Python dependencies. Check your internet connection and re-run ./install.sh."
    printf '%s\n' "$wanted" > "$STAMP"
  fi
}

# ------------------------------------------------------------------------ Ollama
find_ollama() {
  local candidate
  for candidate in \
    "$(command -v ollama 2>/dev/null || true)" \
    "$HOME/.local/bin/ollama" \
    "$HOME/.local/opt/ollama/bin/ollama" \
    "/usr/local/bin/ollama" \
    "/usr/bin/ollama"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

download_ollama() {
  local arch url tmp tool=""
  arch="$(uname -m)"
  case "$arch" in
    x86_64|amd64) url="https://ollama.com/download/ollama-linux-amd64.tar.zst" ;;
    aarch64|arm64) url="https://ollama.com/download/ollama-linux-arm64.tar.zst" ;;
    *)
      warn "No private Ollama archive for architecture '$arch'. Install Ollama from https://ollama.com/download and re-run ./install.sh."
      return 1
      ;;
  esac

  if ! command -v curl >/dev/null 2>&1; then
    warn "curl isn't installed, so Ollama can't be downloaded automatically. Install Ollama from https://ollama.com/download."
    return 1
  fi

  if tar --zstd -tf /dev/null >/dev/null 2>&1; then
    tool="tar"
  elif command -v zstd >/dev/null 2>&1; then
    tool="zstd"
  else
    warn "Can't extract .tar.zst archives (need GNU tar with zstd support or the zstd package). Install Ollama from https://ollama.com/download."
    return 1
  fi

  info "Ollama isn't installed yet — downloading a private copy (no sudo needed) …"
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/himeai-ollama.XXXXXX")"
  if ! curl -fL --progress-bar "$url" -o "$tmp/ollama.tar.zst"; then
    rm -rf "$tmp"
    warn "Ollama download failed. Check your connection, or install Ollama from https://ollama.com/download."
    return 1
  fi

  mkdir -p "$HOME/.local/opt/ollama" "$HOME/.local/bin"
  if [ "$tool" = "tar" ]; then
    tar --zstd -xf "$tmp/ollama.tar.zst" -C "$HOME/.local/opt/ollama"
  else
    zstd -dc "$tmp/ollama.tar.zst" | tar -xf - -C "$HOME/.local/opt/ollama"
  fi
  rm -rf "$tmp"

  if [ -x "$HOME/.local/opt/ollama/bin/ollama" ]; then
    ln -sf "$HOME/.local/opt/ollama/bin/ollama" "$HOME/.local/bin/ollama"
    info "Ollama installed privately at ~/.local/opt/ollama (symlinked in ~/.local/bin)."
    return 0
  fi
  warn "The downloaded Ollama archive didn't look as expected. Install Ollama from https://ollama.com/download."
  return 1
}

server_up() {
  curl -fsS --max-time 2 "$HOST/api/version" >/dev/null 2>&1
}

ensure_server() {
  server_up && return 0
  info "Starting Ollama in the background …"
  mkdir -p "$ROOT/himeai/database"
  nohup "$OLLAMA_BIN" serve >>"$ROOT/himeai/ollama.log" 2>&1 &
  local i
  for i in $(seq 1 60); do
    server_up && return 0
    sleep 0.5
  done
  warn "Ollama didn't become ready. See $ROOT/himeai/ollama.log (HimeAI will also try to start it when it launches)."
  return 1
}

ensure_model() {
  server_up || return 0
  local listed
  listed="$("$OLLAMA_BIN" list 2>/dev/null | awk 'NR > 1 { print $1 }')"
  if printf '%s\n' "$listed" | grep -Fxq "$MODEL" || printf '%s\n' "$listed" | grep -Fxq "${MODEL}:latest"; then
    info "Model '$MODEL' is already installed."
    return 0
  fi
  info "Pulling '$MODEL' (one-time download, about 1.4 GB) …"
  if "$OLLAMA_BIN" pull "$MODEL"; then
    info "Model '$MODEL' is ready."
  else
    warn "Couldn't pull '$MODEL'. You can retry later inside HimeAI with /models, or run: $OLLAMA_BIN pull $MODEL"
  fi
}

# -------------------------------------------------------------------------- main
info "Setting up HimeAI in $ROOT"
setup_python

OLLAMA_BIN="$(find_ollama || true)"
if [ -z "$OLLAMA_BIN" ]; then
  if download_ollama; then
    OLLAMA_BIN="$(find_ollama || true)"
  fi
fi

if [ -n "$OLLAMA_BIN" ]; then
  info "Ollama binary: $OLLAMA_BIN"
  if ensure_server; then
    ensure_model || true
  fi
else
  warn "Ollama isn't available yet. HimeAI needs Ollama to chat — install it from https://ollama.com/download, then run ./launch.sh."
fi

info "All set. Start chatting with:  ./launch.sh"
