#!/usr/bin/env bash
set -euo pipefail

FROM_SOURCE="${H3_FROM_SOURCE:-0}"
for arg in "$@"; do
  case "$arg" in
    --from-source) FROM_SOURCE=1 ;;
    -h|--help)
      cat <<'EOF'
Install h3-rs-mlx on Apple Silicon Macs (Darwin arm64).

Usage:
  ./install.sh               Install prebuilt release binary (fallback to source build if unavailable)
  ./install.sh --from-source Build from source in the current checkout

Env:
  H3_INSTALL_DIR   Destination bin dir (default: ~/.local/bin)
  H3_FROM_SOURCE=1 Same as --from-source
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help)" >&2
      exit 1
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Error: install.sh is for Apple Silicon Macs (Darwin arm64)." >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Missing required tool: ffmpeg (install with: brew install ffmpeg)" >&2
  exit 1
fi

INSTALL_DIR="${H3_INSTALL_DIR:-$HOME/.local/bin}"
mkdir -p "$INSTALL_DIR"

finish_install() {
  case ":${PATH}:" in
    *":$INSTALL_DIR:"*) ;;
    *)
      echo
      echo "Add this to your ~/.zshrc to run 'h3' from anywhere:"
      echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
      ;;
  esac
  echo
  "$INSTALL_DIR/h3" doctor
}

install_prebuilt() {
  local base_url="https://github.com/samaboon/h3-rs-mlx/releases/latest/download"
  local archive="h3-rs-aarch64-apple-darwin.tar.gz"
  local sha_file="${archive}.sha256"
  local tmp_dir
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' RETURN

  echo "[1/3] Downloading prebuilt Apple Silicon release..."
  if ! curl -fsSL "${base_url}/${archive}" -o "${tmp_dir}/${archive}" \
    || ! curl -fsSL "${base_url}/${sha_file}" -o "${tmp_dir}/${sha_file}"; then
    return 1
  fi

  echo "[2/3] Verifying SHA-256 and extracting..."
  (cd "$tmp_dir" && shasum -a 256 -c "$sha_file")
  tar -xzf "${tmp_dir}/${archive}" -C "$tmp_dir"

  local extracted_dir
  extracted_dir="$(find "$tmp_dir" -maxdepth 1 -type d -name 'h3-rs-*' | head -n 1)"
  if [[ -z "$extracted_dir" || ! -f "${extracted_dir}/h3" ]]; then
    echo "Error: unexpected release archive layout." >&2
    return 1
  fi

  cp -f "${extracted_dir}/h3" "$INSTALL_DIR/h3"
  chmod +x "$INSTALL_DIR/h3"
  if [[ -f "${extracted_dir}/mlx.metallib" ]]; then
    cp -f "${extracted_dir}/mlx.metallib" "$INSTALL_DIR/mlx.metallib"
  fi
  xattr -d com.apple.quarantine "$INSTALL_DIR/h3" "$INSTALL_DIR/mlx.metallib" 2>/dev/null || true

  echo "[3/3] Installed $INSTALL_DIR/h3 (prebuilt)"
  return 0
}

install_from_source() {
  local root_dir=""
  if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
    root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  elif [[ -f "./Cargo.toml" ]]; then
    root_dir="$(pwd)"
  fi
  if [[ -z "$root_dir" || ! -f "$root_dir/Cargo.toml" ]]; then
    echo "Error: Cargo.toml not found. Clone the repo and run ./install.sh --from-source." >&2
    exit 1
  fi

  if ! xcode-select -p >/dev/null 2>&1; then
    echo "Missing Xcode Command Line Tools (install with: xcode-select --install)" >&2
    exit 1
  fi
  if ! xcrun -sdk macosx metal -v >/dev/null 2>&1; then
    echo "Missing Apple Metal Toolchain for MLX shaders." >&2
    echo "Install it with: xcodebuild -downloadComponent MetalToolchain" >&2
    exit 1
  fi

  local missing=()
  command -v cargo >/dev/null 2>&1 || missing+=("rust (https://rustup.rs)")
  command -v cmake >/dev/null 2>&1 || missing+=("cmake (brew install cmake)")
  if (( ${#missing[@]} > 0 )); then
    echo "Missing required build tools:" >&2
    for m in "${missing[@]}"; do
      echo "  - $m" >&2
    done
    exit 1
  fi

  cd "$root_dir"
  if command -v pnpm >/dev/null 2>&1; then
    echo "[1/3] Building embedded Web UI..."
    (cd ui && pnpm install --frozen-lockfile && pnpm build)
  else
    echo "[1/3] Skipping Web UI embed (pnpm not found; CLI works without it)"
  fi

  echo "[2/3] Building release binary from source (Apple Silicon MLX + Serve)..."
  local metal_dir="$root_dir/.mlx-metal"
  MLX_RS_METAL_PATH="$metal_dir" cargo build --release --no-default-features --features mlx,serve

  cp -f target/release/h3 "$INSTALL_DIR/h3"
  chmod +x "$INSTALL_DIR/h3"

  local metallib=""
  if [[ -f "$metal_dir/mlx.metallib" ]]; then
    metallib="$metal_dir/mlx.metallib"
  else
    metallib="$(ls -t "$root_dir/target/mlx-metal/mlx.metallib" "$HOME"/.mlx/lib/*/mlx.metallib target/release/build/mlx-sys-*/out/build/lib/mlx.metallib 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -n "$metallib" && -f "$metallib" ]]; then
    cp -f "$metallib" "$INSTALL_DIR/mlx.metallib"
  else
    echo "Warning: mlx.metallib not found; source build cache will be used." >&2
  fi

  echo "[3/3] Installed $INSTALL_DIR/h3 (from source)"
}

if [[ "$FROM_SOURCE" == "1" ]]; then
  install_from_source
  finish_install
else
  if install_prebuilt; then
    finish_install
  else
    echo "Prebuilt release binary unavailable; checking local source build fallback..." >&2
    install_from_source
    finish_install
  fi
fi
