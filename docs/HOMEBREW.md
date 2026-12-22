# Homebrew Tap Formula Template

To keep `samaboon/h3-rs-mlx` free of non-Rust/non-UI source files, host the Homebrew formula in a dedicated tap repository (`samaboon/homebrew-tap` at `Formula/h3-rs-mlx.rb`).

After each tagged release (for example `v0.6.1-mlx.1`), download the checksum from the release assets:

```sh
curl -sL https://github.com/samaboon/h3-rs-mlx/releases/download/v0.6.1-mlx.1/h3-rs-v0.6.1-mlx.1-aarch64-apple-darwin.tar.gz.sha256
```

Then publish `Formula/h3-rs-mlx.rb` in `samaboon/homebrew-tap` with:

```text
class H3RsMlx < Formula
  desc "Standalone zero-Python MiniMax-H3 video + audio engine in Rust + Apple Silicon MLX"
  homepage "https://github.com/samaboon/h3-rs-mlx"
  url "https://github.com/samaboon/h3-rs-mlx/releases/download/v0.6.1-mlx.1/h3-rs-v0.6.1-mlx.1-aarch64-apple-darwin.tar.gz"
  sha256 "<SHA256_FROM_RELEASE_ASSET>"
  license "Apache-2.0"

  depends_on :macos
  depends_on arch: :arm64
  depends_on "ffmpeg"

  def install
    bin.install "h3"
    (share/"h3-rs").install "mlx.metallib"
  end

  test do
    assert_match "h3", shell_output("#{bin}/h3 --version")
  end
end
```

Users can then install and upgrade with:

```sh
brew install samaboon/tap/h3-rs-mlx
brew upgrade h3-rs-mlx
```
