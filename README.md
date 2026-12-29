# OKZ — Lightweight Zstandard-Backed Image Format

**OKZ** is a minimalist, high-speed image container powered by **Zstandard (`zstd`)** compression. Designed for fast GPU texture loading and compact storage, it features a 4-byte header, filterless linear bitstreams, and a nested 16-bit universal perceptual palette ordered along a 3D Hilbert curve.

---

## 1. Binary Format Specification (`.okz`)

A `.okz` file consists of a fixed **4-byte little-endian header** immediately followed by a single standard **Zstandard compressed frame**.

### Header Layout (`4 bytes`)

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | `1 B` | `uint8` | `magic` | Signature byte, must be `0x5A` (`'Z'`). |
| `0x01` | `1 B` | `uint8` | `flags` | Bitfield describing pixel layout and palette mode (see below). |
| `0x02` | `2 B` | `uint16` | `width` | Image width in pixels (`1..65535`, little-endian). |
| `0x04` | `...` | `bytes` | `payload` | Zstandard frame (`level 22` by default) containing raw uncompressed size metadata. |

### `flags` Byte Layout

| Bits | Field | Values |
| :--- | :--- | :--- |
| `0..2` | `bpp_code` | Bits per element: `0` = 1-bit, `1` = 2-bit, `2` = 4-bit, `3` = 8-bit, `4` = 16-bit. |
| `3..4` | `channels_code` | Channel count: `0` = 1 (`L`), `1` = 2 (`LA`), `2` = 3 (`RGB`), `3` = 4 (`RGBA`). |
| `5` | `is_indexed` | `0` = Direct planar channels (`RRR...GGG...BBB...[AAA...]`), `1` = Indexed stream. |
| `6` | `has_local_pal` | When `is_indexed == 1`: `0` = Fixed `OKZ_PALETTE16` (0 bytes in file), `1` = Embedded local palette. |
| `7` | `reserved` | Always `0`. |

### Payload Layout & Height Derivation
Image `height` is not stored in the header; it is derived directly from the decompressed `zstd` frame size (`ZSTD_getFrameContentSize`):

1. **Planar Mode (`is_indexed == 0`, `bpp == 8`):**
   * Payload stores contiguous channel planes (`R`, `G`, `B`, optional `A`) in row-major order.
   * `total_pixels = (raw_bytes / channels / width) * width`
   * `height = total_pixels / width`
2. **Indexed Mode (`is_indexed == 1`):**
   * If `has_local_pal == 1` (`bpp <= 8`): the first `(1 << bpp) * channels` bytes store the embedded palette (`uint8`), followed by the index bitstream.
   * If `has_local_pal == 0`: the entire payload is the index bitstream referencing the first `1 << bpp` entries of the fixed **Universal Palette**.
   * All `1`, `2`, `4`, and `8`-bit indices are stored uncompressed at **1 index per byte (`uint8`)** prior to `zstd` for maximum dictionary alignment and zero bit-shifting overhead; `16`-bit indices are stored as little-endian `uint16`.
   * `bytes_per_elem = 2` if `bpp == 16` else `1`
   * `total_pixels = (stream_bytes / bytes_per_elem / width) * width`
   * `height = total_pixels / width`

### Universal Palette (`palette16`)
A deterministic 65,536-color (`16-bit`) table in `RGBA8888` (`0xAABBGGRR`) generated in perceptual **Oklab** space and sorted along a **3D Hilbert curve** (`256..65535`) so visually similar colors receive adjacent numeric indices for optimal `zstd` dictionary compression:

* **`oklch` (Default Preset — Hierarchical Prefix):**
  * `0..1` (**1-bit**): Black, White.
  * `2..10`: 9 evenly spaced neutral grays.
  * `11..253` (**8-bit prefix**): `27` hues × `9` lightness steps (`2^3 + 1`) with a natural chroma curve (`243` colors; slots `254..255` zero-padded).
  * `256..65535` (**16-bit**): Adaptive-gamut polar grid (`L = 129` steps [`2^7 + 1`], `H = 60` angles, `C = 11` steps fitted to `C_max(L, H)`), sorted along a 3D Hilbert curve.
* **`photo` (Full 16-bit Photo-Centric Preset):**
  * `0..1`: Black, White.
  * `2..65535`: 65,534 Cartesian Body-Centered Cubic (BCC) lattice colors in Oklab (`step = 0.0086`), sorted along a 3D Hilbert curve.

---

## 2. Project Components

* **`gen_palette16.py`** — Deterministic generator for the universal 16-bit palette (`--preset oklch|photo`). Outputs:
  * `palette16.bin` (`262,144 B` raw `RGBA8888` binary for Python encoder / C `incbin`).
  * `palette16.h` (C99 header containing `static const uint32_t OKZ_PALETTE16[65536]`).
  * `palette16_256x256.png` (Visual color map).
* **`okz.py`** — CLI encoder and reference decoder. Supports auto-lossless mode (universal prefix -> embedded local palette -> planar channels), strict lossless validation (`--lossless --univ-pal` / `--bpp`), auto-lossy mode, adaptive quantization (`mediancut`, `maxcoverage`, `fastoctree`), and Floyd-Steinberg dithering.
* **`okz.h`** — Single-header C99 decoder (`stb_image` style). Supports metadata inspection without decompression (`okz_get_info`) and zero-overhead decoding directly into pre-allocated/mapped GPU staging buffers (`okz_decode_into_buffer`).
* **`main.c`** — Minimal C99 CLI test utility that decodes a `.okz` file, benchmarks decompression latency in milliseconds, and writes an uncompressed binary `P6` `.ppm` image (`<input_stem>.ppm`).

---

## 3. Dependencies

### Python Tools (`gen_palette16.py`, `okz.py`)
* **Python 3.10+**
* `numpy`
* `pillow`
* `zstandard`
* `scipy` *(optional, accelerates `cKDTree` nearest-color queries in Oklab; falls back to 3D LUT automatically)*

**Arch / CachyOS installation:**
```bash
sudo pacman -S python-numpy python-pillow python-zstandard python-scipy
```

### C Decoder (`okz.h`, `main.c`)
* C99-compatible compiler (`gcc` or `clang`)
* `libzstd` (`zstd` package)

---

## 4. Build & Usage

### 1. Generate the Universal Palette
Run once before using the encoder or compiling C code:
```bash
# Default hierarchical prefix palette (oklch)
./gen_palette16.py

# Full 16-bit photo-centric BCC palette
./gen_palette16.py --preset photo
```

### 2. Encode & Decode via Python (`okz.py`)
```bash
# Show help
./okz.py -h

# Encode 100% lossless (auto-selects universal prefix, local palette, or planar RGB/RGBA)
./okz.py sprite.png

# Strict lossless using only the universal palette (fails with error if colors don't match)
./okz.py sprite.png --lossless --univ-pal --bpp 8

# Encode lossy using adaptive palette quantization + Floyd-Steinberg dithering
./okz.py photo.png --quant mediancut --dither

# Encode lossy using strictly the fixed universal palette (0 palette bytes in file)
./okz.py photo.png --univ-pal --bpp 8 --dither

# Force planar RGB/RGBA channels without palette
./okz.py texture.png --rgb

# Decode .okz back to <name>_decoded.png
./okz.py sprite.okz
```

### 3. Build & Run the C Decoder (`main.c` + `okz.h`)
```bash
gcc -O3 -Wall -std=c99 main.c -lzstd -o okz
./okz sprite.okz
```
Outputs `sprite.ppm` in the current working directory and prints total decode latency.

### C API Integration Example (Vulkan / OpenGL Staging Buffer)
```c
#include "okz.h"

okz_image_t info;
if (okz_get_info(file_data, file_size, &info) == 0) {
    size_t gpu_bytes = (size_t)info.width * info.height * sizeof(uint32_t);
    uint32_t *mapped_ptr = /* vkMapMemory(...) or glMapBuffer(...) */;
    okz_decode_into_buffer(file_data, file_size, mapped_ptr, gpu_bytes, &info);
    /* Unmap buffer and upload to texture; no okz_free() needed for external buffers */
}
```

