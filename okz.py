#!/bin/python

import sys
import struct
from pathlib import Path
import numpy as np
from PIL import Image
import zstandard as zstd

MAGIC = 0x5A  # 'Z'
HEADER_STRUCT = struct.Struct("<BBH")  # Magic (1B), Flags (1B), Width (2B, LE)

# Flag byte bit layout:
# Bits 0..2: bpp_code (0->1, 1->2, 2->4, 3->8, 4->16)
# Bits 3..4: channels_code (0->1, 1->2, 2->3, 3->4)
# Bit  5:    is_indexed (0->planar channels, 1->indexed stream)
# Bit  6:    has_local_pal (1->embedded palette at payload start, 0->fixed palette16)
# Bit  7:    reserved (0)
BPP_TO_CODE = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}
CODE_TO_BPP = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16}

CH_TO_CODE = {1: 0, 2: 1, 3: 2, 4: 3}
CODE_TO_CH = {0: 1, 1: 2, 2: 3, 3: 4}

PALETTE_PATH = Path(__file__).with_name("palette16.bin")


def load_universal_palette() -> np.ndarray:
    if not PALETTE_PATH.is_file():
        raise FileNotFoundError(f"Palette file not found: '{PALETTE_PATH}'.")
    raw = PALETTE_PATH.read_bytes()
    return np.frombuffer(raw, dtype=np.uint8).reshape(65536, 4)


def srgb_to_oklab_vec(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
    l = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack(
        [
            0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
        ],
        axis=-1,
    )


QUANT_METHODS = {
    "mediancut": Image.Quantize.MEDIANCUT,
    "maxcoverage": Image.Quantize.MAXCOVERAGE,
    "fastoctree": Image.Quantize.FASTOCTREE,
}


def quantize_adaptive_pillow(
    img_rgb: Image.Image, target_bpp: int, method_name: str, dither: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Builds a custom palette (2^target_bpp colors) using the selected Pillow quantization method."""
    pal_entries = 1 << target_bpp
    dither_mode = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    q_img = img_rgb.quantize(
        colors=pal_entries, method=QUANT_METHODS[method_name], dither=dither_mode
    )
    raw_pal = np.array(q_img.getpalette() or [], dtype=np.uint8).reshape(-1, 3)
    palette_arr = np.zeros((pal_entries, 3), dtype=np.uint8)
    copy_n = min(len(raw_pal), pal_entries)
    palette_arr[:copy_n] = raw_pal[:copy_n]
    return palette_arr, np.asarray(q_img, dtype=np.uint8).reshape(-1)


def quantize_dither_floyd_steinberg(
    arr_rgb: np.ndarray, pal_rgb: np.ndarray
) -> np.ndarray:
    """Floyd-Steinberg dithering against a fixed palette (reduces gradient banding)."""
    from scipy.spatial import cKDTree

    h, w, _ = arr_rgb.shape
    q_pal = srgb_to_oklab_vec(pal_rgb)
    tree = cKDTree(q_pal)

    buf = arr_rgb.astype(np.float32).copy()
    out_idx = np.empty((h, w), dtype=np.uint16 if len(pal_rgb) > 256 else np.uint8)

    for y in range(h):
        row_srgb = np.clip(buf[y], 0.0, 255.0).astype(np.uint8)
        _, row_idx = tree.query(srgb_to_oklab_vec(row_srgb), workers=-1)
        for x in range(w):
            old_px = np.clip(buf[y, x], 0.0, 255.0)
            idx = (
                int(row_idx[x])
                if x == 0
                else int(
                    tree.query(srgb_to_oklab_vec(old_px[None, :].astype(np.uint8)))[1][
                        0
                    ]
                )
            )
            out_idx[y, x] = idx
            err = old_px - pal_rgb[idx].astype(np.float32)
            if x + 1 < w:
                buf[y, x + 1] += err * (7.0 / 16.0)
            if y + 1 < h:
                if x > 0:
                    buf[y + 1, x - 1] += err * (3.0 / 16.0)
                buf[y + 1, x] += err * (5.0 / 16.0)
                if x + 1 < w:
                    buf[y + 1, x + 1] += err * (1.0 / 16.0)
    return out_idx.reshape(-1)


def quantize_to_fixed_palette(rgb_flat: np.ndarray, pal_rgb: np.ndarray) -> np.ndarray:
    unique_cols, inverse = np.unique(rgb_flat, axis=0, return_inverse=True)
    q_pixels = srgb_to_oklab_vec(unique_cols)
    q_pal = srgb_to_oklab_vec(pal_rgb)
    try:
        from scipy.spatial import cKDTree

        _, nearest_idx = cKDTree(q_pal).query(q_pixels, workers=-1)
    except ImportError:
        grid = np.linspace(0, 255, 32, dtype=np.uint8)
        r_g, g_g, b_g = np.meshgrid(grid, grid, grid, indexing="ij")
        lut_rgb = np.stack([r_g.ravel(), g_g.ravel(), b_g.ravel()], axis=-1)
        q_lut = srgb_to_oklab_vec(lut_rgb)
        lut_idx = np.empty(len(q_lut), dtype=np.int32)
        step = 512 if len(q_pal) > 256 else 4096
        for i in range(0, len(q_lut), step):
            diff = q_lut[i : i + step, None, :] - q_pal[None, :, :]
            lut_idx[i : i + step] = np.argmin(np.sum(diff * diff, axis=-1), axis=1)
        q_coords = (unique_cols.astype(np.int32) * 31 + 127) // 255
        flat_lut_pos = (q_coords[:, 0] << 10) | (q_coords[:, 1] << 5) | q_coords[:, 2]
        nearest_idx = lut_idx[flat_lut_pos]
    dtype = np.uint16 if len(pal_rgb) > 256 else np.uint8
    return nearest_idx[inverse].astype(dtype)


def pack_flags(
    bpp: int, channels: int, is_indexed: bool, has_local_pal: bool = False
) -> int:
    return (
        (BPP_TO_CODE[bpp] & 0x07)
        | ((CH_TO_CODE[channels] & 0x03) << 3)
        | ((1 if is_indexed else 0) << 5)
        | ((1 if has_local_pal else 0) << 6)
    )


def unpack_flags(flags: int) -> tuple[int, int, bool, bool]:
    bpp = CODE_TO_BPP[flags & 0x07]
    channels = CODE_TO_CH[(flags >> 3) & 0x03]
    is_indexed = bool((flags >> 5) & 0x01)
    has_local_pal = bool((flags >> 6) & 0x01)
    return bpp, channels, is_indexed, has_local_pal


def min_bpp_for_count(unique_colors: int) -> int:
    if unique_colors <= 2:
        return 1
    elif unique_colors <= 4:
        return 2
    elif unique_colors <= 16:
        return 4
    return 8


def pack_bitstream(arr_1d: np.ndarray, bpp: int) -> bytes:
    """Stores 1 element per byte (uint8) for bpp <= 8, or little-endian uint16 for bpp == 16."""
    if bpp == 16:
        return np.ascontiguousarray(arr_1d, dtype="<u2").tobytes()
    return np.ascontiguousarray(arr_1d, dtype=np.uint8).tobytes()


def unpack_bitstream(data: bytes, count: int, bpp: int) -> np.ndarray:
    """Unpacks 1 element per byte (uint8) for bpp <= 8, or little-endian uint16 for bpp == 16."""
    if bpp == 16:
        return np.frombuffer(data, dtype="<u2", count=count).copy()
    mask = (1 << bpp) - 1
    return (np.frombuffer(data, dtype=np.uint8, count=count) & mask).copy()


def encode_okz(
    img: Image.Image,
    lossy: bool = False,
    force_planar: bool = False,
    bpp: int | None = None,
    quant_method: str | None = None,
    force_univ_pal: bool = False,
    dither: bool = False,
    level: int = 22,
) -> tuple[bytes, dict]:
    """Default is lossless (local palette <=256 colors or planar mode); lossy=True uses palette16 or adaptive quant."""
    width, height = img.size
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if img.mode == "L" and not has_alpha and not lossy:
        channels = 1
        arr = np.asarray(img, dtype=np.uint8)[:, :, None]
    elif has_alpha and not lossy:
        channels = 4
        arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    else:
        channels = 3
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)

    flat_pixels = arr.reshape(-1, channels)
    univ_pal = load_universal_palette()[:, :channels]

    def try_exact_universal(target_bpp: int) -> np.ndarray | None:
        pal_entries = 1 << target_bpp
        u_cols, inv = np.unique(flat_pixels, axis=0, return_inverse=True)
        if len(u_cols) > pal_entries:
            return None
        prefix_map = {
            tuple(row): idx for idx, row in enumerate(univ_pal[:pal_entries].tolist())
        }
        u_tuples = [tuple(row) for row in u_cols.tolist()]
        if not all(c in prefix_map for c in u_tuples):
            return None
        dtype = np.uint16 if target_bpp == 16 else np.uint8
        lut = np.array([prefix_map[c] for c in u_tuples], dtype=dtype)
        return lut[inv]

    if lossy:
        pal_rgb = load_universal_palette()[:, :3]
        channels = 3
        rgb_img = img.convert("RGB")

        # If adaptive quantization (--quant) is selected without explicit --bpp, check levels up to 8-bit
        default_cands = [1, 2, 4, 8] if quant_method else [1, 2, 4, 8, 16]
        candidates = [bpp] if bpp is not None else default_cands
        chosen_bpp = candidates[-1]
        indices_1d = None
        local_pal_arr = None
        psnr = 0.0
        is_exact = False
        sample_pixels = flat_pixels[:: max(1, len(flat_pixels) // 4096)]

        for cand in candidates:
            # Step 1: When --quant is not set, check for an exact lossless match in the universal palette
            exact_idx = None if quant_method else try_exact_universal(cand)
            if exact_idx is not None:
                chosen_bpp = cand
                indices_1d = exact_idx
                local_pal_arr = None
                psnr = float("inf")
                is_exact = True
                break

            # Step 2: No exact match in universal palette — quantize
            if quant_method and not force_univ_pal and cand <= 8:
                pal_cand, idx_cand = quantize_adaptive_pillow(
                    rgb_img, cand, quant_method, dither
                )
                rec = pal_cand[idx_cand]
                mse = float(
                    np.mean(
                        (flat_pixels.astype(np.float32) - rec.astype(np.float32)) ** 2
                    )
                )
                psnr = (
                    float("inf")
                    if mse == 0.0
                    else 20.0 * np.log10(255.0 / np.sqrt(mse))
                )
                chosen_bpp = cand
                indices_1d = idx_cand
                local_pal_arr = pal_cand
                is_exact = mse == 0.0
                if bpp is not None or is_exact or psnr >= 36.0:
                    break
            else:
                prefix = pal_rgb[: (1 << cand)]
                if bpp is None and cand < 16:
                    idx_s = quantize_to_fixed_palette(sample_pixels, prefix)
                    rec_s = prefix[idx_s]
                    mse_s = float(
                        np.mean(
                            (
                                sample_pixels.astype(np.float32)
                                - rec_s.astype(np.float32)
                            )
                            ** 2
                        )
                    )
                    psnr_s = (
                        float("inf")
                        if mse_s == 0.0
                        else 20.0 * np.log10(255.0 / np.sqrt(mse_s))
                    )
                    if psnr_s < 38.0:
                        continue
                if dither and cand >= 4:
                    idx_cand = quantize_dither_floyd_steinberg(arr, prefix)
                else:
                    idx_cand = quantize_to_fixed_palette(flat_pixels, prefix)
                rec = prefix[idx_cand]
                mse = float(
                    np.mean(
                        (flat_pixels.astype(np.float32) - rec.astype(np.float32)) ** 2
                    )
                )
                psnr = (
                    float("inf")
                    if mse == 0.0
                    else 20.0 * np.log10(255.0 / np.sqrt(mse))
                )
                chosen_bpp = cand
                indices_1d = idx_cand
                local_pal_arr = None
                is_exact = mse == 0.0
                if bpp is not None or is_exact or psnr >= 38.0:
                    break

        bpp = chosen_bpp
        is_indexed = True
        if local_pal_arr is not None:
            has_local_pal = True
            raw_payload = local_pal_arr.tobytes() + pack_bitstream(indices_1d, bpp)
            flags = pack_flags(
                bpp=bpp, channels=channels, is_indexed=True, has_local_pal=True
            )
            used_n = int(np.unique(indices_1d).size)
            mode_desc = f"Lossy Adaptive [{quant_method}] ({bpp}-bit, local palette {used_n}/{1 << bpp} RGB)"
        else:
            has_local_pal = False
            raw_payload = pack_bitstream(indices_1d, bpp)
            flags = pack_flags(
                bpp=bpp, channels=channels, is_indexed=True, has_local_pal=False
            )
            prefix_label = "Lossless" if is_exact else "Lossy"
            used_n = int(np.unique(indices_1d).size)
            mode_desc = f"{prefix_label} ({bpp}-bit, universal palette {used_n}/{1 << bpp})"
    else:
        use_local_pal = False
        exact_univ_indices = None
        chosen_bpp = 8
        unique_cols = None
        inverse_idx = None

        if not force_planar and channels in (3, 4):
            unique_cols, inverse_idx = np.unique(
                flat_pixels, axis=0, return_inverse=True
            )
            min_needed = (
                min_bpp_for_count(len(unique_cols)) if len(unique_cols) <= 256 else 16
            )

            if bpp is not None and bpp < min_needed:
                raise ValueError(
                    f"Cannot encode lossless at {bpp}-bit: image has {len(unique_cols)} unique colors "
                    f"(requires at least {min_needed}-bit)."
                )

            cand_bpp = bpp if bpp is not None else min_needed

            if cand_bpp <= 16:
                exact_univ_indices = try_exact_universal(cand_bpp)
                if exact_univ_indices is not None:
                    chosen_bpp = cand_bpp
                elif force_univ_pal:
                    raise ValueError(
                        f"Cannot encode lossless with --univ-pal ({cand_bpp}-bit): "
                        f"image contains colors not present in the universal palette prefix 0..{(1 << cand_bpp) - 1}."
                    )
                elif cand_bpp <= 8 and len(unique_cols) <= (1 << cand_bpp):
                    pal_size = (1 << cand_bpp) * channels
                    stream_size = flat_pixels.shape[0] * (2 if cand_bpp == 16 else 1)
                    if bpp is not None or (pal_size + stream_size) < flat_pixels.nbytes:
                        use_local_pal = True
                        chosen_bpp = cand_bpp

        if exact_univ_indices is not None:
            bpp = chosen_bpp
            raw_payload = pack_bitstream(exact_univ_indices, bpp)
            is_indexed = True
            has_local_pal = False
            flags = pack_flags(
                bpp=bpp, channels=channels, is_indexed=True, has_local_pal=False
            )
            used_n = int(np.unique(exact_univ_indices).size)
            mode_desc = f"Lossless ({bpp}-bit, universal palette {used_n}/{1 << bpp})"
        elif use_local_pal:
            bpp = chosen_bpp
            pal_entries = 1 << bpp
            indices_1d = inverse_idx.astype(np.uint8)
            palette_arr = np.zeros((pal_entries, channels), dtype=np.uint8)
            palette_arr[: len(unique_cols)] = unique_cols
            raw_payload = palette_arr.tobytes() + pack_bitstream(indices_1d, bpp)
            is_indexed = True
            has_local_pal = True
            flags = pack_flags(
                bpp=bpp, channels=channels, is_indexed=True, has_local_pal=True
            )
            ch_name = {1: "Gray", 3: "RGB", 4: "RGBA"}.get(channels, f"{channels}ch")
            mode_desc = f"Lossless ({bpp}-bit, local palette {len(unique_cols)}/{pal_entries} {ch_name})"
        else:
            bpp = 8
            is_indexed = False
            has_local_pal = False
            planar_chunks = [
                pack_bitstream(arr[:, :, c].reshape(-1), bpp) for c in range(channels)
            ]
            raw_payload = b"".join(planar_chunks)
            flags = pack_flags(
                bpp=bpp, channels=channels, is_indexed=False, has_local_pal=False
            )
            ch_name = {1: "Gray", 2: "GrayA", 3: "RGB", 4: "RGBA"}.get(channels, f"{channels}ch")
            mode_desc = f"Lossless ({bpp}-bit, planar {ch_name})"

        is_exact = True
        psnr = float("inf")

    header = HEADER_STRUCT.pack(MAGIC, flags, width)
    compressed = zstd.ZstdCompressor(level=level).compress(raw_payload)
    blob = header + compressed

    meta = {
        "width": width,
        "height": height,
        "bpp": bpp,
        "channels": channels,
        "is_indexed": is_indexed,
        "has_local_pal": has_local_pal,
        "lossless": is_exact,
        "psnr": psnr,
        "raw_payload_size": len(raw_payload),
        "mode_desc": mode_desc,
    }
    return blob, meta


def decode_okz(blob: bytes) -> Image.Image:
    """Decodes .okz back into a PIL.Image, deriving height automatically from payload size."""
    magic, flags, width = HEADER_STRUCT.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError("Invalid .okz file signature")

    bpp, channels, is_indexed, has_local_pal = unpack_flags(flags)
    raw_payload = zstd.ZstdDecompressor().decompress(blob[HEADER_STRUCT.size :])

    if is_indexed:
        if has_local_pal:
            pal_entries = 1 << bpp
            pal_size = pal_entries * channels
            pal_arr = np.frombuffer(
                raw_payload, dtype=np.uint8, count=pal_size
            ).reshape(pal_entries, channels)
            stream_data = raw_payload[pal_size:]
        else:
            pal_arr = load_universal_palette()[: (1 << bpp), :channels]
            stream_data = raw_payload

        bytes_per_elem = 2 if bpp == 16 else 1
        total_pixels = (len(stream_data) // bytes_per_elem // width) * width
        height = total_pixels // width

        indices = unpack_bitstream(stream_data, total_pixels, bpp)
        pixels = pal_arr[indices].reshape(height, width, channels)
        mode = {1: "L", 3: "RGB", 4: "RGBA"}[channels]
        if channels == 1:
            pixels = pixels[:, :, 0]
        return Image.fromarray(pixels, mode=mode)
    else:
        # Planar channels without palette
        bytes_per_elem = 2 if bpp == 16 else 1
        total_pixels = (len(raw_payload) // (bytes_per_elem * channels) // width) * width
        height = total_pixels // width
        bytes_per_channel = total_pixels * bytes_per_elem

        ch_arrays = []
        for c in range(channels):
            offset = c * bytes_per_channel
            ch_data = raw_payload[offset : offset + bytes_per_channel]
            ch_1d = unpack_bitstream(ch_data, total_pixels, bpp)
            ch_arrays.append(ch_1d.reshape(height, width))

        if channels == 1:
            return Image.fromarray(ch_arrays[0], mode="L")
        stacked = np.stack(ch_arrays, axis=-1)
        mode = {3: "RGB", 4: "RGBA"}[channels]
        return Image.fromarray(stacked, mode=mode)


def print_help(prog_name: str) -> None:
    print(f"""OKZ — compact image container powered by Zstandard (ultra compression level 22).

Usage:
  Encode: {prog_name} <image> [options]
  Decode: {prog_name} <file.okz>       (saves <name>_decoded.png to current directory)

Encoding modes:
  (default) / --lossless       Auto-lossless (100% bit-exact):
                                 universal palette -> local palette (<=256 colors) -> planar RGB/RGBA
  --lossy                      Auto-lossy: lossy compression via universal palette or --quant (auto bit-depth)
  --quant <method>             Adaptive quantization with embedded palette (automatically enables --lossy):
                                 mediancut   — best for photos and smooth gradients
                                 maxcoverage — preserves rare bright accents and fine details
                                 fastoctree  — best for screenshots, UI, and illustrations
  --univ-pal                   Use ONLY the fixed universal palette (0 palette bytes in file;
                                 automatically enables --lossy unless --lossless is specified)
  --rgb                        Force planar channels (RRR...GGG...BBB...) without a palette

Additional options:
  --bpp <1|2|4|8|16>           Force index bit depth (bits per pixel)
  --dither                     Enable Floyd-Steinberg dithering in lossy mode (reduces gradient banding)
  -h, --help                   Show this help message and exit

Examples:
  {prog_name} sprite.png                                   # 100% lossless (auto mode selection)
  {prog_name} photo.png --lossy                            # Auto-lossy using universal palette
  {prog_name} photo.png --quant mediancut --dither         # Adaptive palette + dithering
  {prog_name} photo.png --univ-pal --bpp 8 --dither        # Strict 8-bit prefix of universal palette
  {prog_name} sprite.png --lossless --univ-pal             # Lossless only if colors exist in universal palette
  {prog_name} sprite.okz                                  # Decode back to PNG""")


def main() -> None:
    prog_name = sys.argv[0]
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print_help(prog_name)
        sys.exit(0 if len(sys.argv) >= 2 else 1)

    src_path = Path(sys.argv[1])
    if (
        src_path.startswith("-")
        if hasattr(src_path, "startswith")
        else sys.argv[1].startswith("-")
    ):
        print(f"Error: unknown flag '{sys.argv[1]}'. Use -h for help.")
        sys.exit(1)

    if not src_path.is_file():
        print(f"Error: file '{src_path}' not found.")
        sys.exit(1)

    # If a .okz file is passed, decode it back to PNG for inspection
    if src_path.suffix.lower() == ".okz":
        blob = src_path.read_bytes()
        restored = decode_okz(blob)
        out_png = Path.cwd() / f"{src_path.stem}_decoded.png"
        restored.save(out_png, format="PNG")
        print(
            f"Decoded: {out_png.name} ({restored.width}x{restored.height}, {restored.mode})"
        )
        return

    args = sys.argv[2:]
    use_lossy = False
    force_planar = False
    use_dither = False
    force_univ_pal = False
    explicit_lossless = False
    bpp = None
    quant_method = None

    i = 0
    while i < len(args):
        opt = args[i]
        if opt in ("-h", "--help"):
            print_help(prog_name)
            sys.exit(0)
        elif opt == "--lossless":
            use_lossy = False
            explicit_lossless = True
        elif opt == "--lossy":
            use_lossy = True
        elif opt == "--rgb":
            force_planar = True
        elif opt == "--dither":
            use_dither = True
        elif opt == "--univ-pal":
            force_univ_pal = True
            quant_method = None
        elif opt == "--bpp":
            if i + 1 >= len(args) or args[i + 1] not in ("1", "2", "4", "8", "16"):
                print("Error: --bpp requires one of: 1, 2, 4, 8, 16")
                sys.exit(1)
            bpp = int(args[i + 1])
            i += 1
        elif opt == "--quant":
            if i + 1 >= len(args) or args[i + 1].lower() not in QUANT_METHODS:
                print(f"Error: --quant requires one of: {', '.join(QUANT_METHODS)}")
                sys.exit(1)
            quant_method = args[i + 1].lower()
            i += 1
        else:
            print(f"Error: unknown flag '{opt}'. Use -h for help.")
            sys.exit(1)
        i += 1

    if (quant_method or (force_univ_pal and not explicit_lossless)) and not use_lossy:
        use_lossy = True

    try:
        with Image.open(src_path) as img:
            packed, meta = encode_okz(
                img,
                lossy=use_lossy,
                force_planar=force_planar,
                bpp=bpp,
                quant_method=quant_method,
                force_univ_pal=force_univ_pal,
                dither=use_dither,
                level=22,
            )
    except ValueError as err:
        print(f"Error: {err}")
        sys.exit(1)

    decoded_check = decode_okz(packed)
    assert decoded_check.size == (meta["width"], meta["height"]), (
        "Dimension mismatch during decode verification!"
    )

    out_path = Path.cwd() / f"{src_path.stem}.okz"
    out_path.write_bytes(packed)

    src_size = src_path.stat().st_size
    out_size = len(packed)
    diff_pct = ((out_size - src_size) / src_size) * 100.0 if src_size > 0 else 0.0

    psnr_str = (
        "LOSSLESS (100% bit-exact)"
        if meta["lossless"]
        else f"PSNR: {meta['psnr']:.2f} dB"
    )

    print(f"Done: {out_path.name}")
    print(
        f"Size: {meta['width']}x{meta['height']} | Mode: {meta['mode_desc']} | {psnr_str}"
    )
    print(f"Raw payload (before zstd): {meta['raw_payload_size']} B")
    print(
        f"Source file: {src_size} B -> Compressed .okz: {out_size} B ({diff_pct:+.1f}%)"
    )


if __name__ == "__main__":
    main()
