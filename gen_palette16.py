#!/bin/python

import sys
import math
from pathlib import Path
import numpy as np
from PIL import Image

def oklab_to_srgb_vec(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized conversion from Oklab to sRGB (N, 3) uint8 with gamut mask."""
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ ** 3
    m = m_ ** 3
    s = s_ ** 3

    r_lin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g_lin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    rgb_lin = np.stack([r_lin, g_lin, b_lin], axis=-1)
    # Mask for colors within valid sRGB gamut [0.0, 1.0]
    in_gamut = np.all((rgb_lin >= -0.001) & (rgb_lin <= 1.001), axis=-1)

    rgb_clamped = np.clip(rgb_lin, 0.0, 1.0)
    rgb_srgb = np.where(
        rgb_clamped <= 0.0031308,
        12.92 * rgb_clamped,
        1.055 * (np.power(rgb_clamped, 1.0 / 2.4)) - 0.055,
    )
    return np.rint(rgb_srgb * 255.0).astype(np.uint8), in_gamut

def srgb_to_oklab_vec(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
    l = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack([
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ], axis=-1)

def hilbert_3d_indices(coords_int: np.ndarray, bits: int = 10) -> np.ndarray:
    """Computes 3D Hilbert curve distance for (N, 3) integer coordinates in [0, 2^bits - 1]."""
    X = coords_int.astype(np.uint32).copy()
    n = len(X)
    M = 1 << (bits - 1)
    Q = M
    while Q > 1:
        P = Q - 1
        for i in range(3):
            mask = (X[:, i] & Q) != 0
            X[mask, 0] ^= P
            if i > 0:
                not_mask = ~mask
                t = (X[not_mask, 0] ^ X[not_mask, i]) & P
                X[not_mask, 0] ^= t
                X[not_mask, i] ^= t
        Q >>= 1
    for i in range(1, 3):
        X[:, i] ^= X[:, i - 1]
    t = np.zeros(n, dtype=np.uint32)
    Q = M
    while Q > 1:
        mask = (X[:, 2] & Q) != 0
        t[mask] ^= (Q - 1)
        Q >>= 1
    for i in range(3):
        X[:, i] ^= t
    h_idx = np.zeros(n, dtype=np.uint64)
    for b in range(bits):
        h_idx |= ((X[:, 0].astype(np.uint64) >> b) & 1) << (3 * b + 2)
        h_idx |= ((X[:, 1].astype(np.uint64) >> b) & 1) << (3 * b + 1)
        h_idx |= ((X[:, 2].astype(np.uint64) >> b) & 1) << (3 * b + 0)
    return h_idx

def sort_colors_hilbert(rgb_arr: np.ndarray) -> np.ndarray:
    """Sorts an (N, 3) uint8 RGB array along a 3D Hilbert curve in perceptual Oklab space."""
    oklab = srgb_to_oklab_vec(rgb_arr)
    norm = np.empty_like(oklab)
    norm[:, 0] = np.clip(oklab[:, 0], 0.0, 1.0) * 1023.0
    norm[:, 1] = np.clip((oklab[:, 1] + 0.35) / 0.70, 0.0, 1.0) * 1023.0
    norm[:, 2] = np.clip((oklab[:, 2] + 0.35) / 0.70, 0.0, 1.0) * 1023.0
    coords = np.rint(norm).astype(np.uint32)
    return rgb_arr[np.argsort(hilbert_3d_indices(coords, bits=10))]

def find_max_chroma_srgb(L: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Vectorized binary search for maximum in-gamut sRGB chroma C_max(L, H) in Oklab."""
    cos_h = np.cos(H)
    sin_h = np.sin(H)
    lo = np.zeros_like(L, dtype=np.float64)
    hi = np.full_like(L, 0.40, dtype=np.float64)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        _, ok = oklab_to_srgb_vec(L, mid * cos_h, mid * sin_h)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return lo

def build_preset_photo() -> np.ndarray:
    """Full 16-bit Photo-Centric palette: 0=Black, 1=White + 65534 Cartesian BCC Oklab colors (3D Hilbert)."""
    anchors = np.array([(0, 0, 0), (255, 255, 255)], dtype=np.uint8)

    # Cartesian Body-Centered Cubic (BCC) lattice in (L, a, b) gives uniform perceptual sphere packing
    step = 0.0086
    Ls = np.arange(0.0, 1.0 + step, step)
    as_ = np.arange(-0.32, 0.32 + step, step)
    bs_ = np.arange(-0.32, 0.32 + step, step)
    gL, ga, gb = np.meshgrid(Ls, as_, bs_, indexing="ij")
    grid_a = np.stack([gL.ravel(), ga.ravel(), gb.ravel()], axis=-1)
    grid_b = grid_a + (0.5 * step)
    pts = np.vstack([grid_a, grid_b])

    cand_rgb, in_gamut = oklab_to_srgb_vec(pts[:, 0], pts[:, 1], pts[:, 2])
    valid_rgb = cand_rgb[in_gamut]

    p_exist = (anchors[:, 0].astype(np.uint32) << 16) | (anchors[:, 1].astype(np.uint32) << 8) | anchors[:, 2].astype(np.uint32)
    p_cand = (valid_rgb[:, 0].astype(np.uint32) << 16) | (valid_rgb[:, 1].astype(np.uint32) << 8) | valid_rgb[:, 2].astype(np.uint32)
    unique_p = np.unique(p_cand)
    new_p = unique_p[~np.isin(unique_p, p_exist)]

    needed = 65536 - 2
    if len(new_p) > needed:
        new_p = new_p[np.linspace(0, len(new_p) - 1, needed, dtype=np.int64)]
    extra_rgb = np.stack([(new_p >> 16) & 0xFF, (new_p >> 8) & 0xFF, new_p & 0xFF], axis=-1).astype(np.uint8)
    sorted_extra = sort_colors_hilbert(extra_rgb)

    full = np.zeros((65536, 3), dtype=np.uint8)
    full[:2] = anchors
    full[2 : 2 + len(sorted_extra)] = sorted_extra
    return full

def build_preset_oklch() -> np.ndarray:
    """Default Preset (oklch): B/W + 9 grays + (27x9) Hue-Lightness grid + 16-bit adaptive gamut (L=129, H=60, C=11) 3D Hilbert."""
    # 0..1: Black, White (2)
    pal = [(0, 0, 0), (255, 255, 255)]
    # 2..10: 9 evenly spaced grays (9)
    for g in np.linspace(25, 230, 9, dtype=int):
        pal.append((int(g), int(g), int(g)))

    # 11..253: 27 Hues x 9 Lightness steps (2^3 + 1 = 9) with natural chroma curve = 243 colors
    Ls_9 = np.linspace(0.20, 0.88, 9)
    Cs_9 = [0.04, 0.06, 0.08, 0.11, 0.13, 0.11, 0.09, 0.06, 0.04]
    L_l, a_l, b_l = [], [], []
    for h_i in range(27):
        ang = (2.0 * math.pi * h_i) / 27.0
        for L, C in zip(Ls_9, Cs_9):
            L_l.append(L)
            a_l.append(C * math.cos(ang))
            b_l.append(C * math.sin(ang))
    grid_243, _ = oklab_to_srgb_vec(np.array(L_l), np.array(a_l), np.array(b_l))
    pal.extend(map(tuple, grid_243.tolist()))

    # 254..255: Leave remaining 2 slots of 8-bit prefix as zeros (0, 0, 0)
    first_256 = np.zeros((256, 3), dtype=np.uint8)
    first_256[: len(pal)] = np.array(pal, dtype=np.uint8)

    # 16-bit grid: Lightness = 129 steps (2^7 + 1), Hue = 60 steps (6 deg), C = 11 adaptive steps in [0..C_max(L, H)]
    Ls_129 = np.linspace(0.0, 1.0, 129)
    Hs_60 = np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False)
    gL, gH = np.meshgrid(Ls_129, Hs_60, indexing="ij")
    flat_L = gL.ravel()
    flat_H = gH.ravel()

    c_max = find_max_chroma_srgb(flat_L, flat_H)
    t_steps = np.linspace(0.0, 1.0, 11) ** 1.15  # Slight perceptual bias toward natural mid-tones

    # Broadcast (7740 rays x 11 chroma steps = 85140 in-gamut candidates)
    all_L = np.repeat(flat_L, len(t_steps))
    all_H = np.repeat(flat_H, len(t_steps))
    all_C = (c_max[:, None] * t_steps[None, :]).ravel()

    cand_rgb, _ = oklab_to_srgb_vec(all_L, all_C * np.cos(all_H), all_C * np.sin(all_H))

    # Deduplicate against first_256 and sort along 3D Hilbert curve
    p_exist = (first_256[:, 0].astype(np.uint32) << 16) | (first_256[:, 1].astype(np.uint32) << 8) | first_256[:, 2].astype(np.uint32)
    p_cand = (cand_rgb[:, 0].astype(np.uint32) << 16) | (cand_rgb[:, 1].astype(np.uint32) << 8) | cand_rgb[:, 2].astype(np.uint32)
    unique_p = np.unique(p_cand)
    new_p = unique_p[~np.isin(unique_p, p_exist)][: 65536 - 256]

    extra_rgb = np.stack([(new_p >> 16) & 0xFF, (new_p >> 8) & 0xFF, new_p & 0xFF], axis=-1).astype(np.uint8)
    sorted_extra = sort_colors_hilbert(extra_rgb)

    full = np.zeros((65536, 3), dtype=np.uint8)
    full[:256] = first_256
    full[256 : 256 + len(sorted_extra)] = sorted_extra
    return full

def main() -> None:
    presets = {
        "oklch": ("Default: B/W + 9 grays + (27x9) Hue-Lightness grid + 16-bit adaptive gamut (L=129, H=60) 3D Hilbert", build_preset_oklch),
        "photo": ("Full 16-bit Photo-Centric: 65536 Cartesian BCC Oklab colors sorted by 3D Hilbert", build_preset_photo),
    }

    prog = sys.argv[0]
    if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help"):
        print(f"Usage: {prog} [--preset oklch|photo]\n")
        for k, (desc, _) in presets.items():
            print(f"  --preset {k:<7} : {desc}")
        sys.exit(0)

    chosen = "oklch"
    if len(sys.argv) >= 2:
        if sys.argv[1] == "--preset" and len(sys.argv) >= 3 and sys.argv[2] in presets:
            chosen = sys.argv[2]
        else:
            print(f"Error: unknown option. Use '{prog} -h' for help.")
            sys.exit(1)

    desc, builder = presets[chosen]
    print(f"Generating palette preset '{chosen}': {desc}...")
    pal_rgb = builder()

    # 1. Save compact RGBA8888 binary palette (65536 * 4 = 262144 bytes, little-endian R,G,B,255)
    pal_rgba = np.empty((65536, 4), dtype=np.uint8)
    pal_rgba[:, :3] = pal_rgb
    pal_rgba[:, 3] = 255
    Path("palette16.bin").write_bytes(pal_rgba.tobytes())

    # 2. Save 256x256 visual color map
    preview_img = Image.fromarray(pal_rgb.reshape(256, 256, 3), mode="RGB")
    preview_img.save("palette16_256x256.png")

    # 3. Generate C99 header palette16.h
    u32_view = pal_rgba.view(np.uint32).reshape(-1)
    with open("palette16.h", "w", encoding="utf-8") as f:
        f.write(f"#ifndef OKZ_PALETTE16_H\n#define OKZ_PALETTE16_H\n\n/* Preset: {chosen} */\n#include <stdint.h>\n\n")
        f.write("static const uint32_t OKZ_PALETTE16[65536] = {\n")
        for row in range(4096):
            chunk = u32_view[row * 16 : (row + 1) * 16]
            line = ", ".join(f"0x{val:08X}u" for val in chunk)
            f.write(f"    {line},\n")
        f.write("};\n\n#endif // OKZ_PALETTE16_H\n")

    print(f"Generated files (preset: {chosen}):")
    print("  1. palette16.bin         (262144 bytes — raw RGBA8888 array for mmap/fread in C)")
    print("  2. palette16.h           (C99 header with const uint32_t OKZ_PALETTE16[65536])")
    print("  3. palette16_256x256.png (visual map of all 65536 colors ordered by index)")

if __name__ == "__main__":
    main()
