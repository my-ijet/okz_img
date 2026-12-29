#ifndef OKZ_DECODER_H
#define OKZ_DECODER_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <zstd.h>

#include "palette16.h" /* static const uint32_t OKZ_PALETTE16[65536] in 0xAABBGGRR format */

#ifdef __cplusplus
extern "C" {
#endif

#define OKZ_MAGIC 0x5A 

typedef struct {
    uint32_t *pixels;        /* Decoded RGBA8888 array (0xAABBGGRR little-endian), free via okz_free() */
    uint32_t  width;
    uint32_t  height;
    uint8_t   bpp;           /* 1, 2, 4, 8, or 16 */
    uint8_t   channels;      /* 1, 2, 3, or 4 */
    uint8_t   is_indexed;
    uint8_t   has_local_pal; /* 1 = embedded local palette, 0 = fixed OKZ_PALETTE16 */
} okz_image_t;

static inline void okz_free(okz_image_t *img) {
    if (img && img->pixels) {
        free(img->pixels);
        img->pixels = NULL;
    }
}

/* Fast metadata and dimensions lookup without decompressing (for GPU staging buffer allocation) */
static inline int okz_get_info(const void *data, size_t size, okz_image_t *out) {
    if (!data || !out || size < 5) return -1;
    memset(out, 0, sizeof(*out));

    const uint8_t *buf = (const uint8_t *)data;
    if (buf[0] != OKZ_MAGIC) return -2;

    uint8_t flags = buf[1];
    uint16_t width = (uint16_t)buf[2] | ((uint16_t)buf[3] << 8);
    if (width == 0) return -3;

    static const uint8_t CODE_TO_BPP[8] = {1, 2, 4, 8, 16, 0, 0, 0};
    static const uint8_t CODE_TO_CH[4]  = {1, 2, 3, 4};

    uint8_t bpp           = CODE_TO_BPP[flags & 0x07];
    uint8_t channels      = CODE_TO_CH[(flags >> 3) & 0x03];
    uint8_t is_indexed    = (flags >> 5) & 0x01;
    uint8_t has_local_pal = (flags >> 6) & 0x01;
    if (bpp == 0) return -4;

    unsigned long long raw_size = ZSTD_getFrameContentSize(buf + 4, size - 4);
    if (raw_size == ZSTD_CONTENTSIZE_ERROR || raw_size == ZSTD_CONTENTSIZE_UNKNOWN) return -5;

    size_t stream_bytes = (size_t)raw_size;
    if (is_indexed && has_local_pal) {
        if (bpp > 8) return -8;
        size_t pal_bytes = (size_t)(1u << bpp) * channels;
        if (stream_bytes <= pal_bytes) return -9;
        stream_bytes -= pal_bytes;
    }

    uint32_t bytes_per_elem = (bpp == 16) ? 2u : 1u;
    uint32_t divisor = is_indexed ? bytes_per_elem : (bytes_per_elem * channels);
    uint32_t total_pixels = (uint32_t)((stream_bytes / divisor / width) * width);
    uint32_t height = total_pixels / width;
    if (height == 0) return -10;

    out->width = width; out->height = height; out->bpp = bpp;
    out->channels = channels; out->is_indexed = is_indexed; out->has_local_pal = has_local_pal;
    return 0;
}

/* Decode .okz from memory buffer directly into RGBA8888. Returns 0 on success, < 0 on error. */
static inline int okz_decode_into_buffer(
    const void *data,
    size_t size,
    uint32_t *dst_pixels,
    size_t dst_capacity_bytes,
    okz_image_t *out
) {
    if (!data || !out || size < 5) return -1;
    memset(out, 0, sizeof(*out));

    const uint8_t *buf = (const uint8_t *)data;
    if (buf[0] != OKZ_MAGIC) return -2; /* Invalid signature */

    uint8_t flags = buf[1];
    uint16_t width = (uint16_t)buf[2] | ((uint16_t)buf[3] << 8);
    if (width == 0) return -3;

    static const uint8_t CODE_TO_BPP[8] = {1, 2, 4, 8, 16, 0, 0, 0};
    static const uint8_t CODE_TO_CH[4]  = {1, 2, 3, 4};

    uint8_t bpp           = CODE_TO_BPP[flags & 0x07];
    uint8_t channels      = CODE_TO_CH[(flags >> 3) & 0x03];
    uint8_t is_indexed    = (flags >> 5) & 0x01;
    uint8_t has_local_pal = (flags >> 6) & 0x01;
    if (bpp == 0) return -4;

    const void *zstd_src = buf + 4;
    size_t zstd_src_size = size - 4;

    unsigned long long raw_size = ZSTD_getFrameContentSize(zstd_src, zstd_src_size);
    if (raw_size == ZSTD_CONTENTSIZE_ERROR || raw_size == ZSTD_CONTENTSIZE_UNKNOWN) {
        return -5;
    }

    uint8_t *raw = (uint8_t *)malloc((size_t)raw_size);
    if (!raw) return -6;

    size_t decompressed = ZSTD_decompress(raw, (size_t)raw_size, zstd_src, zstd_src_size);
    if (ZSTD_isError(decompressed) || decompressed != (size_t)raw_size) {
        free(raw);
        return -7;
    }

    if (is_indexed) {
        uint32_t local_pal_rgba[256];
        const uint32_t *active_pal = OKZ_PALETTE16;
        const uint8_t *stream_data = raw;
        size_t stream_bytes = (size_t)raw_size;

        if (has_local_pal) {
            if (bpp > 8) { free(raw); return -8; }
            uint32_t pal_entries = 1u << bpp;
            size_t pal_bytes = (size_t)pal_entries * channels;
            if (stream_bytes <= pal_bytes) { free(raw); return -9; }

            for (uint32_t i = 0; i < pal_entries; i++) {
                const uint8_t *p = raw + (size_t)i * channels;
                uint32_t r = p[0];
                uint32_t g = (channels >= 2) ? p[1] : r;
                uint32_t b = (channels >= 3) ? p[2] : (channels == 1 ? r : 0u);
                uint32_t a = (channels == 4) ? p[3] : 0xFFu;
                local_pal_rgba[i] = (a << 24) | (b << 16) | (g << 8) | r;
            }
            active_pal = local_pal_rgba;
            stream_data += pal_bytes;
            stream_bytes -= pal_bytes;
        }

        uint32_t bytes_per_elem = (bpp == 16) ? 2u : 1u;
        uint32_t total_pixels = (uint32_t)((stream_bytes / bytes_per_elem / width) * width);
        uint32_t height = total_pixels / width;
        if (height == 0) { free(raw); return -10; }

        size_t needed_bytes = (size_t)total_pixels * sizeof(uint32_t);
        if (dst_pixels && dst_capacity_bytes < needed_bytes) { free(raw); return -12; }
        uint32_t *dst = dst_pixels ? dst_pixels : (uint32_t *)malloc(needed_bytes);
        if (!dst) { free(raw); return -11; }

        if (bpp == 16) {
            const uint16_t *idx16 = (const uint16_t *)stream_data;
            for (uint32_t i = 0; i < total_pixels; i++) {
                dst[i] = active_pal[idx16[i]];
            }
        } else {
            uint8_t mask = (uint8_t)((1u << bpp) - 1u);
            for (uint32_t i = 0; i < total_pixels; i++) {
                dst[i] = active_pal[stream_data[i] & mask];
            }
        }

        free(raw);
        out->pixels        = dst;
        out->width         = width;
        out->height        = height;
        out->bpp           = bpp;
        out->channels      = channels;
        out->is_indexed    = 1;
        out->has_local_pal = has_local_pal;
        return 0;
    } else {
        /* Planar mode (RRR...GGG...BBB...[AAA...]), bpp == 8 */
        uint32_t bytes_per_elem = (bpp == 16) ? 2u : 1u;
        uint32_t total_pixels = (uint32_t)((raw_size / (bytes_per_elem * channels) / width) * width);
        uint32_t height = total_pixels / width;
        if (height == 0) { free(raw); return -10; }

        size_t needed_bytes = (size_t)total_pixels * sizeof(uint32_t);
        if (dst_pixels && dst_capacity_bytes < needed_bytes) { free(raw); return -12; }
        uint32_t *dst = dst_pixels ? dst_pixels : (uint32_t *)malloc(needed_bytes);
        if (!dst) { free(raw); return -11; }

        const uint8_t *ch_r = raw;
        const uint8_t *ch_g = (channels >= 2) ? (raw + total_pixels)     : ch_r;
        const uint8_t *ch_b = (channels >= 3) ? (raw + total_pixels * 2) : ch_r;
        const uint8_t *ch_a = (channels == 4) ? (raw + total_pixels * 3) : NULL;

        for (uint32_t i = 0; i < total_pixels; i++) {
            uint32_t r = ch_r[i];
            uint32_t g = (channels == 1) ? r : ch_g[i];
            uint32_t b = (channels == 1) ? r : ((channels >= 3) ? ch_b[i] : 0u);
            uint32_t a = ch_a ? ch_a[i] : 0xFFu;
            dst[i] = (a << 24) | (b << 16) | (g << 8) | r;
        }

        free(raw);
        out->pixels        = dst;
        out->width         = width;
        out->height        = height;
        out->bpp           = bpp;
        out->channels      = channels;
        out->is_indexed    = 0;
        out->has_local_pal = 0;
        return 0;
    }
}

static inline int okz_decode_memory(const void *data, size_t size, okz_image_t *out) {
    return okz_decode_into_buffer(data, size, NULL, 0, out);
}

/* Helper function to load and decode directly from disk */
static inline int okz_load_file(const char *path, okz_image_t *out) {
    FILE *f = fopen(path, "rb");
    if (!f) return -10;

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize <= 0) { fclose(f); return -11; }

    void *buf = malloc((size_t)fsize);
    if (!buf) { fclose(f); return -12; }

    size_t read_bytes = fread(buf, 1, (size_t)fsize, f);
    fclose(f);
    if (read_bytes != (size_t)fsize) { free(buf); return -13; }

    int res = okz_decode_memory(buf, (size_t)fsize, out);
    free(buf);
    return res;
}

#ifdef __cplusplus
}
#endif

#endif /* OKZ_DECODER_H */
