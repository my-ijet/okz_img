#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "okz.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int save_ppm(const char *path, const okz_image_t *img) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    fprintf(f, "P6\n%u %u\n255\n", img->width, img->height);

    uint8_t *rgb_row = (uint8_t *)malloc((size_t)img->width * 3);
    if (!rgb_row) {
        fclose(f);
        return -2;
    }

    for (uint32_t y = 0; y < img->height; y++) {
        const uint32_t *src = img->pixels + (size_t)y * img->width;
        for (uint32_t x = 0; x < img->width; x++) {
            uint32_t px = src[x];
            rgb_row[x * 3 + 0] = (uint8_t)(px & 0xFFu);         /* R */
            rgb_row[x * 3 + 1] = (uint8_t)((px >> 8) & 0xFFu);  /* G */
            rgb_row[x * 3 + 2] = (uint8_t)((px >> 16) & 0xFFu); /* B */
        }
        fwrite(rgb_row, 1, (size_t)img->width * 3, f);
    }

    free(rgb_row);
    fclose(f);
    return 0;
}

static void make_ppm_filename(const char *in_path, char *out_buf, size_t buf_size) {
    const char *slash = strrchr(in_path, '/');
    const char *base = slash ? (slash + 1) : in_path;
    const char *dot = strrchr(base, '.');
    size_t stem_len = (dot && dot != base) ? (size_t)(dot - base) : strlen(base);

    if (stem_len + 5 > buf_size) {
        stem_len = (buf_size > 5) ? (buf_size - 5) : 0;
    }
    memcpy(out_buf, base, stem_len);
    memcpy(out_buf + stem_len, ".ppm", 5);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.okz> [output.ppm]\n", argv[0]);
        return 1;
    }

    const char *in_path = argv[1];
    char auto_out_path[512];
    const char *out_path = (argc >= 3) ? argv[2] : auto_out_path;
    if (argc < 3) {
        make_ppm_filename(in_path, auto_out_path, sizeof(auto_out_path));
    }

    okz_image_t img;
    double t0 = now_ms();
    int err = okz_load_file(in_path, &img);
    double elapsed = now_ms() - t0;

    if (err != 0) {
        fprintf(stderr, "Failed to decode '%s': error code %d\n", in_path, err);
        return 1;
    }

    printf("Decoded '%s' in %.3f ms (%ux%u, %u-bit, indexed=%u)\n",
           in_path, elapsed, img.width, img.height, img.bpp, img.is_indexed);

    if (save_ppm(out_path, &img) != 0) {
        fprintf(stderr, "Failed to write '%s'\n", out_path);
        okz_free(&img);
        return 1;
    }

    printf("Saved to '%s'.\n", out_path);
    okz_free(&img);
    return 0;
}
