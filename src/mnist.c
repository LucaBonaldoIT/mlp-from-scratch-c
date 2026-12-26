#include "mnist.h"

#include <stdio.h>
#include <stdlib.h>

// HUMAN DISCLAIMER: this loader was written by an LLM as reading IDX files
//                   is not just what I wanted to train myself in

// Read a 4-byte big-endian integer.
static int read_u32_be(FILE* f, uint32_t* out) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) return 0;
    *out = ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | b[3];
    return 1;
}

// Returns count images, each a float[rows*cols] in [0, 1]. NULL on error.
float** load_images(const char* path, uint32_t* count, uint32_t* size) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }

    uint32_t magic, n, rows, cols;
    if (!read_u32_be(f, &magic) || magic != 2051 ||
        !read_u32_be(f, &n) || !read_u32_be(f, &rows) || !read_u32_be(f, &cols)) {
        fprintf(stderr, "%s: not an IDX image file\n", path);
        fclose(f);
        return NULL;
    }

    uint32_t pixels = rows * cols;
    unsigned char* buf = malloc(pixels);
    float** images = malloc(sizeof(float*) * n);

    for (uint32_t i = 0; i < n; i++) {
        if (fread(buf, 1, pixels, f) != pixels) {
            fprintf(stderr, "%s: truncated at image %u\n", path, i);
            exit(1);
        }
        images[i] = malloc(sizeof(float) * pixels);
        for (uint32_t p = 0; p < pixels; p++) {
            images[i][p] = buf[p] / 255.0f;
        }
    }

    free(buf);
    fclose(f);
    *count = n;
    *size = pixels;
    return images;
}

// Returns count one-hot targets, each a float[10]. NULL on error.
float** load_labels(const char* path, uint32_t* count) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }

    uint32_t magic, n;
    if (!read_u32_be(f, &magic) || magic != 2049 || !read_u32_be(f, &n)) {
        fprintf(stderr, "%s: not an IDX label file\n", path);
        fclose(f);
        return NULL;
    }

    float** labels = malloc(sizeof(float*) * n);

    for (uint32_t i = 0; i < n; i++) {
        int digit = fgetc(f);
        if (digit == EOF) {
            fprintf(stderr, "%s: truncated at label %u\n", path, i);
            exit(1);
        }
        labels[i] = calloc(10, sizeof(float));   // all zeros
        labels[i][digit] = 1.0f;                 // one-hot
    }

    fclose(f);
    *count = n;
    return labels;
}
