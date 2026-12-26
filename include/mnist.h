#ifndef MNIST_H
#define MNIST_H

#include <stdint.h>

// Loads an IDX image file (e.g. data/train-images-idx3-ubyte).
// Returns count images, each a float[size] with pixels scaled to [0, 1].
// Returns NULL on error.
float** load_images(const char* path, uint32_t* count, uint32_t* size);

// Loads an IDX label file (e.g. data/train-labels-idx1-ubyte).
// Returns count one-hot targets, each a float[10].
// Returns NULL on error.
float** load_labels(const char* path, uint32_t* count);

#endif /* MNIST_H */
