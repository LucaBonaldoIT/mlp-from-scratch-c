# mlp-from-scratch-c

A learning project: a multilayer perceptron written from scratch in C, no external libraries beyond libc and libm.

The code is fully written by a human, if something is not then is specified by a "HUMAN DISCLAIMER"

## Layout

```
include/   public headers
src/       implementation and the main program
tests/     test programs
data/      datasets (not committed)
```

## Build

```sh
make          # builds ./build/mlp
make run      # builds and runs it
make test     # builds and runs the tests
make clean
```

## Data

```sh
./scripts/get_mnist.sh   # downloads MNIST into data/ (checksums verified)
```

Gives `train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte` and `t10k-labels-idx1-ubyte`: 60000 training and 10000 test images of handwritten digits, 28x28 grayscale, in IDX format.
