# mlp-from-scratch-c

A learning project: a multilayer perceptron written from scratch in C, no external libraries beyond libc and libm.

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
