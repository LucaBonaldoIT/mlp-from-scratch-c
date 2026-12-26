#include <stdio.h>
#include <time.h>
#include <math.h>

#include "mlp.h"

#define TRAINING_SET_SIZE 100000
#define BATCH_SIZE 10

float* my_fun(float x, float y, float z) {
    float* result = malloc(sizeof(float) * 2);
    result[0] = (log(x) * log(y) + 2 * z);
    result[1] = (x * y + 6 * log(z));
    return result;
}

int main(void) {

    srand(time(NULL));

    float** input = malloc(sizeof(float*) * TRAINING_SET_SIZE);
    float** y = malloc(sizeof(float*) * TRAINING_SET_SIZE);

    for (int i = 0; i < TRAINING_SET_SIZE; i++) {

        float a0 = rand() / (float)RAND_MAX + 1;
        float a1 = rand() / (float)RAND_MAX + 1;
        float a2 = rand() / (float)RAND_MAX + 1;
        input[i] = malloc(sizeof(float) * 3);
        input[i][0] = a0;
        input[i][1] = a1;
        input[i][2] = a2;
        y[i] = my_fun(a0, a1, a2);
    }

    uint16_t layers = 4;
    uint16_t sizes[] = {3, 128, 128, 2};

    float*** weights = make_weights(layers, sizes, 1);
    float*** grads = make_weights(layers, sizes, 0);

    Neuron** net = make_neurons(layers, sizes);

    for (int epoch = 0; epoch < 50; epoch++) {
        float total_loss = 0;
        for (int pattern = 0; pattern < TRAINING_SET_SIZE; pattern++) {
            forward_pass(net, input[pattern], weights, layers, sizes);
            backprop(net, y[pattern], weights, grads, layers, sizes);
            if (pattern > 0 && pattern % BATCH_SIZE == 0) {
                update_weights(weights, grads, layers, sizes, 0.003 / BATCH_SIZE);
            }
            total_loss = total_loss + loss(y[pattern], net[layers - 1], sizes[layers - 1]);
        }
        printf("Epoch {%d} Loss {%f}\n", epoch + 1, total_loss);
    }

    return 0;
}
