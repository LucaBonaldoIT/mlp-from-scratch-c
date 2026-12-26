#include <stdio.h>
#include <time.h>
#include <math.h>

#include "mlp.h"
#include "mnist.h"

#define TRAINING_SET_SIZE 100000
#define BATCH_SIZE 100

float* my_fun(float x, float y, float z) {
    float* result = malloc(sizeof(float) * 2);
    result[0] = (log(x) * log(y) + 2 * z);
    result[1] = (x * y + 6 * log(z));
    return result;
}

int main(void) {

    srand(time(NULL));

    uint32_t n, pixels, n_labels;
    float** input = load_images("data/train-images-idx3-ubyte", &n, &pixels);
    float** y     = load_labels("data/train-labels-idx1-ubyte", &n_labels);

    uint32_t n_test, pixels_test, n_labels_test;
    float** input_test = load_images("data/t10k-images-idx3-ubyte", &n_test, &pixels_test);
    float** y_test     = load_labels("data/t10k-labels-idx1-ubyte", &n_labels_test);


    uint16_t sizes[] = {784, 128, 128, 64, 10};

    // float** input = malloc(sizeof(float*) * TRAINING_SET_SIZE);
    // float** y = malloc(sizeof(float*) * TRAINING_SET_SIZE);

    /*for (int i = 0; i < TRAINING_SET_SIZE; i++)
    {

        float a0 = rand() / (float)RAND_MAX + 1;
        float a1 = rand() / (float)RAND_MAX + 1;
        float a2 = rand() / (float)RAND_MAX + 1;
        input[i] = malloc(sizeof(float) * 3);
        input[i][0] = a0;
        input[i][1] = a1;
        input[i][2] = a2;
        y[i] = my_fun(a0, a1, a2);
    }*/

    uint16_t layers = 5;
    //uint16_t sizes[] = {3, 128, 128, 2};

    float*** weights = make_weights(layers, sizes, NN_WI_HE);
    float*** grads = make_weights(layers, sizes, NN_WI_ZERO);

    Neuron** net = make_neurons(layers, sizes);

    for (int epoch = 0; epoch < 50; epoch++) {
        float total_loss = 0;
        int correct = 0;
        for (int pattern = 0; pattern < n; pattern++) {
            forward_pass(net, input[pattern], weights, layers, sizes);
            backprop(net, y[pattern], weights, grads, layers, sizes);
            

            if (pattern > 0 && pattern % BATCH_SIZE == 0) {
                update_weights(weights, grads, layers, sizes, 0.05 / BATCH_SIZE);
            }

            int num = -1;
            float max = -1;

            for (int i = 0; i < 10; i++) {
                float y_i = net[layers - 1][i].f_net;

                if (y_i > max) {
                    num = i;
                    max = y_i;
                }
            }

            for (int i = 0; i < 10; i++) {
                if (y[pattern][i] && i == num) {
                    correct = correct + 1;
                    break;
                }
            }

            total_loss = total_loss + loss(y[pattern], net[layers - 1], sizes[layers - 1]);
        }

        if (epoch > 0 && epoch % 10 == 0) {
            float test_loss = 0;
            float test_correct = 0;

            for (int test_pattern = 0; test_pattern < n_test; test_pattern++) {
                forward_pass(net, input_test[test_pattern], weights, layers, sizes);

                int num = -1;
                float max = -1;

                for (int i = 0; i < 10; i++) {
                    float y_i = net[layers - 1][i].f_net;

                    if (y_i > max) {
                        num = i;
                        max = y_i;
                    }
                }

                for (int i = 0; i < 10; i++) {
                    if (y_test[test_pattern][i] && i == num) {
                        test_correct = test_correct + 1;
                        break;
                    }
                }

                test_loss = test_loss + loss(y_test[test_pattern], net[layers - 1], sizes[layers - 1]);
            }
            printf("Test Loss {%f} Test Accuracy {%f}\n", test_loss / n_test, (float)test_correct/n_test);
        }

        printf("Epoch {%d} Loss {%f} Accuracy {%f}\n", epoch + 1, total_loss / n, (float)correct/n);
    }

    return 0;
}
