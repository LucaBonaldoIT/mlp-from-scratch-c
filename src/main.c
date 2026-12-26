#include <stdio.h>
#include <time.h>
#include <math.h>

#include "mlp.h"
#include "mnist.h"

#define EPOCHS 5
#define BATCH_SIZE 100
#define TRAIN 0

uint16_t sizes[] = {784, 128, 128, 64, 10};

uint16_t layers = 5;

float*** train(Neuron** net) {

    uint32_t n, pixels, n_labels;
    float** input = load_images("data/train-images-idx3-ubyte", &n, &pixels);
    float** y     = load_labels("data/train-labels-idx1-ubyte", &n_labels);

    uint32_t n_test, pixels_test, n_labels_test;
    float** input_test = load_images("data/t10k-images-idx3-ubyte", &n_test, &pixels_test);
    float** y_test     = load_labels("data/t10k-labels-idx1-ubyte", &n_labels_test);


    float*** weights = make_weights(layers, sizes, NN_WI_HE);
    float*** grads = make_weights(layers, sizes, NN_WI_ZERO);

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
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

    return weights;
}

int main(void) {

    srand(time(NULL));

    Neuron** net = make_neurons(layers, sizes);

    const char* weights_path = "data/weights.bin";

    float*** weights;

    if (TRAIN) {
        weights = train(net);
        save_weights(weights, weights_path, layers, sizes);
    }
    else {
        weights = load_weights(weights_path, layers, sizes);

        uint32_t n_test, pixels_test, n_labels_test;
        float** input_test = load_images("data/t10k-images-idx3-ubyte", &n_test, &pixels_test);
        float** y_test     = load_labels("data/t10k-labels-idx1-ubyte", &n_labels_test);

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

    // TODO: use the neural network :)

    return 0;
}
