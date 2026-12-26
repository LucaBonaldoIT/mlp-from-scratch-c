#include "mlp.h"

float uniform_01() {
    return ((float)rand() + 1.0) / ((float)RAND_MAX + 2.0);
}

float rand_normal(float mean, float stddev) {
    float u1 = uniform_01();
    float u2 = uniform_01();
    float z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    return mean + stddev * z0;
}

float relu(float x) {
    if (x < 0) {
        return 0;
    }
    return x;
}

float relu_dx(float x) {
    if (x < 0) {
        return 0;
    }
    return 1;
}

float leaky_relu(float x) {
    if (x < 0) {
        return x * 0.01f;
    }
    return x;
}

float leaky_relu_dx(float x) {
    if (x < 0) {
        return 0.01f;
    }
    return 1;
}

float activate(float x) {
    return leaky_relu(x);
}

float activate_dx(float x) {
    return leaky_relu_dx(x);
}

float loss(float* y, Neuron* y_pred, uint16_t size) {
    
    float square_sum = 0;

    for (int i = 0; i < size; i++) {
        float diff = y[i] - y_pred[i].f_net;
        square_sum = square_sum + diff * diff;
    }

    return 0.5 * square_sum;
}

float loss_dx(float* y, Neuron* y_pred, uint16_t size, uint16_t component) {
    return y[component] - y_pred[component].f_net;
}

Neuron** make_neurons(uint8_t layers, uint16_t* layer_sizes) {
    Neuron** l = malloc(sizeof(Neuron*) * layers);

    for (int i = 0; i < layers; i++) {
        uint16_t layer_size = *(layer_sizes + i);

        *(l + i) = malloc(sizeof(Neuron) * layer_size);

        for (int j = 0; j < layer_size; j++) {
            *(*(l + i) + j) = (Neuron){.0, .0, .0, .0};
        }
    }

    return l;
}

void save_weights(float*** weights, const char* path, uint8_t layers, uint16_t* layer_sizes) {
    FILE* write_ptr = fopen(path, "wb");

    for (int l = 0; l < layers - 1; l++) {
        uint16_t current_layer_size = *(layer_sizes + l);
        uint16_t next_layer_size = *(layer_sizes + l + 1);
        for (int n = 0; n <= current_layer_size; n++) {
            fwrite(weights[l][n], sizeof(float), next_layer_size, write_ptr);
        }
    }

    fclose(write_ptr);
}

float*** load_weights(const char* path, uint8_t layers, uint16_t* layer_sizes) {
    float*** weights = make_weights(layers, layer_sizes, NN_WI_ZERO);
    FILE* read_ptr = fopen(path, "rb");

    for (int l = 0; l < layers - 1; l++) {
        uint16_t current_layer_size = *(layer_sizes + l);
        uint16_t next_layer_size = *(layer_sizes + l + 1);
        for (int n = 0; n <= current_layer_size; n++) {
            fread(weights[l][n], sizeof(float), next_layer_size, read_ptr);
        }
    }

    fclose(read_ptr);

    return weights;
}

float*** make_weights(uint8_t layers, uint16_t* layer_sizes, WeightInit init_type) {
    
    float*** l = malloc(sizeof(float**) * (layers - 1));

    for (int i = 0; i < layers - 1; i++) {

        uint16_t layer_size = *(layer_sizes + i) + 1;
        uint16_t next_layer_size = *(layer_sizes + i + 1);

        float** w = malloc(sizeof(float**) * layer_size);

        for (int j = 0; j < layer_size; j++) {
            *(w + j) = malloc(sizeof(float) * next_layer_size);

            for (int l = 0; l < next_layer_size; l++) {
                if (init_type == NN_WI_RAND) {
                    *(*(w + j) + l) = ((double)rand() - RAND_MAX/2.0) / RAND_MAX;
                }
                else if (init_type == NN_WI_ZERO) {
                    *(*(w + j) + l) = 0.0;
                }
                else if (init_type == NN_WI_HE) {
                    *(*(w + j) + l) = rand_normal(0.0, sqrt(2.0 / (*(layer_sizes + i))));
                }
            }

        }

        *(l + i) = w;
    }

    return l;
}

void forward_pass(Neuron** neurons, float* x, float*** weights, uint8_t layers, uint16_t* layer_sizes) {

    for (int n = 0; n < *layer_sizes; n++) {
        neurons[0][n].net = x[n];
        neurons[0][n].f_net = x[n];
    }

    for (int i = 1; i < layers; i++) {
        for (int n = 0; n < *(layer_sizes + i); n++) {
            float net = 0.0;

            uint16_t previous_layer_size = *(layer_sizes + i - 1);

            for (int m = 0; m < previous_layer_size; m++) {
                net = net + neurons[i - 1][m].f_net * weights[i - 1][m][n];
            }

            net = net + weights[i - 1][previous_layer_size][n]; // bias

            neurons[i][n].net = net;
            neurons[i][n].f_net = activate(net);
            neurons[i][n].f_first_net = activate_dx(net);
        }
    }

    for (int i = 0; i < *(layer_sizes + layers - 1); i++) {
        neurons[layers - 1][i].f_net = neurons[layers - 1][i].net;
        neurons[layers - 1][i].f_first_net = 1;
    }
}

void backprop(Neuron** neurons, float* y, float*** weights, float*** grads, uint8_t layers, uint16_t* layer_sizes) {
    
    for (int n = 0; n < *(layer_sizes + layers - 1); n++) {
        neurons[layers - 1][n].delta = loss_dx(y, neurons[layers - 1], *(layer_sizes + layers - 1), n);
    }
    
    for (int l = layers - 2; l > 0; l--) {
        u_int16_t layer_size = *(layer_sizes + l);
        u_int16_t previous_layer_size = *(layer_sizes + l + 1);

        for (int n = 0; n < layer_size; n++) {
            float local_error = 0.0f;

            for (int m = 0; m < previous_layer_size; m++) {
                local_error = local_error + weights[l][n][m] * neurons[l + 1][m].delta;
            }

            neurons[l][n].delta = local_error * neurons[l][n].f_first_net;
        }
    }

    for (int l = 0; l < layers - 1; l++) {
        uint16_t current_layer_size = *(layer_sizes + l);
        uint16_t next_layer_size = *(layer_sizes + l + 1);
        for (int n = 0; n < current_layer_size; n++) {
            for (int m = 0; m < next_layer_size; m++) {
                // weights[l][n][m] = weights[l][n][m] + learning_rate * neurons[l + 1][m].delta * neurons[l][n].f_net;
                grads[l][n][m] = grads[l][n][m] + neurons[l + 1][m].delta * neurons[l][n].f_net;
            }
        }
        for (int m = 0; m < next_layer_size; m++) {
            // weights[l][current_layer_size][m] = weights[l][current_layer_size][m] + learning_rate * neurons[l + 1][m].delta;
            grads[l][current_layer_size][m] = grads[l][current_layer_size][m] + neurons[l + 1][m].delta;
        }
    }
}

void update_weights(float*** weights, float*** grads, uint8_t layers, uint16_t* layer_sizes, float learning_rate) {
    for (int l = 0; l < layers - 1; l++) {
        uint16_t current_layer_size = *(layer_sizes + l);
        uint16_t next_layer_size = *(layer_sizes + l + 1);
        for (int n = 0; n < current_layer_size; n++) {
            for (int m = 0; m < next_layer_size; m++) {
                weights[l][n][m] = weights[l][n][m] + learning_rate * grads[l][n][m];
                grads[l][n][m] = 0.0;
            }
        }
        for (int m = 0; m < next_layer_size; m++) {
            weights[l][current_layer_size][m] = weights[l][current_layer_size][m] + learning_rate * grads[l][current_layer_size][m];
            grads[l][current_layer_size][m] = 0.0;
        }
    }
}
