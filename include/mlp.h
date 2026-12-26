#ifndef MLP_H
#define MLP_H

#define HIDDEN_LAYERS_NUM 1

#include <stdlib.h>
#include <math.h>
#include <stdio.h>

enum WEIGHT_INIT {
    NN_WI_ZERO = 0,
    NN_WI_RAND = 1,
    NN_WI_HE = 2
} typedef WeightInit;

struct NEURON {
    float net;
    float f_net;
    float f_first_net;
    float delta;
} typedef Neuron;

float*** make_weights(uint8_t layers, uint16_t* layer_sizes, WeightInit init_type);

Neuron** make_neurons(uint8_t layers, uint16_t* layer_sizes);

void forward_pass(Neuron** neurons, float* x, float*** weights, uint8_t layers, uint16_t* layer_sizes);
void backprop(Neuron** neurons, float* y, float*** weights, float*** grads, uint8_t layers, uint16_t* layer_sizes);
void update_weights(float*** weights, float*** grads, uint8_t layers, uint16_t* layer_sizes, float learning_rate);
float loss(float* y, Neuron* y_pred, uint16_t size);

void save_weights(float*** weights, const char* path, uint8_t layers, uint16_t* layer_sizes);

float*** load_weights(const char* path, uint8_t layers, uint16_t* layer_sizes);

#endif /* MLP_H */
