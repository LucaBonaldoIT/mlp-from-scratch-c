#ifndef MLP_H
#define MLP_H

#define HIDDEN_LAYERS_NUM 1

#include <stdlib.h>

struct NEURON {
    float net;
    float f_net;
    float f_first_net;
    float delta;
} typedef Neuron;

float*** make_weights(uint8_t layers, uint16_t* layer_sizes, uint8_t rand_init);

Neuron** make_neurons(uint8_t layers, uint16_t* layer_sizes);

void forward_pass(Neuron** neurons, float* x, float*** weights, uint8_t layers, uint16_t* layer_sizes);
void backprop(Neuron** neurons, float* y, float*** weights, float*** grads, uint8_t layers, uint16_t* layer_sizes);
void update_weights(float*** weights, float*** grads, uint8_t layers, uint16_t* layer_sizes, float learning_rate);
float loss(float* y, Neuron* y_pred, uint16_t size);
#endif /* MLP_H */
