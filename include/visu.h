/* A inclure APRES perceptron.h */
#ifndef VISU_H
#define VISU_H

#include "dataset.h"
#include "perceptron.h"

void visu_activer(void);
void visu_image(Reseau *n, float *x, int epoque, int exemple, int total, float acc);
void visu_fin(Reseau *n, Dataset *d, float acc);
#endif