#include "inference.h"
#include "model_quantized.h"
#include <stdint.h>
namespace edge {
int predict(const int8_t features[12]) {
  int winner = 0;
  float best = 0;
  for (int k = 0; k < edge_model::CLASSES; ++k) {
    int32_t acc = edge_model::BIASES[k];
    for (int j = 0; j < edge_model::INPUTS; ++j)
      acc += static_cast<int32_t>(features[j]) * edge_model::WEIGHTS[k][j];
    // Per-class weight scales differ, so compare rescaled logits.
    const float score = static_cast<float>(acc) * edge_model::WEIGHT_SCALES[k];
    if (k == 0 || score > best) { best = score; winner = k; }
  }
  return winner;
}
}
