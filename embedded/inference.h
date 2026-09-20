#pragma once
#include <stdint.h>
namespace edge {
// Accepts twelve already standardized and quantized features.
int predict(const int8_t features[12]);
}
