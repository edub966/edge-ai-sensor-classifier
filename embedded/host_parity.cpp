#include "inference.h"
#include "test_vectors.h"
#include <cstdio>
int main() {
  for (int i = 0; i < edge_vectors::COUNT; ++i)
    std::printf("%d\n", edge::predict(edge_vectors::X[i]));
  return 0;
}
