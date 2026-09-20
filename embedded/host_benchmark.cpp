#include "inference.h"
#include "test_vectors.h"
#include <chrono>
#include <cstdio>
int main() {
  volatile int sink=0;
  constexpr int repeats=100000;
  auto start=std::chrono::steady_clock::now();
  for (int r=0;r<repeats;++r)
    for (int i=0;i<edge_vectors::COUNT;++i)
      sink += edge::predict(edge_vectors::X[i]);
  auto end=std::chrono::steady_clock::now();
  double ns=std::chrono::duration<double,std::nano>(end-start).count()/(repeats*edge_vectors::COUNT);
  std::printf("%.9f %d\n",ns,sink);
}
