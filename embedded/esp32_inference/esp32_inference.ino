#include <Arduino.h>
#include "../inference.cpp" // Arduino builds sketch-folder sources only; include the shared implementation.
#include "../test_vectors.h"
const char* names[] = {"WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"};
void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("UCI HAR prerecorded held-out window replay; no live sensor input");
  constexpr int repetitions = 1000;
  volatile int sink = 0;
  uint32_t minimum = UINT32_MAX, maximum = 0;
  uint64_t sum = 0;
  for (int i = 0; i < edge_vectors::COUNT; ++i) {
    int prediction = edge::predict(edge_vectors::X[i]);
    Serial.printf("window %u: predicted=%s expected=%s\n", edge_vectors::ORIGINAL_INDEX[i], names[prediction], names[edge_vectors::EXPECTED[i]]);
    for (int r = 0; r < repetitions; ++r) {
      const uint32_t start = micros();
      sink += edge::predict(edge_vectors::X[i]);
      const uint32_t elapsed = micros() - start;
      sum += elapsed;
      if (elapsed < minimum) minimum = elapsed;
      if (elapsed > maximum) maximum = elapsed;
    }
  }
  Serial.printf("replay inference: n=%d, mean=%.3f us, min=%lu us, max=%lu us; checksum=%d\n",
                repetitions * edge_vectors::COUNT, (double)sum / (repetitions * edge_vectors::COUNT),
                (unsigned long)minimum, (unsigned long)maximum, sink);
}
void loop() {}
