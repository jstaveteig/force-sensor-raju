#include <Arduino.h>

#if !defined(CONFIG_IDF_TARGET_ESP32C6)
#error "Select ESP32C6 Dev Module for the ESP32-C6-DevKitC-1."
#endif

constexpr int sensePin = 2;
constexpr int samplesPerReading = 8;

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  pinMode(sensePin, INPUT);
}

void loop() {
  int sum = 0;
  for (int i = 0; i < samplesPerReading; ++i) {
    sum += analogRead(sensePin);
    delay(1);
  }
  Serial.print("FSR ");
  Serial.println(sum / samplesPerReading);
  delay(32);
}
