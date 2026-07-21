/*
  Smart Pest Detection & Automated Spraying System
  ESP32 Firmware - Simplified Version

  Flow:
    1. Publish sensor data every 5 seconds
    2. On "sweep_and_spray" command from dashboard:
       - Relay ON (pump starts)
       - Servo sweeps 0° → 180° slowly
       - Servo sweeps 180° → 0° slowly
       - Relay OFF (pump stops)
       - Publish status Done

  Pins:
    DHT11         → GPIO4
    Soil Moisture → GPIO34
    Servo         → GPIO18
    Relay         → GPIO13
*/

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <PubSubClient.h>
#include <DHT.h>
#include <ArduinoJson.h>
#include <ESP32Servo.h>
#include <soc/soc.h>
#include <soc/rtc_cntl_reg.h>

// ─────────────────────────────────────────────
//  WiFi Credentials
// ─────────────────────────────────────────────
const char* WIFI_SSID     = "Pratik Shetty";
const char* WIFI_PASSWORD = "shetty@9741";

// ─────────────────────────────────────────────
//  HiveMQ Credentials
// ─────────────────────────────────────────────
const char* MQTT_BROKER = "4b9d5e262d014e23aa8494eba78564ab.s1.eu.hivemq.cloud";
const int   MQTT_PORT   = 8883;
const char* MQTT_USER   = "esp32";
const char* MQTT_PASS   = "Esp321234";
const char* MQTT_CLIENT = "ESP32_PestSystem_001";

// ─────────────────────────────────────────────
//  MQTT Topics
// ─────────────────────────────────────────────
const char* TOPIC_SENSORS = "pest/sensors";
const char* TOPIC_COMMAND = "pest/command";   // receives sweep_and_spray
const char* TOPIC_STATUS  = "pest/status";    // publishes servo angle + pump

// ─────────────────────────────────────────────
//  Pin Definitions
// ─────────────────────────────────────────────
#define DHT_PIN      4
#define MOISTURE_PIN 34
#define SERVO_PIN    18
#define RELAY_PIN    13
#define DHT_TYPE     DHT11

// ─────────────────────────────────────────────
//  Sweep Config
// ─────────────────────────────────────────────
#define SWEEP_STEP_DEG   2      // degrees per step (smaller = slower/smoother)
#define SWEEP_STEP_DELAY 20     // ms between each step

// ─────────────────────────────────────────────
//  Global Objects
// ─────────────────────────────────────────────
WiFiClientSecure wifiClient;
PubSubClient     mqttClient(wifiClient);
DHT              dht(DHT_PIN, DHT_TYPE);
Servo            servo;

unsigned long lastSensorTime = 0;
const unsigned long SENSOR_INTERVAL = 5000;
int currentAngle = 0;

// ─────────────────────────────────────────────
//  Setup
// ─────────────────────────────────────────────
void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0); // Fix brownout

  Serial.begin(115200);
  delay(3000);
  Serial.println("\n=== Smart Pest System Starting ===");

  // Relay pin
  pinMode(RELAY_PIN, OUTPUT);
  digitalWrite(RELAY_PIN, LOW);

  // DHT
  dht.begin();

  // Servo
  servo.attach(SERVO_PIN);
  servo.write(0);
  currentAngle = 0;
  delay(300);

  // WiFi
  connectWiFi();

  // MQTT
  wifiClient.setInsecure();
  mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
  mqttClient.setCallback(onMessage);
  mqttClient.setBufferSize(512);

  connectMQTT();

  Serial.println("=== Setup Complete ===\n");
}

// ─────────────────────────────────────────────
//  Loop
// ─────────────────────────────────────────────
void loop() {
  if (!mqttClient.connected()) connectMQTT();
  mqttClient.loop();

  unsigned long now = millis();
  if (now - lastSensorTime >= SENSOR_INTERVAL) {
    lastSensorTime = now;
    publishSensors();
  }
}

// ─────────────────────────────────────────────
//  WiFi
// ─────────────────────────────────────────────
void connectWiFi() {
  Serial.print("Connecting to WiFi: ");
  Serial.println(WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 30) {
    delay(500); Serial.print("."); tries++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi Connected! IP: " + WiFi.localIP().toString());
  } else {
    Serial.println("\nWiFi Failed! Restarting...");
    ESP.restart();
  }
}

// ─────────────────────────────────────────────
//  MQTT Connect
// ─────────────────────────────────────────────
void connectMQTT() {
  Serial.print("Connecting MQTT...");
  int tries = 0;
  while (!mqttClient.connected() && tries < 5) {
    if (mqttClient.connect(MQTT_CLIENT, MQTT_USER, MQTT_PASS)) {
      Serial.println(" Connected!");
      mqttClient.subscribe(TOPIC_COMMAND);
      Serial.println("Subscribed: pest/command");
    } else {
      Serial.print(" Failed RC="); Serial.print(mqttClient.state());
      Serial.println(" retry in 3s...");
      delay(3000); tries++;
    }
  }
  if (!mqttClient.connected()) ESP.restart();
}

// ─────────────────────────────────────────────
//  Publish Sensors
// ─────────────────────────────────────────────
void publishSensors() {
  float temp = dht.readTemperature();
  float humi = dht.readHumidity();
  int   mois = analogRead(MOISTURE_PIN);

  if (isnan(temp) || isnan(humi)) {
    Serial.println("[SENSOR] DHT read failed!");
    return;
  }

  StaticJsonDocument<200> doc;
  doc["temperature"] = round(temp * 10) / 10.0;
  doc["humidity"]    = round(humi);
  doc["moisture"]    = mois;

  char buf[200];
  serializeJson(doc, buf);
  mqttClient.publish(TOPIC_SENSORS, buf);
  Serial.print("[SENSOR] "); Serial.println(buf);
}

// ─────────────────────────────────────────────
//  MQTT Message Received
// ─────────────────────────────────────────────
void onMessage(char* topic, byte* payload, unsigned int length) {
  char msg[256];
  memcpy(msg, payload, min((int)length, 255));
  msg[min((int)length, 255)] = '\0';

  Serial.print("[MQTT] "); Serial.print(topic);
  Serial.print(" → "); Serial.println(msg);

  if (strcmp(topic, TOPIC_COMMAND) == 0) {
    StaticJsonDocument<200> doc;
    if (deserializeJson(doc, msg)) return;

    const char* action = doc["action"] | "";

    if (strcmp(action, "sweep_and_spray") == 0) {
      Serial.println("[ACTION] Sweep and spray started!");
      sweepAndSpray();
    } else if (strcmp(action, "home") == 0) {
      moveServoTo(0);
      Serial.println("[ACTION] Servo returned home.");
    }
  }
}

// ─────────────────────────────────────────────
//  Publish Status
// ─────────────────────────────────────────────
void publishStatus(const char* pump, const char* servoStatus) {
  StaticJsonDocument<200> doc;
  doc["servo_angle"]  = currentAngle;
  doc["pump_status"]  = pump;
  doc["servo_status"] = servoStatus;

  char buf[200];
  serializeJson(doc, buf);
  mqttClient.publish(TOPIC_STATUS, buf);
}

// ─────────────────────────────────────────────
//  Move Servo Smoothly to Target Angle
// ─────────────────────────────────────────────
void moveServoTo(int target) {
  int step = (target > currentAngle) ? SWEEP_STEP_DEG : -SWEEP_STEP_DEG;

  while (currentAngle != target) {
    currentAngle += step;

    // Clamp to target
    if (step > 0 && currentAngle > target) currentAngle = target;
    if (step < 0 && currentAngle < target) currentAngle = target;

    servo.write(currentAngle);
    delay(SWEEP_STEP_DELAY);

    // Keep MQTT alive during sweep
    mqttClient.loop();
  }
}

// ─────────────────────────────────────────────
//  Full Sweep: 0° → 180° → 0° with Pump ON
// ─────────────────────────────────────────────
void sweepAndSpray() {
  // Turn pump ON
  digitalWrite(RELAY_PIN, HIGH);
  Serial.println("[PUMP] ON");
  publishStatus("ON", "Sweeping");

  // Sweep forward: 0° → 180°
  Serial.println("[SERVO] Sweeping 0° → 180°");
  moveServoTo(180);
  publishStatus("ON", "At 180");

  delay(500); // brief pause at end

  // Sweep back: 180° → 0°
  Serial.println("[SERVO] Sweeping 180° → 0°");
  moveServoTo(0);
  publishStatus("ON", "Returning");

  delay(300);

  // Turn pump OFF
  digitalWrite(RELAY_PIN, LOW);
  Serial.println("[PUMP] OFF");
  publishStatus("OFF", "Done");

  Serial.println("[ACTION] Sweep and spray complete!");
}
