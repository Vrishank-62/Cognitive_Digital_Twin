// ================================================
//  ECG Data Logger using AD8232 + ESP32
// ================================================

// ================================================
//  ECG Data Logger using AD8232 + ESP32
// ================================================
// Analog input pin 
const int ecgPin = 34;

// Optional: Lead-off detection pins
const int LOplus = 25;
const int LOminus = 26;

void setup() {
  Serial.begin(115200);       // Start serial monitor
  pinMode(ecgPin, INPUT);
  pinMode(LOplus, INPUT);
  pinMode(LOminus, INPUT);

  Serial.println("AD8232 ECG module initializing...");
  delay(1000);
}

void loop() {
  // Check if electrodes are properly attached
  if ((digitalRead(LOplus) == 1) || (digitalRead(LOminus) == 1)) {
    Serial.println("!!! Electrodes not connected properly !!!");
  } else {
    // Read ECG analog signal
    int ecgValue = analogRead(ecgPin);
    Serial.println(ecgValue);   // send to Serial Plotter
  }

  delay(2); // 500 Hz sampling rate approximately
}

