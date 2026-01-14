/*
 * Cookie Sorter - sterownik tasmy
 * Komunikacja szeregowa z Python
 * Komendy: RUN, STOP, REJECT, CONFIRM, STATUS, SPEED:xxx
 */

// piny A4988
const int DIR_PIN  = 2;
const int STEP_PIN = 3;
const int SLP_PIN  = 4;
const int RST_PIN  = 5;
const int MS3_PIN  = 6;
const int MS2_PIN  = 7;
const int MS1_PIN  = 8;
const int EN_PIN   = 9;
const int LED_PIN  = 13;

enum ConveyorState {
  STATE_STOPPED,
  STATE_RUNNING,
  STATE_WAITING_FOR_OPERATOR
};

ConveyorState currentState = STATE_STOPPED;
String inputBuffer = "";
unsigned int stepDelay = 800;

unsigned long lastStepTime = 0;
bool stepPinState = false;

void setup() {
  Serial.begin(9600);

  pinMode(DIR_PIN, OUTPUT);
  pinMode(STEP_PIN, OUTPUT);
  pinMode(SLP_PIN, OUTPUT);
  pinMode(RST_PIN, OUTPUT);
  pinMode(MS1_PIN, OUTPUT);
  pinMode(MS2_PIN, OUTPUT);
  pinMode(MS3_PIN, OUTPUT);
  pinMode(EN_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);

  digitalWrite(LED_PIN, LOW);
  digitalWrite(EN_PIN, HIGH);
  digitalWrite(SLP_PIN, HIGH);
  digitalWrite(RST_PIN, HIGH);

  // mikrokroki 1/16
  digitalWrite(MS1_PIN, HIGH);
  digitalWrite(MS2_PIN, HIGH);
  digitalWrite(MS3_PIN, HIGH);

  digitalWrite(DIR_PIN, LOW);

  Serial.println("OK:STOPPED");
}

void loop() {
  processSerialCommands();

  if (currentState == STATE_RUNNING) {
    doStep();
  }
}

void processSerialCommands() {
  while (Serial.available() > 0) {
    char c = Serial.read();

    if (c == '\n' || c == '\r') {
      if (inputBuffer.length() > 0) {
        handleCommand(inputBuffer);
        inputBuffer = "";
      }
    } else {
      inputBuffer += c;
    }
  }
}

void handleCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();

  if (cmd == "RUN") {
    startConveyor();
  }
  else if (cmd == "STOP") {
    stopConveyor();
  }
  else if (cmd == "REJECT") {
    stopConveyor();
    currentState = STATE_WAITING_FOR_OPERATOR;
    Serial.println("OK:WAITING");
  }
  else if (cmd == "CONFIRM") {
    if (currentState == STATE_WAITING_FOR_OPERATOR) {
      startConveyor();
    } else {
      Serial.println("OK:RUNNING");
    }
  }
  else if (cmd == "STATUS") {
    sendStatus();
  }
  else if (cmd.startsWith("SPEED:")) {
    int newDelay = cmd.substring(6).toInt();
    if (newDelay >= 100 && newDelay <= 5000) {
      stepDelay = newDelay;
      Serial.println("OK:SPEED");
    } else {
      Serial.println("ERROR:Invalid speed");
    }
  }
  else {
    Serial.println("ERROR:Unknown command");
  }
}

void startConveyor() {
  digitalWrite(EN_PIN, LOW);
  digitalWrite(LED_PIN, HIGH);
  currentState = STATE_RUNNING;
  Serial.println("OK:RUNNING");
}

void stopConveyor() {
  digitalWrite(EN_PIN, HIGH);
  digitalWrite(LED_PIN, LOW);
  currentState = STATE_STOPPED;
  Serial.println("OK:STOPPED");
}

void sendStatus() {
  switch (currentState) {
    case STATE_RUNNING:
      Serial.println("OK:RUNNING");
      break;
    case STATE_STOPPED:
      Serial.println("OK:STOPPED");
      break;
    case STATE_WAITING_FOR_OPERATOR:
      Serial.println("OK:WAITING");
      break;
  }
}

void doStep() {
  digitalWrite(STEP_PIN, HIGH);
  delayMicroseconds(stepDelay);
  digitalWrite(STEP_PIN, LOW);
  delayMicroseconds(stepDelay);
}
