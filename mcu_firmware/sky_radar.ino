#include <Arduino_LED_Matrix.h>
#include "Arduino_RouterBridge.h"
#include <string.h>

Arduino_LED_Matrix matrix;
uint8_t frame[104]; // 8x13 可變緩衝區（row-major）

volatile int riskLevel = 0;      // 0:晴朗, 1:多雲, 2:下雨警戒, 3:雷陣雨
volatile int windSpeedKmh = 0;   // 風速 km/h
volatile int precipProb = 0;     // 降雨機率 0~100
volatile int displayMode = 0;    // 0:未連線待機(全暗), 1:即時偵測, 2:網站模擬
volatile unsigned long lastHeartbeatMs = 0;
volatile bool hasData = false;

// 3x5 數字字型 (0~9)
const uint8_t DIGITS[10][5] = {
  {0b111, 0b101, 0b101, 0b101, 0b111}, // 0
  {0b010, 0b110, 0b010, 0b010, 0b111}, // 1
  {0b111, 0b001, 0b111, 0b100, 0b111}, // 2
  {0b111, 0b001, 0b111, 0b001, 0b111}, // 3
  {0b101, 0b101, 0b111, 0b001, 0b001}, // 4
  {0b111, 0b100, 0b111, 0b001, 0b111}, // 5
  {0b111, 0b100, 0b111, 0b101, 0b111}, // 6
  {0b111, 0b001, 0b001, 0b001, 0b001}, // 7
  {0b111, 0b101, 0b111, 0b101, 0b111}, // 8
  {0b111, 0b101, 0b111, 0b001, 0b111}, // 9
};

static inline void setPx(int x, int y, uint8_t val) {
  if (x >= 0 && x < 13 && y >= 0 && y < 8) {
    frame[y * 13 + x] = val;
  }
}

void clearFrame() {
  memset(frame, 0, sizeof(frame));
}

void drawDigit(int d, int ox, int oy, uint8_t b) {
  if (d < 0 || d > 9) return;
  for (int r = 0; r < 5; r++) {
    for (int c = 0; c < 3; c++) {
      if (DIGITS[d][r] & (1 << (2 - c))) {
        setPx(ox + c, oy + r, b);
      }
    }
  }
}

void drawPercent(int ox, int oy, uint8_t b) {
  const uint8_t pct[5] = {
    0b10001,
    0b00010,
    0b00100,
    0b01000,
    0b10001
  };
  for (int r = 0; r < 5; r++) {
    for (int c = 0; c < 5; c++) {
      if (pct[r] & (1 << (4 - c))) {
        setPx(ox + c, oy + r, b);
      }
    }
  }
}

// 顯示降雨機率數字 + 底部雨量條
void drawProbScreen(int prob) {
  int p = constrain(prob, 0, 100);
  if (p == 100) {
    drawDigit(1, 1, 1, 255);
    drawDigit(0, 5, 1, 255);
    drawDigit(0, 9, 1, 255);
  } else if (p < 10) {
    drawDigit(p, 2, 1, 255);
    drawPercent(6, 1, 220);
  } else {
    drawDigit(p / 10, 0, 1, 255);
    drawDigit(p % 10, 4, 1, 255);
    drawPercent(8, 1, 220);
  }
  int lit = (p * 13 + 50) / 100;
  for (int x = 0; x < lit; x++) {
    setPx(x, 7, 90);
  }
}

// 等級 0：晴朗太陽
void drawSun(unsigned long ms) {
  for (int x = 5; x <= 7; x++) {
    setPx(x, 2, 255);
    setPx(x, 5, 255);
  }
  for (int x = 4; x <= 8; x++) {
    setPx(x, 3, 255);
    setPx(x, 4, 255);
  }
  bool alt = ((ms / 500) % 2) == 1;
  uint8_t bPlus = alt ? 40 : 180;
  uint8_t bDiag = alt ? 180 : 40;
  setPx(6, 0, bPlus);  setPx(6, 7, bPlus);
  setPx(2, 3, bPlus);  setPx(2, 4, bPlus);
  setPx(10, 3, bPlus); setPx(10, 4, bPlus);
  setPx(3, 1, bDiag);  setPx(9, 1, bDiag);
  setPx(3, 6, bDiag);  setPx(9, 6, bDiag);
}

// 等級 1：飄動雲朵
void drawCloud(unsigned long ms) {
  const int offs[4] = {0, 1, 2, 1};
  int ox = offs[(ms / 600) % 4];
  for (int c = 3; c <= 5; c++) setPx(ox + c, 2, 220);
  for (int c = 1; c <= 7; c++) setPx(ox + c, 3, 220);
  for (int c = 0; c <= 9; c++) setPx(ox + c, 4, 180);
  for (int c = 1; c <= 8; c++) setPx(ox + c, 5, 120);
}

// 等級 2：烏雲下雨（風大時雨滴斜飄且變快）
void drawRain(unsigned long ms, int wind) {
  for (int x = 4; x <= 7; x++) setPx(x, 0, 160);
  for (int x = 2; x <= 9; x++) setPx(x, 1, 180);
  for (int x = 1; x <= 11; x++) setPx(x, 2, 160);
  for (int x = 2; x <= 10; x++) setPx(x, 3, 110);

  unsigned long stepMs = (wind >= 25) ? 140 : 220;
  int step = (ms / stepMs) % 4;
  const int dropX[5] = {2, 4, 6, 8, 10};
  const int dropP[5] = {0, 2, 1, 3, 0};
  for (int i = 0; i < 5; i++) {
    int dy = (step + dropP[i]) % 4;
    int rx = dropX[i] - ((wind >= 20) ? (dy / 2) : 0);
    setPx(rx, 4 + dy, 255);
  }
}

// 等級 3：暴雨閃電
void drawStorm(unsigned long ms) {
  for (int x = 2; x <= 9; x++) setPx(x, 0, 130);
  for (int x = 0; x <= 12; x++) setPx(x, 1, 160);
  for (int x = 1; x <= 11; x++) setPx(x, 2, 120);

  int phase = (ms / 180) % 6;
  if (phase == 0 || phase == 2) {
    setPx(6, 3, 255); setPx(7, 3, 255);
    setPx(5, 4, 255); setPx(6, 4, 255);
    setPx(5, 5, 255); setPx(6, 5, 255); setPx(7, 5, 255);
    setPx(6, 6, 255);
    setPx(5, 7, 255);
    setPx(1, 4, 110); setPx(2, 6, 110);
    setPx(10, 5, 110); setPx(11, 7, 110);
  } else {
    int step = (ms / 140) % 5;
    const int rainX[6] = {1, 3, 5, 7, 9, 11};
    for (int i = 0; i < 6; i++) {
      int ry = 3 + ((step + i) % 5);
      setPx(rainX[i], ry, 200);
    }
  }
}

// 4 個獨立 int 參數，m=0 代表未連線待機
void setRadar(int r, int w, int p, int m) {
  riskLevel = constrain(r, 0, 3);
  windSpeedKmh = constrain(w, 0, 255);
  precipProb = constrain(p, 0, 100);
  displayMode = constrain(m, 0, 2);
  lastHeartbeatMs = millis();
  hasData = true;
}

void renderCurrent(unsigned long now) {
  clearFrame();

  bool active = hasData && (displayMode >= 1) && (now - lastHeartbeatMs <= 8000);
  if (!active) {
    // 網站未連線、已斷線或超過 8 秒無心跳：維持全暗待機
    matrix.draw(frame);
    return;
  }

  int r = riskLevel;
  int w = windSpeedKmh;
  int p = precipProb;

  int cycle = (now / 1000) % 5; // 前 3 秒天氣圖案，後 2 秒降雨機率 % + 底部雨量條
  if (cycle < 3) {
    if (r == 0) drawSun(now);
    else if (r == 1) drawCloud(now);
    else if (r == 2) drawRain(now, w);
    else drawStorm(now);
  } else {
    drawProbScreen(p);
  }

  matrix.draw(frame);
}

void setup() {
  matrix.begin();
  matrix.setGrayscaleBits(8);
  clearFrame();
  matrix.draw(frame); // 啟動先全暗待機，等網站連線並傳入資料後才顯示

  Bridge.begin();
  Bridge.provide_safe("setRadar", setRadar);
}

void loop() {
  static unsigned long lastDrawMs = 0;
  unsigned long now = millis();
  if (now - lastDrawMs >= 60) {
    lastDrawMs = now;
    renderCurrent(now);
  }
}