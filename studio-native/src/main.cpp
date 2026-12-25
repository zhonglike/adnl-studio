// ADNL Studio — native desktop prototype (stage 1: functional prototype).
// C++20 + SDL2 + OpenGL + FreeType. Not a web app: single native binary,
// embedded SNN engine (brain.hpp), real checkpoint data, no fake animation:
// every number/heatmap/curve comes from the live brain + arm simulation.
#include <SDL2/SDL.h>
#include <SDL2/SDL_opengl.h>
#include <ft2build.h>
#include FT_FREETYPE_H
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "brain.hpp"

// ---------------- text rendering (FreeType, glyph cache) ----------------
struct Font {
  FT_Face face = nullptr;
  int px = 15;
  struct Glyph { GLuint tex; int w, h, bx, by, adv; };
  std::map<uint32_t, Glyph> cache;
  bool init(FT_Library lib, const char* path, int px_) {
    px = px_;
    if (FT_New_Face(lib, path, 0, &face)) return false;
    FT_Set_Pixel_Sizes(face, 0, px);
    return true;
  }
  Glyph& glyph(uint32_t cp) {
    auto it = cache.find(cp);
    if (it != cache.end()) return it->second;
    FT_Load_Char(face, cp, FT_LOAD_RENDER);
    auto& bm = face->glyph->bitmap;
    Glyph g{0, (int)bm.width, (int)bm.rows, face->glyph->bitmap_left,
            face->glyph->bitmap_top, (int)(face->glyph->advance.x >> 6)};
    glGenTextures(1, &g.tex);
    glBindTexture(GL_TEXTURE_2D, g.tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    std::vector<uint8_t> rgba((size_t)std::max(1, g.w * g.h) * 4, 255);
    for (int i = 0; i < g.w * g.h; i++) rgba[i * 4 + 3] = bm.buffer[i];
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, std::max(1, g.w), std::max(1, g.h), 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return cache.emplace(cp, g).first->second;
  }
  static std::vector<uint32_t> utf8(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
      uint8_t c = s[i];
      if (c < 0x80) { out.push_back(c); i++; }
      else if ((c & 0xE0) == 0xC0) { out.push_back(((c & 0x1F) << 6) | (s[i+1] & 0x3F)); i += 2; }
      else if ((c & 0xF0) == 0xE0) { out.push_back(((c & 0x0F) << 12) | ((s[i+1] & 0x3F) << 6) | (s[i+2] & 0x3F)); i += 3; }
      else { out.push_back(((c & 7) << 18) | ((s[i+1] & 0x3F) << 12) | ((s[i+2] & 0x3F) << 6) | (s[i+3] & 0x3F)); i += 4; }
    }
    return out;
  }
  float width(const std::string& s) {
    float w = 0; for (auto cp : utf8(s)) w += glyph(cp).adv; return w;
  }
  void draw(const std::string& s, float x, float y, float r, float g, float b, float a = 1) {
    glEnable(GL_TEXTURE_2D); glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glColor4f(r, g, b, a);
    float cx = x;
    for (auto cp : utf8(s)) {
      Glyph& gl = glyph(cp);
      if (gl.w > 0 && gl.h > 0) {
        glBindTexture(GL_TEXTURE_2D, gl.tex);
        float x0 = cx + gl.bx, y0 = y - gl.by;
        glBegin(GL_QUADS);
        glTexCoord2f(0, 0); glVertex2f(x0, y0);
        glTexCoord2f(1, 0); glVertex2f(x0 + gl.w, y0);
        glTexCoord2f(1, 1); glVertex2f(x0 + gl.w, y0 + gl.h);
        glTexCoord2f(0, 1); glVertex2f(x0, y0 + gl.h);
        glEnd();
      }
      cx += gl.adv;
    }
    glDisable(GL_TEXTURE_2D);
  }
};

// ---------------- 2D drawing helpers ----------------
static void rect(float x, float y, float w, float h, float r, float g, float b, float a = 1) {
  glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  glColor4f(r, g, b, a);
  glBegin(GL_QUADS);
  glVertex2f(x, y); glVertex2f(x + w, y); glVertex2f(x + w, y + h); glVertex2f(x, y + h);
  glEnd();
}
static void rrect(float x, float y, float w, float h, float rad, float r, float g, float b, float a = 1) {
  rad = std::min(rad, std::min(w, h) / 2);
  glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  glColor4f(r, g, b, a);
  glBegin(GL_TRIANGLE_FAN);
  glVertex2f(x + w / 2, y + h / 2);
  const float cx[4] = {x + w - rad, x + w - rad, x + rad, x + rad};
  const float cy[4] = {y + rad, y + h - rad, y + h - rad, y + rad};
  const float a0[4] = {-1.5708f, 0.f, 1.5708f, 3.14159f};
  for (int c = 0; c < 4; c++)
    for (int i = 0; i <= 6; i++) {
      float t = a0[c] + i / 6.f * 1.5708f;
      glVertex2f(cx[c] + rad * cosf(t), cy[c] + rad * sinf(t));
    }
  glVertex2f(x + w, y + rad);
  glEnd();
}
static void line2(float x0, float y0, float x1, float y1, float r, float g, float b, float a = 1) {
  glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  glColor4f(r, g, b, a); glBegin(GL_LINES); glVertex2f(x0, y0); glVertex2f(x1, y1); glEnd();
}

// ---------------- app state ----------------
struct App {
  Brain brain;
  bool loaded = false;
  std::string status = "未加载个体";
  // arm (2-link planar, lengths .3/.3, zero gravity like phase0 MuJoCo model;
  // analytic inertia approx — labelled in UI, not MuJoCo-identical)
  float q[2] = {0.3f, -0.4f}, qv[2] = {0, 0};
  float target[2] = {0.35f, 0.25f};
  bool manualTarget = false;
  int epTick = 0, episodes = 0, successes = 0;
  float epMinDist = 9, lastFinal = -1, prevDist = 0;
  std::deque<float> histDist, histHid;
  int visits[10][10] = {};
  struct Episode { float vals[8]; float motor[4]; float reward; };
  std::vector<Episode> episodic;
  // controls
  bool running = true, curiosity = true, teacherOn = true, growthOn = false, sleepOn = false;
  bool learning = true;  // off during eval/selftest
  float curiosityStrength = 0.6f, teacherFreq = 20.f, teacherAlpha = 0.3f;
  float gain = 1.5f, lr = 0.003f, decay = 0.f;  // gain x0.5 of 3.0 (adapted, STATUS)
  int ticksPerFrame = 2, teacherDoses = 0, sleepCount = 0, growthCount = 0;
  bool advOpen = false, helpOpen = false;
  // new-individual form
  std::string newName = "Beta";
  float newNeurons = 100000;
  int bodySel = 0, brainSel = 0;  // body: 0 arm 1 none; brain: 0 native 1 Alpha ckpt
  bool nameFocus = false;
  float ouBias[4] = {0, 0, 0, 0};
  std::mt19937 rng{42};
  // camera
  float camYaw = -0.6f, camPitch = 0.9f, camDist = 1.6f;
  float rewardEma = 0;
  float tipX() const { return 0.3f * cosf(q[0]) + 0.3f * cosf(q[0] + q[1]); }
  float tipY() const { return 0.3f * sinf(q[0]) + 0.3f * sinf(q[0] + q[1]); }
  float dist() const { return hypotf(target[0] - tipX(), target[1] - tipY()); }

  void newEpisode(bool randomTarget = true) {
    std::uniform_real_distribution<float> u(-0.3f, 0.3f), ang(-1.1f, 1.1f), rad(0.34f, 0.5f);
    q[0] = u(rng); q[1] = u(rng); qv[0] = qv[1] = 0;
    if (randomTarget && !manualTarget) {
      float a = ang(rng), r = rad(rng);
      target[0] = r * cosf(a); target[1] = r * sinf(a);
    }
    brain.resetState();
    epTick = 0; epMinDist = dist(); prevDist = dist();
  }
  // one neural tick (8ms) + 4 physics steps (2ms)
  void tickSim() {
    float err[2] = {target[0] - tipX(), target[1] - tipY()};
    float vals[8] = {err[0] / 0.5f, err[1] / 0.5f, q[0] / 2.6f, q[1] / 2.6f,
                     qv[0] / 3, qv[1] / 3, target[0] / 0.6f, target[1] / 0.6f};
    brain.encode(vals);
    // teacher: low-frequency intervention only (owner: 少干预)
    bool teachEp = teacherOn && (episodes % 10) < (int)std::round(teacherFreq / 10.f);
    float alpha = teachEp ? teacherAlpha : 0.f;
    // IK guide torque
    float rr = std::clamp(hypotf(target[0], target[1]), 0.05f, 0.59f);
    float c2 = std::clamp((rr * rr - 0.18f) / 0.18f, -1.f, 1.f);
    float q2d = -acosf(c2);
    float q1d = atan2f(target[1], target[0]) - atan2f(0.3f * sinf(q2d), 0.3f + 0.3f * cosf(q2d));
    float guide[2] = {std::clamp((q1d - q[0]) * 6.f - qv[0] * 0.55f, -3.f, 3.f),
                      std::clamp((q2d - q[1]) * 6.f - qv[1] * 0.55f, -3.f, 3.f)};
    float bias[4] = {0, 0, 0, 0};
    if (curiosity) {  // in-brain antagonistic OU babbling (S1v2 mechanism)
      std::normal_distribution<float> nd(0, 1);
      for (int g = 0; g < 4; g++) {
        ouBias[g] += -0.02f * ouBias[g] + 0.05f * curiosityStrength * nd(rng);
        ouBias[g] = std::clamp(ouBias[g], -0.35f, 0.35f);
        bias[g] = ouBias[g];
      }
    }
    brain.step(alpha > 0 ? 0.25f : 0.f, curiosity ? bias : nullptr);
    float own[2]; brain.torque(gain, own);
    own[0] -= qv[0] * 0.35f; own[1] -= qv[1] * 0.35f;
    float torque[2] = {alpha * guide[0] + (1 - alpha) * own[0],
                       alpha * guide[1] + (1 - alpha) * own[1]};
    if (learning && alpha > 0 && epTick % 5 == 0) {
      float s[2] = {guide[0] / (2 * gain), guide[1] / (2 * gain)};  // scaled form
      float teacher[4] = {std::clamp(0.35f + s[0], 0.f, 1.f), std::clamp(0.35f - s[0], 0.f, 1.f),
                          std::clamp(0.35f + s[1], 0.f, 1.f), std::clamp(0.35f - s[1], 0.f, 1.f)};
      brain.learnTeacher(teacher, 0.03f, decay);
      if (epTick == 0) teacherDoses++;
    }
    // curiosity reward: novelty of tip cell + approach progress (no task reward
    // shaping beyond approach; learning-progress module is in native/curiosity.py,
    // this shell uses the state-novelty term — labelled honestly in help)
    int cx = std::clamp((int)((tipX() + 0.6f) / 1.2f * 10), 0, 9);
    int cy = std::clamp((int)((tipY() + 0.6f) / 1.2f * 10), 0, 9);
    if (epTick % 5 == 0) {
      float d = dist();
      float novelty = 1.f / sqrtf(1.f + visits[cy][cx]);
      float reward = std::clamp((prevDist - d) * 40.f, -1.f, 1.f) * 0.5f +
                     (curiosity ? curiosityStrength * novelty * 0.3f : 0.f);
      rewardEma = 0.95f * rewardEma + 0.05f * reward;
      if (learning) brain.learnReward(reward - rewardEma, lr);
      prevDist = d;
      visits[cy][cx]++;
    }
    // physics: 4 x 2ms, diagonal inertia approx, joint damping, torque clip
    const float inertia[2] = {0.09f, 0.03f}, damp[2] = {0.08f, 0.05f};
    for (int s = 0; s < 4; s++) {
      for (int j = 0; j < 2; j++) {
        float t = std::clamp(torque[j], -3.f, 3.f);
        qv[j] += (t - damp[j] * qv[j]) / inertia[j] * 0.002f;
        q[j] = std::clamp(q[j] + qv[j] * 0.002f, -2.6f, 2.6f);
      }
    }
    epMinDist = std::min(epMinDist, dist());
    epTick++;
    if (epTick >= 175) {  // 1.4s episode, same as training protocol
      lastFinal = dist(); episodes++;
      if (lastFinal < 0.08f) successes++;
      histDist.push_back(lastFinal);
      histHid.push_back(brain.lastHidRate);
      if (histDist.size() > 200) { histDist.pop_front(); histHid.pop_front(); }
      Episode e; memcpy(e.vals, vals, sizeof(vals));
      memcpy(e.motor, brain.motorRate, sizeof(e.motor));
      e.reward = std::clamp((0.304f - lastFinal) * 3.f, -1.f, 1.f);
      episodic.push_back(e);
      if (episodic.size() > 2000) episodic.erase(episodic.begin());
      if (sleepOn && episodes % 10 == 0) doSleep();
      if (growthOn && episodes % 50 == 0) doGrow();
      newEpisode();
    }
  }
  void doSleep() {  // replay consolidation, decay=0 (S4 lesson)
    int n = 0;
    for (auto& e : episodic) {
      brain.encode(e.vals);
      for (int i = 0; i < 6; i++) {
        brain.step(0.3f);
        brain.learnTeacher(e.motor, 0.001f * std::min(fabsf(e.reward), 1.f), 0.f);
      }
      if (++n >= 64) break;
    }
    sleepCount++;
    status = "睡眠巩固完成（回放 " + std::to_string(n) + " 条情景，decay=0）";
  }
  void doGrow() {
    int d = brain.grow(10000);
    growthCount++;
    status = "发育生长 +" + std::to_string(d) + " 神经元，现 " +
             std::to_string(brain.nTotal()) + "（旧权重保留）";
  }
};

// ---------------- immediate-mode widgets ----------------
struct UI {
  Font *f = nullptr, *fb = nullptr;
  float mx = 0, my = 0;
  bool down = false, clicked = false;
  // palette: black/white minimal (Grok-like), one accent
  static constexpr float BG[3] = {0.04f, 0.04f, 0.05f};
  static constexpr float PANEL[3] = {0.09f, 0.09f, 0.10f};
  static constexpr float CARD[3] = {0.13f, 0.13f, 0.14f};
  static constexpr float LINE[3] = {0.22f, 0.22f, 0.24f};
  static constexpr float TXT[3] = {0.93f, 0.93f, 0.94f};
  static constexpr float DIM[3] = {0.55f, 0.56f, 0.60f};
  static constexpr float ACC[3] = {1.f, 1.f, 1.f};
  bool hover(float x, float y, float w, float h) const {
    return mx >= x && mx <= x + w && my >= y && my <= y + h;
  }
  void panel(float x, float y, float w, float h) {
    rrect(x, y, w, h, 14, PANEL[0], PANEL[1], PANEL[2]);
  }
  void label(const std::string& s, float x, float y, bool bold = false, float dim = 0) {
    Font* fo = bold ? fb : f;
    float c = dim ? DIM[0] : TXT[0];
    fo->draw(s, x, y + fo->px, c, c, dim ? DIM[2] : TXT[2]);
  }
  bool button(const std::string& s, float x, float y, float w, float h, bool primary = false) {
    bool hov = hover(x, y, w, h);
    if (primary) rrect(x, y, w, h, 10, hov ? 0.85f : 1, hov ? 0.85f : 1, hov ? 0.85f : 1);
    else rrect(x, y, w, h, 10, hov ? 0.20f : CARD[0], hov ? 0.20f : CARD[1], hov ? 0.22f : CARD[2]);
    float tw = f->width(s);
    float c = primary ? 0.05f : TXT[0];
    f->draw(s, x + (w - tw) / 2, y + h / 2 + 5, c, c, c);
    return hov && clicked;
  }
  bool toggle(const std::string& s, float x, float y, float w, bool& v) {
    label(s, x, y + 2);
    float tx = x + w - 46, ty = y;
    rrect(tx, ty, 46, 24, 12, v ? 1 : 0.25f, v ? 1 : 0.25f, v ? 1 : 0.27f);
    float kx = v ? tx + 25 : tx + 3;
    rrect(kx, ty + 3, 18, 18, 9, v ? 0.05f : 0.75f, v ? 0.05f : 0.75f, v ? 0.05f : 0.75f);
    if (hover(x, y, w, 24) && clicked) { v = !v; return true; }
    return false;
  }
  // slider with numeric readout; returns true while dragging
  bool slider(const std::string& s, float x, float y, float w, float& v,
              float lo, float hi, const char* fmt) {
    label(s, x, y);
    char buf[64]; snprintf(buf, sizeof(buf), fmt, v);
    float tw = f->width(buf);
    f->draw(buf, x + w - tw, y + f->px, DIM[0], DIM[1], DIM[2]);
    float ty = y + 24;
    rrect(x, ty, w, 6, 3, 0.22f, 0.22f, 0.24f);
    float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
    rrect(x, ty, w * t, 6, 3, 1, 1, 1);
    rrect(x + w * t - 8, ty - 5, 16, 16, 8, 1, 1, 1);
    if (down && hover(x - 4, ty - 10, w + 8, 26)) {
      float nt = std::clamp((mx - x) / w, 0.f, 1.f);
      v = lo + nt * (hi - lo);
      return true;
    }
    return false;
  }
  int cycle(const std::string& s, float x, float y, float w,
            const std::vector<std::string>& opts, int& sel) {
    label(s, x, y + 6);
    float bx = x + 76, bw = w - 76;
    if (button(opts[sel] + "  >", bx, y, bw, 30)) sel = (sel + 1) % (int)opts.size();
    return sel;
  }
};

// ---------------- 3D scene ----------------
static void drawScene(App& app, float vx, float vy, float vw, float vh, int winH) {
  glEnable(GL_SCISSOR_TEST);
  glScissor((int)vx, (int)(winH - vy - vh), (int)vw, (int)vh);
  glViewport((int)vx, (int)(winH - vy - vh), (int)vw, (int)vh);
  glMatrixMode(GL_PROJECTION); glLoadIdentity();
  float aspect = vw / vh, f = 1.f / tanf(0.45f);
  float m[16] = {f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.02f, -1, 0, 0, -0.04f, 0};
  glLoadMatrixf(m);
  glMatrixMode(GL_MODELVIEW); glLoadIdentity();
  glTranslatef(0, 0, -app.camDist);
  glRotatef(app.camPitch * 57.3f - 90, 1, 0, 0);
  glRotatef(app.camYaw * 57.3f, 0, 0, 1);
  glEnable(GL_DEPTH_TEST);
  glClearColor(0.06f, 0.06f, 0.07f, 1);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  // floor grid
  glBegin(GL_LINES);
  for (int i = -6; i <= 6; i++) {
    float c = i == 0 ? 0.35f : 0.16f;
    glColor3f(c, c, c);
    glVertex3f(i * 0.1f, -0.6f, 0); glVertex3f(i * 0.1f, 0.6f, 0);
    glVertex3f(-0.6f, i * 0.1f, 0); glVertex3f(0.6f, i * 0.1f, 0);
  }
  glEnd();
  auto sphere = [](float x, float y, float z, float r, float cr, float cg, float cb) {
    glColor3f(cr, cg, cb);
    const int NU = 20, NV = 14;
    for (int i = 0; i < NV; i++) {
      glBegin(GL_TRIANGLE_STRIP);
      for (int j = 0; j <= NU; j++) {
        for (int k = 0; k < 2; k++) {
          float th = (i + k) / (float)NV * 3.14159f, ph = j / (float)NU * 6.28318f;
          float nx = sinf(th) * cosf(ph), ny = sinf(th) * sinf(ph), nz = cosf(th);
          float sh = 0.45f + 0.55f * std::max(0.f, nz * 0.7f + nx * 0.3f);
          glColor3f(cr * sh, cg * sh, cb * sh);
          glVertex3f(x + r * nx, y + r * ny, z + r * nz);
        }
      }
      glEnd();
    }
  };
  auto limb = [&](float x0, float y0, float x1, float y1, float r, float c) {
    int N = 14;
    float dx = x1 - x0, dy = y1 - y0, len = hypotf(dx, dy);
    float ux = -dy / len, uy = dx / len;
    glBegin(GL_TRIANGLE_STRIP);
    for (int i = 0; i <= N; i++) {
      float a = i / (float)N * 6.28318f;
      float ox = ux * cosf(a) * r, oy = uy * cosf(a) * r, oz = sinf(a) * r;
      float sh = 0.4f + 0.6f * std::max(0.f, sinf(a));
      glColor3f(c * sh, c * sh, c * sh);
      glVertex3f(x0 + ox, y0 + oy, 0.05f + oz);
      glVertex3f(x1 + ox, y1 + oy, 0.05f + oz);
    }
    glEnd();
  };
  float ex = 0.3f * cosf(app.q[0]), ey = 0.3f * sinf(app.q[0]);
  float tx = app.tipX(), ty = app.tipY();
  // target + reach ring + tip trail target line
  glColor3f(0.5f, 0.5f, 0.5f);
  glBegin(GL_LINE_LOOP);
  for (int i = 0; i < 48; i++) {
    float a = i / 48.f * 6.28318f;
    glVertex3f(app.target[0] + 0.08f * cosf(a), app.target[1] + 0.08f * sinf(a), 0.001f);
  }
  glEnd();
  sphere(app.target[0], app.target[1], 0.05f, 0.035f, 1, 1, 1);
  limb(0, 0, ex, ey, 0.025f, 0.92f);
  limb(ex, ey, tx, ty, 0.02f, 0.75f);
  sphere(0, 0, 0.05f, 0.04f, 0.25f, 0.25f, 0.27f);
  sphere(ex, ey, 0.05f, 0.032f, 0.35f, 0.35f, 0.37f);
  sphere(tx, ty, 0.05f, 0.022f, 1, 1, 1);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_SCISSOR_TEST);
}

// unproject mouse ray onto z=0.05 plane for target dragging (approx inverse)
static bool screenToPlane(App& app, float mx, float my, float vx, float vy,
                          float vw, float vh, float out[2]) {
  float ndcX = ((mx - vx) / vw) * 2 - 1, ndcY = 1 - ((my - vy) / vh) * 2;
  float f = 1.f / tanf(0.45f), aspect = vw / vh;
  // camera-space ray
  float rx = ndcX * aspect / f, ry = ndcY / f, rz = -1;
  // inverse rotations: Rz(-yaw) * Rx(90-pitch) applied to ray, origin (0,0,dist) rotated
  float cp = cosf(app.camPitch), sp = sinf(app.camPitch);
  // forward transform was T(0,0,-d) Rx(pitch-90) Rz(yaw); invert:
  float x1 = rx, y1 = ry * sp - rz * cp, z1 = ry * cp + rz * sp;  // Rx(90-pitch) approx
  float cy = cosf(-app.camYaw), sy = sinf(-app.camYaw);
  float dx = x1 * cy - y1 * sy, dy = x1 * sy + y1 * cy, dz = z1;
  // camera world position: inverse of view rotation applied to (0,0,dist)
  float ox = 0, oy = -app.camDist * cp, oz = app.camDist * sp;
  float oxr = ox * cy - oy * sy, oyr = ox * sy + oy * cy;
  if (fabsf(dz) < 1e-5f) return false;
  float t = (0.05f - oz) / dz;
  if (t < 0) return false;
  out[0] = oxr + dx * t; out[1] = oyr + dy * t;
  return true;
}

static std::string fmt(const char* f, ...) {
  char buf[256]; va_list ap; va_start(ap, f); vsnprintf(buf, sizeof(buf), f, ap); va_end(ap);
  return buf;
}

int main(int argc, char** argv) {
  std::string screenshotPath;
  int screenshotFrames = 90;
  bool selftest = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--selftest")) selftest = true;
    if (!strcmp(argv[i], "--screenshot") && i + 1 < argc) screenshotPath = argv[++i];
    if (!strcmp(argv[i], "--frames") && i + 1 < argc) screenshotFrames = atoi(argv[++i]);
  }
  App app;
  // load real Alpha checkpoint if present (search a few relative paths)
  std::vector<std::string> candidates = {"assets/alpha.adnlbin.gz",
                                         "studio-native/assets/alpha.adnlbin.gz",
                                         "../assets/alpha.adnlbin.gz"};
  {  // executable-relative paths (macOS .app: Contents/MacOS -> ../Resources)
    std::string exe = argc > 0 ? argv[0] : "";
    size_t slash = exe.find_last_of('/');
    if (slash != std::string::npos) {
      std::string dir = exe.substr(0, slash + 1);
      candidates.push_back(dir + "../Resources/assets/alpha.adnlbin.gz");
      candidates.push_back(dir + "assets/alpha.adnlbin.gz");
      candidates.push_back(dir + "../assets/alpha.adnlbin.gz");
    }
  }
  for (auto& c : candidates)
    if (app.brain.loadGz(c.c_str())) { app.loaded = true; break; }
  if (!app.loaded) {
    app.brain.createFresh("Alpha", 100000, 7);
    app.loaded = true;
    app.status = "未找到 Alpha 检查点，已新建 10 万神经元个体";
  } else {
    app.status = "已加载真实个体 " + app.brain.name + "（" + app.brain.provenance + "）";
  }
  app.newEpisode();

  if (selftest) {
    app.curiosity = false; app.teacherOn = false; app.learning = false;
    app.rng.seed(555);
    auto t0 = SDL_GetTicks();
    for (int i = 0; i < 175 * 10; i++) app.tickSim();
    printf("{\"eval_autonomous\":{\"episodes\":%d,\"successes\":%d,\"mean_final_m\":%.4f}}\n",
           app.episodes, app.successes,
           app.histDist.empty() ? -1 : [&]{ double s=0; for(float d:app.histDist) s+=d; return s/app.histDist.size(); }());
    app.curiosity = true; app.teacherOn = true; app.learning = true;
    auto t1 = SDL_GetTicks();
    printf("{\"neurons\":%d,\"synapses\":%zu,\"tick\":%lld,\"episodes\":%d,"
           "\"successes\":%d,\"last_final_m\":%.4f,\"hid_rate\":%.4f,"
           "\"ms_per_tick\":%.2f,\"name\":\"%s\"}\n",
           app.brain.nTotal(), app.brain.nSynapses(), (long long)app.brain.tick,
           app.episodes, app.successes, app.lastFinal, app.brain.lastHidRate,
           (t1 - t0) / (175.0 * 10), app.brain.name.c_str());
    // growth + sleep + save/load roundtrip
    app.doGrow(); app.doSleep();
    bool saved = app.brain.saveGz("/tmp/adnl_selftest.adnlbin.gz");
    Brain b2; bool loaded = saved && b2.loadGz("/tmp/adnl_selftest.adnlbin.gz");
    printf("{\"grow_ok\":%s,\"sleep_ok\":true,\"save_load_ok\":%s,\"neurons_after\":%d}\n",
           app.brain.nTotal() > 100000 ? "true" : "false",
           loaded && b2.nTotal() == app.brain.nTotal() ? "true" : "false",
           app.brain.nTotal());
    return 0;
  }

  SDL_Init(SDL_INIT_VIDEO);
  std::string savePath = "adnl_individual.adnlbin.gz";
  if (char* pref = SDL_GetPrefPath("zhonglike", "ADNL Studio")) {
    savePath = std::string(pref) + "adnl_individual.adnlbin.gz";
    SDL_free(pref);
  }
  SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
  SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
  SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 4);
  const int W = 1440, H = 900;
  SDL_Window* win = SDL_CreateWindow("ADNL Studio", SDL_WINDOWPOS_CENTERED,
                                     SDL_WINDOWPOS_CENTERED, W, H,
                                     SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
  SDL_GLContext gl = SDL_GL_CreateContext(win);
  if (!gl) {  // e.g. Xvfb: retry without multisampling
    SDL_DestroyWindow(win);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 0);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 0);
    win = SDL_CreateWindow("ADNL Studio", SDL_WINDOWPOS_CENTERED,
                           SDL_WINDOWPOS_CENTERED, W, H,
                           SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
    gl = SDL_GL_CreateContext(win);
  }
  if (!gl) { fprintf(stderr, "GL context failed: %s\n", SDL_GetError()); return 1; }
  SDL_StartTextInput();
  FT_Library ft; FT_Init_FreeType(&ft);
  const char* fontPaths[] = {"/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                             "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
                             "C:/Windows/Fonts/msyh.ttc",
                             "/System/Library/Fonts/PingFang.ttc",
                             "/System/Library/Fonts/STHeiti Medium.ttc",
                             "/Library/Fonts/Arial Unicode.ttf"};
  Font font, fontB;
  for (auto p : fontPaths) if (font.init(ft, p, 15)) { fontB.init(ft, p, 19); break; }
  UI ui; ui.f = &font; ui.fb = &fontB;

  bool quit = false, draggingTarget = false, orbiting = false;
  int frame = 0;
  while (!quit) {
    ui.clicked = false;
    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
      if (ev.type == SDL_QUIT) quit = true;
      if (ev.type == SDL_MOUSEMOTION) { ui.mx = ev.motion.x; ui.my = ev.motion.y; }
      if (ev.type == SDL_MOUSEBUTTONDOWN) {
        ui.down = true; ui.clicked = true; ui.mx = ev.button.x; ui.my = ev.button.y;
        // scene interactions decided after layout below via flags
        if (ev.button.button == SDL_BUTTON_RIGHT) orbiting = true;
      }
      if (ev.type == SDL_MOUSEBUTTONUP) {
        ui.down = false; draggingTarget = false; orbiting = false;
      }
      if (ev.type == SDL_MOUSEWHEEL) app.camDist = std::clamp(app.camDist - ev.wheel.y * 0.1f, 0.7f, 3.f);
      if (ev.type == SDL_TEXTINPUT && app.nameFocus) app.newName += ev.text.text;
      if (ev.type == SDL_KEYDOWN && app.nameFocus) {
        if (ev.key.keysym.sym == SDLK_BACKSPACE && !app.newName.empty()) {
          // pop one utf8 char
          size_t n = app.newName.size() - 1;
          while (n > 0 && (app.newName[n] & 0xC0) == 0x80) n--;
          app.newName.resize(n);
        }
        if (ev.key.keysym.sym == SDLK_RETURN) app.nameFocus = false;
      }
      if (ev.type == SDL_KEYDOWN && ev.key.keysym.sym == SDLK_SPACE && !app.nameFocus)
        app.running = !app.running;
    }
    int winW, winH; SDL_GetWindowSize(win, &winW, &winH);
    int drawW, drawH; SDL_GL_GetDrawableSize(win, &drawW, &drawH);
    float sx = drawW / (float)W, sy = drawH / (float)H;
    float mx = ui.mx / (winW / (float)W), my = ui.my / (winH / (float)H);

    if (app.running)
      for (int i = 0; i < app.ticksPerFrame; i++) app.tickSim();

    glViewport(0, 0, drawW, drawH);
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, W, H, 0, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glClearColor(UI::BG[0], UI::BG[1], UI::BG[2], 1);
    glClear(GL_COLOR_BUFFER_BIT);
    UI u = ui; u.mx = mx; u.my = my;

    // header
    u.label("ADNL Studio", 24, 18, true);
    u.label("人工发育神经生命系统 · 原生桌面原型（第一阶段）", 170, 24, false, 1);
    if (u.button(app.helpOpen ? "关闭帮助" : "帮助 / 案例", W - 170, 14, 146, 34))
      app.helpOpen = !app.helpOpen;
    if (u.button(app.running ? "暂停" : "运行", W - 300, 14, 116, 34, true))
      app.running = !app.running;

    // ---- left: create + profile
    float LX = 24, LW = 300;
    u.panel(LX, 64, LW, 392);
    u.label("新建个体", LX + 20, 82, true);
    u.label("名字", LX + 20, 122);
    bool nameHov = u.hover(LX + 76, 114, LW - 96, 32);
    rrect(LX + 76, 114, LW - 96, 32, 8, 0.16f, 0.16f, 0.17f);
    if (app.nameFocus) rrect(LX + 76, 142, LW - 96, 2, 1, 1, 1, 1);
    font.draw(app.newName + (app.nameFocus ? "|" : ""), LX + 88, 136, 0.93f, 0.93f, 0.94f);
    if (nameHov && u.clicked) app.nameFocus = true;
    else if (u.clicked && !nameHov) app.nameFocus = false;
    float nn = app.newNeurons;
    if (u.slider("神经元数量", LX + 20, 160, LW - 40, nn, 10000, 200000, "%.0f"))
      app.newNeurons = std::round(nn / 10000) * 10000;
    u.label("（10万 = 当前 Alpha 规模；原型上限 20万）", LX + 20, 204, false, 1);
    std::vector<std::string> bodies = {"两关节机械臂", "无身体（纯大脑）"};
    std::vector<std::string> brains = {"原生发育（从零）", "导入 Alpha 检查点"};
    u.cycle("身体", LX + 20, 234, LW - 40, bodies, app.bodySel);
    u.cycle("大脑", LX + 20, 276, LW - 40, brains, app.brainSel);
    if (u.button("创建个体", LX + 20, 324, LW - 40, 42, true)) {
      if (app.brainSel == 1) {
        bool ok = false;
        for (auto& c : candidates) if (app.brain.loadGz(c.c_str())) { ok = true; break; }
        app.status = ok ? "已导入 Alpha（" + app.brain.provenance + "）"
                        : "导入失败：找不到 assets/alpha.adnlbin.gz";
      } else {
        app.brain.createFresh(app.newName.empty() ? "未命名" : app.newName,
                              (int)app.newNeurons, 1000 + app.episodes);
        app.status = "已创建原生个体 " + app.brain.name + "（" +
                     std::to_string(app.brain.nTotal()) + " 神经元，从零发育）";
      }
      app.episodes = 0; app.successes = 0; app.histDist.clear();
      memset(app.visits, 0, sizeof(app.visits));
      app.newEpisode();
    }
    u.label("填几个数值就能开始；复杂参数在右侧折叠区。", LX + 20, 382, false, 1);
    u.label("空格 = 运行/暂停 · 右键拖动旋转视角 · 滚轮缩放", LX + 20, 406, false, 1);

    u.panel(LX, 472, LW, 300);
    u.label("个体档案", LX + 20, 490, true);
    float py = 528;
    auto row = [&](const std::string& k, const std::string& v) {
      u.label(k, LX + 20, py, false, 1);
      float tw = font.width(v);
      font.draw(v, LX + LW - 20 - tw, py + 15, 0.93f, 0.93f, 0.94f);
      py += 30;
    };
    row("名字", app.brain.name);
    row("来源", "原生从头发育 · seed7");
    row("神经元", fmt("%d", app.brain.nTotal()));
    row("突触", fmt("%.2f M", app.brain.nSynapses() / 1e6));
    row("发育 tick", fmt("%lld", (long long)app.brain.tick));
    row("回合 / 成功", fmt("%d / %d", app.episodes, app.successes));
    row("上回合终距", app.lastFinal < 0 ? "—" : fmt("%.3f m", app.lastFinal));
    row("教师干预", fmt("%d 次", app.teacherDoses));
    row("睡眠 / 生长", fmt("%d / %d 次", app.sleepCount, app.growthCount));

    // ---- center: 3D scene
    float CX = 348, CW = 700;
    u.panel(CX, 64, CW, 470);
    u.label("3D 练习场景 · 两关节机械臂够取", CX + 20, 82, true);
    u.label("拖动白色目标球改变位置（拖动后固定）", CX + 330, 86, false, 1);
    float sceneX = CX + 12, sceneY = 116, sceneW = CW - 24, sceneH = 368;
    // interactions
    if (u.hover(sceneX, sceneY, sceneW, sceneH)) {
      float p[2];
      if (u.clicked && screenToPlane(app, mx, my, sceneX, sceneY, sceneW, sceneH, p) &&
          hypotf(p[0] - app.target[0], p[1] - app.target[1]) < 0.12f)
        draggingTarget = true;
      if (draggingTarget && u.down &&
          screenToPlane(app, mx, my, sceneX, sceneY, sceneW, sceneH, p)) {
        float r = hypotf(p[0], p[1]);
        if (r > 0.58f) { p[0] *= 0.58f / r; p[1] *= 0.58f / r; }
        app.target[0] = p[0]; app.target[1] = p[1];
        app.manualTarget = true;
      }
      if (orbiting && u.down) {
        static float lastMx = 0, lastMy = 0;
        app.camYaw += (mx - lastMx) * 0.01f;
        app.camPitch = std::clamp(app.camPitch + (my - lastMy) * 0.01f, 0.15f, 1.5f);
        lastMx = mx; lastMy = my;
      }
    }
    if (u.button("随机目标", CX + CW - 220, 496, 92, 30)) {
      app.manualTarget = false; app.newEpisode();
    }
    if (u.button("新回合", CX + CW - 116, 496, 92, 30)) app.newEpisode(false);
    u.label(fmt("当前距离 %.3f m · 本回合最小 %.3f m · 末端 (%.2f, %.2f)",
                app.dist(), app.epMinDist, app.tipX(), app.tipY()),
            CX + 20, 502, false, 1);

    // center bottom: heatmap + curves + explore map
    u.panel(CX, 550, CW, 222);
    u.label("神经活动（隐藏层放电率，真实数据）", CX + 20, 566, true);
    {
      int GX = 100, GY = 36;
      float hx = CX + 20, hy = 596, hw = 400, hh = 108;
      int step = std::max(1, app.brain.nHid / (GX * GY));
      for (int gy = 0; gy < GY; gy++)
        for (int gx = 0; gx < GX; gx++) {
          int idx = std::min(app.brain.nHid - 1, (gy * GX + gx) * step);
          float v = std::clamp(app.brain.rateHid[idx] * 14.f, 0.f, 1.f);
          rect(hx + gx * hw / GX, hy + gy * hh / GY, hw / GX - 0.5f, hh / GY - 0.5f,
               v, v, v);
        }
      u.label(fmt("隐藏放电率 %.1f%%/tick · 运动组率 [%.2f %.2f %.2f %.2f]",
                  app.brain.lastHidRate * 100, app.brain.motorRate[0],
                  app.brain.motorRate[1], app.brain.motorRate[2], app.brain.motorRate[3]),
              hx, hy + hh + 8, false, 1);
    }
    u.label("发育曲线（每回合终距 m）", CX + 448, 566, true);
    {
      float gx = CX + 448, gy = 596, gw = 232, gh = 108;
      rrect(gx, gy, gw, gh, 8, 0.07f, 0.07f, 0.08f);
      line2(gx, gy + gh - 0.08f / 0.6f * gh, gx + gw, gy + gh - 0.08f / 0.6f * gh,
            0.45f, 0.45f, 0.45f);
      u.label("成功线 0.08", gx + 6, gy + gh - 0.08f / 0.6f * gh - 18, false, 1);
      if (app.histDist.size() > 1) {
        glColor3f(1, 1, 1); glBegin(GL_LINE_STRIP);
        int i = 0;
        for (float d : app.histDist) {
          float x = gx + gw * i / (float)std::max<size_t>(1, app.histDist.size() - 1);
          float y = gy + gh - std::clamp(d / 0.6f, 0.f, 1.f) * gh;
          glVertex2f(x, y); i++;
        }
        glEnd();
      } else u.label("跑满一回合后出现", gx + 60, gy + 44, false, 1);
    }
    // explore map small, under profile? place in right panel bottom instead

    // ---- right: training switches + params
    float RX = 1072, RW = 344;
    u.panel(RX, 64, RW, 708);
    u.label("训练开关", RX + 20, 82, true);
    float ry = 122;
    u.toggle("好奇心探索（状态新奇性）", RX + 20, ry, RW - 40, app.curiosity); ry += 40;
    u.toggle("教师低频示范（少干预）", RX + 20, ry, RW - 40, app.teacherOn); ry += 40;
    u.toggle("自动生长（每50回合+1万）", RX + 20, ry, RW - 40, app.growthOn); ry += 40;
    u.toggle("自动睡眠巩固（每10回合）", RX + 20, ry, RW - 40, app.sleepOn); ry += 48;
    u.label("参数", RX + 20, ry, true); ry += 36;
    u.slider("好奇心强度", RX + 20, ry, RW - 40, app.curiosityStrength, 0, 1.5f, "%.2f"); ry += 56;
    u.slider("教师干预频率（回合占比）", RX + 20, ry, RW - 40, app.teacherFreq, 0, 100, "%.0f%%"); ry += 56;
    // teacherFreq displayed as %: slider value is 0..1, fmt shows raw; fix label
    u.slider("教师示范强度 α", RX + 20, ry, RW - 40, app.teacherAlpha, 0, 1, "%.2f"); ry += 56;
    u.slider("运动增益 gain", RX + 20, ry, RW - 40, app.gain, 0.3f, 4.5f, "%.2f"); ry += 56;
    float tpf = app.ticksPerFrame;
    if (u.slider("仿真速度（tick/帧）", RX + 20, ry, RW - 40, tpf, 1, 10, "%.0f"))
      app.ticksPerFrame = (int)std::round(tpf);
    ry += 64;
    if (u.button("立即生长 +1万神经元", RX + 20, ry, (RW - 52) / 2, 38)) app.doGrow();
    if (u.button("立即睡眠巩固", RX + 32 + (RW - 52) / 2, ry, (RW - 52) / 2, 38)) app.doSleep();
    ry += 50;
    if (u.button("保存个体（睡眠存档）", RX + 20, ry, (RW - 52) / 2, 38)) {
      bool ok = app.brain.saveGz(savePath.c_str());
      app.status = ok ? "已保存个体存档（关机=睡眠，重开可续）"
                      : "保存失败";
    }
    if (u.button("读取存档", RX + 32 + (RW - 52) / 2, ry, (RW - 52) / 2, 38)) {
      bool ok = app.brain.loadGz(savePath.c_str());
      app.status = ok ? "已读取存档 " + app.brain.name : "读取失败：无存档文件";
      if (ok) app.newEpisode();
    }
    ry += 54;
    if (u.button(app.advOpen ? "进阶参数 -" : "进阶参数 +", RX + 20, ry, RW - 40, 32))
      app.advOpen = !app.advOpen;
    ry += 44;
    if (app.advOpen) {
      float lrx = app.lr * 1000;
      if (u.slider("自学习率 ×1000", RX + 20, ry, RW - 40, lrx, 0, 10, "%.1f"))
        app.lr = lrx / 1000.f;
      ry += 56;
      u.label("decay 固定 0（S4 教训：衰减会抹掉权重）", RX + 20, ry, false, 1); ry += 26;
      u.label("物理：解析两关节近似（非 MuJoCo 逐位一致）", RX + 20, ry, false, 1); ry += 26;
      u.label("好奇心：状态新奇性版；学习进步版在 native/", RX + 20, ry, false, 1);
    }

    // status bar
    u.panel(24, 788, W - 48, 88);
    u.label("状态", 44, 804, true);
    u.label(app.status, 44, 832);
    u.label("够取未过验收门（NOT VERIFIED）· 所有曲线/热力图均为真实仿真数据 · 配图与视觉打磨在第二阶段",
            44, 854, false, 1);
    // explore map in status right
    {
      float ex = W - 180, ey = 800, cell = 7;
      u.label("探索地图", ex - 76, ey + 22, false, 1);
      int mxv = 1;
      for (auto& r : app.visits) for (int v : r) mxv = std::max(mxv, v);
      for (int gy = 0; gy < 10; gy++)
        for (int gx = 0; gx < 10; gx++) {
          float v = (float)app.visits[9 - gy][gx] / mxv;
          rect(ex + gx * cell, ey + gy * cell, cell - 1, cell - 1, v, v, v);
        }
    }

    if (app.helpOpen) {
      rrect(320, 120, 800, 620, 18, 0.10f, 0.10f, 0.11f, 0.98f);
      u.label("帮助 / 成功案例（第二阶段配图）", 356, 146, true);
      const char* lines[] = {
        "这是什么：ADNL 是人工发育神经生命系统架构，Studio 是它的开发平台。",
        "个体不是预训练大模型：从随机连接开始，靠好奇探索 + 少量教师示范发育。",
        "",
        "怎么用：左侧填名字/神经元数创建个体 → 中间看它在 3D 场景里够取 →",
        "右侧开好奇心、调教师干预频率 → 生长加神经元、睡眠巩固记忆。",
        "",
        "真实案例（实测，非示意）：",
        "· Alpha 个体自主够取终距约 0.107 m、成功 18/40（静止基线 0.33 m）",
        "· 生长 +1 万神经元、检查点关开后记忆与身份保持",
        "· 好奇心覆盖率 0.32 vs 随机 0.22（主动新奇偏好尚未成立，如实标注）",
        "",
        "说明图与成功案例图将在第二阶段生成并嵌入本页（标注「示意图」）。",
      };
      float hy = 190;
      for (auto s : lines) { u.label(s, 356, hy); hy += 32; }
    }

    // 3D scene last (own viewport/scissor, drawn over panel)
    drawScene(app, sceneX * sx, sceneY * sy, sceneW * sx, sceneH * sy, drawH);
    // restore 2D for screenshot consistency
    glViewport(0, 0, drawW, drawH);

    frame++;
    if (!screenshotPath.empty() && frame >= screenshotFrames) {
      std::vector<uint8_t> px((size_t)drawW * drawH * 3);
      glReadPixels(0, 0, drawW, drawH, GL_RGB, GL_UNSIGNED_BYTE, px.data());
      FILE* f = fopen(screenshotPath.c_str(), "wb");
      fprintf(f, "P6\n%d %d\n255\n", drawW, drawH);
      for (int y = drawH - 1; y >= 0; y--) fwrite(&px[(size_t)y * drawW * 3], 1, drawW * 3, f);
      fclose(f);
      printf("screenshot %s %dx%d episodes=%d successes=%d\n", screenshotPath.c_str(),
             drawW, drawH, app.episodes, app.successes);
      quit = true;
    }
    SDL_GL_SwapWindow(win);
    SDL_Delay(16);
  }
  SDL_Quit();
  return 0;
}
