// ADNL native SNN engine (C++20 port of native/core.py equations).
// LIF populations: sensory / hidden-memory / motor / modulation, sparse CSR.
// Plasticity: teacher delta-Hebbian + reward three-factor (centered dev).
// No external base model; imported checkpoint weights keep their provenance
// label in the UI (Alpha = native-from-scratch individual, seed 7 lineage).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <zlib.h>

struct CSR {
  int rows = 0, cols = 0;
  std::vector<int32_t> indptr;   // rows+1
  std::vector<int32_t> indices;  // nnz
  std::vector<float> data;       // nnz
  size_t nnz() const { return data.size(); }
  void spmv(const float* x, float* y) const {  // y = A x (overwrite)
#pragma omp parallel for schedule(static) if(rows > 4000)
    for (int r = 0; r < rows; r++) {
      float s = 0.f;
      for (int32_t k = indptr[r]; k < indptr[r + 1]; k++) s += data[k] * x[indices[k]];
      y[r] = s;
    }
  }
};

// Build CSR from COO triplets.
static CSR csrFromCOO(int rows, int cols, std::vector<int32_t>& pr,
                      std::vector<int32_t>& pc, std::vector<float>& pv) {
  CSR m; m.rows = rows; m.cols = cols;
  std::vector<int32_t> order(pr.size());
  for (size_t i = 0; i < order.size(); i++) order[i] = (int32_t)i;
  std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    return pr[a] != pr[b] ? pr[a] < pr[b] : pc[a] < pc[b];
  });
  m.indptr.assign(rows + 1, 0);
  for (auto i : order) m.indptr[pr[i] + 1]++;
  for (int r = 0; r < rows; r++) m.indptr[r + 1] += m.indptr[r];
  m.indices.resize(pr.size()); m.data.resize(pr.size());
  std::vector<int32_t> cur = m.indptr;
  for (auto i : order) { int32_t k = cur[pr[i]]++; m.indices[k] = pc[i]; m.data[k] = pv[i]; }
  return m;
}

// Same distribution as core.py _sparse: centred sign (0.8*+0.5, 0.2*-2.0).
static CSR makeSparse(std::mt19937_64& rng, int nPost, int nPre, int fanout, float wScale) {
  std::uniform_int_distribution<int> postD(0, nPost - 1);
  std::uniform_real_distribution<float> u01(0.f, 1.f);
  std::vector<int32_t> pr, pc; std::vector<float> pv;
  pr.reserve((size_t)nPre * fanout); pc.reserve(pr.capacity()); pv.reserve(pr.capacity());
  for (int pre = 0; pre < nPre; pre++)
    for (int f = 0; f < fanout; f++) {
      float sign = u01(rng) < 0.8f ? 0.5f : -2.0f;
      pr.push_back(postD(rng)); pc.push_back(pre);
      pv.push_back(u01(rng) * wScale * sign);
    }
  return csrFromCOO(nPost, nPre, pr, pc, pv);
}
static CSR makeSparseNNZ(std::mt19937_64& rng, int nPost, int nPre, size_t nnz, float wScale) {
  std::uniform_int_distribution<int> postD(0, nPost - 1), preD(0, nPre - 1);
  std::uniform_real_distribution<float> u01(0.f, 1.f);
  std::vector<int32_t> pr, pc; std::vector<float> pv;
  pr.reserve(nnz); pc.reserve(nnz); pv.reserve(nnz);
  for (size_t i = 0; i < nnz; i++) {
    float sign = u01(rng) < 0.8f ? 0.5f : -2.0f;
    pr.push_back(postD(rng)); pc.push_back(preD(rng));
    pv.push_back(u01(rng) * wScale * sign);
  }
  return csrFromCOO(nPost, nPre, pr, pc, pv);
}

struct Brain {
  std::string name = "Alpha";
  std::string provenance = "原生从头发育";
  int seed = 7;
  int nSens = 0, nHid = 0, nMotor = 0, nMod = 0;
  CSR Wsh, Whh, Wmh, Whmod, Wmodh;
  std::vector<float> vH, vM, vMod, thrH, thrM, traceSens, eligHid, rateHid;
  std::vector<float> hidSpk, modSpk, sensSpk;
  std::vector<int8_t> refH, refM;
  float motorRate[4] = {0, 0, 0, 0};
  float modRate = 0.f, lastHidRate = 0.f;
  int64_t tick = 0, spikesTotal = 0;
  std::mt19937_64 rng{12345};
  // plastic-update helpers for Wmh (post group / pre per nnz, CSR order)
  std::vector<int32_t> mhGroup, mhPre;

  int nTotal() const { return nSens + nHid + nMotor + nMod; }
  size_t nSynapses() const {
    return Wsh.nnz() + Whh.nnz() + Wmh.nnz() + Whmod.nnz() + Wmodh.nnz();
  }
  void rebuildHelpers() {
    mhGroup.resize(Wmh.nnz()); mhPre.resize(Wmh.nnz());
    int per = std::max(1, nMotor / 4);
    for (int r = 0; r < Wmh.rows; r++)
      for (int32_t k = Wmh.indptr[r]; k < Wmh.indptr[r + 1]; k++) {
        mhGroup[k] = std::min(3, r / per); mhPre[k] = Wmh.indices[k];
      }
  }
  void allocState() {
    vH.assign(nHid, 0); vM.assign(nMotor, 0); vMod.assign(nMod, 0);
    thrH.assign(nHid, 1.f); thrM.resize(nMotor);
    for (int i = 0; i < nMotor; i++)
      thrM[i] = 0.7f + 0.6f * (float)(i % (nMotor / 4)) / std::max(1, nMotor / 4 - 1);
    traceSens.assign(nSens, 0); eligHid.assign(nHid, 0); rateHid.assign(nHid, 0);
    hidSpk.assign(nHid, 0); modSpk.assign(nMod, 0); sensSpk.assign(nSens, 0);
    refH.assign(nHid, 0); refM.assign(nMotor, 0);
  }
  // Fresh individual at a chosen scale (proportions of core.py 20/60/10/10).
  void createFresh(const std::string& nm, int totalNeurons, int seed_) {
    name = nm; seed = seed_; provenance = "原生从头发育（新建）";
    nSens = totalNeurons / 5; nMotor = totalNeurons / 10; nMod = totalNeurons / 10;
    nHid = totalNeurons - nSens - nMotor - nMod;
    std::mt19937_64 r((uint64_t)seed * 2654435761ull + 97);
    Wsh = makeSparse(r, nHid, nSens, 50, 0.24f);
    Whh = makeSparse(r, nHid, nHid, 100, 0.06f);
    Wmh = makeSparse(r, nMotor, nHid, 25, 0.05f);
    Whmod = makeSparse(r, nHid, nMod, 50, 0.03f);
    Wmodh = makeSparse(r, nMod, nHid, 10, 0.05f);
    tick = 0; spikesTotal = 0;
    rng.seed((uint64_t)seed + 99991);
    allocState(); rebuildHelpers();
  }
  void resetState() {
    std::fill(vH.begin(), vH.end(), 0.f); std::fill(vM.begin(), vM.end(), 0.f);
    std::fill(vMod.begin(), vMod.end(), 0.f);
    std::fill(refH.begin(), refH.end(), 0); std::fill(refM.begin(), refM.end(), 0);
    std::fill(traceSens.begin(), traceSens.end(), 0.f);
    std::fill(eligHid.begin(), eligHid.end(), 0.f);
    std::fill(hidSpk.begin(), hidSpk.end(), 0.f);
    std::fill(modSpk.begin(), modSpk.end(), 0.f);
    motorRate[0] = motorRate[1] = motorRate[2] = motorRate[3] = 0;
  }
  // 8 vars -> sensory spikes (population code, same as core.py encode).
  void encode(const float vals8[8]) {
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    int per = nSens / 8;
    for (int i = 0; i < 8; i++) {
      float v = std::clamp(vals8[i], -1.f, 1.f);
      for (int j = 0; j < per; j++) {
        float c = -1.f + 2.f * (float)j / std::max(1, per - 1);
        float d = c - v;
        float act = std::exp(-(d * d) / (2 * 0.18f * 0.18f)) * 0.55f;
        sensSpk[i * per + j] = u01(rng) < act ? 1.f : 0.f;
      }
    }
  }
  // One neural tick (equations ported from core.py step()).
  void step(float modDrive = 0.f, const float* motorBias = nullptr, float thrMRate = 0.02f) {
    tick++;
    for (int i = 0; i < nSens; i++) traceSens[i] = traceSens[i] * 0.92f + 0.08f * sensSpk[i];
    static thread_local std::vector<float> Ih, tmp, Imod, Im;
    Ih.resize(nHid); tmp.resize(nHid);
    Wsh.spmv(sensSpk.data(), Ih.data());
    Whh.spmv(hidSpk.data(), tmp.data());
    for (int i = 0; i < nHid; i++) Ih[i] += tmp[i];
    Whmod.spmv(modSpk.data(), tmp.data());
    int spkH = 0;
    for (int i = 0; i < nHid; i++) {
      vH[i] = vH[i] * 0.90f + Ih[i] + tmp[i];
      bool spk = vH[i] >= thrH[i] && refH[i] <= 0;
      if (spk) { vH[i] = 0; refH[i] = 2; spkH++; }
      else if (refH[i] > 0) refH[i]--;
      hidSpk[i] = spk ? 1.f : 0.f;
      thrH[i] = std::clamp(thrH[i] + 0.03f * (hidSpk[i] - 0.05f), 0.4f, 2.5f);
      eligHid[i] = eligHid[i] * 0.96f + 0.04f * hidSpk[i];
      rateHid[i] = rateHid[i] * 0.98f + 0.02f * hidSpk[i];
    }
    lastHidRate = nHid ? (float)spkH / nHid : 0.f;
    Imod.resize(nMod);
    Wmodh.spmv(hidSpk.data(), Imod.data());
    int spkMod = 0;
    for (int i = 0; i < nMod; i++) {
      vMod[i] = vMod[i] * 0.92f + Imod[i] + modDrive;
      bool spk = vMod[i] >= 1.0f;
      if (spk) { vMod[i] = 0; spkMod++; }
      modSpk[i] = spk ? 1.f : 0.f;
    }
    modRate = 0.95f * modRate + 0.05f * (nMod ? (float)spkMod / nMod : 0.f);
    Im.resize(nMotor);
    Wmh.spmv(hidSpk.data(), Im.data());
    int per = std::max(1, nMotor / 4);
    float group[4] = {0, 0, 0, 0};
    int spkM = 0;
    for (int i = 0; i < nMotor; i++) {
      float bias = motorBias ? motorBias[std::min(3, i / per)] : 0.f;
      vM[i] = vM[i] * 0.90f + Im[i] + 0.07f + bias;
      bool spk = vM[i] >= thrM[i] && refM[i] <= 0;
      if (spk) { vM[i] = 0; refM[i] = 2; spkM++; group[std::min(3, i / per)] += 1.f; }
      else if (refM[i] > 0) refM[i]--;
      thrM[i] = std::clamp(thrM[i] + thrMRate * ((spk ? 1.f : 0.f) - 0.035f), 0.3f, 2.0f);
    }
    for (int g = 0; g < 4; g++)
      motorRate[g] = 0.90f * motorRate[g] + 0.10f * (group[g] / per) * 10.f;
    spikesTotal += spkH + spkM + spkMod;
  }
  void torque(float gain, float out[2]) const {
    out[0] = (motorRate[0] - motorRate[1]) * gain;
    out[1] = (motorRate[2] - motorRate[3]) * gain;
  }
  void learnTeacher(const float teacherAct[4], float lr = 0.03f, float decay = 0.f) {
    float err[4];
    for (int g = 0; g < 4; g++) err[g] = teacherAct[g] - motorRate[g];
    for (size_t k = 0; k < Wmh.nnz(); k++) {
      float d = lr * err[mhGroup[k]] * eligHid[mhPre[k]];
      Wmh.data[k] = std::clamp(Wmh.data[k] + d - decay * Wmh.data[k], -0.6f, 0.6f);
    }
  }
  void learnReward(float reward, float lr = 0.003f, float devCap = 0.2f) {
    if (reward == 0) return;
    float mean = (motorRate[0] + motorRate[1] + motorRate[2] + motorRate[3]) / 4.f;
    float dev[4];
    for (int g = 0; g < 4; g++) dev[g] = std::clamp(motorRate[g] - mean, -devCap, devCap);
    for (size_t k = 0; k < Wmh.nnz(); k++) {
      float d = lr * reward * dev[mhGroup[k]] * eligHid[mhPre[k]];
      Wmh.data[k] = std::clamp(Wmh.data[k] + d, -0.6f, 0.6f);
    }
  }
  // Developmental growth: add hidden neurons, old weights preserved.
  int grow(int deltaHid) {
    if (deltaHid <= 0) return 0;
    std::mt19937_64 r((uint64_t)seed + 777 + (uint64_t)tick);
    auto expand = [&](CSR& m, int newRows, int newCols, size_t addNNZ, float wScale) {
      std::vector<int32_t> pr, pc; std::vector<float> pv;
      pr.reserve(m.nnz() + addNNZ); pc.reserve(pr.capacity()); pv.reserve(pr.capacity());
      for (int row = 0; row < m.rows; row++)
        for (int32_t k = m.indptr[row]; k < m.indptr[row + 1]; k++) {
          pr.push_back(row); pc.push_back(m.indices[k]); pv.push_back(m.data[k]);
        }
      // new entries only in the added row/column bands
      std::uniform_real_distribution<float> u01(0.f, 1.f);
      for (size_t i = 0; i < addNNZ; i++) {
        int row, col;
        if (newRows > m.rows && (newCols == m.cols || (i & 1))) {
          row = m.rows + (int)(r() % (uint64_t)(newRows - m.rows));
          col = (int)(r() % (uint64_t)newCols);
        } else {
          row = (int)(r() % (uint64_t)m.rows);
          col = m.cols + (int)(r() % (uint64_t)(newCols - m.cols));
        }
        float sign = u01(r) < 0.8f ? 0.5f : -2.0f;
        pr.push_back(row); pc.push_back(col); pv.push_back(u01(r) * wScale * sign);
      }
      m = csrFromCOO(newRows, newCols, pr, pc, pv);
    };
    int old = nHid, nw = old + deltaHid;
    expand(Wsh, nw, nSens, (size_t)deltaHid * 17, 0.24f);
    expand(Whh, nw, nw, (size_t)deltaHid * 200, 0.06f);
    expand(Wmh, nMotor, nw, (size_t)deltaHid * 25, 0.05f);
    expand(Wmodh, nMod, nw, (size_t)deltaHid * 10, 0.05f);
    expand(Whmod, nw, nMod, (size_t)deltaHid * 8, 0.03f);
    auto ext = [&](std::vector<float>& a, float fill = 0.f) { a.resize(nw, fill); };
    ext(vH); ext(thrH, 1.f); ext(eligHid); ext(rateHid); ext(hidSpk);
    refH.resize(nw, 0);
    nHid = nw;
    rebuildHelpers();
    return deltaHid;
  }
  // ---- binary checkpoint (gzip), shared with tools/export_checkpoint.py
  bool saveGz(const std::string& path) const;
  bool loadGz(const std::string& path);
};

namespace binio {
struct Writer {
  gzFile f;
  bool ok = true;
  void raw(const void* p, size_t n) { if (gzwrite(f, p, (unsigned)n) <= 0) ok = false; }
  template <class T> void val(T v) { raw(&v, sizeof(T)); }
  void str(const std::string& s) { val<int32_t>((int32_t)s.size()); raw(s.data(), s.size()); }
  void csr(const CSR& m) {
    val<int32_t>(m.rows); val<int32_t>(m.cols); val<int64_t>((int64_t)m.nnz());
    raw(m.indptr.data(), m.indptr.size() * 4);
    int idx16 = m.cols < 65536 ? 1 : 0;
    val<int32_t>(idx16);
    if (idx16) { for (auto v : m.indices) val<uint16_t>((uint16_t)v); }
    else raw(m.indices.data(), m.indices.size() * 4);
    raw(m.data.data(), m.data.size() * 4);
  }
  void fvec(const std::vector<float>& v) {
    val<int64_t>((int64_t)v.size()); raw(v.data(), v.size() * 4);
  }
};
struct Reader {
  gzFile f;
  bool ok = true;
  void raw(void* p, size_t n) { if (gzread(f, p, (unsigned)n) != (int)n) ok = false; }
  template <class T> T val() { T v{}; raw(&v, sizeof(T)); return v; }
  std::string str() {
    int32_t n = val<int32_t>(); std::string s(n, 0); raw(s.data(), n); return s;
  }
  CSR csr() {
    CSR m; m.rows = val<int32_t>(); m.cols = val<int32_t>();
    int64_t nnz = val<int64_t>();
    m.indptr.resize(m.rows + 1); raw(m.indptr.data(), m.indptr.size() * 4);
    int idx16 = val<int32_t>();
    m.indices.resize(nnz);
    if (idx16) { for (int64_t i = 0; i < nnz; i++) m.indices[i] = val<uint16_t>(); }
    else raw(m.indices.data(), nnz * 4);
    m.data.resize(nnz); raw(m.data.data(), nnz * 4);
    return m;
  }
  std::vector<float> fvec() {
    int64_t n = val<int64_t>(); std::vector<float> v(n); raw(v.data(), n * 4); return v;
  }
};
}  // namespace binio

inline bool Brain::saveGz(const std::string& path) const {
  gzFile f = gzopen(path.c_str(), "wb6");
  if (!f) return false;
  binio::Writer w{f};
  w.raw("ADNLBIN1", 8);
  w.str(name); w.str(provenance);
  w.val<int32_t>(seed); w.val<int64_t>(tick); w.val<int64_t>(spikesTotal);
  w.val<int32_t>(nSens); w.val<int32_t>(nHid); w.val<int32_t>(nMotor); w.val<int32_t>(nMod);
  w.csr(Wsh); w.csr(Whh); w.csr(Wmh); w.csr(Whmod); w.csr(Wmodh);
  w.fvec(vH); w.fvec(vM); w.fvec(vMod); w.fvec(thrH); w.fvec(thrM);
  w.fvec(traceSens); w.fvec(eligHid); w.fvec(rateHid);
  for (int g = 0; g < 4; g++) w.val<float>(motorRate[g]);
  gzclose(f);
  return w.ok;
}
inline bool Brain::loadGz(const std::string& path) {
  gzFile f = gzopen(path.c_str(), "rb");
  if (!f) return false;
  binio::Reader r{f};
  char magic[8]; r.raw(magic, 8);
  if (memcmp(magic, "ADNLBIN1", 8) != 0) { gzclose(f); return false; }
  name = r.str(); provenance = r.str();
  seed = r.val<int32_t>(); tick = r.val<int64_t>(); spikesTotal = r.val<int64_t>();
  nSens = r.val<int32_t>(); nHid = r.val<int32_t>();
  nMotor = r.val<int32_t>(); nMod = r.val<int32_t>();
  Wsh = r.csr(); Whh = r.csr(); Wmh = r.csr(); Whmod = r.csr(); Wmodh = r.csr();
  vH = r.fvec(); vM = r.fvec(); vMod = r.fvec(); thrH = r.fvec(); thrM = r.fvec();
  traceSens = r.fvec(); eligHid = r.fvec(); rateHid = r.fvec();
  for (int g = 0; g < 4; g++) motorRate[g] = r.val<float>();
  gzclose(f);
  if (!r.ok) return false;
  hidSpk.assign(nHid, 0); modSpk.assign(nMod, 0); sensSpk.assign(nSens, 0);
  refH.assign(nHid, 0); refM.assign(nMotor, 0);
  rng.seed((uint64_t)seed + 99991 + (uint64_t)tick);
  rebuildHelpers();
  return true;
}
