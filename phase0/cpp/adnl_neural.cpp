// ADNL Phase 0 neural kernel: LIF point neurons (L1 fidelity), deterministic.
// Populations: input (encoded sensory channels, rate-coded currents)
//              hidden (recurrent-free random-feature layer in Phase 0)
//              motor (4 antagonistic groups x 16)
// Plasticity: teacher-guided delta-Hebbian (developmental scaffolding) on
//             input->motor and hidden->motor synapses; STDP trace terms are
//             included via pre/post traces. Plasticity can be frozen for
//             control experiments. No GUI, no external dependencies.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace {
constexpr int N_IN = 160;  // v0.2: + proprioceptive velocity channels
constexpr int N_H = 256;
constexpr int N_M = 64;
constexpr double DT = 0.002;  // 2 ms neural step (Phase 0)

struct Kernel {
  bool plastic = true;
  double lr = 0.02;
  double hm_scale = 0.1;  // hidden->motor lr factor (v0.2 stabilization)
  std::vector<double> W_im;  // [N_M x N_IN]
  std::vector<double> W_ih;  // [N_H x N_IN]
  std::vector<double> b_h;   // [N_H]
  std::vector<double> W_hm;  // [N_M x N_H]
  std::vector<double> Vh, Vm, Ih, Im, rate_m, elig;  // elig: normalized eligibility trace (v0.2)
  std::vector<int> ref_h, ref_m;
  uint64_t tick = 0;
  uint64_t spikes_h = 0, spikes_m = 0;
};

double clip(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
}  // namespace

extern "C" {

void* adnl_create(uint64_t seed, int plastic, double lr) {
  auto* k = new Kernel();
  k->plastic = plastic != 0;
  k->lr = lr;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> n_small(0.0, 0.02), n_ih(0.0, 0.3), n_b(0.0, 0.3);
  k->W_im.resize(N_M * N_IN);
  for (auto& w : k->W_im) w = n_small(rng);
  k->W_ih.resize(N_H * N_IN);
  for (auto& w : k->W_ih) w = n_ih(rng);
  k->b_h.resize(N_H);
  for (auto& w : k->b_h) w = n_b(rng);
  k->W_hm.resize(N_M * N_H);
  for (auto& w : k->W_hm) w = n_small(rng);
  k->Vh.assign(N_H, 0); k->Vm.assign(N_M, 0); k->elig.assign(N_IN, 0);
  k->Ih.assign(N_H, 0); k->Im.assign(N_M, 0); k->rate_m.assign(N_M, 0);
  k->ref_h.assign(N_H, 0); k->ref_m.assign(N_M, 0);
  return k;
}

void adnl_destroy(void* h) { delete static_cast<Kernel*>(h); }
void adnl_set_plastic(void* h, int plastic) { static_cast<Kernel*>(h)->plastic = plastic != 0; }
void adnl_set_lr(void* h, double lr) { static_cast<Kernel*>(h)->lr = lr; }
void adnl_set_hm_scale(void* h, double s) { static_cast<Kernel*>(h)->hm_scale = s; }
// Weight export/import for SWA (weight averaging) in the experiment layer.
int adnl_wim_size() { return N_M * N_IN; }
void adnl_get_wim(void* h, double* out) {
  auto* k = static_cast<Kernel*>(h);
  for (size_t i = 0; i < k->W_im.size(); ++i) out[i] = k->W_im[i];
}
void adnl_set_wim(void* h, const double* in) {
  auto* k = static_cast<Kernel*>(h);
  for (size_t i = 0; i < k->W_im.size(); ++i) k->W_im[i] = in[i];
}
uint64_t adnl_tick(void* h) { return static_cast<Kernel*>(h)->tick; }
uint64_t adnl_spikes(void* h) {
  auto* k = static_cast<Kernel*>(h);
  return k->spikes_h + k->spikes_m;
}
double adnl_weight_norm(void* h) {
  auto* k = static_cast<Kernel*>(h);
  double s = 0;
  for (double w : k->W_im) s += w * w;
  for (double w : k->W_hm) s += w * w;
  return std::sqrt(s);
}

// input: N_IN floats in [0,1]; teacher: 4 floats in [0,1] or nullptr;
// out_motor_spikes: N_M bytes (0/1).
void adnl_step(void* h, const float* input, const float* teacher, uint8_t* out_motor_spikes) {
  auto* k = static_cast<Kernel*>(h);
  const double decay = std::exp(-DT / 0.020);
  const double idecay = std::exp(-DT / 0.006);
  // Hidden layer
  std::vector<uint8_t> sp_h(N_H, 0);
  for (int i = 0; i < N_H; ++i) {
    double drive = k->b_h[i] * 0.02;
    const double* row = &k->W_ih[i * N_IN];
    double acc = 0;
    for (int j = 0; j < N_IN; ++j) acc += row[j] * input[j];
    k->Ih[i] = k->Ih[i] * idecay + acc * 0.10 + drive;
    k->Vh[i] = k->Vh[i] * decay + k->Ih[i] * 0.12;
    if (k->ref_h[i] > 0) { k->Vh[i] = 0; k->ref_h[i]--; }
    if (k->Vh[i] >= 1.0) { sp_h[i] = 1; k->Vh[i] = 0; k->ref_h[i] = 2; k->spikes_h++; }
  }
  // Motor layer
  for (int i = 0; i < N_M; ++i) {
    double acc = 0;
    const double* row_im = &k->W_im[i * N_IN];
    for (int j = 0; j < N_IN; ++j) acc += row_im[j] * input[j];
    double acc_h = 0;
    const double* row_hm = &k->W_hm[i * N_H];
    for (int j = 0; j < N_H; ++j) if (sp_h[j]) acc_h += row_hm[j];
    k->Im[i] = k->Im[i] * idecay + acc * 1.0 + acc_h * 0.15;
    double drive = 0.13 + ((i % 16) - 7.5) * 0.012;  // tonic + staggered thresholds
    (void)teacher;
    k->Vm[i] = k->Vm[i] * decay + k->Im[i] * 0.40 + drive;
    if (k->ref_m[i] > 0) { k->Vm[i] = 0; k->ref_m[i]--; }
    uint8_t sp = 0;
    if (k->Vm[i] >= 1.0) { sp = 1; k->Vm[i] = 0; k->ref_m[i] = 2; k->spikes_m++; }
    k->rate_m[i] = k->rate_m[i] * std::exp(-DT / 0.050) + (sp ? 1.0 : 0.0);
    out_motor_spikes[i] = sp;
  }
  // v0.2 plasticity: signed contrastive delta + normalized eligibility trace
  // + torque-magnitude gate (ported from enhance_v2.py formal config).
  {
    const double edecay = std::exp(-DT / 0.080);
    for (int j = 0; j < N_IN; ++j)
      k->elig[j] = k->elig[j] * edecay + input[j] * (1.0 - edecay);
  }
  if (k->plastic && teacher) {
    double rm[4] = {0, 0, 0, 0};
    for (int i = 0; i < N_M; ++i) rm[i / 16] += k->rate_m[i] / 16.0 / 5.0;
    const double s_des[2] = {(teacher[0] - teacher[1]) / 2.0, (teacher[2] - teacher[3]) / 2.0};
    const double s_act[2] = {rm[0] - rm[1], rm[2] - rm[3]};
    for (int i = 0; i < N_M; ++i) {
      const int joint = (i / 16) / 2;
      const double sign = ((i / 16) % 2 == 0) ? 1.0 : -1.0;
      const double gate = clip(std::fabs(s_des[joint]) / 0.15, 0.0, 1.0);
      const double delta = sign * (s_des[joint] - s_act[joint]) * gate;
      double* row_im = &k->W_im[i * N_IN];
      for (int j = 0; j < N_IN; ++j)
        row_im[j] = clip(row_im[j] + k->lr * delta * k->elig[j] - 0.0002 * row_im[j], -2.0, 2.0);
      double* row_hm = &k->W_hm[i * N_H];
      for (int j = 0; j < N_H; ++j)
        row_hm[j] = clip(row_hm[j] + k->lr * k->hm_scale * delta * (sp_h[j] ? 1.0 : 0.0) - 0.0002 * row_hm[j], -2.0, 2.0);
    }
  }
  k->tick++;
}

// Checkpoint: binary, versioned. Returns 0 on success.
int adnl_save(void* h, const char* path) {
  auto* k = static_cast<Kernel*>(h);
  std::ofstream f(path, std::ios::binary);
  if (!f) return 1;
  const char magic[8] = {'A','D','N','L','C','K','0','2'};
  f.write(magic, 8);
  f.write(reinterpret_cast<const char*>(&k->tick), sizeof(k->tick));
  f.write(reinterpret_cast<const char*>(&k->spikes_h), sizeof(k->spikes_h));
  f.write(reinterpret_cast<const char*>(&k->spikes_m), sizeof(k->spikes_m));
  auto write_vec = [&](const std::vector<double>& v) {
    f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(double));
  };
  write_vec(k->W_im); write_vec(k->W_ih); write_vec(k->b_h); write_vec(k->W_hm);
  write_vec(k->Vh); write_vec(k->Vm); write_vec(k->Ih); write_vec(k->Im); write_vec(k->rate_m); write_vec(k->elig);
  f.write(reinterpret_cast<const char*>(k->ref_h.data()), k->ref_h.size() * sizeof(int));
  f.write(reinterpret_cast<const char*>(k->ref_m.data()), k->ref_m.size() * sizeof(int));
  return f.good() ? 0 : 2;
}

int adnl_load(void* h, const char* path) {
  auto* k = static_cast<Kernel*>(h);
  std::ifstream f(path, std::ios::binary);
  if (!f) return 1;
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "ADNLCK02", 8) != 0) return 3;
  f.read(reinterpret_cast<char*>(&k->tick), sizeof(k->tick));
  f.read(reinterpret_cast<char*>(&k->spikes_h), sizeof(k->spikes_h));
  f.read(reinterpret_cast<char*>(&k->spikes_m), sizeof(k->spikes_m));
  auto read_vec = [&](std::vector<double>& v) {
    f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(double));
  };
  read_vec(k->W_im); read_vec(k->W_ih); read_vec(k->b_h); read_vec(k->W_hm);
  read_vec(k->Vh); read_vec(k->Vm); read_vec(k->Ih); read_vec(k->Im); read_vec(k->rate_m); read_vec(k->elig);
  f.read(reinterpret_cast<char*>(k->ref_h.data()), k->ref_h.size() * sizeof(int));
  f.read(reinterpret_cast<char*>(k->ref_m.data()), k->ref_m.size() * sizeof(int));
  return f.good() ? 0 : 2;
}

}  // extern "C"
