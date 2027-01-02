#include "system/loggerd/storage_uploader/crypto.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace storage {

namespace {

// OpenSSL 3.x ABI constants (verified on OpenSSL 3.0.13 and 3.5.10).
constexpr int kEvpCtrlAeadSetIvlen = 0x9;
constexpr int kEvpCtrlAeadGetTag = 0x10;
constexpr int kEvpPkeyX25519 = 1034;

struct LibCrypto {
  void *handle = nullptr;

  void *(*EVP_MD_CTX_new)() = nullptr;
  void (*EVP_MD_CTX_free)(void *) = nullptr;
  int (*EVP_DigestInit_ex)(void *, const void *, void *) = nullptr;
  int (*EVP_DigestUpdate)(void *, const void *, size_t) = nullptr;
  int (*EVP_DigestFinal_ex)(void *, unsigned char *, unsigned int *) = nullptr;
  int (*EVP_DigestFinalXOF)(void *, unsigned char *, size_t) = nullptr;
  const void *(*EVP_sha256)() = nullptr;
  const void *(*EVP_sha384)() = nullptr;
  const void *(*EVP_sha3_256)() = nullptr;
  const void *(*EVP_sha3_512)() = nullptr;
  const void *(*EVP_shake128)() = nullptr;
  const void *(*EVP_shake256)() = nullptr;
  unsigned char *(*HMAC)(const void *, const void *, int, const unsigned char *, size_t, unsigned char *, unsigned int *) = nullptr;

  void *(*EVP_CIPHER_CTX_new)() = nullptr;
  void (*EVP_CIPHER_CTX_free)(void *) = nullptr;
  int (*EVP_EncryptInit_ex)(void *, const void *, void *, const unsigned char *, const unsigned char *) = nullptr;
  int (*EVP_EncryptUpdate)(void *, unsigned char *, int *, const unsigned char *, int) = nullptr;
  int (*EVP_EncryptFinal_ex)(void *, unsigned char *, int *) = nullptr;
  int (*EVP_CIPHER_CTX_ctrl)(void *, int, int, void *) = nullptr;
  const void *(*EVP_aes_256_ctr)() = nullptr;
  const void *(*EVP_aes_256_gcm)() = nullptr;

  int (*RAND_bytes)(unsigned char *, int) = nullptr;

  void *(*EVP_PKEY_new_raw_public_key)(int, void *, const unsigned char *, size_t) = nullptr;
  int (*EVP_PKEY_get_raw_public_key)(const void *, unsigned char *, size_t *) = nullptr;
  void (*EVP_PKEY_free)(void *) = nullptr;
  void *(*EVP_PKEY_CTX_new)(void *, void *) = nullptr;
  void *(*EVP_PKEY_CTX_new_id)(int, void *) = nullptr;
  void (*EVP_PKEY_CTX_free)(void *) = nullptr;
  int (*EVP_PKEY_keygen_init)(void *) = nullptr;
  int (*EVP_PKEY_keygen)(void *, void **) = nullptr;
  int (*EVP_PKEY_derive_init)(void *) = nullptr;
  int (*EVP_PKEY_derive_set_peer)(void *, void *) = nullptr;
  int (*EVP_PKEY_derive)(void *, unsigned char *, size_t *) = nullptr;

  // Optional OpenSSL 3.5+ native ML-DSA-65 verification.
  void *(*EVP_PKEY_new_raw_public_key_ex)(void *, const char *, const char *, const unsigned char *, size_t) = nullptr;
  int (*EVP_DigestVerifyInit)(void *, void **, const void *, void *, void *) = nullptr;
  int (*EVP_DigestVerify)(void *, const unsigned char *, size_t, const unsigned char *, size_t) = nullptr;

  template <typename T>
  void load_req(T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(handle, name));
    if (!fn) {
      throw std::runtime_error(std::string("libcrypto missing symbol: ") + name);
    }
  }

  template <typename T>
  void load_opt(T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(handle, name));
  }
};

const LibCrypto &crypto_api() {
  static LibCrypto api;
  static std::once_flag once;
  std::call_once(once, []() {
#if defined(__APPLE__)
    const char *candidates[] = {"libcrypto.3.dylib", "libcrypto.dylib"};
#else
    const char *candidates[] = {"libcrypto.so.3", "libcrypto.so"};
#endif
    for (const char *name : candidates) {
      api.handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
      if (api.handle) break;
    }
    if (!api.handle) {
      throw std::runtime_error("failed to load libcrypto.so.3");
    }
    api.load_req(api.EVP_MD_CTX_new, "EVP_MD_CTX_new");
    api.load_req(api.EVP_MD_CTX_free, "EVP_MD_CTX_free");
    api.load_req(api.EVP_DigestInit_ex, "EVP_DigestInit_ex");
    api.load_req(api.EVP_DigestUpdate, "EVP_DigestUpdate");
    api.load_req(api.EVP_DigestFinal_ex, "EVP_DigestFinal_ex");
    api.load_req(api.EVP_DigestFinalXOF, "EVP_DigestFinalXOF");
    api.load_req(api.EVP_sha256, "EVP_sha256");
    api.load_req(api.EVP_sha384, "EVP_sha384");
    api.load_req(api.EVP_sha3_256, "EVP_sha3_256");
    api.load_req(api.EVP_sha3_512, "EVP_sha3_512");
    api.load_req(api.EVP_shake128, "EVP_shake128");
    api.load_req(api.EVP_shake256, "EVP_shake256");
    api.load_req(api.HMAC, "HMAC");
    api.load_req(api.EVP_CIPHER_CTX_new, "EVP_CIPHER_CTX_new");
    api.load_req(api.EVP_CIPHER_CTX_free, "EVP_CIPHER_CTX_free");
    api.load_req(api.EVP_EncryptInit_ex, "EVP_EncryptInit_ex");
    api.load_req(api.EVP_EncryptUpdate, "EVP_EncryptUpdate");
    api.load_req(api.EVP_EncryptFinal_ex, "EVP_EncryptFinal_ex");
    api.load_req(api.EVP_CIPHER_CTX_ctrl, "EVP_CIPHER_CTX_ctrl");
    api.load_req(api.EVP_aes_256_ctr, "EVP_aes_256_ctr");
    api.load_req(api.EVP_aes_256_gcm, "EVP_aes_256_gcm");
    api.load_req(api.RAND_bytes, "RAND_bytes");
    api.load_req(api.EVP_PKEY_new_raw_public_key, "EVP_PKEY_new_raw_public_key");
    api.load_req(api.EVP_PKEY_get_raw_public_key, "EVP_PKEY_get_raw_public_key");
    api.load_req(api.EVP_PKEY_free, "EVP_PKEY_free");
    api.load_req(api.EVP_PKEY_CTX_new, "EVP_PKEY_CTX_new");
    api.load_req(api.EVP_PKEY_CTX_new_id, "EVP_PKEY_CTX_new_id");
    api.load_req(api.EVP_PKEY_CTX_free, "EVP_PKEY_CTX_free");
    api.load_req(api.EVP_PKEY_keygen_init, "EVP_PKEY_keygen_init");
    api.load_req(api.EVP_PKEY_keygen, "EVP_PKEY_keygen");
    api.load_req(api.EVP_PKEY_derive_init, "EVP_PKEY_derive_init");
    api.load_req(api.EVP_PKEY_derive_set_peer, "EVP_PKEY_derive_set_peer");
    api.load_req(api.EVP_PKEY_derive, "EVP_PKEY_derive");
    api.load_opt(api.EVP_PKEY_new_raw_public_key_ex, "EVP_PKEY_new_raw_public_key_ex");
    api.load_opt(api.EVP_DigestVerifyInit, "EVP_DigestVerifyInit");
    api.load_opt(api.EVP_DigestVerify, "EVP_DigestVerify");
  });
  return api;
}

void digest_fixed(const void *md, const uint8_t *in, size_t in_len, uint8_t *out, unsigned int expected_len) {
  const auto &api = crypto_api();
  void *ctx = api.EVP_MD_CTX_new();
  if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
  unsigned int out_len = 0;
  bool ok = api.EVP_DigestInit_ex(ctx, md, nullptr) == 1 &&
            api.EVP_DigestUpdate(ctx, in, in_len) == 1 &&
            api.EVP_DigestFinal_ex(ctx, out, &out_len) == 1 &&
            out_len == expected_len;
  api.EVP_MD_CTX_free(ctx);
  if (!ok) throw std::runtime_error("EVP_Digest failed");
}

void digest_xof(const void *md, const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len) {
  const auto &api = crypto_api();
  void *ctx = api.EVP_MD_CTX_new();
  if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
  bool ok = api.EVP_DigestInit_ex(ctx, md, nullptr) == 1 &&
            api.EVP_DigestUpdate(ctx, in, in_len) == 1 &&
            api.EVP_DigestFinalXOF(ctx, out, out_len) == 1;
  api.EVP_MD_CTX_free(ctx);
  if (!ok) throw std::runtime_error("EVP_DigestFinalXOF failed");
}

// --- FIPS 203 ML-KEM-768 Encapsulation (k=3, n=256, q=3329, eta1=2, eta2=2, du=10, dv=4) ---
namespace mlkem768 {

constexpr int Q = 3329;
constexpr int K = 3;
constexpr int N = 256;

int16_t mod_q(int32_t x) {
  int32_t r = x % Q;
  return static_cast<int16_t>(r < 0 ? r + Q : r);
}

int bitrev7(int x) {
  int r = 0;
  for (int i = 0; i < 7; ++i) {
    r = (r << 1) | ((x >> i) & 1);
  }
  return r;
}

int16_t pow_mod(int32_t base, int exp) {
  int32_t res = 1;
  base %= Q;
  while (exp > 0) {
    if (exp & 1) res = (res * base) % Q;
    base = (base * base) % Q;
    exp >>= 1;
  }
  return static_cast<int16_t>(res);
}

const std::array<int16_t, 128> &zetas() {
  static std::array<int16_t, 128> table = []() {
    std::array<int16_t, 128> t{};
    for (int i = 0; i < 128; ++i) {
      t[i] = pow_mod(17, bitrev7(i));
    }
    return t;
  }();
  return table;
}

using Poly = std::array<int16_t, N>;

void ntt(Poly &f) {
  const auto &z = zetas();
  int k = 1;
  for (int len = 128; len >= 2; len >>= 1) {
    for (int start = 0; start < N; start += 2 * len) {
      int32_t zeta = z[k++];
      for (int j = start; j < start + len; ++j) {
        int32_t t = (zeta * f[j + len]) % Q;
        f[j + len] = mod_q(f[j] - t);
        f[j] = mod_q(f[j] + t);
      }
    }
  }
}

void inv_ntt(Poly &f) {
  const auto &z = zetas();
  int k = 127;
  for (int len = 2; len <= 128; len <<= 1) {
    for (int start = 0; start < N; start += 2 * len) {
      int32_t zeta = z[k--];
      for (int j = start; j < start + len; ++j) {
        int32_t t = f[j];
        f[j] = mod_q(t + f[j + len]);
        f[j + len] = mod_q(zeta * (f[j + len] - t));
      }
    }
  }
  // 128^-1 mod 3329 = 3303
  for (int i = 0; i < N; ++i) {
    f[i] = mod_q(static_cast<int32_t>(f[i]) * 3303);
  }
}

void poly_basemul_acc(Poly &acc, const Poly &a, const Poly &b) {
  const auto &z = zetas();
  for (int i = 0; i < 64; ++i) {
    int32_t gamma = z[64 + i];
    // Pair 2*i (with +gamma)
    int idx0 = 4 * i;
    int32_t c0 = (static_cast<int32_t>(a[idx0]) * b[idx0] +
                  ((static_cast<int32_t>(a[idx0 + 1]) * b[idx0 + 1]) % Q) * gamma) % Q;
    int32_t c1 = (static_cast<int32_t>(a[idx0]) * b[idx0 + 1] +
                  static_cast<int32_t>(a[idx0 + 1]) * b[idx0]) % Q;
    acc[idx0] = mod_q(acc[idx0] + c0);
    acc[idx0 + 1] = mod_q(acc[idx0 + 1] + c1);

    // Pair 2*i + 1 (with -gamma)
    int idx1 = idx0 + 2;
    int32_t d0 = (static_cast<int32_t>(a[idx1]) * b[idx1] -
                  ((static_cast<int32_t>(a[idx1 + 1]) * b[idx1 + 1]) % Q) * gamma) % Q;
    int32_t d1 = (static_cast<int32_t>(a[idx1]) * b[idx1 + 1] +
                  static_cast<int32_t>(a[idx1 + 1]) * b[idx1]) % Q;
    acc[idx1] = mod_q(acc[idx1] + d0);
    acc[idx1 + 1] = mod_q(acc[idx1 + 1] + d1);
  }
}

bool decode_poly12_checked(const uint8_t *in, Poly &out) {
  for (int i = 0; i < 128; ++i) {
    uint16_t d0 = static_cast<uint16_t>(in[3 * i]) | (static_cast<uint16_t>(in[3 * i + 1] & 0x0F) << 8);
    uint16_t d1 = (static_cast<uint16_t>(in[3 * i + 1]) >> 4) | (static_cast<uint16_t>(in[3 * i + 2]) << 4);
    if (d0 >= Q || d1 >= Q) return false;
    out[2 * i] = static_cast<int16_t>(d0);
    out[2 * i + 1] = static_cast<int16_t>(d1);
  }
  return true;
}

Poly sample_ntt(const uint8_t rho[32], uint8_t b0, uint8_t b1) {
  uint8_t seed[34];
  std::memcpy(seed, rho, 32);
  seed[32] = b0;
  seed[33] = b1;
  // 840 bytes of SHAKE128 output yields >= 256 samples < 3329 with overwhelming probability (>1 - 2^-100);
  // extend if ever needed.
  std::vector<uint8_t> buf(1024);
  shake128(seed, sizeof(seed), buf.data(), buf.size());
  Poly out{};
  int j = 0;
  size_t pos = 0;
  while (j < N) {
    if (pos + 3 > buf.size()) {
      buf.resize(buf.size() * 2);
      shake128(seed, sizeof(seed), buf.data(), buf.size());
    }
    uint16_t d1 = static_cast<uint16_t>(buf[pos]) | (static_cast<uint16_t>(buf[pos + 1] & 0x0F) << 8);
    uint16_t d2 = (static_cast<uint16_t>(buf[pos + 1]) >> 4) | (static_cast<uint16_t>(buf[pos + 2]) << 4);
    pos += 3;
    if (d1 < Q) out[j++] = static_cast<int16_t>(d1);
    if (d2 < Q && j < N) out[j++] = static_cast<int16_t>(d2);
  }
  return out;
}

Poly sample_cbd2(const uint8_t sigma[32], uint8_t nonce) {
  uint8_t in[33];
  std::memcpy(in, sigma, 32);
  in[32] = nonce;
  uint8_t buf[128];
  shake256(in, sizeof(in), buf, sizeof(buf));
  Poly out{};
  for (int i = 0; i < N; ++i) {
    int bit_idx = 4 * i;
    auto bit = [&](int k) -> int {
      int pos = bit_idx + k;
      return (buf[pos >> 3] >> (pos & 7)) & 1;
    };
    int a = bit(0) + bit(1);
    int b = bit(2) + bit(3);
    out[i] = mod_q(a - b);
  }
  return out;
}

uint16_t compress_u(int16_t x, int d) {
  uint32_t num = (static_cast<uint32_t>(mod_q(x)) << d) + (Q / 2);
  return static_cast<uint16_t>((num / Q) & ((1u << d) - 1u));
}

void encode_poly10(const Poly &p, uint8_t *out) {
  for (int i = 0; i < 64; ++i) {
    uint16_t c0 = compress_u(p[4 * i + 0], 10);
    uint16_t c1 = compress_u(p[4 * i + 1], 10);
    uint16_t c2 = compress_u(p[4 * i + 2], 10);
    uint16_t c3 = compress_u(p[4 * i + 3], 10);
    out[5 * i + 0] = static_cast<uint8_t>(c0 & 0xFF);
    out[5 * i + 1] = static_cast<uint8_t>((c0 >> 8) | ((c1 & 0x3F) << 2));
    out[5 * i + 2] = static_cast<uint8_t>((c1 >> 6) | ((c2 & 0x0F) << 4));
    out[5 * i + 3] = static_cast<uint8_t>((c2 >> 4) | ((c3 & 0x03) << 6));
    out[5 * i + 4] = static_cast<uint8_t>(c3 >> 2);
  }
}

void encode_poly4(const Poly &p, uint8_t *out) {
  for (int i = 0; i < 128; ++i) {
    uint8_t c0 = static_cast<uint8_t>(compress_u(p[2 * i], 4));
    uint8_t c1 = static_cast<uint8_t>(compress_u(p[2 * i + 1], 4));
    out[i] = static_cast<uint8_t>(c0 | (c1 << 4));
  }
}

bool validate_ek(const uint8_t ek[1184]) {
  Poly tmp{};
  for (int i = 0; i < K; ++i) {
    if (!decode_poly12_checked(ek + i * 384, tmp)) return false;
  }
  return true;
}

std::pair<std::array<uint8_t, 32>, std::array<uint8_t, 1088>> encaps(const uint8_t ek[1184]) {
  std::array<Poly, K> t_hat{};
  for (int i = 0; i < K; ++i) {
    if (!decode_poly12_checked(ek + i * 384, t_hat[i])) {
      throw std::runtime_error("Invalid ML-KEM-768 encapsulation key");
    }
  }
  const uint8_t *rho = ek + 1152;

  uint8_t m[32];
  random_bytes(m, sizeof(m));
  auto h_ek = sha3_256_bytes(ek, 1184);
  uint8_t g_in[64];
  std::memcpy(g_in, m, 32);
  std::memcpy(g_in + 32, h_ek.data(), 32);
  auto g_out = sha3_512_bytes(g_in, sizeof(g_in));

  std::array<uint8_t, 32> shared{};
  std::memcpy(shared.data(), g_out.data(), 32);
  const uint8_t *r_seed = g_out.data() + 32;

  std::array<Poly, K> r_hat{};
  std::array<Poly, K> e1{};
  for (int i = 0; i < K; ++i) {
    r_hat[i] = sample_cbd2(r_seed, static_cast<uint8_t>(i));
    ntt(r_hat[i]);
    e1[i] = sample_cbd2(r_seed, static_cast<uint8_t>(K + i));
  }
  Poly e2 = sample_cbd2(r_seed, static_cast<uint8_t>(2 * K));

  std::array<uint8_t, 1088> ct{};
  // u = INV_NTT(A_hat^T * r_hat) + e1
  // KeyGen sets A_hat[i][j] = SampleNTT(rho, j, i), so A_hat^T[i][j] = SampleNTT(rho, i, j).
  for (int i = 0; i < K; ++i) {
    Poly acc{};
    for (int j = 0; j < K; ++j) {
      Poly a_ji = sample_ntt(rho, static_cast<uint8_t>(i), static_cast<uint8_t>(j));
      poly_basemul_acc(acc, a_ji, r_hat[j]);
    }
    inv_ntt(acc);
    for (int n = 0; n < N; ++n) {
      acc[n] = mod_q(acc[n] + e1[i][n]);
    }
    encode_poly10(acc, ct.data() + i * 320);
  }

  // v = INV_NTT(t_hat^T * r_hat) + e2 + Decompress_1(m)
  Poly v{};
  for (int j = 0; j < K; ++j) {
    poly_basemul_acc(v, t_hat[j], r_hat[j]);
  }
  inv_ntt(v);
  constexpr int16_t kHalfQ = (Q + 1) / 2;  // 1665
  for (int n = 0; n < N; ++n) {
    int bit = (m[n >> 3] >> (n & 7)) & 1;
    v[n] = mod_q(v[n] + e2[n] + (bit ? kHalfQ : 0));
  }
  encode_poly4(v, ct.data() + 960);

  return {shared, ct};
}

}  // namespace mlkem768

// --- FIPS 204 ML-DSA-65 pure verification fallback (for OpenSSL < 3.5, e.g. Ubuntu 24.04 PC) ---
namespace mldsa65 {

constexpr int32_t Q = 8380417;
constexpr int K = 6;
constexpr int L = 5;
constexpr int N = 256;
constexpr int D = 13;
constexpr int TAU = 49;
constexpr int32_t GAMMA1 = 1 << 19;      // 524288
constexpr int32_t GAMMA2 = (Q - 1) / 32; // 261888
constexpr int32_t BETA = 196;
constexpr int OMEGA = 55;
constexpr size_t C_TILDE_BYTES = 48;

int32_t mod_q(int64_t x) {
  int64_t r = x % Q;
  return static_cast<int32_t>(r < 0 ? r + Q : r);
}

int bitrev8(int x) {
  int r = 0;
  for (int i = 0; i < 8; ++i) r = (r << 1) | ((x >> i) & 1);
  return r;
}

int32_t pow_mod(int64_t base, int exp) {
  int64_t res = 1;
  base %= Q;
  while (exp > 0) {
    if (exp & 1) res = (res * base) % Q;
    base = (base * base) % Q;
    exp >>= 1;
  }
  return static_cast<int32_t>(res);
}

const std::array<int32_t, 256> &zetas() {
  static std::array<int32_t, 256> table = []() {
    std::array<int32_t, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = pow_mod(1753, bitrev8(i));
    return t;
  }();
  return table;
}

using Poly = std::array<int32_t, N>;

void ntt(Poly &w) {
  const auto &z = zetas();
  int m = 0;
  for (int len = 128; len >= 1; len >>= 1) {
    for (int start = 0; start < N; start += 2 * len) {
      int64_t zeta = z[++m];
      for (int j = start; j < start + len; ++j) {
        int64_t t = (zeta * w[j + len]) % Q;
        w[j + len] = mod_q(w[j] - t);
        w[j] = mod_q(w[j] + t);
      }
    }
  }
}

void inv_ntt(Poly &w) {
  const auto &z = zetas();
  int m = 256;
  for (int len = 1; len <= 128; len <<= 1) {
    for (int start = 0; start < N; start += 2 * len) {
      int64_t zeta = -z[--m];
      for (int j = start; j < start + len; ++j) {
        int64_t t = w[j];
        w[j] = mod_q(t + w[j + len]);
        w[j + len] = mod_q(zeta * (t - w[j + len]));
      }
    }
  }
  // 256^-1 mod Q = 8347681
  for (int i = 0; i < N; ++i) {
    w[i] = mod_q(static_cast<int64_t>(w[i]) * 8347681);
  }
}

Poly rej_ntt_poly(const uint8_t rho[32], uint8_t s, uint8_t r) {
  uint8_t seed[34];
  std::memcpy(seed, rho, 32);
  seed[32] = s;
  seed[33] = r;
  std::vector<uint8_t> buf(1024);
  shake128(seed, sizeof(seed), buf.data(), buf.size());
  Poly out{};
  int j = 0;
  size_t pos = 0;
  while (j < N) {
    if (pos + 3 > buf.size()) {
      buf.resize(buf.size() * 2);
      shake128(seed, sizeof(seed), buf.data(), buf.size());
    }
    uint32_t v = static_cast<uint32_t>(buf[pos]) |
                 (static_cast<uint32_t>(buf[pos + 1]) << 8) |
                 (static_cast<uint32_t>(buf[pos + 2] & 0x7F) << 16);
    pos += 3;
    if (v < static_cast<uint32_t>(Q)) out[j++] = static_cast<int32_t>(v);
  }
  return out;
}

Poly sample_in_ball(const uint8_t c_tilde[C_TILDE_BYTES]) {
  std::vector<uint8_t> buf(512);
  shake256(c_tilde, C_TILDE_BYTES, buf.data(), buf.size());
  uint64_t signs = 0;
  for (int i = 0; i < 8; ++i) signs |= static_cast<uint64_t>(buf[i]) << (8 * i);
  Poly c{};
  size_t pos = 8;
  for (int i = N - TAU; i < N; ++i) {
    uint8_t j = 0;
    do {
      if (pos >= buf.size()) {
        buf.resize(buf.size() * 2);
        shake256(c_tilde, C_TILDE_BYTES, buf.data(), buf.size());
      }
      j = buf[pos++];
    } while (j > i);
    c[i] = c[j];
    c[j] = (signs & 1) ? (Q - 1) : 1;
    signs >>= 1;
  }
  return c;
}

int32_t use_hint(int h, int32_t r) {
  int32_t r_mod = mod_q(r);
  int32_t r0 = r_mod % (2 * GAMMA2);
  if (r0 > GAMMA2) r0 -= 2 * GAMMA2;
  int32_t r1 = 0;
  if (r_mod - r0 == Q - 1) {
    r1 = 0;
    r0 -= 1;
  } else {
    r1 = (r_mod - r0) / (2 * GAMMA2);
  }
  if (h == 0) return r1;
  constexpr int32_t m = (Q - 1) / (2 * GAMMA2);  // 16
  if (r0 > 0) return (r1 + 1) % m;
  return (r1 + m - 1) % m;
}

bool verify_pure(const uint8_t *pk, const uint8_t *msg, size_t msg_len, const uint8_t *sig) {
  // Unpack pk: rho[32] || t1[K * 320] (10-bit coefficients)
  const uint8_t *rho = pk;
  std::array<Poly, K> t1{};
  for (int i = 0; i < K; ++i) {
    const uint8_t *p = pk + 32 + i * 320;
    for (int g = 0; g < 64; ++g) {
      uint32_t v0 = static_cast<uint32_t>(p[5 * g + 0]) | (static_cast<uint32_t>(p[5 * g + 1] & 0x03) << 8);
      uint32_t v1 = (static_cast<uint32_t>(p[5 * g + 1]) >> 2) | (static_cast<uint32_t>(p[5 * g + 2] & 0x0F) << 6);
      uint32_t v2 = (static_cast<uint32_t>(p[5 * g + 2]) >> 4) | (static_cast<uint32_t>(p[5 * g + 3] & 0x3F) << 4);
      uint32_t v3 = (static_cast<uint32_t>(p[5 * g + 3]) >> 6) | (static_cast<uint32_t>(p[5 * g + 4]) << 2);
      t1[i][4 * g + 0] = static_cast<int32_t>(v0 << D);
      t1[i][4 * g + 1] = static_cast<int32_t>(v1 << D);
      t1[i][4 * g + 2] = static_cast<int32_t>(v2 << D);
      t1[i][4 * g + 3] = static_cast<int32_t>(v3 << D);
    }
    ntt(t1[i]);
  }

  // Unpack sig: c_tilde[48] || z[L * 640] (20-bit signed) || h[OMEGA + K]
  const uint8_t *c_tilde = sig;
  std::array<Poly, L> z{};
  for (int i = 0; i < L; ++i) {
    const uint8_t *p = sig + C_TILDE_BYTES + i * 640;
    for (int g = 0; g < 128; ++g) {
      uint32_t u0 = static_cast<uint32_t>(p[5 * g + 0]) |
                    (static_cast<uint32_t>(p[5 * g + 1]) << 8) |
                    (static_cast<uint32_t>(p[5 * g + 2] & 0x0F) << 16);
      uint32_t u1 = (static_cast<uint32_t>(p[5 * g + 2]) >> 4) |
                    (static_cast<uint32_t>(p[5 * g + 3]) << 4) |
                    (static_cast<uint32_t>(p[5 * g + 4]) << 12);
      int32_t s0 = GAMMA1 - static_cast<int32_t>(u0);
      int32_t s1 = GAMMA1 - static_cast<int32_t>(u1);
      if (std::abs(s0) >= GAMMA1 - BETA || std::abs(s1) >= GAMMA1 - BETA) return false;
      z[i][2 * g + 0] = mod_q(s0);
      z[i][2 * g + 1] = mod_q(s1);
    }
    ntt(z[i]);
  }

  // Unpack hint h
  const uint8_t *y = sig + C_TILDE_BYTES + L * 640;
  std::array<std::array<uint8_t, N>, K> h{};
  int idx = 0;
  for (int i = 0; i < K; ++i) {
    int limit = y[OMEGA + i];
    if (limit < idx || limit > OMEGA) return false;
    int first = idx;
    while (idx < limit) {
      if (idx > first && y[idx] <= y[idx - 1]) return false;
      h[i][y[idx]] = 1;
      ++idx;
    }
  }
  for (int i = idx; i < OMEGA; ++i) {
    if (y[i] != 0) return false;
  }

  // tr = SHAKE256(pk, 64), mu = SHAKE256(tr || 0x00 || 0x00 || msg, 64)
  uint8_t tr[64];
  shake256(pk, 1952, tr, 64);
  std::vector<uint8_t> mu_in;
  mu_in.reserve(64 + 2 + msg_len);
  mu_in.insert(mu_in.end(), tr, tr + 64);
  mu_in.push_back(0x00);  // pure ML-DSA domain
  mu_in.push_back(0x00);  // empty context length
  mu_in.insert(mu_in.end(), msg, msg + msg_len);
  uint8_t mu[64];
  shake256(mu_in.data(), mu_in.size(), mu, 64);

  Poly c = sample_in_ball(c_tilde);
  ntt(c);

  // w1_packed = 6 * 128 bytes (4-bit values in [0, 15])
  std::vector<uint8_t> c_in;
  c_in.reserve(64 + K * 128);
  c_in.insert(c_in.end(), mu, mu + 64);

  for (int i = 0; i < K; ++i) {
    Poly w{};
    for (int j = 0; j < L; ++j) {
      Poly a_ij = rej_ntt_poly(rho, static_cast<uint8_t>(j), static_cast<uint8_t>(i));
      for (int n = 0; n < N; ++n) {
        w[n] = mod_q(w[n] + static_cast<int64_t>(a_ij[n]) * z[j][n]);
      }
    }
    for (int n = 0; n < N; ++n) {
      w[n] = mod_q(w[n] - static_cast<int64_t>(c[n]) * t1[i][n]);
    }
    inv_ntt(w);
    for (int n = 0; n < 128; ++n) {
      int32_t w0 = use_hint(h[i][2 * n], w[2 * n]);
      int32_t w1 = use_hint(h[i][2 * n + 1], w[2 * n + 1]);
      c_in.push_back(static_cast<uint8_t>((w0 & 0x0F) | ((w1 & 0x0F) << 4)));
    }
  }

  uint8_t c_check[C_TILDE_BYTES];
  shake256(c_in.data(), c_in.size(), c_check, C_TILDE_BYTES);
  return std::memcmp(c_check, c_tilde, C_TILDE_BYTES) == 0;
}

}  // namespace mldsa65

}  // namespace

std::string b64url_encode(const uint8_t *data, size_t len) {
  static constexpr char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  size_t i = 0;
  while (i + 3 <= len) {
    uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                 (static_cast<uint32_t>(data[i + 1]) << 8) |
                 static_cast<uint32_t>(data[i + 2]);
    out.push_back(kAlpha[(v >> 18) & 0x3F]);
    out.push_back(kAlpha[(v >> 12) & 0x3F]);
    out.push_back(kAlpha[(v >> 6) & 0x3F]);
    out.push_back(kAlpha[v & 0x3F]);
    i += 3;
  }
  size_t rem = len - i;
  if (rem == 1) {
    uint32_t v = static_cast<uint32_t>(data[i]) << 16;
    out.push_back(kAlpha[(v >> 18) & 0x3F]);
    out.push_back(kAlpha[(v >> 12) & 0x3F]);
  } else if (rem == 2) {
    uint32_t v = (static_cast<uint32_t>(data[i]) << 16) | (static_cast<uint32_t>(data[i + 1]) << 8);
    out.push_back(kAlpha[(v >> 18) & 0x3F]);
    out.push_back(kAlpha[(v >> 12) & 0x3F]);
    out.push_back(kAlpha[(v >> 6) & 0x3F]);
  }
  return out;
}

std::vector<uint8_t> b64url_decode(const std::string &s) {
  size_t len = s.size();
  while (len > 0 && s[len - 1] == '=') --len;
  if (len % 4 == 1) throw std::runtime_error("Invalid base64url length");
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '-') return 62;
    if (c == '_') return 63;
    return -1;
  };
  std::vector<uint8_t> out;
  out.reserve((len * 3) / 4);
  size_t i = 0;
  while (i + 4 <= len) {
    int a = val(s[i]), b = val(s[i + 1]), c = val(s[i + 2]), d = val(s[i + 3]);
    if (a < 0 || b < 0 || c < 0 || d < 0) throw std::runtime_error("Invalid base64url character");
    uint32_t v = (static_cast<uint32_t>(a) << 18) | (static_cast<uint32_t>(b) << 12) |
                 (static_cast<uint32_t>(c) << 6) | static_cast<uint32_t>(d);
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    i += 4;
  }
  size_t rem = len - i;
  if (rem == 2) {
    int a = val(s[i]), b = val(s[i + 1]);
    if (a < 0 || b < 0) throw std::runtime_error("Invalid base64url character");
    uint32_t v = (static_cast<uint32_t>(a) << 18) | (static_cast<uint32_t>(b) << 12);
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
  } else if (rem == 3) {
    int a = val(s[i]), b = val(s[i + 1]), c = val(s[i + 2]);
    if (a < 0 || b < 0 || c < 0) throw std::runtime_error("Invalid base64url character");
    uint32_t v = (static_cast<uint32_t>(a) << 18) | (static_cast<uint32_t>(b) << 12) |
                 (static_cast<uint32_t>(c) << 6);
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
  }
  return out;
}

bool is_identity(const std::string &value) {
  static constexpr char kBase58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
  if (value.size() != 44) return false;
  uint8_t bytes[32] = {};
  for (char ch : value) {
    const char *p = std::strchr(kBase58, ch);
    if (!p || ch == '\0') return false;
    uint32_t carry = static_cast<uint32_t>(p - kBase58);
    for (int i = 31; i >= 0; --i) {
      carry += static_cast<uint32_t>(bytes[i]) * 58u;
      bytes[i] = static_cast<uint8_t>(carry & 0xFFu);
      carry >>= 8;
    }
    if (carry != 0) return false;  // >= 2^256
  }
  return true;
}

void random_bytes(uint8_t *out, size_t len) {
  if (len == 0) return;
  if (crypto_api().RAND_bytes(out, static_cast<int>(len)) != 1) {
    throw std::runtime_error("RAND_bytes failed");
  }
}

std::vector<uint8_t> random_bytes(size_t len) {
  std::vector<uint8_t> out(len);
  random_bytes(out.data(), len);
  return out;
}

std::array<uint8_t, 32> sha256_bytes(const uint8_t *data, size_t len) {
  std::array<uint8_t, 32> out{};
  digest_fixed(crypto_api().EVP_sha256(), data, len, out.data(), 32);
  return out;
}

std::string sha256_hex(const uint8_t *data, size_t len) {
  static constexpr char kHex[] = "0123456789abcdef";
  auto d = sha256_bytes(data, len);
  std::string out(64, '0');
  for (size_t i = 0; i < 32; ++i) {
    out[2 * i] = kHex[d[i] >> 4];
    out[2 * i + 1] = kHex[d[i] & 0x0F];
  }
  return out;
}

std::array<uint8_t, 32> sha3_256_bytes(const uint8_t *data, size_t len) {
  std::array<uint8_t, 32> out{};
  digest_fixed(crypto_api().EVP_sha3_256(), data, len, out.data(), 32);
  return out;
}

std::array<uint8_t, 64> sha3_512_bytes(const uint8_t *data, size_t len) {
  std::array<uint8_t, 64> out{};
  digest_fixed(crypto_api().EVP_sha3_512(), data, len, out.data(), 64);
  return out;
}

void shake128(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len) {
  digest_xof(crypto_api().EVP_shake128(), in, in_len, out, out_len);
}

void shake256(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len) {
  digest_xof(crypto_api().EVP_shake256(), in, in_len, out, out_len);
}

Sha256Hasher::Sha256Hasher() {
  const auto &api = crypto_api();
  ctx_ = api.EVP_MD_CTX_new();
  if (!ctx_ || api.EVP_DigestInit_ex(ctx_, api.EVP_sha256(), nullptr) != 1) {
    if (ctx_) api.EVP_MD_CTX_free(ctx_);
    ctx_ = nullptr;
    throw std::runtime_error("Sha256Hasher init failed");
  }
}

Sha256Hasher::~Sha256Hasher() {
  if (ctx_) crypto_api().EVP_MD_CTX_free(ctx_);
}

void Sha256Hasher::update(const uint8_t *data, size_t len) {
  if (len == 0) return;
  if (crypto_api().EVP_DigestUpdate(ctx_, data, len) != 1) {
    throw std::runtime_error("Sha256Hasher update failed");
  }
}

void Sha256Hasher::reset() {
  const auto &api = crypto_api();
  if (api.EVP_DigestInit_ex(ctx_, api.EVP_sha256(), nullptr) != 1) {
    throw std::runtime_error("Sha256Hasher reset failed");
  }
}

std::array<uint8_t, 32> Sha256Hasher::finalize() {
  std::array<uint8_t, 32> out{};
  unsigned int out_len = 0;
  if (crypto_api().EVP_DigestFinal_ex(ctx_, out.data(), &out_len) != 1 || out_len != 32) {
    throw std::runtime_error("Sha256Hasher finalize failed");
  }
  return out;
}

namespace {

std::array<uint8_t, 32> hkdf_32(const void *md, size_t hash_len,
                                const uint8_t *ikm, size_t ikm_len,
                                const uint8_t *salt, size_t salt_len,
                                const uint8_t *info, size_t info_len) {
  const auto &api = crypto_api();
  uint8_t zero_salt[64] = {};
  const uint8_t *s_ptr = salt_len ? salt : zero_salt;
  int s_len = static_cast<int>(salt_len ? salt_len : hash_len);
  uint8_t prk[64];
  unsigned int prk_len = 0;
  if (!api.HMAC(md, s_ptr, s_len, ikm, ikm_len, prk, &prk_len) || prk_len != hash_len) {
    throw std::runtime_error("HKDF extract failed");
  }
  std::vector<uint8_t> expand_in(info_len + 1);
  if (info_len) std::memcpy(expand_in.data(), info, info_len);
  expand_in[info_len] = 1;
  uint8_t okm[64];
  unsigned int okm_len = 0;
  if (!api.HMAC(md, prk, static_cast<int>(prk_len), expand_in.data(), expand_in.size(), okm, &okm_len) || okm_len < 32) {
    throw std::runtime_error("HKDF expand failed");
  }
  std::array<uint8_t, 32> out{};
  std::memcpy(out.data(), okm, 32);
  return out;
}

}  // namespace

std::array<uint8_t, 32> hkdf_sha256_32(const uint8_t *ikm, size_t ikm_len,
                                       const uint8_t *salt, size_t salt_len,
                                       const uint8_t *info, size_t info_len) {
  return hkdf_32(crypto_api().EVP_sha256(), 32, ikm, ikm_len, salt, salt_len, info, info_len);
}

std::array<uint8_t, 32> hkdf_sha384_32(const uint8_t *ikm, size_t ikm_len,
                                       const uint8_t *salt, size_t salt_len,
                                       const uint8_t *info, size_t info_len) {
  return hkdf_32(crypto_api().EVP_sha384(), 48, ikm, ikm_len, salt, salt_len, info, info_len);
}

void aes256_ctr_inplace(const uint8_t key[32], const uint8_t iv[16], uint8_t *buf, size_t len) {
  if (len == 0) return;
  Aes256CtrCipher cipher;
  cipher.reset(key, iv);
  cipher.update_inplace(buf, len);
  cipher.finalize();
}

Aes256CtrCipher::Aes256CtrCipher() {
  ctx_ = crypto_api().EVP_CIPHER_CTX_new();
  if (!ctx_) throw std::runtime_error("EVP_CIPHER_CTX_new failed");
}

Aes256CtrCipher::~Aes256CtrCipher() {
  if (ctx_) crypto_api().EVP_CIPHER_CTX_free(ctx_);
}

void Aes256CtrCipher::reset(const uint8_t key[32], const uint8_t iv[16]) {
  const auto &api = crypto_api();
  if (api.EVP_EncryptInit_ex(ctx_, api.EVP_aes_256_ctr(), nullptr, key, iv) != 1) {
    throw std::runtime_error("AES-256-CTR init failed");
  }
}

void Aes256CtrCipher::update_inplace(uint8_t *buf, size_t len) {
  if (len == 0) return;
  const auto &api = crypto_api();
  size_t off = 0;
  while (off < len) {
    int chunk = static_cast<int>(std::min<size_t>(len - off, 1u << 28));
    int out_len = 0;
    if (api.EVP_EncryptUpdate(ctx_, buf + off, &out_len, buf + off, chunk) != 1 || out_len != chunk) {
      throw std::runtime_error("AES-256-CTR update failed");
    }
    off += static_cast<size_t>(chunk);
  }
}

void Aes256CtrCipher::finalize() {
  uint8_t tail[32];
  int fin = 0;
  if (crypto_api().EVP_EncryptFinal_ex(ctx_, tail, &fin) != 1) {
    throw std::runtime_error("AES-256-CTR finalize failed");
  }
}

Aes256GcmEncryptor::Aes256GcmEncryptor(const uint8_t key[32], const uint8_t iv[12],
                                       const uint8_t *aad, size_t aad_len) {
  const auto &api = crypto_api();
  ctx_ = api.EVP_CIPHER_CTX_new();
  if (!ctx_) throw std::runtime_error("EVP_CIPHER_CTX_new failed");
  int dummy = 0;
  bool ok = api.EVP_EncryptInit_ex(ctx_, api.EVP_aes_256_gcm(), nullptr, nullptr, nullptr) == 1 &&
            api.EVP_CIPHER_CTX_ctrl(ctx_, kEvpCtrlAeadSetIvlen, 12, nullptr) == 1 &&
            api.EVP_EncryptInit_ex(ctx_, nullptr, nullptr, key, iv) == 1;
  if (ok && aad_len > 0) {
    ok = api.EVP_EncryptUpdate(ctx_, nullptr, &dummy, aad, static_cast<int>(aad_len)) == 1;
  }
  if (!ok) {
    api.EVP_CIPHER_CTX_free(ctx_);
    ctx_ = nullptr;
    throw std::runtime_error("AES-256-GCM init failed");
  }
}

Aes256GcmEncryptor::~Aes256GcmEncryptor() {
  if (ctx_) crypto_api().EVP_CIPHER_CTX_free(ctx_);
}

void Aes256GcmEncryptor::update(const uint8_t *in, size_t len, std::vector<uint8_t> &out) {
  if (len == 0) return;
  size_t base = out.size();
  out.resize(base + len);
  int written = 0;
  if (crypto_api().EVP_EncryptUpdate(ctx_, out.data() + base, &written, in, static_cast<int>(len)) != 1) {
    throw std::runtime_error("AES-256-GCM update failed");
  }
  out.resize(base + static_cast<size_t>(written));
}

void Aes256GcmEncryptor::finalize(std::vector<uint8_t> &out) {
  const auto &api = crypto_api();
  size_t base = out.size();
  out.resize(base + 32);
  int fin = 0;
  if (api.EVP_EncryptFinal_ex(ctx_, out.data() + base, &fin) != 1) {
    throw std::runtime_error("AES-256-GCM finalize failed");
  }
  uint8_t tag[16];
  if (api.EVP_CIPHER_CTX_ctrl(ctx_, kEvpCtrlAeadGetTag, 16, tag) != 1) {
    throw std::runtime_error("AES-256-GCM get tag failed");
  }
  out.resize(base + static_cast<size_t>(fin));
  out.insert(out.end(), tag, tag + 16);
}

std::vector<uint8_t> aes256_gcm_encrypt(const uint8_t key[32], const uint8_t iv[12],
                                        const uint8_t *aad, size_t aad_len,
                                        const uint8_t *pt, size_t pt_len) {
  std::vector<uint8_t> out;
  out.reserve(pt_len + 16);
  Aes256GcmEncryptor enc(key, iv, aad, aad_len);
  enc.update(pt, pt_len, out);
  enc.finalize(out);
  return out;
}

std::pair<std::array<uint8_t, 32>, std::vector<uint8_t>> xwing_encapsulate(const uint8_t *pk, size_t pk_len) {
  if (pk_len != 1216) {
    throw std::runtime_error("Invalid X-Wing public key length");
  }
  const auto &api = crypto_api();

  // Classical X25519 ephemeral exchange (OpenSSL rejects low-order peer public keys).
  void *peer = api.EVP_PKEY_new_raw_public_key(kEvpPkeyX25519, nullptr, pk + 1184, 32);
  if (!peer) throw std::runtime_error("Invalid X25519 public key");

  void *kctx = api.EVP_PKEY_CTX_new_id(kEvpPkeyX25519, nullptr);
  void *ephem = nullptr;
  bool kg_ok = kctx && api.EVP_PKEY_keygen_init(kctx) == 1 && api.EVP_PKEY_keygen(kctx, &ephem) == 1;
  if (kctx) api.EVP_PKEY_CTX_free(kctx);
  if (!kg_ok || !ephem) {
    api.EVP_PKEY_free(peer);
    throw std::runtime_error("X25519 keygen failed");
  }

  uint8_t ct_x[32];
  size_t ct_x_len = sizeof(ct_x);
  uint8_t ss_x[32];
  size_t ss_x_len = sizeof(ss_x);
  void *dctx = api.EVP_PKEY_CTX_new(ephem, nullptr);
  bool ex_ok = api.EVP_PKEY_get_raw_public_key(ephem, ct_x, &ct_x_len) == 1 && ct_x_len == 32 &&
               dctx &&
               api.EVP_PKEY_derive_init(dctx) == 1 &&
               api.EVP_PKEY_derive_set_peer(dctx, peer) == 1 &&
               api.EVP_PKEY_derive(dctx, ss_x, &ss_x_len) == 1 && ss_x_len == 32;
  if (dctx) api.EVP_PKEY_CTX_free(dctx);
  api.EVP_PKEY_free(ephem);
  api.EVP_PKEY_free(peer);
  if (!ex_ok) {
    throw std::runtime_error("X25519 exchange rejected public key");
  }

  // Post-quantum ML-KEM-768 encapsulation.
  auto [ss_m, ct_m] = mlkem768::encaps(pk);

  // X-Wing combiner: SHA3-256(ss_m || ss_x || ct_x || pk_x || 0x5c2e2f2f5e5c)
  static constexpr uint8_t kLabel[6] = {0x5c, 0x2e, 0x2f, 0x2f, 0x5e, 0x5c};
  uint8_t comb[32 + 32 + 32 + 32 + 6];
  std::memcpy(comb + 0, ss_m.data(), 32);
  std::memcpy(comb + 32, ss_x, 32);
  std::memcpy(comb + 64, ct_x, 32);
  std::memcpy(comb + 96, pk + 1184, 32);
  std::memcpy(comb + 128, kLabel, 6);
  auto shared = sha3_256_bytes(comb, sizeof(comb));

  std::vector<uint8_t> ct;
  ct.reserve(1088 + 32);
  ct.insert(ct.end(), ct_m.begin(), ct_m.end());
  ct.insert(ct.end(), ct_x, ct_x + 32);
  return {shared, ct};
}

bool xwing_public_key_valid(const std::string &b64_pk) {
  if (b64_pk.size() != 1622) return false;
  try {
    auto raw = b64url_decode(b64_pk);
    if (raw.size() != 1216) return false;
    if (!mlkem768::validate_ek(raw.data())) return false;
    // Also exercise X25519 exchange to reject low-order points (matching can_wrap_for in storage_api.py).
    (void)xwing_encapsulate(raw.data(), raw.size());
    return true;
  } catch (...) {
    return false;
  }
}

bool mldsa65_verify(const uint8_t *pk, size_t pk_len,
                    const uint8_t *msg, size_t msg_len,
                    const uint8_t *sig, size_t sig_len) {
  if (pk_len != 1952 || sig_len != 3309) return false;
  const auto &api = crypto_api();
  if (api.EVP_PKEY_new_raw_public_key_ex && api.EVP_DigestVerifyInit && api.EVP_DigestVerify) {
    void *pkey = api.EVP_PKEY_new_raw_public_key_ex(nullptr, "ML-DSA-65", nullptr, pk, pk_len);
    if (pkey) {
      void *mctx = api.EVP_MD_CTX_new();
      bool ok = false;
      if (mctx) {
        ok = api.EVP_DigestVerifyInit(mctx, nullptr, nullptr, nullptr, pkey) == 1 &&
             api.EVP_DigestVerify(mctx, sig, sig_len, msg, msg_len) == 1;
        api.EVP_MD_CTX_free(mctx);
      }
      api.EVP_PKEY_free(pkey);
      return ok;
    }
  }
  return mldsa65::verify_pure(pk, msg, msg_len, sig);
}

}  // namespace storage
