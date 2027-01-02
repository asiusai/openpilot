#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace storage {

// Base64url without '=' padding (RFC 4648 §5) matching openpilot/system/asius/session.py.
std::string b64url_encode(const uint8_t *data, size_t len);
inline std::string b64url_encode(const std::vector<uint8_t> &v) {
  return b64url_encode(v.data(), v.size());
}
inline std::string b64url_encode(const std::string &s) {
  return b64url_encode(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}
std::vector<uint8_t> b64url_decode(const std::string &s);

// Strict 44-char Base58 identity validation (< 2^256) matching identity.py.
bool is_identity(const std::string &value);

// Random bytes via OpenSSL RAND_bytes.
void random_bytes(uint8_t *out, size_t len);
std::vector<uint8_t> random_bytes(size_t len);

// Hashing helpers (backed by libcrypto.so.3).
std::array<uint8_t, 32> sha256_bytes(const uint8_t *data, size_t len);
inline std::array<uint8_t, 32> sha256_bytes(const std::string &s) {
  return sha256_bytes(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}
std::string sha256_hex(const uint8_t *data, size_t len);
std::array<uint8_t, 32> sha3_256_bytes(const uint8_t *data, size_t len);
std::array<uint8_t, 64> sha3_512_bytes(const uint8_t *data, size_t len);
void shake128(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len);
void shake256(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len);

// Incremental SHA-256 hasher.
class Sha256Hasher {
public:
  Sha256Hasher();
  ~Sha256Hasher();
  Sha256Hasher(const Sha256Hasher &) = delete;
  Sha256Hasher &operator=(const Sha256Hasher &) = delete;

  void update(const uint8_t *data, size_t len);
  void update(const std::string &s) {
    update(reinterpret_cast<const uint8_t *>(s.data()), s.size());
  }
  void reset();
  std::array<uint8_t, 32> finalize();

private:
  void *ctx_ = nullptr;
};

// HKDF (RFC 5869) using SHA-256 or SHA-384.
std::array<uint8_t, 32> hkdf_sha256_32(const uint8_t *ikm, size_t ikm_len,
                                       const uint8_t *salt, size_t salt_len,
                                       const uint8_t *info, size_t info_len);
std::array<uint8_t, 32> hkdf_sha384_32(const uint8_t *ikm, size_t ikm_len,
                                       const uint8_t *salt, size_t salt_len,
                                       const uint8_t *info, size_t info_len);

// AES-256-CTR in-place encryption (16-byte IV/counter).
void aes256_ctr_inplace(const uint8_t key[32], const uint8_t iv[16], uint8_t *buf, size_t len);

// Streaming reusable AES-256-CTR cipher so subsample encryption keeps one continuous CTR keystream per sample.
class Aes256CtrCipher {
public:
  Aes256CtrCipher();
  ~Aes256CtrCipher();
  Aes256CtrCipher(const Aes256CtrCipher &) = delete;
  Aes256CtrCipher &operator=(const Aes256CtrCipher &) = delete;

  void reset(const uint8_t key[32], const uint8_t iv[16]);
  void update_inplace(uint8_t *buf, size_t len);
  void finalize();

private:
  void *ctx_ = nullptr;
};

// Streaming AES-256-GCM encryption (12-byte IV, 16-byte tag).
class Aes256GcmEncryptor {
public:
  Aes256GcmEncryptor(const uint8_t key[32], const uint8_t iv[12], const uint8_t *aad, size_t aad_len);
  ~Aes256GcmEncryptor();
  Aes256GcmEncryptor(const Aes256GcmEncryptor &) = delete;
  Aes256GcmEncryptor &operator=(const Aes256GcmEncryptor &) = delete;

  void update(const uint8_t *in, size_t len, std::vector<uint8_t> &out);
  void finalize(std::vector<uint8_t> &out);

private:
  void *ctx_ = nullptr;
};

std::vector<uint8_t> aes256_gcm_encrypt(const uint8_t key[32], const uint8_t iv[12],
                                        const uint8_t *aad, size_t aad_len,
                                        const uint8_t *pt, size_t pt_len);

// X-Wing KEM encapsulation (draft-connolly-cfrg-xwing-kem-06+: ML-KEM-768 + X25519 + SHA3-256).
// Public key: 1216 bytes (1184 ML-KEM-768 ek || 32 X25519 pk).
// Returns (shared_secret[32], ciphertext[1120]).
std::pair<std::array<uint8_t, 32>, std::vector<uint8_t>> xwing_encapsulate(const uint8_t *pk, size_t pk_len);
bool xwing_public_key_valid(const std::string &b64_pk);

// ML-DSA-65 (FIPS 204) signature verification (pure message, empty context).
// pk: 1952 bytes, sig: 3309 bytes.
bool mldsa65_verify(const uint8_t *pk, size_t pk_len,
                    const uint8_t *msg, size_t msg_len,
                    const uint8_t *sig, size_t sig_len);

}  // namespace storage
