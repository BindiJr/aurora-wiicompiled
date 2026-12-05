#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#define XXH_STATIC_LINKING_ONLY
#include <xxhash.h>

namespace aurora {
#if INTPTR_MAX == INT32_MAX
using HashType = XXH32_hash_t;
#else
using HashType = XXH64_hash_t;
#endif

namespace detail {
// XXH3_64bits_withSeed rebuilds a 192-byte secret from the seed for every input longer than 240
// bytes (pipeline configs, bind group entry lists: about half of the FIFO thread's hashing time at
// 8 screens). A secret made once per seed with XXH3_generateSecret_fromSeed gives exactly the same
// hashes through XXH3_64bits_withSecretandSeed (xxhash.h's own contract), so persisted pipeline
// cache keys don't change. A few recent seeds are kept per thread.
inline XXH64_hash_t xxh3_long_seeded(const void* input, size_t len, XXH64_hash_t seed) {
  struct Entry {
    alignas(64) unsigned char secret[XXH3_SECRET_DEFAULT_SIZE];
    XXH64_hash_t seed = 0;
    bool valid = false;
  };
  thread_local Entry t_entries[4];
  thread_local unsigned t_next = 0;
  for (auto& entry : t_entries) {
    if (entry.valid && entry.seed == seed) {
      return XXH3_64bits_withSecretandSeed(input, len, entry.secret, sizeof(entry.secret), seed);
    }
  }
  auto& entry = t_entries[t_next++ % 4];
  XXH3_generateSecret_fromSeed(entry.secret, seed);
  entry.seed = seed;
  entry.valid = true;
  return XXH3_64bits_withSecretandSeed(input, len, entry.secret, sizeof(entry.secret), seed);
}
} // namespace detail

inline HashType xxh3_hash_s(const void* input, size_t len, HashType seed = 0) {
  if (seed == 0 || len <= XXH3_MIDSIZE_MAX) {
    return static_cast<HashType>(XXH3_64bits_withSeed(input, len, seed));
  }
  return static_cast<HashType>(detail::xxh3_long_seeded(input, len, seed));
}

template <typename T>
HashType xxh3_hash(const T& input, HashType seed = 0) {
  static_assert(std::has_unique_object_representations_v<T>);
  return xxh3_hash_s(&input, sizeof(T), seed);
}

class Hasher {
public:
  explicit Hasher(XXH64_hash_t seed = 0) {
    XXH3_INITSTATE(&m_state);
    XXH3_64bits_reset_withSeed(&m_state, seed);
  }

  void update(const void* data, size_t size) { XXH3_64bits_update(&m_state, data, size); }

  template <typename T>
  void update(const T& data) {
    static_assert(std::has_unique_object_representations_v<T>);
    update(&data, sizeof(T));
  }

  [[nodiscard]] XXH64_hash_t digest() const { return XXH3_64bits_digest(&m_state); }

private:
  XXH3_state_t m_state;
};
} // namespace aurora
