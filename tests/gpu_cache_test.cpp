#include "internal.hpp"
#include "io.hpp"
#include "webgpu/gpu.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <random>
#include <sqlite3.h>
#include <vector>

namespace aurora::webgpu {
namespace {
class GpuCacheTest : public ::testing::Test {
protected:
  const std::filesystem::path dir = std::filesystem::temp_directory_path() /
      ("aurora-cache-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  const std::string path = io::fs_path_to_string(dir);
  const std::string file = io::fs_path_to_string(dir / "dawn_cache.db");
  const char* previous = g_config.cachePath;
  static constexpr char key[] = "shader";
  static constexpr char value[] = "test data";

  bool created = false;

  void SetUp() override {
    created = std::filesystem::create_directory(dir);
    ASSERT_TRUE(created);
    g_config.cachePath = path.c_str();
  }

  void TearDown() override {
    cache_shutdown();
    g_config.cachePath = previous;
    if (created) std::filesystem::remove_all(dir);
  }

  void Store() { store_to_cache(key, sizeof(key), value, sizeof(value), nullptr); }

  size_t Load() {
    char out[sizeof(value)]{};
    const auto size = load_from_cache(key, sizeof(key), out, sizeof(out), nullptr);
    if (size) {
      EXPECT_EQ(std::memcmp(out, value, sizeof(value)), 0);
    }
    return size;
  }

  void Exec(const char* sql) {
    sqlite3* db = nullptr;
    ASSERT_EQ(sqlite3_open(file.c_str(), &db), SQLITE_OK);
    EXPECT_EQ(sqlite3_exec(db, sql, nullptr, nullptr, nullptr), SQLITE_OK);
    EXPECT_EQ(sqlite3_close(db), SQLITE_OK);
  }

  void DamageSecondPage() {
    std::fstream stream(dir / "dawn_cache.db", std::ios::in | std::ios::out | std::ios::binary);
    stream.seekp(4096);
    stream.put('!');
    stream.close();
    ASSERT_TRUE(stream);
  }

  // one start as Dawn does it: every shader is looked up, and stored only when it isn't found
  int Start() {
    int misses = 0;
    for (uint32_t i = 0; i < 200; ++i) {
      std::vector<uint8_t> payload(3000), out(payload.size());
      std::mt19937 random(i);
      for (auto& byte : payload) byte = static_cast<uint8_t>(random());
      if (load_from_cache(&i, sizeof(i), out.data(), out.size(), nullptr) == out.size()) {
        EXPECT_EQ(out, payload);
      } else {
        ++misses;
        store_to_cache(&i, sizeof(i), payload.data(), payload.size(), nullptr);
      }
    }
    cache_shutdown();
    return misses;
  }

  void Overwrite(std::uintmax_t offset, size_t size) {
    std::fstream stream(dir / "dawn_cache.db", std::ios::in | std::ios::out | std::ios::binary);
    stream.seekp(static_cast<std::streamoff>(offset));
    stream << std::string(size, '!');
    stream.close();
    ASSERT_TRUE(stream);
  }

  // damage found at any point costs one slow start, never two
  void ExpectOneSlowStart(const std::function<void(std::uintmax_t)>& damage) {
    ASSERT_EQ(Start(), 200);
    ASSERT_EQ(Start(), 0);
    damage(std::filesystem::file_size(dir / "dawn_cache.db"));
    EXPECT_GT(Start(), 0);
    EXPECT_EQ(Start(), 0);
  }

  void LoadWhileLocked() {
    sqlite3* writer = nullptr;
    ASSERT_EQ(sqlite3_open(file.c_str(), &writer), SQLITE_OK);
    ASSERT_EQ(sqlite3_exec(writer, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr), SQLITE_OK);
    EXPECT_EQ(Load(), 0u);
    EXPECT_EQ(sqlite3_close(writer), SQLITE_OK);
  }
};

TEST_F(GpuCacheTest, RebuildsDamagedFile) {
  std::ofstream(dir / "dawn_cache.db", std::ios::binary) << "not a database file";
  EXPECT_EQ(Load(), 0u);
  Store();
  EXPECT_EQ(Load(), sizeof(value));
}

TEST_F(GpuCacheTest, RebuildsDamagedSchemaPage) {
  Exec("PRAGMA page_size=4096; CREATE TABLE aurora_schema(value INTEGER); INSERT INTO aurora_schema VALUES(2)");
  DamageSecondPage();
  Store();
  EXPECT_EQ(Load(), sizeof(value));
}

TEST_F(GpuCacheTest, DamagedHeaderCostsOneSlowStart) {
  ExpectOneSlowStart([this](auto) { Overwrite(0, 100); });
}

TEST_F(GpuCacheTest, DamagedMiddleCostsOneSlowStart) {
  ExpectOneSlowStart([this](auto size) { Overwrite(size / 2, 65536); });
}

TEST_F(GpuCacheTest, TruncatedFileCostsOneSlowStart) {
  ExpectOneSlowStart([this](auto size) { std::filesystem::resize_file(dir / "dawn_cache.db", size / 2); });
}

TEST_F(GpuCacheTest, DamagedMiddleCostsOneSlowStartBesideAnotherInstance) {
  sqlite3* other = nullptr;
  ExpectOneSlowStart([&](auto size) {
    Overwrite(size / 2, 65536);
    ASSERT_EQ(sqlite3_open(file.c_str(), &other), SQLITE_OK);
    ASSERT_EQ(sqlite3_exec(other, "SELECT * FROM aurora_schema", nullptr, nullptr, nullptr), SQLITE_OK);
  });
  EXPECT_EQ(sqlite3_exec(other, "SELECT * FROM aurora_schema", nullptr, nullptr, nullptr), SQLITE_OK);
  EXPECT_EQ(sqlite3_close(other), SQLITE_OK);
}

TEST_F(GpuCacheTest, RetriesWhenWriterReleasesLock) {
  Store();
  cache_shutdown();
  LoadWhileLocked();
  EXPECT_EQ(Load(), sizeof(value));
}

TEST_F(GpuCacheTest, RetriesDamagedCacheResetAfterWriterReleasesLock) {
  // damage the cache table so opening succeeds but the first lookup fails
  Exec("PRAGMA page_size=4096;"
       "CREATE TABLE cache(key BLOB PRIMARY KEY, value BLOB, size INTEGER, compressed INTEGER) WITHOUT ROWID;"
       "CREATE TABLE aurora_schema(value INTEGER); INSERT INTO aurora_schema VALUES(2)");
  DamageSecondPage();
  EXPECT_EQ(Load(), 0u);
  LoadWhileLocked();
  Store();
  EXPECT_EQ(Load(), sizeof(value));
}

TEST_F(GpuCacheTest, ReadsLegacyRawEntries) {
  Store();
  Exec("UPDATE cache SET value=x'74657374206461746100', compressed=0");
  EXPECT_EQ(Load(), sizeof(value));
}

TEST_F(GpuCacheTest, StoreCanRecoverAfterStatementFailure) {
  ASSERT_EQ(Load(), 0u);
  Exec("CREATE TRIGGER reject BEFORE INSERT ON cache BEGIN SELECT RAISE(FAIL,'blocked'); END");
  store_to_cache("other", 6, value, sizeof(value), nullptr);
  EXPECT_EQ(Load(), 0u);
  Exec("DROP TRIGGER reject");
  Store();
  EXPECT_EQ(Load(), sizeof(value));
}

#ifdef AURORA_CACHE_USE_ZSTD
TEST_F(GpuCacheTest, RejectsChangedPayloadWithSameSize) {
  Store();
  ASSERT_EQ(Load(), sizeof(value));
  Exec("UPDATE cache SET value=CAST(substr(value,1,length(value)-1) || "
       "CASE WHEN substr(value,-1)=x'00' THEN x'01' ELSE x'00' END AS BLOB)");
  EXPECT_EQ(Load(), 0u);
  Store();
  EXPECT_EQ(Load(), sizeof(value));
}
#endif
} // namespace
} // namespace aurora::webgpu
