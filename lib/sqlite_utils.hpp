#pragma once

#include "internal.hpp"
#include "io.hpp"

#include <sqlite3.h>

#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

namespace aurora::sqlite {

inline int exec(sqlite3* db, const char* sql) { return sqlite3_exec(db, sql, nullptr, nullptr, nullptr); }

template <typename T>
int exec(sqlite3* db, const char* sql, T callback, char** errmsg = nullptr) {
  return sqlite3_exec(
      db, sql,
      [](void* cb, int argc, char** argv, char** columns) -> int {
        auto& fp = *static_cast<T*>(cb);
        if constexpr (std::is_same_v<decltype(fp(0, 0, 0)), void>) {
          fp(argc, argv, columns);
          return 0;
        } else {
          return fp(argc, argv, columns);
        }
      },
      &callback, errmsg);
}

class Transaction {
public:
  Transaction(sqlite3* db, Module& log, bool immediate = false) : m_db(db), m_log(log) {
    const auto type = immediate ? "BEGIN IMMEDIATE" : "BEGIN";
    const auto ret = sqlite3_exec(m_db, type, nullptr, nullptr, nullptr);
    if (ret != SQLITE_OK) {
      m_log.error("Failed to start transaction: {}", sqlite3_errmsg(m_db));
      return;
    }
    m_active = true;
  }

  Transaction(const Transaction&) = delete;
  Transaction& operator=(const Transaction&) = delete;
  Transaction(Transaction&&) = delete;
  Transaction& operator=(Transaction&&) = delete;

  ~Transaction() {
    if (!m_active) {
      return;
    }

    const auto ret = sqlite3_exec(m_db, "ROLLBACK", nullptr, nullptr, nullptr);
    if (ret != SQLITE_OK) {
      m_log.error("Failed to roll back transaction (uh oh?): {}", sqlite3_errmsg(m_db));
    }
  }

  void commit() {
    if (!m_active) {
      return;
    }

    const auto ret = sqlite3_exec(m_db, "COMMIT", nullptr, nullptr, nullptr);
    if (ret != SQLITE_OK) {
      m_log.error("Failed to commit transaction: {}", sqlite3_errmsg(m_db));
      return;
    }

    m_active = false;
  }

  explicit operator bool() const { return m_active; }

private:
  sqlite3* m_db = nullptr;
  Module& m_log;
  bool m_active = false;
};

// True unless PRAGMA quick_check reports damage. A database that can't be checked for another
// reason (busy, locked) counts as healthy here.
inline bool passes_quick_check(sqlite3* db) {
  sqlite3_stmt* stmt = nullptr;
  int ret = sqlite3_prepare_v2(db, "PRAGMA quick_check", -1, &stmt, nullptr);
  bool healthy = true;
  if (ret == SQLITE_OK) {
    ret = sqlite3_step(stmt);
    if (ret == SQLITE_ROW) {
      const auto* message = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
      healthy = message != nullptr && std::strcmp(message, "ok") == 0;
    }
  }
  sqlite3_finalize(stmt);
  const int primary = ret & 0xff;
  if (primary == SQLITE_CORRUPT || primary == SQLITE_NOTADB) {
    healthy = false;
  }
  return healthy;
}

// Opens a cache database. If it is damaged, it is closed and moved aside with its -wal and -shm
// files (to <name>.damaged), and a fresh one is opened in its place, so a damaged cache is rebuilt
// instead of staying broken for good. If it can't be moved (another process has it open), the
// damaged database is returned open and the caller's own handling applies. *healthy (when given) says
// whether the database returned passed the check (a fresh one does), so the caller needn't run its own
// quick_check, which reads the whole database again (~50 ms for a 110 MB shader cache, audit C4).
inline int open_cache_db(const std::string& path, sqlite3** db, Module& log, bool* healthy = nullptr) {
  if (healthy != nullptr) {
    *healthy = true;
  }
  int ret = sqlite3_open(path.c_str(), db);
  if (ret != SQLITE_OK || passes_quick_check(*db)) {
    return ret;
  }
  sqlite3_close(*db);
  *db = nullptr;
  const auto file = io::fs_path_from_string(path);
  auto aside = file;
  aside += ".damaged";
  std::error_code ec;
  for (const char* suffix : {"", "-wal", "-shm"}) {
    auto old = aside;
    old += suffix;
    std::filesystem::remove(old, ec);
  }
  std::filesystem::rename(file, aside, ec);
  if (ec) {
    log.warn("Cache database '{}' is damaged and could not be moved aside ({}); leaving it", path, ec.message());
    if (healthy != nullptr) {
      *healthy = false;
    }
    return sqlite3_open(path.c_str(), db);
  } else {
    for (const char* suffix : {"-wal", "-shm"}) {
      auto from = file;
      from += suffix;
      auto to = aside;
      to += suffix;
      std::error_code sideEc;
      std::filesystem::rename(from, to, sideEc);
    }
    log.warn("Cache database '{}' was damaged; moved it aside and starting a fresh one", path);
  }
  return sqlite3_open(path.c_str(), db);
}

} // namespace aurora::sqlite
