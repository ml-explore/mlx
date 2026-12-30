// Copyright © 2023 Apple Inc.

#pragma once

#include <cerrno>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "mlx/threadpool.h"

// Strictly we need to operate on files in binary mode (to avoid \r getting
// automatically inserted), but every modern system except for Windows no
// longer differentiates between binary and text files and for them define
// the flag as no-op.
#ifndef O_BINARY
#define O_BINARY 0
#endif

namespace mlx::core {

namespace io {

ThreadPool& thread_pool();

// `path` is UTF-8, but Windows reads narrow strings as the ANSI code page.
inline std::filesystem::path utf8_path(const std::string& path) {
  return std::u8string(path.begin(), path.end());
}

// Calls `write` with a temporary path next to `file`, then renames that file
// over `file`. If `write` throws, an existing `file` is left unchanged. A
// symlink at `file` is followed, and the replaced file keeps its permissions.
void write_and_replace(
    const std::filesystem::path& file,
    const std::function<void(const std::filesystem::path&)>& write);
void write_and_replace(
    const std::string& file,
    const std::function<void(const std::string&)>& write);

class Reader {
 public:
  virtual bool is_open() const = 0;
  virtual bool good() const = 0;
  virtual size_t tell() = 0; // tellp is non-const in iostream
  virtual void seek(
      int64_t off,
      std::ios_base::seekdir way = std::ios_base::beg) = 0;
  virtual void read(char* data, size_t n) = 0;
  virtual void read(char* data, size_t n, size_t offset) = 0;
  virtual std::string label() const = 0;
  virtual ~Reader() = default;
};

class Writer {
 public:
  virtual bool is_open() const = 0;
  virtual bool good() const = 0;
  virtual size_t tell() = 0;
  virtual void seek(
      int64_t off,
      std::ios_base::seekdir way = std::ios_base::beg) = 0;
  virtual void write(const char* data, size_t n) = 0;
  virtual std::string label() const = 0;
  virtual void open() {}

  virtual ~Writer() = default;
};

class ParallelFileReader : public Reader {
 public:
  explicit ParallelFileReader(std::string file_path);

  ~ParallelFileReader() override;

  bool is_open() const override {
    return fd_ >= 0;
  }

  bool good() const override {
    return is_open();
  }

  size_t tell() override {
#ifdef _WIN32
    return _lseeki64(fd_, 0, SEEK_CUR);
#else
    return lseek(fd_, 0, SEEK_CUR);
#endif
  }

  // Warning: do not use this function from multiple threads as
  // it advances the file descriptor
  void seek(int64_t off, std::ios_base::seekdir way = std::ios_base::beg)
      override {
    int origin;
    if (way == std::ios_base::beg) {
      origin = SEEK_SET;
    } else if (way == std::ios_base::end) {
      origin = SEEK_END;
    } else {
      origin = SEEK_CUR;
    }
#ifdef _WIN32
    _lseeki64(fd_, off, origin);
#else
    lseek(fd_, off, origin);
#endif
  }

  // Warning: do not use this function from multiple threads as
  // it advances the file descriptor
  void read(char* data, size_t n) override;

  void read(char* data, size_t n, size_t offset) override;

  std::string label() const override {
    return "file " + label_;
  }

 private:
  // Reads larger than this are split in batches and read in parallel.
  static constexpr size_t batch_size_ = 1 << 25;

  // The pool that reads the batches, held from the first batched read until
  // the reader is destroyed. It cannot be io::thread_pool(), the tasks that
  // run there wait for these batches and would deadlock in the same pool.
  ThreadPool& thread_pool();

#ifdef __APPLE__
  uint64_t file_size_{0};
  bool nocache_{false};
#endif

  int fd_;
  std::string label_;
  std::once_flag pool_once_;
  std::shared_ptr<ThreadPool> pool_;
};

class FileWriter : public Writer {
 public:
  explicit FileWriter() {}
  explicit FileWriter(std::string file_path)
      : file_path_(std::move(file_path)) {}

  FileWriter(const FileWriter&) = delete;
  FileWriter& operator=(const FileWriter&) = delete;
  FileWriter(FileWriter&& other)
      : fd_(std::exchange(other.fd_, -1)),
        file_path_(std::move(other.file_path_)) {
    other.file_path_.clear();
  }

  ~FileWriter() override {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }

  // Kept separate from construction so lazy inputs can be evaluated first,
  // they may still read from the file.
  void open() override {
    if (fd_ < 0 && !file_path_.empty()) {
#ifdef _WIN32
      fd_ = ::_wopen(
          utf8_path(file_path_).c_str(),
          O_CREAT | O_WRONLY | O_TRUNC | O_BINARY,
          0644);
#else
      fd_ = ::open(
          file_path_.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_BINARY, 0644);
#endif
    }
  }

  bool is_open() const override {
    return fd_ >= 0;
  }

  bool good() const override {
    return is_open();
  }

  size_t tell() override {
    check_open();
#ifdef _WIN32
    auto pos = _lseeki64(fd_, 0, SEEK_CUR);
#else
    auto pos = lseek(fd_, 0, SEEK_CUR);
#endif
    if (pos < 0) {
      throw_error(errno, "[tell] Unable to get the position in");
    }
    return pos;
  }

  void seek(int64_t off, std::ios_base::seekdir way = std::ios_base::beg)
      override {
    check_open();
    int origin;
    if (way == std::ios_base::beg) {
      origin = SEEK_SET;
    } else if (way == std::ios_base::end) {
      origin = SEEK_END;
    } else {
      origin = SEEK_CUR;
    }
#ifdef _WIN32
    auto pos = _lseeki64(fd_, off, origin);
#else
    auto pos = lseek(fd_, off, origin);
#endif
    if (pos < 0) {
      throw_error(errno, "[seek] Unable to seek in");
    }
  }

  void write(const char* data, size_t n) override {
    check_open();
    while (n != 0) {
      auto m = ::write(fd_, data, std::min(n, static_cast<size_t>(INT32_MAX)));
      int error = errno;
      if (m < 0 && error == EINTR) {
        continue;
      }
      if (m <= 0) {
        throw_error(
            m < 0 ? error : EIO,
            "[write] Unable to write " + std::to_string(n) + " bytes to");
      }
      data += m;
      n -= m;
    }
  }

  // Flushes the data to the device and closes the file.
  void close() {
    check_open();
    int sync_error = sync();
    int closed = ::close(std::exchange(fd_, -1));
    int close_error = errno;
    if (sync_error != 0) {
      throw_error(sync_error, "[close] Unable to flush");
    }
    if (closed != 0 && close_error != EINTR) {
      throw_error(close_error, "[close] Unable to close");
    }
  }

  std::string label() const override {
    return "file " + file_path_;
  }

 private:
  void check_open() const {
    if (!is_open()) {
      throw std::runtime_error("[write] File " + file_path_ + " is not open.");
    }
  }

  // Returns 0 or the errno of the failed flush.
  int sync() const {
#ifdef _WIN32
    return _commit(fd_) == 0 ? 0 : errno;
#else
#ifdef __APPLE__
    // fsync only moves the data to the drive; see fsync(2).
    if (fcntl(fd_, F_FULLFSYNC) == 0) {
      return 0;
    }
    if (int e = errno;
        e != ENOTSUP && e != EOPNOTSUPP && e != EINVAL && e != ENOTTY) {
      return e;
    }
#endif
    return fsync(fd_) == 0 ? 0 : errno;
#endif
  }

  [[noreturn]] void throw_error(int error, const std::string& what) const {
    throw std::system_error(
        error, std::generic_category(), what + " " + label());
  }

  int fd_{-1};
  std::string file_path_;
};

} // namespace io
} // namespace mlx::core
