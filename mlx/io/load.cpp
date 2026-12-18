// Copyright © 2023-2026 Apple Inc.
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif // _WIN32

#ifdef __APPLE__
#include <mach/mach.h>
#endif // __APPLE__

#include "mlx/backend/cuda/cuda.h"
#include "mlx/io.h"
#include "mlx/io/load.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

// Adapted from
// https://github.com/angeloskath/supervised-lda/blob/master/include/ldaplusplus/NumpyFormat.hpp

namespace mlx::core {

namespace {

constexpr uint8_t MAGIC[] = {
    0x93,
    0x4e,
    0x55,
    0x4d,
    0x50,
    0x59,
};

inline bool is_big_endian() {
  union ByteOrder {
    int32_t i;
    uint8_t c[4];
  };
  ByteOrder b = {0x01234567};

  return b.c[0] == 0x01;
}

// Array protocol typestring for Dtype
std::string dtype_to_array_protocol(const Dtype& t) {
  std::ostringstream r;
  if (size_of(t) > 1) {
    r << (is_big_endian() ? ">" : "<");
  } else {
    r << "|";
  }
  r << kindof(t) << (int)size_of(t);
  return r.str();
}

// Dtype from array protocol type string
Dtype dtype_from_array_protocol(std::string_view t) {
  if (t.length() == 2 || t.length() == 3) {
    std::string_view r = t.length() == 3 ? t.substr(1, 2) : t;

    if (r == "V2") {
      return bfloat16;
    }

    uint8_t size = r[1] - '0';

    switch (r[0]) {
      case 'b': {
        if (size == 1)
          return bool_;
        break;
      }
      case 'i': {
        if (size == 1)
          return int8;
        else if (size == 2)
          return int16;
        else if (size == 4)
          return int32;
        else if (size == 8)
          return int64;
        break;
      }
      case 'u': {
        if (size == 1)
          return uint8;
        else if (size == 2)
          return uint16;
        else if (size == 4)
          return uint32;
        else if (size == 8)
          return uint64;
        break;
      }
      case 'f': {
        if (size == 2)
          return float16;
        else if (size == 4)
          return float32;
        else if (size == 8)
          return float64;
        break;
      }
      case 'c': {
        if (size == 8)
          return complex64;
        break;
      }
    }
  }

  throw std::invalid_argument(
      "[from_str] Unsupported array protocol type-string: " + std::string(t));
}

#ifdef _WIN32

// There is no pread on Windows, emulate it with ReadFile.
int64_t pread(int fd, void* buf, uint64_t size, uint64_t offset) {
  HANDLE file = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
  if (file == INVALID_HANDLE_VALUE) {
    return -1;
  }

  OVERLAPPED overlapped = {0};
  overlapped.Offset = offset & 0xFFFFFFFF;
  overlapped.OffsetHigh = (offset >> 32) & 0xFFFFFFFF;

  DWORD bytes_read;
  if (!ReadFile(file, buf, size, &bytes_read, &overlapped)) {
    if (GetLastError() != ERROR_HANDLE_EOF) {
      return -1;
    }
  }

  return bytes_read;
}

// Share delete access, so that a save can replace the file while it is open.
int open_for_read(const std::string& file_path) {
  HANDLE file = CreateFileA(
      file_path.c_str(),
      GENERIC_READ,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      nullptr,
      OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL,
      nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    return -1;
  }
  int fd =
      _open_osfhandle(reinterpret_cast<intptr_t>(file), _O_RDONLY | _O_BINARY);
  if (fd < 0) {
    CloseHandle(file);
  }
  return fd;
}

#if NTDDI_VERSION >= NTDDI_WIN10_RS1
// MoveFileExW, which fs::rename uses, cannot replace a file that is open.
// A rename with POSIX semantics can, if all open handles share delete access.
bool posix_rename(
    const std::filesystem::path& from,
    const std::filesystem::path& to) {
  HANDLE file = CreateFileW(
      from.c_str(),
      DELETE,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      nullptr,
      OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL,
      nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    return false;
  }
  std::error_code error;
  auto target = std::filesystem::absolute(to, error);
  if (error) {
    CloseHandle(file);
    return false;
  }
  std::wstring name = target.wstring();
  auto name_size = static_cast<DWORD>(name.size() * sizeof(wchar_t));
  std::vector<char> buffer(
      offsetof(FILE_RENAME_INFO, FileName) + name_size + sizeof(wchar_t));
  auto info = reinterpret_cast<FILE_RENAME_INFO*>(buffer.data());
  info->Flags =
      FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
  info->RootDirectory = nullptr;
  info->FileNameLength = name_size;
  std::memcpy(info->FileName, name.c_str(), name_size + sizeof(wchar_t));
  bool renamed =
      SetFileInformationByHandle(
          file, FileRenameInfoEx, info, static_cast<DWORD>(buffer.size())) != 0;
  CloseHandle(file);
  return renamed;
}
#endif // NTDDI_VERSION >= NTDDI_WIN10_RS1

#else // _WIN32

int open_for_read(const std::string& file_path) {
  return open(file_path.c_str(), O_RDONLY | O_BINARY);
}

#endif

// Rename `from` over `to`, replacing `to` if it exists.
void replace_file(
    const std::filesystem::path& from,
    const std::filesystem::path& to) {
#ifdef _WIN32
#if NTDDI_VERSION >= NTDDI_WIN10_RS1
  if (posix_rename(from, to)) {
    return;
  }
#endif // NTDDI_VERSION >= NTDDI_WIN10_RS1
#endif // _WIN32
  std::filesystem::rename(from, to);
}

} // namespace

/** Save array to out stream in .npy format */
void save(std::shared_ptr<io::Writer> out_stream, array a) {
  ////////////////////////////////////////////////////////
  // Check array

  a = contiguous(a, true);
  a.eval();

  // Open only after the inputs are evaluated: opening a FileWriter
  // truncates the file and lazy inputs may still read from it.
  out_stream->open();

  ////////////////////////////////////////////////////////
  // Check file
  if (!out_stream->good() || !out_stream->is_open()) {
    throw std::runtime_error("[save] Failed to open " + out_stream->label());
  }

  ////////////////////////////////////////////////////////
  // Prepare header
  std::ostringstream magic_ver_len;
  magic_ver_len.write(reinterpret_cast<const char*>(MAGIC), 6);

  std::string fortran_order = a.flags().col_contiguous ? "True" : "False";
  std::ostringstream header;
  header << "{'descr': '" << dtype_to_array_protocol(a.dtype()) << "',"
         << " 'fortran_order': " << fortran_order << "," << " 'shape': (";
  for (auto i : a.shape()) {
    header << i << ", ";
  }
  header << ")}";

  size_t header_len = static_cast<size_t>(header.tellp());
  bool is_v1 = header_len + 15 < std::numeric_limits<uint16_t>::max();

  // Pad out magic + version + header_len + header + \n to be divisible by 16
  size_t padding = (6 + 2 + (2 + 2 * is_v1) + header_len + 1) % 16;

  header << std::string(padding, ' ') << '\n';

  if (is_v1) {
    magic_ver_len << (char)0x01 << (char)0x00;

    uint16_t v1_header_len = header.tellp();
    const char* len_bytes = reinterpret_cast<const char*>(&v1_header_len);

    if (!is_big_endian()) {
      magic_ver_len.write(len_bytes, 2);
    } else {
      magic_ver_len.write(len_bytes + 1, 1);
      magic_ver_len.write(len_bytes, 1);
    }
  } else {
    magic_ver_len << (char)0x02 << (char)0x00;

    uint32_t v2_header_len = header.tellp();
    const char* len_bytes = reinterpret_cast<const char*>(&v2_header_len);

    if (!is_big_endian()) {
      magic_ver_len.write(len_bytes, 4);
    } else {
      magic_ver_len.write(len_bytes + 3, 1);
      magic_ver_len.write(len_bytes + 2, 1);
      magic_ver_len.write(len_bytes + 1, 1);
      magic_ver_len.write(len_bytes, 1);
    }
  }
  ////////////////////////////////////////////////////////
  // Serialize array

  out_stream->write(magic_ver_len.str().c_str(), magic_ver_len.str().length());
  out_stream->write(header.str().c_str(), header.str().length());
  // An empty array has no data to write, and asking for its pointer is not
  // meaningful, so stop after the header.
  if (a.nbytes() > 0) {
    out_stream->write(a.data<char>(), a.nbytes());
  }
}

/** Save array to file in .npy format */
void save(std::string file, array a) {
  // Add .npy to file name if it is not there
  if (file.length() < 4 || file.substr(file.length() - 4, 4) != ".npy")
    file += ".npy";

  // Serialize array
  io::write_and_replace(file, [&a](const std::string& path) {
    save(std::make_shared<io::FileWriter>(path), a);
  });
}

/** Load array from reader in .npy format */
array load(std::shared_ptr<io::Reader> in_stream, StreamOrDevice s) {
  ////////////////////////////////////////////////////////
  // Open and check file
  if (!in_stream->good() || !in_stream->is_open()) {
    throw std::runtime_error("[load] Failed to open " + in_stream->label());
  }

  auto stream = cu::is_available() ? to_stream(s) : to_stream(s, Device::cpu);

  ////////////////////////////////////////////////////////
  // Read header and prepare array details

  // Read and check magic
  char read_magic_and_ver[8];
  in_stream->read(read_magic_and_ver, 8);
  if (std::memcmp(read_magic_and_ver, MAGIC, 6) != 0) {
    throw std::runtime_error("[load] Invalid header in " + in_stream->label());
  }

  // Read and check version
  if (read_magic_and_ver[6] != 1 && read_magic_and_ver[6] != 2) {
    throw std::runtime_error(
        "[load] Unsupported npy format version in " + in_stream->label());
  }

  // Read header len and header
  int header_len_size = read_magic_and_ver[6] == 1 ? 2 : 4;
  size_t header_len;

  if (header_len_size == 2) {
    uint16_t v1_header_len;
    in_stream->read(reinterpret_cast<char*>(&v1_header_len), header_len_size);
    header_len = v1_header_len;
  } else {
    uint32_t v2_header_len;
    in_stream->read(reinterpret_cast<char*>(&v2_header_len), header_len_size);
    header_len = v2_header_len;
  }

  // Read the header
  std::vector<char> buffer(header_len + 1);
  in_stream->read(&buffer[0], header_len);
  buffer[header_len] = 0;
  std::string header(buffer.data(), header_len);

  // Read data type from header
  std::string dtype_str = header.substr(11, 3);
  bool read_is_big_endian = dtype_str[0] == '>';
  Dtype dtype = dtype_from_array_protocol(dtype_str);

  // Read contiguity order
  bool col_contiguous = header.at(34) == 'T';

  // Read array shape from header
  Shape shape;

  size_t st = header.find_last_of('(') + 1;
  size_t ed = header.find_last_of(')');
  std::string shape_str = header.substr(st, ed - st);

  size_t max_size = std::numeric_limits<size_t>::max() / size_of(dtype);
  size_t total_size = 1;
  while (!shape_str.empty()) {
    // Read current number and get position of comma
    size_t pos;
    int dim = std::stoi(shape_str, &pos);

    // Reject negative dims and a total byte count that overflows size_t
    if (dim < 0) {
      throw std::runtime_error(
          "[load] Negative dimension in shape in " + in_stream->label());
    }
    if (dim != 0 && total_size > max_size / dim) {
      throw std::runtime_error(
          "[load] Shape is too large in " + in_stream->label());
    }
    total_size *= dim;
    shape.push_back(dim);

    // Skip the comma and space and read the next number
    if (pos + 2 <= shape_str.length())
      shape_str = shape_str.substr(pos + 2);
    else {
      shape_str = shape_str.substr(pos);
      if (!shape_str.empty() && shape_str != " " && shape_str != ",") {
        throw std::runtime_error(
            "[load] Unknown error while parsing header in " +
            in_stream->label());
      }
      shape_str = "";
    }
  }

  ////////////////////////////////////////////////////////
  // Build primitive

  size_t offset = 8 + header_len_size + header.length();
  bool swap_endianness = read_is_big_endian != is_big_endian();

  if (col_contiguous) {
    std::reverse(shape.begin(), shape.end());
  }
  auto loaded_array = array(
      shape,
      dtype,
      std::make_shared<Load>(stream, in_stream, offset, swap_endianness),
      std::vector<array>{});
  if (col_contiguous) {
    loaded_array = transpose(loaded_array, s);
  }

  return loaded_array;
}

/** Load array from file in .npy format */
array load(std::string file, StreamOrDevice s) {
  return load(std::make_shared<io::ParallelFileReader>(std::move(file)), s);
}

namespace io {

namespace {

// The reads to keep in flight while reading a file in batches. The disk, not
// the cpu, is the limit here: a thread waits for it most of the time, but a
// queue deeper than the device can serve only adds latency. Half the cores
// saturates the storage of a machine, which is faster on the machines that
// have more cores.
size_t batch_thread_count() {
  size_t n_cores = std::thread::hardware_concurrency();
  return std::clamp<size_t>(n_cores / 2, 4, 16);
}

// The pool of the batched reads. Every reader shares it, because the disk is
// one resource: a pool per file would multiply the reads in flight by the
// number of open files, which is how a sharded model is read.
//
// It is held with a weak reference, so the threads start with the first
// batched read and stop once the readers that use them are destroyed. Reading
// a file is a startup task, and this keeps no thread for the rest of the run.
std::shared_ptr<ThreadPool> acquire_batch_pool() {
  static std::mutex mtx;
  static std::weak_ptr<ThreadPool> weak_pool;

  std::lock_guard<std::mutex> lock(mtx);
  auto pool = weak_pool.lock();
  if (!pool) {
    pool = std::make_shared<ThreadPool>(batch_thread_count());
    weak_pool = pool;
  }
  return pool;
}

} // namespace

void write_and_replace(
    const std::filesystem::path& file,
    const std::function<void(const std::filesystem::path&)>& write) {
  namespace fs = std::filesystem;

  // Replace the file a symlink points to, not the symlink.
  std::error_code error;
  auto target = fs::canonical(file, error);
  bool exists = !error;
  if (!exists) {
    target = file;
  }

  // A unique name, so concurrent saves to the same file do not share it.
  auto tmp = target;
  tmp += ".tmp" + std::to_string(std::random_device{}());
  try {
    write(tmp);
    if (exists) {
      fs::permissions(tmp, fs::status(target).permissions());
    }
    replace_file(tmp, target);
  } catch (...) {
    fs::remove(tmp, error);
    throw;
  }
}

void write_and_replace(
    const std::string& file,
    const std::function<void(const std::string&)>& write) {
  write_and_replace(
      std::filesystem::path(file),
      [&](const std::filesystem::path& tmp) { write(tmp.string()); });
}

ThreadPool& thread_pool() {
  // Leak - see Scheduler singleton comment in scheduler.cpp.
  static ThreadPool* pool_ = new ThreadPool{4};
  return *pool_;
}

#ifdef __APPLE__
struct OpenFile {
  int readers{0};
  int64_t unread{0};
  // Whether the file is read through the file cache, once its first read
  // decides.
  std::optional<bool> cached;
};
#endif // __APPLE__

namespace {

bool pread_all(int fd, size_t offset, size_t size, char* buffer) {
  while (size != 0) {
    auto m = pread(fd, buffer, size, offset);
    if (m < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (m == 0) {
      return false;
    }
    buffer += m;
    size -= m;
    offset += m;
  }
  return true;
}

#ifdef __APPLE__

// What loads may still allocate, from the system's last free memory count.
struct LoadMemory {
  std::mutex mtx;
  // One send right, held for the life of the process.
  mach_port_t host{mach_host_self()};
  vm_statistics64_data_t stats{};
  int64_t free_bytes{0};
  // Bytes read since the system counted free memory.
  int64_t landed{0};
  // Bytes of open files not read yet, and of those read through the cache.
  int64_t unread{0};
  int64_t unread_cached{0};
  // A file can have many readers, each reading some of its arrays.
  std::unordered_map<std::string, OpenFile> files;
};

LoadMemory& load_memory() {
  // Leak - see Scheduler singleton comment in scheduler.cpp.
  static LoadMemory* memory = new LoadMemory;
  return *memory;
}

// A cached read leaves a second copy of the file in the file cache. Under
// memory pressure the system keeps those recent pages and compresses the
// memory of other processes instead, so only cache a file that fits in the
// memory that stays free after the rest of the load.
bool fits_in_free_memory(LoadMemory& m, int64_t size) {
  vm_statistics64_data_t stats{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(
          m.host,
          HOST_VM_INFO64,
          reinterpret_cast<host_info64_t>(&stats),
          &count) != KERN_SUCCESS) {
    return true;
  }
  // Apps share a limit on how often the system counts memory. Over the limit,
  // a call returns the last count made for any app, so the same count again
  // is not news.
  if (std::memcmp(&stats, &m.stats, sizeof(stats)) != 0) {
    m.stats = stats;
    m.free_bytes =
        (int64_t(stats.free_count) - int64_t(stats.speculative_count)) *
        int64_t(vm_page_size);
    m.landed = 0;
  }
  return m.free_bytes - m.landed > size + m.unread + m.unread_cached;
}

// F_NOCACHE skips the file cache only for page aligned reads, so read whole
// pages into a small aligned buffer and copy the bytes out.
bool pread_uncached(int fd, size_t offset, size_t size, char* buffer) {
  constexpr size_t max_staging = 1 << 22;
  size_t start = offset / vm_page_size * vm_page_size;
  size_t end = (offset + size + vm_page_size - 1) / vm_page_size * vm_page_size;
  size_t staging_size = std::min(max_staging, end - start);
  void* staging = nullptr;
  if (posix_memalign(&staging, vm_page_size, staging_size) != 0) {
    return false;
  }
  bool ok = true;
  while (ok && size != 0) {
    start = offset / vm_page_size * vm_page_size;
    size_t skip = offset - start;
    size_t n = std::min(size, staging_size - skip);
    ok = pread_all(fd, start, skip + n, static_cast<char*>(staging));
    if (ok) {
      std::memcpy(buffer, static_cast<char*>(staging) + skip, n);
    }
    buffer += n;
    offset += n;
    size -= n;
  }
  free(staging);
  return ok;
}

#endif // __APPLE__

} // namespace

ParallelFileReader::ParallelFileReader(std::string file_path)
    : fd_(open_for_read(file_path)), label_(std::move(file_path)) {
#ifdef __APPLE__
  if (fd_ >= 0) {
    auto size = std::max<int64_t>(lseek(fd_, 0, SEEK_END), 0);
    lseek(fd_, 0, SEEK_SET);
    auto& m = load_memory();
    std::lock_guard<std::mutex> lock(m.mtx);
    file_ = &m.files[label_];
    if (file_->readers++ == 0) {
      file_->unread = size;
      m.unread += size;
    }
  }
#endif // __APPLE__
}

ParallelFileReader::~ParallelFileReader() {
  if (fd_ >= 0) {
    close(fd_);
  }
#ifdef __APPLE__
  if (file_) {
    auto& m = load_memory();
    std::lock_guard<std::mutex> lock(m.mtx);
    if (--file_->readers == 0) {
      m.unread -= file_->unread;
      if (file_->cached.value_or(false)) {
        m.unread_cached -= file_->unread;
      }
      m.files.erase(label_);
    }
  }
#endif // __APPLE__
}

ThreadPool& ParallelFileReader::thread_pool() {
  std::call_once(pool_once_, [this]() { pool_ = acquire_batch_pool(); });
  return *pool_;
}

void ParallelFileReader::read(char* data, size_t n) {
  while (n != 0) {
    auto m = ::read(fd_, data, std::min(n, static_cast<size_t>(INT32_MAX)));
    if (m < 0) {
      if (errno == EINTR) {
        continue;
      }
      std::ostringstream msg;
      msg << "[read] Unable to read " << n << " bytes from file.";
      throw std::runtime_error(msg.str());
    }
    if (m == 0) {
      std::ostringstream msg;
      msg << "[read] Unable to read " << n << " bytes from file.";
      throw std::runtime_error(msg.str());
    }
    data += m;
    n -= m;
  }
}

void ParallelFileReader::read(char* data, size_t n, size_t offset) {
#ifdef __APPLE__
  // The first read decides for the file and all its readers.
  std::call_once(cache_once_, [this]() {
    if (!file_) {
      return;
    }
    auto& m = load_memory();
    {
      std::lock_guard<std::mutex> lock(m.mtx);
      if (!file_->cached) {
        file_->cached = fits_in_free_memory(m, file_->unread);
        if (*file_->cached) {
          m.unread_cached += file_->unread;
        }
      }
      cached_ = *file_->cached;
    }
    // Without F_NOCACHE the reads go through the file cache anyway.
    if (!cached_ && fcntl(fd_, F_NOCACHE, 1) != 0) {
      cached_ = true;
    }
  });
#endif // __APPLE__
  auto readfn = [this](size_t offset, size_t size, char* buffer) {
#ifdef __APPLE__
    if (!file_) {
      return pread_all(fd_, offset, size, buffer);
    }
    bool ok = cached_ ? pread_all(fd_, offset, size, buffer)
                      : pread_uncached(fd_, offset, size, buffer);
    if (!ok) {
      return false;
    }
    auto& m = load_memory();
    std::lock_guard<std::mutex> lock(m.mtx);
    auto read = std::min<int64_t>(file_->unread, size);
    file_->unread -= read;
    m.unread -= read;
    if (*file_->cached) {
      m.unread_cached -= read;
    }
    m.landed += cached_ ? 2 * int64_t(size) : int64_t(size);
    return true;
#else
    return pread_all(fd_, offset, size, buffer);
#endif // __APPLE__
  };
  // Read the whole batches in the pool and what is left in this thread.
  std::vector<std::future<bool>> futs;
  while (n >= batch_size_) {
    futs.emplace_back(thread_pool().enqueue(readfn, offset, batch_size_, data));
    data += batch_size_;
    offset += batch_size_;
    n -= batch_size_;
  }
  bool ok = n == 0 || readfn(offset, n, data);

  // Wait for every batch, they all write into |data|.
  for (auto& f : futs) {
    ok = f.get() && ok;
  }
  if (!ok) {
    throw std::runtime_error("[read] Unable to read from file.");
  }
}

} // namespace io

} // namespace mlx::core
