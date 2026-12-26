// Copyright © 2023-2024 Apple Inc.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/io/gguf.h"
#include "mlx/io/load.h"
#include "mlx/ops.h"

namespace mlx::core {

// https://github.com/antirez/gguf-tools/blob/af7d88d808a7608a33723fba067036202910acb3/gguflib.h#L102-L108
constexpr int gguf_array_header_size = 12;

namespace {

template <typename T>
  requires std::is_trivially_copyable_v<T>
T load_unaligned(const void* src) {
  T value;
  std::memcpy(&value, src, sizeof(T));
  return value;
}

template <typename T>
  requires std::is_trivially_copyable_v<T>
void store_unaligned(void* dst, const T& value) {
  std::memcpy(dst, &value, sizeof(T));
}

template <typename From, typename To = From>
  requires std::is_trivially_copyable_v<From> &&
    std::is_trivially_copyable_v<To>
array load_unaligned_array(const char* data, int size, Dtype dtype) {
  auto storage = allocator::malloc(sizeof(To) * size);
  auto* out = static_cast<To*>(storage.buffer().raw_ptr());
  if constexpr (std::is_same_v<From, To>) {
    if (size > 0) {
      std::memcpy(out, data, sizeof(To) * size);
    }
  } else {
    std::generate_n(out, size, [src = data]() mutable {
      auto value = load_unaligned<From>(src);
      src += sizeof(From);
      return static_cast<To>(value);
    });
  }
  return array(std::move(storage), {size}, dtype);
}

void store_array_header(char* dst, uint32_t type, uint64_t len) {
  store_unaligned(dst, type);
  store_unaligned(dst + sizeof(type), len);
}

} // namespace

std::optional<uint32_t> dtype_to_gguf_tensor_type(const Dtype& dtype) {
  switch (dtype) {
    case float32:
      return GGUF_TYPE_F32;
    case float16:
      return GGUF_TYPE_F16;
    case int8:
      return GGUF_TYPE_I8;
    case int16:
      return GGUF_TYPE_I16;
    case int32:
      return GGUF_TYPE_I32;
    default:
      return {};
  }
}

std::optional<Dtype> gguf_type_to_dtype(const uint32_t& gguf_type) {
  switch (gguf_type) {
    case GGUF_TYPE_F32:
      return float32;
    case GGUF_TYPE_F16:
      return float16;
    case GGUF_TYPE_I8:
      return int8;
    case GGUF_TYPE_I16:
      return int16;
    case GGUF_TYPE_I32:
      return int32;
    default:
      return {};
  }
}

[[noreturn]] void tensor_error(
    const gguf_tensor& tensor,
    const std::string& what) {
  std::ostringstream msg;
  msg << "[load_gguf] Tensor '" << std::string(tensor.name, tensor.namelen)
      << "' " << what << ". Perhaps an incomplete download or corrupt file?";
  throw std::runtime_error(msg.str());
}

Shape get_shape(const gguf_tensor& tensor) {
  Shape shape;
  uint64_t num_weights = 1;
  // The dimension order in GGML is the reverse of the order used in MLX.
  for (int i = tensor.ndim - 1; i >= 0; i--) {
    auto dim = tensor.dim[i];
    if (dim > std::numeric_limits<ShapeElem>::max()) {
      tensor_error(tensor, "has a dimension that is too large");
    }
    if (dim != 0 && num_weights > std::numeric_limits<uint64_t>::max() / dim) {
      tensor_error(
          tensor, "has a dimension product that does not fit in 64 bits");
    }
    num_weights *= dim;
    shape.push_back(dim);
  }
  return shape;
}

std::tuple<allocator::Data, Dtype> extract_tensor_data(
    gguf_tensor* tensor,
    Stream s) {
  if (tensor == nullptr) {
    throw std::invalid_argument(
        "[extract_tensor_data] Input tensor pointer is null.");
  }
  std::optional<Dtype> equivalent_dtype = gguf_type_to_dtype(tensor->type);
  // If there's an equivalent type, we can simply copy.
  if (equivalent_dtype.has_value()) {
    if (tensor->weights_data == nullptr) {
      throw std::runtime_error("[load_gguf] NULL tensor data pointer");
    }
    auto out = allocator::malloc(tensor->bsize);
    memcpy(
        out.buffer().raw_ptr(),
        tensor->weights_data,
        tensor->num_weights * equivalent_dtype.value().size());
    allocator::move_to_device_memory(out.buffer(), s);
    return {std::move(out), equivalent_dtype.value()};
  }
  // Otherwise, we convert to float16.
  // TODO: Add other dequantization options.
  if (tensor->num_weights >
      std::numeric_limits<size_t>::max() / sizeof(int16_t)) {
    tensor_error(*tensor, "has too many elements to convert to float16");
  }
  int16_t* data = gguf_tensor_to_f16(tensor);
  if (data == NULL) {
    throw std::runtime_error("[load_gguf] gguf_tensor_to_f16 failed");
  }
  const size_t new_size = tensor->num_weights * sizeof(int16_t);
  auto out = allocator::malloc(new_size);
  memcpy(out.buffer().raw_ptr(), data, new_size);
  free(data);
  allocator::move_to_device_memory(out.buffer(), s);
  return {std::move(out), float16};
}

inline size_t gguf_value_type_size(uint32_t type);

void set_mx_value_from_gguf(
    gguf_ctx* ctx,
    uint32_t type,
    gguf_value* val,
    GGUFMetaData& value) {
  const auto* p = reinterpret_cast<const char*>(val);
  switch (type) {
    case GGUF_VALUE_TYPE_UINT8:
      value = array(load_unaligned<uint8_t>(p), uint8);
      break;
    case GGUF_VALUE_TYPE_INT8:
      value = array(load_unaligned<int8_t>(p), int8);
      break;
    case GGUF_VALUE_TYPE_UINT16:
      value = array(load_unaligned<uint16_t>(p), uint16);
      break;
    case GGUF_VALUE_TYPE_INT16:
      value = array(load_unaligned<int16_t>(p), int16);
      break;
    case GGUF_VALUE_TYPE_UINT32:
      value = array(load_unaligned<uint32_t>(p), uint32);
      break;
    case GGUF_VALUE_TYPE_INT32:
      value = array(load_unaligned<int32_t>(p), int32);
      break;
    case GGUF_VALUE_TYPE_UINT64:
      value = array(load_unaligned<uint64_t>(p), uint64);
      break;
    case GGUF_VALUE_TYPE_INT64:
      value = array(load_unaligned<int64_t>(p), int64);
      break;
    case GGUF_VALUE_TYPE_FLOAT32:
      value = array(load_unaligned<float>(p), float32);
      break;
    case GGUF_VALUE_TYPE_BOOL:
      value = array(load_unaligned<uint8_t>(p) != 0, bool_);
      break;
    case GGUF_VALUE_TYPE_STRING:
      value = std::string(p + sizeof(uint64_t), load_unaligned<uint64_t>(p));
      break;
    case GGUF_VALUE_TYPE_FLOAT64:
      value = array(load_unaligned<double>(p), float32);
      break;
    case GGUF_VALUE_TYPE_ARRAY: {
      ctx->off += gguf_array_header_size; // Skip header
      const auto* data = p + gguf_array_header_size;
      auto array_type = load_unaligned<uint32_t>(p);
      auto len = load_unaligned<uint64_t>(p + sizeof(uint32_t));
      if (len > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(
            "[load_gguf] Array metadata value is too large.");
      }
      auto size = static_cast<int>(len);
      if (array_type == GGUF_VALUE_TYPE_ARRAY) {
        throw std::invalid_argument(
            "[load_gguf] Only supports loading 1-layer of nested arrays.");
      }
      switch (array_type) {
        case GGUF_VALUE_TYPE_UINT8:
          value = load_unaligned_array<uint8_t>(data, size, uint8);
          break;
        case GGUF_VALUE_TYPE_INT8:
          value = load_unaligned_array<int8_t>(data, size, int8);
          break;
        case GGUF_VALUE_TYPE_UINT16:
          value = load_unaligned_array<uint16_t>(data, size, uint16);
          break;
        case GGUF_VALUE_TYPE_INT16:
          value = load_unaligned_array<int16_t>(data, size, int16);
          break;
        case GGUF_VALUE_TYPE_UINT32:
          value = load_unaligned_array<uint32_t>(data, size, uint32);
          break;
        case GGUF_VALUE_TYPE_INT32:
          value = load_unaligned_array<int32_t>(data, size, int32);
          break;
        case GGUF_VALUE_TYPE_UINT64:
          value = load_unaligned_array<uint64_t>(data, size, uint64);
          break;
        case GGUF_VALUE_TYPE_INT64:
          value = load_unaligned_array<int64_t>(data, size, int64);
          break;
        case GGUF_VALUE_TYPE_FLOAT32:
          value = load_unaligned_array<float>(data, size, float32);
          break;
        case GGUF_VALUE_TYPE_BOOL:
          value = load_unaligned_array<uint8_t, bool>(data, size, bool_);
          break;
        case GGUF_VALUE_TYPE_STRING: {
          std::vector<std::string> strs(size);
          for (auto& str : strs) {
            auto len = load_unaligned<uint64_t>(data);
            str = std::string(data + sizeof(uint64_t), len);
            data += sizeof(uint64_t) + len;
            ctx->off += sizeof(uint64_t) + len;
          }
          value = std::move(strs);
          break;
        }
        case GGUF_VALUE_TYPE_FLOAT64:
          value = load_unaligned_array<double, float>(data, size, float32);
          break;
        default:
          throw std::runtime_error(
              "[load_gguf] Multiple levels of nested arrays are not supported.");
      }
      break;
    }
    default:
      throw std::runtime_error("[load_gguf] Received unexpected type.");
      break;
  }
  if (type == GGUF_VALUE_TYPE_STRING) {
    ctx->off += (sizeof(gguf_string) + std::get<std::string>(value).size());
  } else if (auto pv = std::get_if<array>(&value); pv) {
    auto elem_type =
        type == GGUF_VALUE_TYPE_ARRAY ? load_unaligned<uint32_t>(p) : type;
    ctx->off += pv->size() * gguf_value_type_size(elem_type);
  }
}

inline size_t gguf_value_type_size(uint32_t type) {
  switch (type) {
    case GGUF_VALUE_TYPE_BOOL:
    case GGUF_VALUE_TYPE_UINT8:
    case GGUF_VALUE_TYPE_INT8:
      return 1;
    case GGUF_VALUE_TYPE_UINT16:
    case GGUF_VALUE_TYPE_INT16:
      return 2;
    case GGUF_VALUE_TYPE_UINT32:
    case GGUF_VALUE_TYPE_INT32:
    case GGUF_VALUE_TYPE_FLOAT32:
      return 4;
    case GGUF_VALUE_TYPE_UINT64:
    case GGUF_VALUE_TYPE_INT64:
    case GGUF_VALUE_TYPE_FLOAT64:
      return 8;
    default:
      return 0;
  }
}

void check_metadata_value_in_file(
    const gguf_ctx* ctx,
    uint32_t type,
    const gguf_value* val) {
  auto end = ctx->data + ctx->size;
  // Bytes available from a pointer up to the end of the mapping; 0 if the
  // pointer lies outside [ctx->data, end].
  auto avail = [&](const uint8_t* p) -> size_t {
    return (p < ctx->data || p > end) ? 0 : static_cast<size_t>(end - p);
  };
  auto base = reinterpret_cast<const uint8_t*>(val);
  auto fail = [](const char* what) {
    std::ostringstream msg;
    msg << "[load_gguf] " << what
        << " Perhaps an incomplete download or corrupt file?";
    throw std::runtime_error(msg.str());
  };

  size_t fixed = gguf_value_type_size(type);
  if (fixed) {
    if (fixed > avail(base)) {
      fail("Metadata value extends past the end of the file.");
    }
    return;
  }

  auto check_string = [&](const uint8_t* p) -> const uint8_t* {
    auto len = load_unaligned<uint64_t>(p);
    if (sizeof(uint64_t) + len > avail(p)) {
      fail("String metadata value extends past the end of the file.");
    }
    return p + sizeof(uint64_t) + len;
  };

  if (type == GGUF_VALUE_TYPE_STRING) {
    if (sizeof(uint64_t) > avail(base)) {
      fail("String metadata value extends past the end of the file.");
    }
    check_string(base);
    return;
  }

  if (type == GGUF_VALUE_TYPE_ARRAY) {
    if (gguf_array_header_size > avail(base)) {
      fail("Metadata value extends past the end of the file.");
    }
    const uint8_t* elt = base + gguf_array_header_size;
    auto array_type = load_unaligned<uint32_t>(base);
    auto array_len = load_unaligned<uint64_t>(base + sizeof(uint32_t));
    size_t elt_size = gguf_value_type_size(array_type);
    if (elt_size) {
      if (array_len > avail(elt) / elt_size) {
        fail("Array metadata value extends past the end of the file.");
      }
      return;
    }
    if (array_type == GGUF_VALUE_TYPE_STRING) {
      const uint8_t* p = elt;
      for (uint64_t i = 0; i < array_len; i++) {
        if (sizeof(uint64_t) > avail(p)) {
          fail("Array metadata value extends past the end of the file.");
        }
        p = check_string(p);
      }
    }
    return;
  }

  throw std::runtime_error("[load_gguf] Received unexpected type.");
}

void check_header_in_file(const gguf_ctx* ctx, uint64_t off, uint64_t len) {
  if (off > ctx->size || len > ctx->size - off) {
    throw std::runtime_error(
        "[load_gguf] Header extends past the end of the file."
        " Perhaps an incomplete download or corrupt file?");
  }
}

// Metadata keys and tensor headers both start with a length-prefixed name
// followed by a uint32. Returns the offset of that uint32.
uint64_t check_name_in_file(const gguf_ctx* ctx, uint64_t off) {
  check_header_in_file(ctx, off, sizeof(uint64_t));
  auto len = load_unaligned<uint64_t>(ctx->data + off);
  off += sizeof(uint64_t);
  check_header_in_file(ctx, off, len);
  check_header_in_file(ctx, off + len, sizeof(uint32_t));
  return off + len;
}

std::unordered_map<std::string, GGUFMetaData> load_metadata(gguf_ctx* ctx) {
  std::unordered_map<std::string, GGUFMetaData> metadata;
  gguf_key key;
  while (ctx->left_kv > 0) {
    // Check the value first, gguf_get_key reads the one of general.alignment.
    auto type = ctx->data + check_name_in_file(ctx, ctx->off);
    check_metadata_value_in_file(
        ctx,
        load_unaligned<uint32_t>(type),
        reinterpret_cast<const gguf_value*>(type + sizeof(uint32_t)));
    gguf_get_key(ctx, &key);
    std::string key_name = std::string(key.name, key.namelen);
    auto& val = metadata.insert({key_name, GGUFMetaData{}}).first->second;
    set_mx_value_from_gguf(ctx, key.type, key.val, val);
  }
  return metadata;
}

// The first call to gguf_get_tensor walks all the tensor headers, so they have
// to be checked before it.
void check_tensor_headers(const gguf_ctx* ctx) {
  if (ctx->alignment == 0) {
    throw std::runtime_error("[load_gguf] general.alignment cannot be 0.");
  }
  auto off = ctx->off;
  for (uint64_t i = 0; i < ctx->left_tensors; i++) {
    off = check_name_in_file(ctx, off);
    auto ndim = load_unaligned<uint32_t>(ctx->data + off);
    off += sizeof(uint32_t) + ndim * sizeof(uint64_t);
    // The type and the data offset follow the dimensions.
    check_header_in_file(ctx, off, sizeof(uint32_t) + sizeof(uint64_t));
    auto type = load_unaligned<uint32_t>(ctx->data + off);
    // Q4_2 and Q4_3 were removed and have a block size of 0 in gguflib.
    if (type == 4 || type == 5) {
      throw std::runtime_error(
          "[load_gguf] Q4_2 and Q4_3 tensors are not supported.");
    }
    off += sizeof(uint32_t) + sizeof(uint64_t);
  }
}

void check_tensor_in_file(const gguf_ctx* ctx, const gguf_tensor& tensor) {
  if (tensor.offset < ctx->data_off) {
    tensor_error(tensor, "has a data offset that overflows the data section");
  }
  if (tensor.offset > ctx->size) {
    tensor_error(tensor, "has a data offset past the end of the file");
  }
  if (tensor.bsize > ctx->size - tensor.offset) {
    tensor_error(tensor, "extends past the end of the file");
  }
}

std::unordered_map<std::string, array> load_arrays(gguf_ctx* ctx, Stream s) {
  std::unordered_map<std::string, array> array_map;
  gguf_tensor tensor;

  auto check_insert = [](const auto& inserted) {
    if (!inserted.second) {
      std::ostringstream msg;
      msg << "[load_gguf] Duplicate parameter name " << inserted.first->second
          << " this can happend when loading quantized tensors.";
      throw std::runtime_error(msg.str());
    }
  };

  check_tensor_headers(ctx);
  while (gguf_get_tensor(ctx, &tensor)) {
    check_tensor_in_file(ctx, tensor);
    if (tensor.type == GGUF_TYPE_Q4_0 || tensor.type == GGUF_TYPE_Q4_1 ||
        tensor.type == GGUF_TYPE_Q8_0) {
      gguf_load_quantized(array_map, tensor, s);
    } else {
      std::string name(tensor.name, tensor.namelen);
      auto [data, dtype] = extract_tensor_data(&tensor, s);
      array loaded_array = array(std::move(data), get_shape(tensor), dtype);
      check_insert(array_map.insert({name, loaded_array}));
    }
  }
  return array_map;
}

GGUFLoad load_gguf(const std::string& file, StreamOrDevice s) {
  bool exists;
  {
    std::ifstream f(file.c_str());
    exists = f.good();
  }
  if (!exists) {
    throw std::invalid_argument("[load_gguf] Failed to open " + file);
  }

  std::unique_ptr<gguf_ctx, decltype(&gguf_close)> ctx(
      gguf_open(file.data()), gguf_close);
  if (!ctx) {
    throw std::runtime_error("[load_gguf] gguf_init failed");
  }
  auto metadata = load_metadata(ctx.get());
  auto arrays = load_arrays(ctx.get(), to_stream(s));
  return {arrays, metadata};
}

void append_kv_array(
    gguf_ctx* ctx,
    const std::string& key,
    array& val,
    uint32_t gguf_type) {
  if (val.ndim() == 1) {
    size_t gguf_size = val.nbytes() + gguf_array_header_size;
    std::vector<char> val_vec(gguf_size);
    store_array_header(val_vec.data(), gguf_type, val.size());
    memcpy(
        val_vec.data() + gguf_array_header_size,
        val.data<char>(),
        val.nbytes());
    gguf_append_kv(
        ctx,
        key.c_str(),
        key.length(),
        GGUF_VALUE_TYPE_ARRAY,
        reinterpret_cast<void*>(val_vec.data()),
        gguf_size);
  } else {
    gguf_append_kv(
        ctx,
        key.c_str(),
        key.length(),
        gguf_type,
        reinterpret_cast<void*>(val.data<char>()),
        val.nbytes());
  }
}

namespace {

void write_gguf(
    const std::string& file,
    std::unordered_map<std::string, array> array_map,
    std::unordered_map<std::string, GGUFMetaData> metadata) {
  std::unique_ptr<gguf_ctx, decltype(&gguf_close)> ctx(
      gguf_create(file.c_str(), GGUF_OVERWRITE), gguf_close);
  if (!ctx) {
    throw std::runtime_error("[save_gguf] gguf_create failed");
  }

  auto string_to_gguf = [](char* dst, const std::string& src) {
    store_unaligned(dst, static_cast<uint64_t>(src.length()));
    memcpy(dst + sizeof(uint64_t), src.data(), src.length());
  };

  // Save any meta data
  for (auto& [key, value] : metadata) {
    if (auto pv = std::get_if<std::string>(&value); pv) {
      const std::string& str = *pv;
      size_t size = sizeof(gguf_string) + str.length();
      std::vector<char> val_vec(size);
      string_to_gguf(val_vec.data(), str);
      gguf_append_kv(
          ctx.get(),
          key.c_str(),
          key.length(),
          GGUF_VALUE_TYPE_STRING,
          static_cast<void*>(val_vec.data()),
          size);
    } else if (auto pv = std::get_if<std::vector<std::string>>(&value); pv) {
      const auto& str_vec = *pv;
      auto mem_size = std::accumulate(
          str_vec.begin(), str_vec.end(), 0, [](size_t accum, const auto& s) {
            return accum + s.size();
          });
      mem_size += str_vec.size() * sizeof(gguf_string) + gguf_array_header_size;
      std::vector<char> val_vec(mem_size);
      store_array_header(
          val_vec.data(), GGUF_VALUE_TYPE_STRING, str_vec.size());
      auto str_ptr = val_vec.data() + gguf_array_header_size;
      for (auto& str : str_vec) {
        string_to_gguf(str_ptr, str);
        str_ptr += str.length() + sizeof(gguf_string);
      }
      gguf_append_kv(
          ctx.get(),
          key.c_str(),
          key.length(),
          GGUF_VALUE_TYPE_ARRAY,
          val_vec.data(),
          mem_size);
    } else if (auto pv = std::get_if<array>(&value); pv) {
      array v = *pv;
      if (v.ndim() > 1) {
        throw std::runtime_error(
            "[save_gguf] Cannot save arrays with more than one dimension.");
      }
      if (v.size() == 0) {
        throw std::runtime_error("[save_gguf] Cannot save empty arrays.");
      }

      eval(v);
      if (!v.flags().row_contiguous) {
        v = reshape(flatten(v), v.shape());
      }
      if (!v.flags().row_contiguous) {
        throw std::runtime_error(
            "[save_gguf] Cannot save non contiguous arrays.");
      }
      switch (v.dtype()) {
        case float32:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_FLOAT32);
          break;
        case int64:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_INT64);
          break;
        case int32:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_INT32);
          break;
        case int16:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_INT16);
          break;
        case int8:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_INT8);
          break;
        case uint64:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_UINT64);
          break;
        case uint32:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_UINT32);
          break;
        case uint16:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_UINT16);
          break;
        case uint8:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_UINT8);
          break;
        case bool_:
          append_kv_array(ctx.get(), key, v, GGUF_VALUE_TYPE_BOOL);
          break;
        default:
          std::ostringstream msg;
          msg << "[save_gguf] array type " << v.dtype()
              << " not support for metadata.";
          throw std::invalid_argument(msg.str());
      }
    } else {
      throw std::runtime_error(
          "[save_gguf] Received unexpected type in metadata");
    }
  }

  // Tensor offsets are relative to data section, so we start at offset 0.
  uint64_t tensor_offset = 0;

  // First, append the tensor info
  for (auto& [key, arr] : array_map) {
    arr.eval();

    // Try to make it row contiguous
    if (!arr.flags().row_contiguous) {
      arr = reshape(flatten(arr), arr.shape());
      arr.eval();
    }

    // Has to be row-major now but, check one more time in case
    // any of the above change in the future
    if (!arr.flags().row_contiguous) {
      throw std::invalid_argument(
          "[save_gguf] can only serialize row-major arrays");
    }

    tensor_offset += gguf_get_alignment_padding(ctx->alignment, tensor_offset);
    const std::optional<uint32_t> gguf_type =
        dtype_to_gguf_tensor_type(arr.dtype());
    if (!gguf_type.has_value()) {
      std::ostringstream msg;
      msg << "[save_gguf] dtype " << arr.dtype() << " is not supported";
      throw std::runtime_error(msg.str());
    }
    const char* tensorname = key.c_str();
    const uint64_t namelen = key.length();
    const uint32_t num_dim = arr.ndim();
    std::vector<uint64_t> dim(num_dim);
    for (int i = 0; i < num_dim; i++) {
      dim[i] = arr.shape()[num_dim - 1 - i];
    }
    if (!gguf_append_tensor_info(
            ctx.get(),
            tensorname,
            namelen,
            num_dim,
            dim.data(),
            gguf_type.value(),
            tensor_offset)) {
      throw std::runtime_error("[save_gguf] gguf_append_tensor_info failed");
    }
    tensor_offset += arr.nbytes();
  }

  // Then, append the tensor weights
  for (const auto& [key, arr] : array_map) {
    if (!gguf_append_tensor_data(
            ctx.get(), (void*)arr.data<void>(), arr.nbytes())) {
      throw std::runtime_error("[save_gguf] gguf_append_tensor_data failed");
    }
  }
}

} // namespace

void save_gguf(
    std::string file,
    std::unordered_map<std::string, array> array_map,
    std::unordered_map<std::string, GGUFMetaData> metadata /* = {} */) {
  // Add .gguf to file name if it is not there
  if (file.length() < 5 || file.substr(file.length() - 5, 5) != ".gguf") {
    file += ".gguf";
  }

  io::write_and_replace(file, [&array_map, &metadata](const std::string& path) {
    write_gguf(path, array_map, metadata);
  });
}

} // namespace mlx::core
