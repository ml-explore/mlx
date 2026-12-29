// Copyright © 2024-2026 Apple Inc.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <map>
#include <numeric>
#include <set>
#include <sstream>

#include "mlx/3rdparty/pocketfft.h"
#include "mlx/backend/common/utils.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/gpu/slicing.h"
#include "mlx/backend/metal/binary.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/unary.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/utils.h"

namespace mlx::core {

using MTLFC = std::tuple<const void*, MTL::DataType, NS::UInteger>;

#define MAX_STOCKHAM_FFT_SIZE 4096
#define MAX_RADER_FFT_SIZE 2048
#define MAX_BLUESTEIN_FFT_SIZE 2048
// Threadgroup memory batching improves throughput for small n
#define MIN_THREADGROUP_MEM_SIZE 256
// For strided reads/writes, coalesce at least this many complex64s
#define MIN_COALESCE_WIDTH 4
// Precomputed radix twiddles pay off for the largest batched fused plan.
constexpr int BLUESTEIN_TWIDDLE_TABLE_FFT_SIZE = 4096;
constexpr int BLUESTEIN_TWIDDLE_TABLE_SIZE = 584;
constexpr int MIN_BLUESTEIN_TWIDDLE_TABLE_BATCH = 1024;

inline const std::vector<int> supported_radices() {
  // Ordered by preference in decomposition.
  return {13, 11, 8, 7, 6, 5, 4, 3, 2};
}

std::vector<int> prime_factors(int n) {
  int z = 2;
  std::vector<int> factors;
  while (z * z <= n) {
    if (n % z == 0) {
      factors.push_back(z);
      n /= z;
    } else {
      z++;
    }
  }
  if (n > 1) {
    factors.push_back(n);
  }
  return factors;
}

struct FourStepParams {
  bool required = false;
  bool first_step = true;
  int n1 = 0;
  int n2 = 0;
};

// Forward Declaration
void fft_op(
    const array& in,
    array& out,
    size_t axis,
    bool inverse,
    bool real,
    const FourStepParams four_step_params,
    bool inplace,
    const Stream& s);

struct FFTPlan {
  int n = 0;
  // Number of steps for each radix in the Stockham decomposition
  std::vector<int> stockham;
  // Number of steps for each radix in the Rader decomposition
  std::vector<int> rader;
  // Rader factor, 1 if no rader factors
  int rader_n = 1;
  int bluestein_n = -1;
  // Four step FFT
  bool four_step = false;
  int n1 = 0;
  int n2 = 0;
};

int next_fast_n(int n) {
  return next_power_of_2(n);
}

std::vector<int> plan_stockham_fft(int n) {
  auto radices = supported_radices();
  std::vector<int> plan(radices.size(), 0);
  int orig_n = n;
  if (n == 1) {
    return plan;
  }
  for (int i = 0; i < radices.size(); i++) {
    int radix = radices[i];
    // Manually tuned radices for powers of 2
    if (is_power_of_2(orig_n) && orig_n < 512 && radix > 4) {
      continue;
    }
    while (n % radix == 0) {
      plan[i] += 1;
      n /= radix;
      if (n == 1) {
        return plan;
      }
    }
  }
  throw std::runtime_error("Unplannable");
}

FFTPlan plan_fft(int n) {
  auto radices = supported_radices();
  std::set<int> radices_set(radices.begin(), radices.end());

  FFTPlan plan;
  plan.n = n;
  plan.rader = std::vector<int>(radices.size(), 0);
  auto factors = prime_factors(n);
  int remaining_n = n;

  // Four Step FFT when N is too large for shared mem.
  if (n > MAX_STOCKHAM_FFT_SIZE && is_power_of_2(n)) {
    // For power's of two we have a fast, no transpose four step implementation.
    plan.four_step = true;
    // Rough heuristic for choosing faster powers of two when we can
    plan.n2 = n > 65536 ? 1024 : 64;
    plan.n1 = n / plan.n2;
    // Each step is a single threadgroup FFT, so neither factor can be larger
    // than the largest Stockham size. The no transpose kernels cannot
    // decompose a step any further, so grow n2 instead of nesting four step.
    if (plan.n1 > MAX_STOCKHAM_FFT_SIZE) {
      plan.n1 = MAX_STOCKHAM_FFT_SIZE;
      plan.n2 = n / plan.n1;
    }
    if (plan.n2 > MAX_STOCKHAM_FFT_SIZE) {
      std::ostringstream msg;
      msg << "[FFT] GPU FFT is not supported for size " << n
          << ", the largest supported size is "
          << MAX_STOCKHAM_FFT_SIZE * MAX_STOCKHAM_FFT_SIZE
          << ". Run the FFT on the CPU stream instead.";
      throw std::runtime_error(msg.str());
    }
    return plan;
  } else if (n > MAX_STOCKHAM_FFT_SIZE) {
    plan.four_step = true;
    // The same four step kernels work for a product of supported radices. Use
    // the two factors that are closest to each other.
    bool supported = std::all_of(factors.begin(), factors.end(), [&](int f) {
      return radices_set.contains(f);
    });
    if (supported && n <= MAX_STOCKHAM_FFT_SIZE * MAX_STOCKHAM_FFT_SIZE) {
      int n2 = std::sqrt(n);
      while (n % n2 != 0) {
        n2--;
      }
      if (n / n2 <= MAX_STOCKHAM_FFT_SIZE) {
        plan.n1 = n / n2;
        plan.n2 = n2;
        return plan;
      }
    }
    // Otherwise we use a multi-upload Bluestein's
    plan.bluestein_n = next_fast_n(2 * n - 1);
    return plan;
  }

  for (int factor : factors) {
    // Make sure the factor is a supported radix
    if (radices_set.find(factor) == radices_set.end()) {
      // We only support a single Rader factor currently
      // TODO(alexbarron) investigate weirdness with large
      // Rader sizes -- possibly a compiler issue?
      if (plan.rader_n > 1 || n > MAX_RADER_FFT_SIZE) {
        plan.four_step = n > MAX_BLUESTEIN_FFT_SIZE;
        plan.bluestein_n = next_fast_n(2 * n - 1);
        plan.stockham = plan_stockham_fft(plan.bluestein_n);
        plan.rader = std::vector<int>(radices.size(), 0);
        return plan;
      }
      // See if we can use Rader's algorithm to Stockham decompose n - 1
      auto rader_factors = prime_factors(factor - 1);
      for (int rf : rader_factors) {
        // We don't nest Rader's algorithm so if `factor - 1`
        // isn't Stockham decomposable we give up and do Bluestein's.
        if (radices_set.find(rf) == radices_set.end()) {
          plan.four_step = n > MAX_BLUESTEIN_FFT_SIZE;
          plan.bluestein_n = next_fast_n(2 * n - 1);
          plan.stockham = plan_stockham_fft(plan.bluestein_n);
          plan.rader = std::vector<int>(radices.size(), 0);
          return plan;
        }
      }
      plan.rader = plan_stockham_fft(factor - 1);
      plan.rader_n = factor;
      remaining_n /= factor;
    }
  }

  plan.stockham = plan_stockham_fft(remaining_n);
  return plan;
}

int compute_elems_per_thread(FFTPlan plan) {
  // Heuristics for selecting an efficient number
  // of threads to use for a particular mixed-radix FFT.
  auto n = plan.n;

  std::vector<int> steps;
  auto radices = supported_radices();
  steps.insert(steps.end(), plan.stockham.begin(), plan.stockham.end());
  steps.insert(steps.end(), plan.rader.begin(), plan.rader.end());
  std::set<int> used_radices;
  for (int i = 0; i < steps.size(); i++) {
    int radix = radices[i % radices.size()];
    if (steps[i] > 0) {
      used_radices.insert(radix);
    }
  }

  // Manual tuning for 7/11/13
  if (used_radices.find(7) != used_radices.end() &&
      (used_radices.find(11) != used_radices.end() ||
       used_radices.find(13) != used_radices.end())) {
    return 7;
  } else if (
      used_radices.find(11) != used_radices.end() &&
      used_radices.find(13) != used_radices.end()) {
    return 11;
  }

  // TODO(alexbarron) Some really weird stuff is going on
  // for certain `elems_per_thread` on large composite n.
  // Possibly a compiler issue?
  if (n == 3159)
    return 13;
  if (n == 3645)
    return 5;
  if (n == 3969)
    return 7;
  if (n == 1982)
    return 5;

  if (used_radices.size() == 1) {
    return *(used_radices.begin());
  }
  if (used_radices.size() == 2) {
    if (used_radices.find(11) != used_radices.end() ||
        used_radices.find(13) != used_radices.end()) {
      return std::accumulate(used_radices.begin(), used_radices.end(), 0) / 2;
    }
    std::vector<int> radix_vec(used_radices.begin(), used_radices.end());
    return radix_vec[1];
  }
  // In all other cases use the second smallest radix.
  std::vector<int> radix_vec(used_radices.begin(), used_radices.end());
  return radix_vec[1];
}

// Rader
int mod_exp(int x, int y, int n) {
  int out = 1;
  while (y) {
    if (y & 1) {
      out = out * x % n;
    }
    y >>= 1;
    x = x * x % n;
  }
  return out;
}

int primitive_root(int n) {
  auto factors = prime_factors(n - 1);

  for (int r = 2; r < n - 1; r++) {
    bool found = true;
    for (int factor : factors) {
      if (mod_exp(r, (n - 1) / factor, n) == 1) {
        found = false;
        break;
      }
    }
    if (found) {
      return r;
    }
  }
  return -1;
}

std::tuple<array, array, array> compute_raders_constants(
    int rader_n,
    const Stream& s) {
  int proot = primitive_root(rader_n);
  // Fermat's little theorem
  int inv = mod_exp(proot, rader_n - 2, rader_n);
  std::vector<short> g_q(rader_n - 1);
  std::vector<short> g_minus_q(rader_n - 1);
  for (int i = 0; i < rader_n - 1; i++) {
    g_q[i] = mod_exp(proot, i, rader_n);
    g_minus_q[i] = mod_exp(inv, i, rader_n);
  }
  array g_q_arr(g_q.begin(), {rader_n - 1});
  array g_minus_q_arr(g_minus_q.begin(), {rader_n - 1});

  std::vector<std::complex<float>> b_q(rader_n - 1);
  for (int i = 0; i < rader_n - 1; i++) {
    float pi_i = (float)g_minus_q[i] * -2.0 * M_PI / rader_n;
    b_q[i] = std::exp(std::complex<float>(0, pi_i));
  }

  array b_q_fft({rader_n - 1}, complex64, nullptr, {});
  b_q_fft.set_data(allocator::malloc(b_q_fft.nbytes()));
  auto b_q_fft_ptr =
      reinterpret_cast<std::complex<float>*>(b_q_fft.data<complex64_t>());
  std::ptrdiff_t item_size = b_q_fft.itemsize();
  size_t fft_size = rader_n - 1;
  // This FFT is always small (<4096, batch 1) so save some overhead
  // and do it on the CPU
  pocketfft::c2c(
      /* shape= */ {fft_size},
      /* stride_in= */ {item_size},
      /* stride_out= */ {item_size},
      /* axes= */ {0},
      /* forward= */ true,
      /* data_in= */ b_q.data(),
      /* data_out= */ b_q_fft_ptr,
      /* scale= */ 1.0f);
  return std::make_tuple(b_q_fft, g_q_arr, g_minus_q_arr);
}

// Bluestein
std::pair<array, array> compute_bluestein_constants(
    int n,
    int bluestein_n,
    int radix_twiddle_size = 0) {
  // We need to calculate the Bluestein twiddle factors
  // in double precision for the overall numerical stability
  // of Bluestein's FFT algorithm to be acceptable.
  //
  // Metal doesn't support float64, so instead we
  // manually implement the required operations on cpu.
  //
  // In numpy:
  // w_k = np.exp(-1j * np.pi / N * (np.arange(-N + 1, N) ** 2))
  // w_q = np.fft.fft(1/w_k)
  // return w_k, w_q
  std::vector<std::complex<float>> w_k_vec(n);
  std::vector<std::complex<float>> w_q_vec(bluestein_n, 0);

  for (int i = -n + 1; i < n; i++) {
    double theta = pow(i, 2) * M_PI / (double)n;
    w_q_vec[i + n - 1] = std::exp(std::complex<double>(0, theta));
    if (i >= 0) {
      w_k_vec[i] = std::exp(std::complex<double>(0, -theta));
    }
  }

  array w_k({n}, complex64, nullptr, {});
  w_k.set_data(allocator::malloc(w_k.nbytes()));
  std::copy(w_k_vec.begin(), w_k_vec.end(), w_k.data<complex64_t>());

  array w_q({bluestein_n + radix_twiddle_size}, complex64, nullptr, {});
  w_q.set_data(allocator::malloc(w_q.nbytes()));
  auto w_q_ptr =
      reinterpret_cast<std::complex<float>*>(w_q.data<complex64_t>());

  std::ptrdiff_t item_size = w_q.itemsize();
  size_t fft_size = bluestein_n;
  pocketfft::c2c(
      /* shape= */ {fft_size},
      /* stride_in= */ {item_size},
      /* stride_out= */ {item_size},
      /* axes= */ {0},
      /* forward= */ true,
      /* data_in= */ w_q_vec.data(),
      /* data_out= */ w_q_ptr,
      /* scale= */ 1.0f);
  return std::make_tuple(w_k, w_q);
}

void multi_upload_bluestein_fft(
    const array& in,
    array& out,
    size_t axis,
    bool inverse,
    bool real,
    FFTPlan& plan,
    std::vector<array>& copies,
    const Stream& s) {
  // TODO(alexbarron) Implement fused kernels for mutli upload bluestein's
  // algorithm
  int n = inverse ? out.shape(axis) : in.shape(axis);
  auto [w_k, w_q] = compute_bluestein_constants(n, plan.bluestein_n);
  copies.push_back(w_k);
  copies.push_back(w_q);

  auto temp_shape = inverse ? out.shape() : in.shape();
  array temp(temp_shape, complex64, nullptr, {});
  array temp1(temp_shape, complex64, nullptr, {});

  if (real && !inverse) {
    // Convert float32->complex64
    copy_gpu(in, temp, CopyType::General, s);
    copies.push_back(temp);
  } else if (real && inverse) {
    int back_offset = n % 2 == 0 ? 2 : 1;
    auto slice_shape = in.shape();
    slice_shape[axis] -= back_offset;
    array slice_temp(slice_shape, complex64, nullptr, {});
    array conj_temp(in.shape(), complex64, nullptr, {});
    copies.push_back(conj_temp);

    Shape rstarts(in.ndim(), 0);
    Shape rstrides(in.ndim(), 1);
    rstarts[axis] = in.shape(axis) - back_offset;
    rstrides[axis] = -1;
    unary_op_gpu({in}, conj_temp, "Conjugate", s);
    slice_gpu(in, slice_temp, rstarts, rstrides, s);
    concatenate_gpu({conj_temp, slice_temp}, temp, (int)axis, s);
    copies.push_back(temp);
  } else if (inverse) {
    unary_op_gpu({in}, temp, "Conjugate", s);
    copies.push_back(temp);
  } else {
    temp.copy_shared_buffer(in);
  }

  Strides b_strides(in.ndim(), 0);
  b_strides[axis] = 1;
  array w_k_broadcast(temp.shape(), complex64, nullptr, {});
  w_k_broadcast.copy_shared_buffer(w_k, b_strides, {}, w_k.data_size());
  binary_op_gpu({temp, w_k_broadcast}, temp1, "Multiply", s);

  std::vector<std::pair<int, int>> pads;
  auto padded_shape = out.shape();
  padded_shape[axis] = plan.bluestein_n;
  array pad_temp(padded_shape, complex64, nullptr, {});
  auto zero = array(complex64_t{0.0f, 0.0f});
  copies.push_back(zero);
  pad_gpu(temp1, zero, pad_temp, {(int)axis}, {0}, s);
  copies.push_back(pad_temp);

  array pad_temp1(padded_shape, complex64, nullptr, {});
  fft_op(
      pad_temp,
      pad_temp1,
      axis,
      /*inverse=*/false,
      /*real=*/false,
      FourStepParams(),
      /*inplace=*/false,
      s);
  copies.push_back(pad_temp1);

  array w_q_broadcast(pad_temp1.shape(), complex64, nullptr, {});
  w_q_broadcast.copy_shared_buffer(w_q, b_strides, {}, w_q.data_size());
  binary_op_gpu_inplace({pad_temp1, w_q_broadcast}, pad_temp, "Multiply", s);

  fft_op(
      pad_temp,
      pad_temp1,
      axis,
      /* inverse= */ true,
      /* real= */ false,
      FourStepParams(),
      /*inplace=*/true,
      s);

  int offset = plan.bluestein_n - (2 * n - 1);
  Shape starts(in.ndim(), 0);
  Shape strides(in.ndim(), 1);
  starts[axis] = plan.bluestein_n - offset - n;

  array temp2(temp_shape, complex64, nullptr, {});
  slice_gpu(pad_temp1, temp2, starts, strides, s);

  binary_op_gpu_inplace({temp2, w_k_broadcast}, temp1, "Multiply", s);

  if (real && !inverse) {
    Shape rstarts(in.ndim(), 0);
    Shape rstrides(in.ndim(), 1);
    slice_gpu(temp1, out, rstarts, strides, s);
  } else if (real && inverse) {
    Strides b_strides(in.ndim(), 0);
    auto inv_n = array({1.0f / n}, {1}, float32);
    array temp_float(out.shape(), out.dtype(), nullptr, {});
    copies.push_back(temp_float);
    copies.push_back(inv_n);
    copies.push_back(temp1);

    copy_gpu(temp1, temp_float, CopyType::General, s);
    binary_op_gpu({temp_float, inv_n}, out, "Multiply", s);
  } else if (inverse) {
    auto inv_n = array({1.0f / n}, {1}, complex64);
    array temp3(temp_shape, complex64, nullptr, {});
    unary_op_gpu({temp1}, temp3, "Conjugate", s);
    binary_op_gpu({temp3, inv_n}, out, "Multiply", s);
    copies.push_back(inv_n);
    copies.push_back(temp1);
    copies.push_back(temp3);
  } else {
    out.copy_shared_buffer(temp1);
  }
}

void four_step_fft(
    const array& in,
    array& out,
    size_t axis,
    bool inverse,
    bool real,
    FFTPlan& plan,
    std::vector<array>& copies,
    const Stream& s,
    bool in_place) {
  if (plan.bluestein_n == -1) {
    // Fast no transpose implementation
    FourStepParams four_step_params = {
        /* required= */ true, /* first_step= */ true, plan.n1, plan.n2};
    auto temp_shape = (real && inverse) ? out.shape() : in.shape();
    array temp(temp_shape, complex64, nullptr, {});
    fft_op(
        in, temp, axis, inverse, real, four_step_params, /*inplace=*/false, s);
    four_step_params.first_step = false;
    fft_op(
        temp,
        out,
        axis,
        inverse,
        real,
        four_step_params,
        /*inplace=*/in_place,
        s);
    copies.push_back(temp);
  } else {
    multi_upload_bluestein_fft(in, out, axis, inverse, real, plan, copies, s);
  }
}

void fft_op(
    const array& in,
    array& out,
    size_t axis,
    bool inverse,
    bool real,
    const FourStepParams four_step_params,
    bool inplace,
    const Stream& s) {
  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  // Trivial skip
  size_t n = out.dtype() == float32 ? out.shape(axis) : in.shape(axis);
  if (n == 1) {
    if (in.dtype() == out.dtype()) {
      out.copy_shared_buffer(in);
    } else {
      copy_gpu(in, out, CopyType::General, s);
    }
    return;
  }

  if (four_step_params.required) {
    // Four Step FFT decomposes into two FFTs: n1 on columns, n2 on rows
    n = four_step_params.first_step ? four_step_params.n1 : four_step_params.n2;
  }

  std::vector<array> copies;

  // Make plan
  auto plan = plan_fft(n);

  // The four step makes copies anyway
  if (plan.four_step) {
    four_step_fft(in, out, axis, inverse, real, plan, copies, s, inplace);
    compute_encoder.add_temporaries(std::move(copies));
    return;
  }

  // Helper lambdas
  auto is_contiguous_fft = [&axis](const array& x) {
    return x.strides()[axis] == 1 &&
        (x.flags().row_contiguous || x.flags().col_contiguous);
  };

  // Find axis ordering by strides
  auto stride_order = [](const array& x) {
    Shape order(x.ndim());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&x](int l, int r) {
      return std::abs(x.strides()[l]) > std::abs(x.strides()[r]);
    });
    return order;
  };

  // Dense strides with a stride 1 axis and the other axes in the given order
  auto axis_dense_strides = [&axis](const Shape& shape, const Shape& order) {
    Strides strides(shape.size());
    strides[axis] = 1;
    int64_t stride = shape[axis];
    for (int i = shape.size() - 1; i >= 0; i--) {
      if (order[i] != static_cast<int>(axis)) {
        strides[order[i]] = stride;
        stride *= shape[order[i]];
      }
    }
    return strides;
  };

  // TODO: Pass the strides to the kernel so we can avoid the copy
  // when x is not contiguous in other paths

  // Rader and stockham can now take strides
  const bool do_strided_load = !inplace && plan.bluestein_n < 0 &&
      !four_step_params.required && !is_contiguous_fft(in);

  // Make sure that the array is contiguous and has stride 1 in the FFT dim
  auto check_input = [&axis,
                      &copies,
                      &is_contiguous_fft,
                      &stride_order,
                      &axis_dense_strides,
                      &s,
                      &compute_encoder](const array& x) {
    if (is_contiguous_fft(x)) {
      return x;
    } else {
      array x_copy(x.shape(), x.dtype(), nullptr, {});

      auto inp_order = stride_order(x);
      auto strides = axis_dense_strides(x.shape(), inp_order);

      auto flags = x.flags();
      auto [data_size, is_row_contiguous, is_col_contiguous] =
          check_contiguity(x.shape(), strides);

      flags.col_contiguous = is_col_contiguous;
      flags.row_contiguous = is_row_contiguous;
      flags.contiguous = data_size == x_copy.size();

      x_copy.set_data(
          compute_encoder.malloc(x.nbytes()), data_size, strides, flags);
      copy_gpu_inplace(x, x_copy, CopyType::GeneralGeneral, s);
      copies.push_back(x_copy);
      return x_copy;
    }
  };

  // If we are directly reading strided, we do not need to check
  const array& in_contiguous = do_strided_load ? in : check_input(in);

  // real to complex: n -> (n/2)+1
  // complex to real: (n/2)+1 -> n

  Shape order;
  auto out_strides = in_contiguous.strides();
  size_t out_data_size = in_contiguous.data_size();
  auto out_flags = in_contiguous.flags();

  // Regular path, we build output strides based on input strides / shapes
  if (!do_strided_load) {
    if (in.shape(axis) != out.shape(axis)) {
      for (int i = 0; i < out_strides.size(); i++) {
        if (out_strides[i] != 1) {
          out_strides[i] = out_strides[i] / in.shape(axis) * out.shape(axis);
        }
      }
      out_data_size = out_data_size / in.shape(axis) * out.shape(axis);
    }
  } else {
    // We generate output strides based on output shape
    order = stride_order(in);
    out_strides = axis_dense_strides(out.shape(), order);
    out_data_size = out.size();

    auto [_, is_row_contiguous, is_col_contiguous] =
        check_contiguity(out.shape(), out_strides);
    out_flags.contiguous = true;
    out_flags.row_contiguous = is_row_contiguous;
    out_flags.col_contiguous = is_col_contiguous;
  }

  // TODO: allow donation here
  if (!inplace) {
    out.set_data(
        compute_encoder.malloc(out.nbytes()),
        out_data_size,
        out_strides,
        out_flags);
  } else {
    // Reuse the buffer with this step's layout.
    out.copy_shared_buffer(out, out_strides, out_flags, out_data_size);
  }

  // Collapse input batches
  Shape in_batch_adjusted;
  Strides in_strides_adjusted;
  int batch_ndim = 0;

  if (do_strided_load) {
    Shape shape;
    Strides batch_strides;
    for (int a : order) {
      if (a != static_cast<int>(axis)) {
        shape.push_back(in.shape(a));
        batch_strides.push_back(in.strides()[a]);
      }
    }
    auto [collapsed_shape, collapsed_strides] =
        collapse_contiguous_dims(shape, batch_strides);
    in_batch_adjusted = std::move(collapsed_shape);
    in_strides_adjusted = std::move(collapsed_strides);
    in_strides_adjusted.push_back(in.strides()[axis]);

    batch_ndim = in_batch_adjusted.size();
  }

  auto radices = supported_radices();
  int fft_size = plan.bluestein_n > 0 ? plan.bluestein_n : n;

  // Setup function constants
  bool power_of_2 = is_power_of_2(fft_size);

  auto make_int = [](const int* a, int i) {
    return std::make_tuple(a, MTL::DataType::DataTypeInt, i);
  };
  auto make_bool = [](const bool* a, int i) {
    return std::make_tuple(a, MTL::DataType::DataTypeBool, i);
  };

  std::vector<MTLFC> func_consts = {
      make_bool(&inverse, 0), make_bool(&power_of_2, 1)};

  // Start of radix/rader step constants
  int index = 4;
  for (int i = 0; i < plan.stockham.size(); i++) {
    func_consts.push_back(make_int(&plan.stockham[i], index));
    index += 1;
  }
  for (int i = 0; i < plan.rader.size(); i++) {
    func_consts.push_back(make_int(&plan.rader[i], index));
    index += 1;
  }
  int elems_per_thread = compute_elems_per_thread(plan);
  func_consts.push_back(make_int(&elems_per_thread, 2));

  int rader_m = n / plan.rader_n;
  func_consts.push_back(make_int(&rader_m, 3));

  // The overall number of FFTs we're going to compute for this input
  size_t size = out.dtype() == float32 ? out.size() : in.size();
  if (real && inverse && four_step_params.required) {
    size = out.size();
  }

  size_t n_transforms = size / n;

  // TODO: Fix and support larger indices
  if (n_transforms > INT32_MAX) {
    std::ostringstream msg;
    msg << "[FFT] GPU FFT supports at most " << INT32_MAX
        << " transforms per call, but got " << n_transforms << ".";
    throw std::runtime_error(msg.str());
  }

  int total_batch_size = n_transforms;

  static const std::vector<int> bluestein_twiddle_table_plan = {
      0, 0, 4, 0, 0, 0, 0, 0, 0};
  bool use_bluestein_twiddle_table = !real &&
      plan.bluestein_n == BLUESTEIN_TWIDDLE_TABLE_FFT_SIZE &&
      plan.stockham == bluestein_twiddle_table_plan &&
      total_batch_size >= MIN_BLUESTEIN_TWIDDLE_TABLE_BATCH;
  if (plan.bluestein_n > 0 && !real) {
    func_consts.push_back(make_bool(&use_bluestein_twiddle_table, 22));
  }
  func_consts.push_back(make_bool(&do_strided_load, 50));

  int threads_per_fft = (fft_size + elems_per_thread - 1) / elems_per_thread;

  // We batch among threadgroups for improved efficiency when n is small
  int threadgroup_batch_size = std::max(MIN_THREADGROUP_MEM_SIZE / fft_size, 1);
  // The transforms of one threadgroup are next to each other in a stride, so
  // their number has to divide it.
  const int four_step_stride =
      four_step_params.first_step ? four_step_params.n2 : four_step_params.n1;
  if (four_step_params.required) {
    // Batch the four step FFT so we can coalesce the memory accesses, but
    // never past what fits in threadgroup memory.
    threadgroup_batch_size = std::max(
        threadgroup_batch_size,
        std::min(MIN_COALESCE_WIDTH, MAX_STOCKHAM_FFT_SIZE / fft_size));
    while (four_step_stride % threadgroup_batch_size != 0) {
      threadgroup_batch_size--;
    }
  }

  // Batching for strided as well
  if (do_strided_load) {
    threadgroup_batch_size = std::max(
        threadgroup_batch_size,
        std::min(MIN_COALESCE_WIDTH, MAX_STOCKHAM_FFT_SIZE / fft_size));
  }

  auto in_type_str = in.dtype() == float32 ? "float" : "float2";
  auto out_type_str = out.dtype() == float32 ? "float" : "float2";
  // Only required by four step
  int step = -1;
  std::string base_name;
  std::string template_def;
  auto make_kernel = [&]() {
    // The kernels exist from MIN_THREADGROUP_MEM_SIZE up
    int threadgroup_mem_size = std::max(
        next_power_of_2(threadgroup_batch_size * fft_size),
        MIN_THREADGROUP_MEM_SIZE);
    // The plan keeps every step within the threadgroup memory limit
    assert(threadgroup_mem_size <= MAX_STOCKHAM_FFT_SIZE);
    std::ostringstream kname;
    std::string inv_string = inverse ? "true" : "false";
    std::string real_string = real ? "true" : "false";
    std::string func_name;
    if (plan.bluestein_n > 0) {
      kname << "bluestein_fft_mem_" << threadgroup_mem_size << "_"
            << in_type_str << "_" << out_type_str;
      func_name = "bluestein_fft";
    } else if (plan.rader_n > 1) {
      kname << "rader_fft_mem_" << threadgroup_mem_size << "_" << in_type_str
            << "_" << out_type_str;
      func_name = "rader_fft";
    } else if (four_step_params.required) {
      step = four_step_params.first_step ? 0 : 1;
      kname << "four_step_mem_" << threadgroup_mem_size << "_" << in_type_str
            << "_" << out_type_str << "_" << step << "_" << real_string;
      func_name = "four_step_fft";
    } else {
      kname << "fft_mem_" << threadgroup_mem_size << "_" << in_type_str << "_"
            << out_type_str;
      func_name = "fft";
    }
    base_name = kname.str();
    // We use a specialized kernel for each FFT size
    kname << "_n" << fft_size << "_inv_" << inverse;
    if (use_bluestein_twiddle_table) {
      kname << "_precomputed";
    }
    if (do_strided_load) {
      kname << "_strided";
    }

    std::string hash_name = kname.str();
    if (func_name == "four_step_fft") {
      template_def = get_template_definition(
          base_name,
          func_name,
          threadgroup_mem_size,
          in_type_str,
          out_type_str,
          step,
          real);
    } else {
      template_def = get_template_definition(
          base_name,
          func_name,
          threadgroup_mem_size,
          in_type_str,
          out_type_str);
    }
    auto kernel =
        get_fft_kernel(d, base_name, hash_name, func_consts, template_def);
    int max_threads = kernel->maxTotalThreadsPerThreadgroup();
    return std::make_tuple(kernel, max_threads);
  };

  auto [kernel, max_threads] = make_kernel();

  // Batching must also respect the thread limit of the pipeline. Exceeding it
  // is undefined behavior and silently gives wrong results.
  while (threadgroup_batch_size > 1 &&
         threadgroup_batch_size * threads_per_fft > max_threads) {
    if (four_step_params.required) {
      do {
        threadgroup_batch_size--;
      } while (four_step_stride % threadgroup_batch_size != 0);
    } else {
      threadgroup_batch_size = std::max(max_threads / threads_per_fft, 1);
    }
    std::tie(kernel, max_threads) = make_kernel();
  }

  int batch_size = ceildiv(total_batch_size, threadgroup_batch_size);
  if (real && !four_step_params.required) {
    // We can perform 2 RFFTs at once so the batch size is halved.
    batch_size = (batch_size + 2 - 1) / 2;
  }

  {
    if (plan.bluestein_n > 0) {
      // Precomputed twiddle factors for Bluestein's
      auto [w_k, w_q] = use_bluestein_twiddle_table
          ? compute_bluestein_constants(
                n, plan.bluestein_n, BLUESTEIN_TWIDDLE_TABLE_SIZE)
          : compute_bluestein_constants(n, plan.bluestein_n);
      copies.push_back(w_q);
      copies.push_back(w_k);

      if (use_bluestein_twiddle_table) {
        auto twiddle_kernel =
            get_fft_twiddle_kernel(d, base_name, template_def);
        compute_encoder.set_compute_pipeline_state(twiddle_kernel);
        compute_encoder.set_output_array(
            w_q,
            0,
            plan.bluestein_n * static_cast<int64_t>(sizeof(complex64_t)));
        auto twiddle_group_size = std::min(
            static_cast<NS::UInteger>(BLUESTEIN_TWIDDLE_TABLE_SIZE),
            twiddle_kernel->maxTotalThreadsPerThreadgroup());
        compute_encoder.dispatch_threads(
            MTL::Size(BLUESTEIN_TWIDDLE_TABLE_SIZE, 1, 1),
            MTL::Size(twiddle_group_size, 1, 1));
      }

      compute_encoder.set_compute_pipeline_state(kernel);
      compute_encoder.set_input_array(in_contiguous, 0);
      compute_encoder.set_output_array(out, 1);

      compute_encoder.set_input_array(w_q, 2); // w_q
      compute_encoder.set_input_array(w_k, 3); // w_k
      compute_encoder.set_bytes(n, 4);
      compute_encoder.set_bytes(plan.bluestein_n, 5);
      compute_encoder.set_bytes(total_batch_size, 6);
    } else if (plan.rader_n > 1) {
      compute_encoder.set_compute_pipeline_state(kernel);
      compute_encoder.set_input_array(in_contiguous, 0);
      compute_encoder.set_output_array(out, 1);

      auto [b_q, g_q, g_minus_q] = compute_raders_constants(plan.rader_n, s);
      copies.push_back(b_q);
      copies.push_back(g_q);
      copies.push_back(g_minus_q);

      compute_encoder.set_input_array(b_q, 2);
      compute_encoder.set_input_array(g_q, 3);
      compute_encoder.set_input_array(g_minus_q, 4);
      compute_encoder.set_bytes(n, 5);
      compute_encoder.set_bytes(total_batch_size, 6);
      compute_encoder.set_bytes(plan.rader_n, 7);

      if (do_strided_load) {
        compute_encoder.set_bytes(batch_ndim, 8);
        compute_encoder.set_vector_bytes(in_batch_adjusted, 9);
        compute_encoder.set_vector_bytes(in_strides_adjusted, 10);
      }

    } else if (four_step_params.required) {
      compute_encoder.set_compute_pipeline_state(kernel);
      compute_encoder.set_input_array(in_contiguous, 0);
      compute_encoder.set_output_array(out, 1);

      compute_encoder.set_bytes(four_step_params.n1, 2);
      compute_encoder.set_bytes(four_step_params.n2, 3);
      compute_encoder.set_bytes(total_batch_size, 4);
    } else {
      compute_encoder.set_compute_pipeline_state(kernel);
      compute_encoder.set_input_array(in_contiguous, 0);
      compute_encoder.set_output_array(out, 1);

      compute_encoder.set_bytes(n, 2);
      compute_encoder.set_bytes(total_batch_size, 3);

      if (do_strided_load) {
        compute_encoder.set_bytes(batch_ndim, 8);
        compute_encoder.set_vector_bytes(in_batch_adjusted, 9);
        compute_encoder.set_vector_bytes(in_strides_adjusted, 10);
      }
    }

    auto group_dims = MTL::Size(1, threadgroup_batch_size, threads_per_fft);
    auto grid_dims =
        MTL::Size(batch_size, threadgroup_batch_size, threads_per_fft);
    compute_encoder.dispatch_threads(grid_dims, group_dims);
  }

  compute_encoder.add_temporaries(std::move(copies));
}

void fft_op(
    const array& in,
    array& out,
    size_t axis,
    bool inverse,
    bool real,
    bool inplace,
    const Stream& s) {
  fft_op(in, out, axis, inverse, real, FourStepParams(), inplace, s);
}

// The n == 1 and multi upload Bluestein paths replace the buffer of out.
bool fft_supports_inplace(int n) {
  if (n == 1) {
    return false;
  }
  auto plan = plan_fft(n);
  return !plan.four_step || plan.bluestein_n == -1;
}

void nd_fft_op(
    const array& in,
    array& out,
    const std::vector<size_t>& axes,
    bool inverse,
    bool real,
    const Stream& s) {
  // Skip identity transforms so temporaries cannot alias the input or output.
  std::vector<size_t> filtered_axes;
  for (auto axis : axes) {
    if (in.shape(axis) != 1 || (real && axis == axes.back())) {
      filtered_axes.push_back(axis);
    }
  }
  if (filtered_axes.empty()) {
    out.copy_shared_buffer(in);
    return;
  }
  if (filtered_axes.size() == 1) {
    fft_op(in, out, filtered_axes[0], inverse, real, /*inplace=*/false, s);
    return;
  }

  // Perform ND FFT on GPU as a series of 1D FFTs
  auto temp_shape = inverse ? in.shape() : out.shape();
  std::vector<array> temp_arrs;
  temp_arrs.emplace_back(temp_shape, complex64, nullptr, std::vector<array>{});
  if (filtered_axes.size() > 2) {
    temp_arrs.emplace_back(
        temp_shape, complex64, nullptr, std::vector<array>{});
  }
  for (int i = filtered_axes.size() - 1; i >= 0; i--) {
    int reverse_index = filtered_axes.size() - i - 1;
    // Reuse the two temporaries once both exist.
    bool inplace = reverse_index >= 2 && i != 0;
    // Opposite order for fft vs ifft
    int index = inverse ? reverse_index : i;
    size_t axis = filtered_axes[index];
    // Mirror np.fft.(i)rfftn and perform a real transform
    // only on the final axis.
    bool step_real = (real && index == filtered_axes.size() - 1);
    const array& in_arr = i == filtered_axes.size() - 1 ? in : temp_arrs[i % 2];
    array& out_arr = i == 0 ? out : temp_arrs[1 - i % 2];
    if (inplace && !fft_supports_inplace(in_arr.shape(axis))) {
      // Earlier kernels still read the old buffer.
      metal::get_command_encoder(s).add_temporary(out_arr);
      out_arr = array(temp_shape, complex64, nullptr, {});
      inplace = false;
    }
    fft_op(in_arr, out_arr, axis, inverse, step_real, inplace, s);
  }

  metal::get_command_encoder(s).add_temporaries(std::move(temp_arrs));
}

void FFT::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& in = inputs[0];

  if (out.size() == 0) {
    out.set_data(allocator::malloc(0));
    return;
  }

  if (axes_.size() > 1) {
    nd_fft_op(in, out, axes_, inverse_, real_, s);
  } else {
    fft_op(in, out, axes_[0], inverse_, real_, /*inplace=*/false, s);
  }
}

} // namespace mlx::core
