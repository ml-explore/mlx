// Copyright © 2023-2026 Apple Inc.
#include <algorithm>
#include <cassert>
#include <numeric>

#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"
#include "mlx/transforms_impl.h"

namespace mlx::core::fast {

std::vector<array> Custom::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  auto [_, vjps] = mlx::core::vjp(fallback_, primals, cotangents);
  std::vector<array> vjp_outs;
  for (int i = 0, j = 0; i < vjps.size(); ++i) {
    if (j < argnums.size() && i == argnums[j]) {
      vjp_outs.push_back(vjps[i]);
      j++;
    }
  }
  return vjp_outs;
}

std::vector<array> Custom::jvp(
    const std::vector<array>& primals,
    const std::vector<array>& tangents,
    const std::vector<int>& argnums) {
  std::vector<array> all_tangents;
  for (int i = 0, j = 0; i < primals.size(); i++) {
    if (j < argnums.size() && i == argnums[j]) {
      all_tangents.emplace_back(tangents[j++]);
    } else {
      all_tangents.emplace_back(zeros_like(primals[i], stream()));
    }
  }
  auto [_, jvps] = mlx::core::jvp(fallback_, primals, all_tangents);
  return jvps;
}

std::pair<std::vector<array>, std::vector<int>> Custom::vmap(
    const std::vector<array>& inputs,
    const std::vector<int>& axes) {
  auto outputs = mlx::core::vmap(fallback_, axes)(inputs);
  auto out_axes = std::vector<int>(outputs.size(), 0);
  return {outputs, out_axes};
}

array rms_norm(
    const array& x,
    const std::optional<array>& weight,
    float eps,
    StreamOrDevice s_ /* = {} */) {
  bool has_weight = weight.has_value();

  if (x.ndim() == 0) {
    std::ostringstream msg;
    msg << "[rms_norm] Input must have at least 1 dimension but got input with "
           "0 dimensions.";
    throw std::invalid_argument(msg.str());
  }
  if (has_weight) {
    if ((*weight).ndim() != 1) {
      std::ostringstream msg;
      msg << "[rms_norm] (*weight) must have 1 dimension but has "
          << (*weight).ndim() << " dimensions.";
      throw std::invalid_argument(msg.str());
    }
    if ((*weight).size() != x.shape(-1)) {
      std::ostringstream msg;
      msg << "[rms_norm] (*weight) must have the same size as the last dimension of"
             " x but has "
          << (*weight).size() << " elements.";
      throw std::invalid_argument(msg.str());
    }
  }

  auto out_type = (weight.has_value()) ? result_type(x, (*weight)) : x.dtype();
  if (!issubdtype(out_type, floating)) {
    std::ostringstream msg;
    msg << "[rms_norm] Received unsupported type " << out_type << ".";
    throw std::invalid_argument(msg.str());
  }

  auto s = to_stream(s_);
  auto fallback =
      [has_weight, eps, out_type, s](const std::vector<array>& inputs) {
        auto x = astype(inputs[0], float32, s);
        x = multiply(
            x,
            rsqrt(
                add(mean(square(x, s), -1, /* keepdims */ true, s),
                    array(eps, float32),
                    s),
                s),
            s);
        x = astype(x, out_type, s);

        if (has_weight) {
          x = multiply(x, inputs[1], s);
        }

        return std::vector<array>{x};
      };

  auto passed_weight =
      (has_weight) ? astype(*weight, out_type, s) : array(1, out_type);

  if (!RMSNorm::use_fallback(s)) {
    return array(
        x.shape(),
        out_type,
        std::make_shared<RMSNorm>(s, fallback, eps),
        {astype(x, out_type, s), passed_weight});
  }
  return fallback({x, passed_weight})[0];
}

std::vector<array> RMSNorm::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  assert(primals.size() == 2);
  assert(outputs.size() == 1);
  assert(cotangents.size() == 1);

  auto s = stream();
  auto fallback = [eps = eps_, s](const std::vector<array>& inputs) {
    auto& x = inputs[0];
    auto& w = inputs[1];
    auto& g = inputs[2];

    std::vector<array> vjps;

    auto n = rsqrt(
        add(mean(square(x, s), /* axis= */ -1, /* keepdims= */ true, s),
            array(eps, x.dtype()),
            s),
        s);
    auto n3 = power(n, array(3, x.dtype()), s);

    // df/dx
    auto gw = multiply(g, w, s);
    auto t = mean(multiply(gw, x, s), /* axis= */ -1, /* keepdims= */ true, s);
    t = multiply(multiply(x, t, s), n3, s);
    vjps.push_back(subtract(multiply(gw, n, s), t, s));

    // df/dw
    std::vector<int> axes(g.ndim() - 1);
    std::iota(axes.begin(), axes.end(), 0);
    if (w.ndim() == 0) {
      vjps.push_back(zeros_like(w, s));
    } else {
      vjps.push_back(sum(
          multiply(g, multiply(x, n, s), s), axes, /* keepdims= */ false, s));
    }

    return vjps;
  };

  auto vjps = array::make_arrays(
      {primals[0].shape(), primals[1].shape()},
      {primals[0].dtype(), primals[1].dtype()},
      std::make_shared<RMSNormVJP>(s, fallback, eps_),
      {primals[0], primals[1], cotangents[0]});

  std::vector<array> returned_vjps;
  for (auto& arg : argnums) {
    returned_vjps.push_back(std::move(vjps[arg]));
  }

  return returned_vjps;
}

bool RMSNorm::is_equivalent(const Primitive& other) const {
  const RMSNorm& a_other = static_cast<const RMSNorm&>(other);
  return eps_ == a_other.eps_;
}

bool RMSNormVJP::is_equivalent(const Primitive& other) const {
  const RMSNormVJP& a_other = static_cast<const RMSNormVJP&>(other);
  return eps_ == a_other.eps_;
}

array cross_entropy(
    const array& logits,
    const array& targets,
    StreamOrDevice s_ /* = {} */) {
  if (logits.ndim() < 1) {
    throw std::invalid_argument(
        "[cross_entropy] logits must have at least 1 dimension but got input "
        "with 0 dimensions.");
  }
  auto expected = logits.shape();
  expected.pop_back();
  if (targets.shape() != expected) {
    std::ostringstream msg;
    msg << "[cross_entropy] targets shape " << targets.shape()
        << " does not match logits shape " << logits.shape()
        << " with the last axis removed.";
    throw std::invalid_argument(msg.str());
  }
  if (!issubdtype(logits.dtype(), floating)) {
    std::ostringstream msg;
    msg << "[cross_entropy] Received unsupported logits type " << logits.dtype()
        << ".";
    throw std::invalid_argument(msg.str());
  }
  if (!issubdtype(targets.dtype(), integer)) {
    std::ostringstream msg;
    msg << "[cross_entropy] targets must be integer class indices but got "
        << targets.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }

  auto s = to_stream(s_);
  auto fallback = [s](const std::vector<array>& inputs) {
    auto& x = inputs[0];
    auto& y = inputs[1];
    auto score =
        squeeze(take_along_axis(x, expand_dims(y, -1, s), -1, s), -1, s);
    auto loss = subtract(logsumexp(x, -1, /* keepdims= */ false, s), score, s);
    return std::vector<array>{astype(loss, float32, s)};
  };

  auto passed_targets = astype(targets, int32, s);

  if (!CrossEntropy::use_fallback(s)) {
    return array(
        expected,
        float32,
        std::make_shared<CrossEntropy>(s, fallback),
        {logits, passed_targets});
  }
  return fallback({logits, passed_targets})[0];
}

std::vector<array> CrossEntropy::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  assert(primals.size() == 2);
  assert(outputs.size() == 1);
  assert(cotangents.size() == 1);

  for (auto arg : argnums) {
    if (arg != 0) {
      throw std::invalid_argument(
          "[cross_entropy] Cannot differentiate with respect to the targets.");
    }
  }

  auto s = stream();
  auto fallback = [s](const std::vector<array>& inputs) {
    auto& x = inputs[0];
    auto& y = inputs[1];
    auto& loss = inputs[2];
    auto& g = inputs[3];

    auto score =
        squeeze(take_along_axis(x, expand_dims(y, -1, s), -1, s), -1, s);
    auto lse = add(loss, astype(score, float32, s), s);
    auto p =
        exp(subtract(astype(x, float32, s), expand_dims(lse, -1, s), s), s);
    Shape class_shape(x.ndim(), 1);
    class_shape.back() = x.shape(-1);
    auto onehot = astype(
        equal(
            expand_dims(y, -1, s),
            reshape(arange(x.shape(-1), y.dtype(), s), class_shape, s),
            s),
        float32,
        s);
    auto gx = multiply(expand_dims(g, -1, s), subtract(p, onehot, s), s);
    return std::vector<array>{astype(gx, x.dtype(), s)};
  };

  return {array(
      primals[0].shape(),
      primals[0].dtype(),
      std::make_shared<CrossEntropyVJP>(s, fallback),
      {primals[0], primals[1], outputs[0], cotangents[0]})};
}

array layer_norm(
    const array& x,
    const std::optional<array>& weight,
    const std::optional<array>& bias,
    float eps,
    StreamOrDevice s_ /* = {} */) {
  bool has_weight = weight.has_value();
  bool has_bias = bias.has_value();

  if (x.ndim() == 0) {
    std::ostringstream msg;
    msg << "[layer_norm] Input must have at least 1 dimension but got input with "
           "0 dimensions.";
    throw std::invalid_argument(msg.str());
  }
  if (has_weight) {
    if ((*weight).ndim() != 1) {
      std::ostringstream msg;
      msg << "[layer_norm] weight must have 1 dimension but has "
          << (*weight).ndim() << " dimensions.";
      throw std::invalid_argument(msg.str());
    }
    if ((*weight).size() != x.shape(-1)) {
      std::ostringstream msg;
      msg << "[layer_norm] weight must have the same size as the last dimension of"
             " x but has "
          << (*weight).size() << " elements.";
      throw std::invalid_argument(msg.str());
    }
  }
  if (has_bias) {
    if ((*bias).ndim() != 1) {
      std::ostringstream msg;
      msg << "[layer_norm] bias must have 1 dimension but has "
          << (*bias).ndim() << " dimensions.";
      throw std::invalid_argument(msg.str());
    }
    if ((*bias).size() != x.shape(-1)) {
      std::ostringstream msg;
      msg << "[layer_norm] bias must have the same size as the last dimension of"
             " x but has "
          << (*bias).size() << " elements.";
      throw std::invalid_argument(msg.str());
    }
  }

  auto out_type = (has_weight)
      ? ((has_bias) ? result_type(x, *weight, *bias) : result_type(x, *weight))
      : x.dtype();
  if (!issubdtype(out_type, floating)) {
    std::ostringstream msg;
    msg << "[layer_norm] Received unsupported type " << out_type << ".";
    throw std::invalid_argument(msg.str());
  }

  auto s = to_stream(s_);
  auto fallback = [has_weight, has_bias, eps, out_type, s](
                      const std::vector<array>& inputs) {
    auto x = astype(inputs[0], float32, s);

    auto mu = mean(x, /* axis= */ -1, /* keepdims= */ true, s);
    auto xc = subtract(x, mu, s);
    auto v = mean(square(xc, s), /* axis= */ -1, /* keepdims= */ true, s);

    x = multiply(xc, rsqrt(add(v, array(eps, float32), s), s), s);
    x = astype(x, out_type, s);

    // If the LN is affine then transform x according to the weight and bias
    if (has_weight) {
      x = multiply(x, inputs[1], s);
    }
    if (has_bias) {
      x = add(x, inputs[2], s);
    }

    return std::vector<array>{x};
  };

  auto passed_weight =
      (has_weight) ? astype(*weight, out_type, s) : array(1, out_type);
  auto passed_bias =
      (has_bias) ? astype(*bias, out_type, s) : array(0, out_type);

  if (!LayerNorm::use_fallback(s)) {
    return array(
        x.shape(),
        out_type,
        std::make_shared<LayerNorm>(s, fallback, eps),
        {astype(x, out_type, s), passed_weight, passed_bias});
  }
  return fallback({x, passed_weight, passed_bias})[0];
}

std::vector<array> LayerNorm::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  assert(primals.size() == 3);
  assert(outputs.size() == 1);
  assert(cotangents.size() == 1);

  auto s = stream();
  auto fallback = [eps = eps_, s](const std::vector<array>& inputs) {
    auto& x = inputs[0];
    auto& w = inputs[1];
    auto& b = inputs[2];
    auto& g = inputs[3];

    std::vector<array> vjps;

    auto norm = number_of_elements(x, {-1}, true, x.dtype(), s);
    auto sumx = sum(x, /* axis= */ -1, /* keepdims= */ true, s);
    auto sumx2 = sum(square(x, s), /* axis= */ -1, /* keepdims= */ true, s);
    auto mu = multiply(sumx, norm, s);
    auto mu2 = multiply(sumx2, norm, s);
    auto var = subtract(mu2, square(mu, s), s);
    auto n = rsqrt(add(var, array(eps, x.dtype()), s), s);
    auto n3 = power(n, array(3, x.dtype()), s);
    auto x_c = subtract(x, mu, s);

    // df/dx
    auto wg = multiply(w, g, s);
    auto sumwg =
        multiply(sum(wg, /* axis= */ -1, /* keepdims= */ true, s), norm, s);
    auto sumwgxc = multiply(
        sum(multiply(wg, x_c, s), /* axis= */ -1, /* keepdims= */ true, s),
        norm,
        s);
    auto t1 = multiply(multiply(x_c, sumwgxc, s), n3, s);
    auto t2 = multiply(subtract(wg, sumwg, s), n, s);
    vjps.push_back(subtract(t2, t1, s));

    // df/dw
    std::vector<int> axes(g.ndim() - 1);
    std::iota(axes.begin(), axes.end(), 0);
    if (w.ndim() == 0) {
      vjps.push_back(zeros_like(w, s));
    } else {
      vjps.push_back(sum(
          multiply(g, multiply(x_c, n, s), s), axes, /* keepdims= */ false, s));
    }

    // df/db
    if (b.ndim() == 0) {
      vjps.push_back(zeros_like(b, s));
    } else {
      vjps.push_back(sum(g, axes, /* keepdims= */ false, s));
    }

    return vjps;
  };

  auto vjps = array::make_arrays(
      {primals[0].shape(), primals[1].shape(), primals[2].shape()},
      {primals[0].dtype(), primals[1].dtype(), primals[2].dtype()},
      std::make_shared<LayerNormVJP>(s, fallback, eps_),
      {primals[0], primals[1], primals[2], cotangents[0]});

  std::vector<array> returned_vjps;
  for (auto& arg : argnums) {
    returned_vjps.push_back(std::move(vjps[arg]));
  }

  return returned_vjps;
}

bool LayerNorm::is_equivalent(const Primitive& other) const {
  const LayerNorm& a_other = static_cast<const LayerNorm&>(other);
  return eps_ == a_other.eps_;
}

bool LayerNormVJP::is_equivalent(const Primitive& other) const {
  const LayerNormVJP& a_other = static_cast<const LayerNormVJP&>(other);
  return eps_ == a_other.eps_;
}

array rope(
    std::vector<array> inputs,
    int dims,
    bool traditional,
    float base,
    float scale,
    bool forward,
    StreamOrDevice s) {
  auto& x = inputs[0];
  auto& offset = inputs[1];
  if (x.ndim() < 3) {
    std::ostringstream msg;
    msg << "[rope] Input must have at least 3 dimensions but got input with "
        << x.ndim() << " dimensions.";
    throw std::invalid_argument(msg.str());
  }
  if (!issubdtype(x.dtype(), floating)) {
    std::ostringstream msg;
    msg << "[rope] Input must be a floating type but got " << x.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (offset.ndim() > 1) {
    std::ostringstream msg;
    msg << "[rope] offset must have at most one dimension but has shape "
        << offset.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (offset.size() != 1 && offset.size() != x.shape(0)) {
    std::ostringstream msg;
    msg << "[rope] offset must be a scalar or vector with " << x.shape(0)
        << " elements but has shape " << offset.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (!issubdtype(offset.dtype(), integer)) {
    std::ostringstream msg;
    msg << "[rope] offset must be an integer but got type " << offset.dtype()
        << ".";
    throw std::invalid_argument(msg.str());
  }
  if (offset.dtype().size() != 4) {
    inputs[1] = astype(offset, int32, s);
  }
  if (dims <= 0) {
    std::ostringstream msg;
    msg << "[rope] dims must be positive but got " << dims << ".";
    throw std::invalid_argument(msg.str());
  }
  if (dims % 2 != 0) {
    std::ostringstream msg;
    msg << "[rope] dims must be even but got " << dims << ".";
    throw std::invalid_argument(msg.str());
  }
  if (dims > x.shape(-1)) {
    std::ostringstream msg;
    msg << "[rope] dims must not exceed the input's last dimension ("
        << x.shape(-1) << ") but got " << dims << ".";
    throw std::invalid_argument(msg.str());
  }

  if (inputs.size() == 3 &&
      (inputs[2].ndim() != 1 || inputs[2].shape(0) != dims / 2)) {
    std::ostringstream msg;
    msg << "[rope] freqs must be one dimensional with size " << dims / 2
        << " but got shape " << inputs[2].shape() << ".";
    throw std::invalid_argument(msg.str());
  }

  auto fallback = [dims, traditional, base, scale, forward, s](
                      std::vector<array> inputs) {
    auto x = inputs[0];
    auto shape = x.shape();
    if (x.ndim() == 3) {
      x = expand_dims(x, 1, s);
    } else if (x.ndim() > 4) {
      x = flatten(x, 1, 1 + (x.ndim() - 4), s);
    }

    auto B = x.shape(0);
    auto N = x.shape(1);
    auto T = x.shape(2);
    auto t = x.dtype();
    // Compute sines and cosines
    auto half_dims = dims / 2;
    auto offset = inputs[1];
    if (offset.size() > 1) {
      offset = expand_dims(offset, {-1, -2}, s);
    }
    auto positions = multiply(
        add(arange(x.shape(2), float32, s), offset, s),
        array(scale, float32),
        s);

    auto default_inv_freqs = [&s, base, half_dims]() {
      return exp(
          multiply(
              arange(0, -half_dims, -1, float32, s),
              array(std::log(base) / half_dims, float32),
              s),
          s);
    };

    auto inv_freqs =
        inputs.size() == 3 ? reciprocal(inputs[2], s) : default_inv_freqs();
    auto theta = multiply(expand_dims(positions, -1, s), inv_freqs, s);
    auto coss = astype(cos(theta, s), t, s);
    auto sins = astype(sin(theta, s), t, s);

    auto apply_rope = [forward, s](
                          const array& x1,
                          const array& x2,
                          const array& coss,
                          const array& sins) {
      std::vector<array> outs;
      if (forward) {
        outs.push_back(
            subtract(multiply(x1, coss, s), multiply(x2, sins, s), s));
        outs.push_back(add(multiply(x1, sins, s), multiply(x2, coss, s), s));
      } else {
        outs.push_back(add(multiply(x2, sins, s), multiply(x1, coss, s), s));
        outs.push_back(
            subtract(multiply(x2, coss, s), multiply(x1, sins, s), s));
      }
      return outs;
    };

    if (traditional) {
      auto x1 = slice(x, {0, 0, 0, 0}, {B, N, T, dims}, {1, 1, 1, 2}, s);
      auto x2 = slice(x, {0, 0, 0, 1}, {B, N, T, dims}, {1, 1, 1, 2}, s);
      auto outs = apply_rope(x1, x2, coss, sins);
      for (auto& o : outs) {
        o = expand_dims(o, -1, s);
      }
      auto out = reshape(concatenate(outs, -1, s), {B, N, T, dims}, s);
      if (dims < x.shape(-1)) {
        out =
            concatenate({out, slice(x, {0, 0, 0, dims}, x.shape(), s)}, -1, s);
      }
      return std::vector<array>{reshape(out, shape, s)};
    } else {
      auto out_s = x.shape();
      out_s.back() = half_dims;
      auto x1 = slice(x, {0, 0, 0, 0}, out_s, s);
      out_s.back() = dims;
      auto x2 = slice(x, {0, 0, 0, half_dims}, out_s, s);

      auto outs = apply_rope(x1, x2, coss, sins);
      if (dims < x.shape(-1)) {
        outs.push_back(slice(x, {0, 0, 0, dims}, x.shape(), s));
      }
      return std::vector<array>{reshape(concatenate(outs, -1, s), shape, s)};
    }
  };
  auto stream = to_stream(s);
  if (!RoPE::use_fallback(stream)) {
    return array(
        x.shape(),
        x.dtype(),
        std::make_shared<RoPE>(
            stream, fallback, dims, traditional, base, scale, forward),
        std::move(inputs));
  }
  return fallback(std::move(inputs))[0];
}

array rope(
    const array& x,
    int dims,
    bool traditional,
    std::optional<float> base,
    float scale,
    const array& offset,
    const std::optional<array>& freqs /* = std::nullopt */,
    StreamOrDevice s /* = {} */) {
  std::vector<array> inputs = {x, offset};
  if (freqs) {
    inputs.push_back(astype(*freqs, float32, s));
    if (base) {
      throw std::invalid_argument(
          "[rope] Only one of base or freqs can have a value.");
    }
  } else if (!base) {
    throw std::invalid_argument("[rope] Neither base nor freqs has a value.");
  }
  return rope(
      std::move(inputs),
      dims,
      traditional,
      base.has_value() ? *base : 1.0,
      scale,
      true,
      s);
}

array rope(
    const array& x,
    int dims,
    bool traditional,
    std::optional<float> base,
    float scale,
    int offset,
    const std::optional<array>& freqs /* = std::nullopt */,
    StreamOrDevice s /* = {} */) {
  return rope(
      x, dims, traditional, base, scale, array(offset, int32), freqs, s);
}

std::vector<array> RoPE::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  auto s = stream();
  auto fallback = [dims = dims_,
                   traditional = traditional_,
                   base = base_,
                   scale = scale_,
                   forward = forward_,
                   s](std::vector<array> inputs) {
    return std::vector<array>{
        rope(std::move(inputs), dims, traditional, base, scale, !forward, s)};
  };
  if (argnums.size() > 1 || argnums[0] != 0) {
    throw std::invalid_argument(
        "[RoPE::vjp] vjp for offset or frequencies not supported");
  }
  auto inputs = std::vector<array>{cotangents[0], primals[1]};
  if (primals.size() == 3) {
    inputs.push_back(primals[2]);
  }
  return {array(
      cotangents[0].shape(),
      cotangents[0].dtype(),
      std::make_shared<RoPE>(
          s, fallback, dims_, traditional_, base_, scale_, !forward_),
      std::move(inputs))};
}

bool RoPE::is_equivalent(const Primitive& other) const {
  const RoPE& a_other = static_cast<const RoPE&>(other);
  return (
      dims_ == a_other.dims_ && base_ == a_other.base_ &&
      scale_ == a_other.scale_ && traditional_ == a_other.traditional_ &&
      forward_ == a_other.forward_);
}

/** Computes: O = softmax(Q @ K.T) @ V **/
array scaled_dot_product_attention(
    const array& queries,
    const array& keys,
    const array& values,
    const float scale,
    int window_size /* = -1 */,
    const std::string& mask_mode /* = "" */,
    std::optional<array> mask_arr /* = {} */,
    const std::optional<array>& sinks /* = {} */,
    bool force_fused /* = false */,
    StreamOrDevice s /* = {} */) {
  for (const auto& tensor : {queries, keys, values}) {
    if (tensor.ndim() != 4) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] input with shape "
          << tensor.shape() << " expected to be rank 4";
      throw std::invalid_argument(msg.str());
    }
  }
  if (window_size == 0 || window_size < -1) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] Invalid window_size " << window_size
        << ". window_size must be positive or -1 for no window.";
    throw std::invalid_argument(msg.str());
  }
  bool has_window = window_size > 0;

  // Check valid mask
  if (mask_mode != "" && mask_mode != "causal" && mask_mode != "array") {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] Invalid mask_mode " << mask_mode
        << ". mask_mode must be 'causal', 'array' or ''.";
    throw std::invalid_argument(msg.str());
  }

  bool do_causal = false;
  bool has_mask = false;
  bool has_arr_mask = false;
  bool has_bool_mask = false;

  if (mask_mode == "causal") {
    has_mask = true;
    do_causal = true;

    if (mask_arr) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] Invalid mask_arr for mask_mode "
          << "'casusal'. No array mask should be passed.";
      throw std::invalid_argument(msg.str());
    }
  } else if (mask_arr) {
    has_mask = true;
    has_arr_mask = true;
    has_bool_mask = mask_arr->dtype() == bool_;
  }

  if (has_arr_mask && mask_arr->ndim() > 4) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] the mask with shape "
        << mask_arr->shape() << " expected to have at most rank 4.";
    throw std::invalid_argument(msg.str());
  }

  const size_t batch_dim = queries.shape(0);
  for (const auto& tensor : {keys, values}) {
    if (tensor.shape(0) != batch_dim) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] mismatching batch dimension for input with shape "
          << tensor.shape() << ".";
      throw std::invalid_argument(msg.str());
    }
  }

  // Q, K must have matching last dims (d_k aka 'head_dim');
  if (queries.shape(-1) != keys.shape(-1)) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] query, keys expected to have matching last dimension; found query shape "
        << queries.shape() << " for keys shape " << keys.shape() << ".";
    throw std::invalid_argument(msg.str());
  }

  // K, V must have matching number of heads (n_kv_heads);
  auto n_q_heads = queries.shape(-3);
  auto n_kv_heads = keys.shape(-3);

  if (keys.shape(-3) != values.shape(-3)) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] keys, values expected to have matching n_kv_heads; found keys with n_heads "
        << keys.shape(-3) << " for values with n_heads " << values.shape(-3)
        << ".";
    throw std::invalid_argument(msg.str());
  }

  // n_heads % n_kv_heads == 0; n_heads >= 1, n_kv_heads >= 1.
  if (n_q_heads % n_kv_heads != 0) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] n_heads must be a multiple of n_kv_heads, found n_heads "
        << n_q_heads << " for n_kv_heads " << n_kv_heads << ".";
    throw std::invalid_argument(msg.str());
  }

  auto final_type = result_type(queries, keys, values);
  if (!issubdtype(final_type, floating)) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] Received unsupported type "
        << final_type << ".";
    throw std::invalid_argument(msg.str());
  }
  bool has_sinks = sinks.has_value();

  auto q = astype(queries, final_type, s);
  auto k = astype(keys, final_type, s);
  auto v = astype(values, final_type, s);

  auto fallback = [scale,
                   n_q_heads,
                   n_kv_heads,
                   do_causal,
                   window_size,
                   has_sinks,
                   has_arr_mask,
                   s](const std::vector<array>& inputs) {
    auto q = multiply(array(scale, inputs[0].dtype()), inputs[0], s);
    int n_repeats = n_q_heads / n_kv_heads;
    auto k = inputs[1];
    auto v = inputs[2];
    if (n_repeats > 1) {
      q = unflatten(q, 1, {n_kv_heads, n_repeats}, s);
      k = expand_dims(k, 2, s);
      v = expand_dims(v, 2, s);
    }
    auto scores = matmul(q, swapaxes(k, -1, -2, s), s);
    std::optional<array> has_visible_key;
    if (has_arr_mask || do_causal || window_size > 0) {
      // Mask must be broadcast-compatible with [B, n_q_heads, L_q, L_kv]
      auto make_or_fetch_mask = [&]() {
        if (do_causal || window_size > 0) {
          int kL = k.shape(-2);
          int qL = q.shape(-2);
          int offset = kL - qL;
          auto q_idx = arange(offset, qL + offset, s);
          auto k_idx = arange(0, kL, s);
          q_idx = expand_dims(q_idx, 1, s);
          k_idx = expand_dims(k_idx, 0, s);

          if (window_size > 0) {
            auto dist = abs(subtract(q_idx, k_idx, s), s);
            auto window_mask = less(dist, array(window_size, dist.dtype()), s);

            if (do_causal) {
              auto causal_mask = greater_equal(q_idx, k_idx, s);
              window_mask = logical_and(window_mask, causal_mask, s);
            }

            return window_mask;
          }

          return greater_equal(q_idx, k_idx, s);
        }
        return inputs[3];
      };
      auto mask = make_or_fetch_mask();

      // If we have an array mask on top of a built mask
      if ((do_causal || window_size > 0) && has_arr_mask) {
        auto arr_mask = inputs[3];

        if (arr_mask.dtype() == bool_) {
          mask = logical_and(mask, arr_mask, s);
        } else {
          auto minarr = array(finfo(scores.dtype()).min, scores.dtype());
          mask = where(mask, arr_mask, minarr, s);
        }
      }

      if (n_repeats > 1 && mask.ndim() >= 3) {
        if (mask.shape(-3) == 1) {
          mask = expand_dims(mask, -3, s);
        } else {
          mask = unflatten(mask, -3, {n_kv_heads, n_repeats}, s);
        }
      }
      if (mask.dtype() == bool_) {
        if (!has_sinks) {
          has_visible_key = any(mask, -1, true, s);
        }
        scores = where(
            mask, scores, array(finfo(scores.dtype()).min, scores.dtype()), s);
      } else {
        scores = add(scores, mask, s);
      }
    }
    if (has_sinks) {
      auto sinks = inputs.back();
      // scores has shape B N_q N_k L_q L_k
      sinks = expand_dims(sinks, {0, 2, 3}, s);
      if (scores.ndim() == 5) {
        sinks = unflatten(sinks, 1, {n_kv_heads, n_repeats}, s);
      }
      auto bsx_shape = scores.shape();
      bsx_shape.back() = 1;
      scores = concatenate({broadcast_to(sinks, bsx_shape, s), scores}, -1, s);
    }
    scores = softmax(scores, std::vector<int>{-1}, true, s);
    scores = where(isnan(scores, s), array(0, scores.dtype()), scores, s);
    if (has_visible_key) {
      // Make sure scores are zero when all keys are masked out.
      scores = where(*has_visible_key, scores, array(0, scores.dtype()), s);
    }
    if (has_sinks) {
      // Slice off scores
      auto start = Shape(scores.ndim(), 0);
      start.back() = 1;
      auto stop = scores.shape();
      scores = slice(scores, std::move(start), std::move(stop), s);
    }
    auto out = matmul(scores, v, s);
    if (n_repeats > 1) {
      out = flatten(out, 1, 2, s);
    }
    return std::vector<array>{out};
  };

  auto stream = to_stream(s);
  std::vector<array> inputs = {q, k, v};
  if (has_arr_mask) {
    // Check type
    has_bool_mask = mask_arr->dtype() == bool_;
    if (promote_types(mask_arr->dtype(), final_type) != final_type) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] Mask type must promote to output type "
          << final_type << ".";
      throw std::invalid_argument(msg.str());
    } else if (!has_bool_mask) {
      mask_arr = astype(*mask_arr, final_type, stream);
    }
    // Broadcast mask
    auto mask_shape = queries.shape();
    mask_shape.back() = keys.shape(-2);
    inputs.push_back(broadcast_to(*mask_arr, mask_shape, stream));
  }
  if (has_sinks) {
    if (promote_types(sinks->dtype(), final_type) != final_type) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] Type of sinks must promote to output type "
          << final_type << ".";
      throw std::invalid_argument(msg.str());
    }
    if (sinks->ndim() != 1 || sinks->shape(0) != n_q_heads) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] Received invalid shape for sinks "
          << sinks->shape() << ".";
      throw std::invalid_argument(msg.str());
    }
    inputs.push_back(astype(*sinks, final_type, stream));
  }

  bool is_training = detail::in_grad_tracing();
  bool has_fast_vjp = !ScaledDotProductAttentionVJP::use_fallback(q, stream);
  bool output_logsumexp = is_training && has_fast_vjp;
  if (!ScaledDotProductAttention::use_fallback(
          q,
          k,
          v,
          has_mask,
          has_arr_mask,
          do_causal,
          has_sinks,
          window_size,
          is_training,
          output_logsumexp,
          force_fused,
          stream)) {
    if (has_bool_mask && !ScaledDotProductAttention::supports_bool_mask()) {
      // Convert bool mask to additive mask before the broadcast, so it is not
      // copied for each head. The fused kernel needs a contiguous last axis.
      float inf = std::numeric_limits<float>::infinity();
      auto shape = mask_arr->ndim() > 0 ? mask_arr->shape() : Shape{1};
      shape.back() = keys.shape(-2);
      auto mask = where(
          broadcast_to(*mask_arr, shape, stream),
          array(0.0f, final_type),
          array(-inf, final_type),
          stream);
      mask = contiguous(mask, false, stream);
      inputs[3] = broadcast_to(mask, inputs[3].shape(), stream);
    }
    Shape out_shape{q.shape(0), q.shape(1), q.shape(2), v.shape(-1)};
    auto primitive = std::make_shared<ScaledDotProductAttention>(
        stream,
        fallback,
        scale,
        do_causal,
        has_sinks,
        window_size,
        output_logsumexp,
        force_fused);
    if (output_logsumexp) {
      return array::make_arrays(
          {std::move(out_shape), Shape{q.shape(0), q.shape(1), q.shape(2), 1}},
          {final_type, float32},
          primitive,
          std::move(inputs))[0];
    } else {
      return array(
          std::move(out_shape), final_type, primitive, std::move(inputs));
    }
  }
  return fallback(std::move(inputs))[0];
}

std::vector<array> ScaledDotProductAttention::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  assert(primals.size() >= 3);
  assert(cotangents.size() == outputs.size());
  auto s = stream();
  if (ScaledDotProductAttentionVJP::use_fallback(primals[0], s)) {
    assert(outputs.size() == 1);
    return Custom::vjp(primals, cotangents, argnums, outputs);
  }

  // The fused backward computes only the gradients of q, k and v.
  bool other_grads = std::any_of(
      argnums.begin(), argnums.end(), [](int arg) { return arg >= 3; });
  if (outputs.size() != 2 || other_grads) {
    return Custom::vjp(primals, cotangents, argnums, outputs);
  }

  // The inputs are the primals, the output, the logsumexp and the cotangent.
  auto fallback = [sdpa = fallback_, s](const std::vector<array>& inputs) {
    std::vector<array> primals(inputs.begin(), inputs.end() - 3);
    auto [_, vjps] = mlx::core::vjp(sdpa, primals, {inputs.back()});
    return std::vector<array>(vjps.begin(), vjps.begin() + 3);
  };

  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  for (int i = 0; i < /* outputs size */ 3; ++i) {
    shapes.push_back(primals[i].shape());
    dtypes.push_back(primals[i].dtype());
  }
  auto primitive = std::make_shared<ScaledDotProductAttentionVJP>(
      s, fallback, scale_, do_causal_, has_sinks_, window_size_);
  std::vector<array> inputs = primals;
  inputs.push_back(outputs[0]);
  inputs.push_back(outputs[1]);
  inputs.push_back(cotangents[0]);
  auto vjps = array::make_arrays(std::move(shapes), dtypes, primitive, inputs);

  std::vector<array> returned_vjps;
  for (int arg : argnums) {
    returned_vjps.push_back(std::move(vjps[arg]));
  }
  return returned_vjps;
}

bool ScaledDotProductAttention::is_equivalent(const Primitive& other) const {
  const ScaledDotProductAttention& a_other =
      static_cast<const ScaledDotProductAttention&>(other);
  return scale_ == a_other.scale_ && do_causal_ == a_other.do_causal_ &&
      has_sinks_ == a_other.has_sinks_ &&
      window_size_ == a_other.window_size_ &&
      output_logsumexp_ == a_other.output_logsumexp_ &&
      force_fused_ == a_other.force_fused_;
}

bool ScaledDotProductAttentionVJP::is_equivalent(const Primitive& other) const {
  const ScaledDotProductAttentionVJP& a_other =
      static_cast<const ScaledDotProductAttentionVJP&>(other);
  return scale_ == a_other.scale_ && do_causal_ == a_other.do_causal_ &&
      has_sinks_ == a_other.has_sinks_ && window_size_ == a_other.window_size_;
}

std::vector<array> gated_delta_update(
    const array& queries,
    const array& keys,
    const array& values,
    const array& gates,
    const array& beta_,
    const std::optional<array>& initial_state, /* = std::nullopt */
    const std::optional<array>& mask_, /* = std::nullopt */
    std::optional<int> state_at, /* = std::nullopt */
    bool intermediate_states, /* = false */
    StreamOrDevice s_ /* = {} */) {
  // determine output dtype
  auto s = to_stream(s_);

  auto promoted = promote_types(queries.dtype(), keys.dtype());
  auto out_dtype = issubdtype(promoted, floating)
      ? promoted
      : promote_types(promoted, float32);

  // cast all inputs
  auto q = astype(queries, out_dtype, s);
  auto k = astype(keys, out_dtype, s);
  auto v = astype(values, out_dtype, s);
  // The decay sits close to 1, where a 16-bit type has too few mantissa
  // bits, so gates and beta stay float32 regardless of the type of q.
  auto g = astype(gates, float32, s);
  auto beta = astype(beta_, float32, s);

  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = q.shape(2);
  int Dk = q.shape(3);
  int Hv = v.shape(2);
  int Dv = v.shape(3);

  if (state_at && intermediate_states) {
    throw std::invalid_argument(
        "[gated_delta_update] Pass at most one of state_at and intermediate_states.");
  }
  if (state_at && (*state_at <= 0 || *state_at >= T)) {
    std::ostringstream msg;
    msg << "[gated_delta_update] state_at must be in (0, T) but got "
        << *state_at << " with T = " << T << ".";
    throw std::invalid_argument(msg.str());
  }
  // 0: final state only; c: states after c and T steps; T: every step.
  int state_step = intermediate_states ? T : state_at.value_or(0);

  auto h0 = initial_state.has_value() ? astype(*initial_state, float32, s)
                                      : zeros({B, Hv, Dv, Dk}, float32, s);

  if (intermediate_states && T == 0) {
    return {
        zeros({B, 0, Hv, Dv}, out_dtype, s),
        zeros({0, B, Hv, Dv, Dk}, float32, s)};
  }

  bool has_mask = mask_.has_value();
  auto mask = has_mask ? astype(*mask_, bool_, s) : array(false);

  auto fallback = [B, T, Hk, Dk, Hv, Dv, has_mask, state_step, s](
                      std::vector<array> inputs) {
    auto out_dtype = inputs[0].dtype();
    auto q = inputs[0];
    auto k = inputs[1];
    auto v = inputs[2];
    auto g = inputs[3];
    auto beta = inputs[4];
    auto state = astype(inputs[5], float32, s);

    if (Hv != Hk) {
      int repeat_factor = Hv / Hk;
      q = repeat(q, repeat_factor, 2, s);
      k = repeat(k, repeat_factor, 2, s);
    }

    array mask = has_mask ? astype(inputs[6], bool_, s) : array(false);
    const array zero = array(0.0f, float32);

    std::vector<array> outputs;
    std::vector<array> states;
    for (int t = 0; t < T; t++) {
      auto get_t = [&](const array& a, int t) {
        Shape start(a.ndim(), 0), stop = a.shape();
        start[1] = t;
        stop[1] = t + 1;
        return squeeze(slice(a, start, stop, s), 1, s);
      };
      auto q_t = get_t(q, t);
      auto k_t = get_t(k, t);
      auto v_t = get_t(v, t);
      auto g_t = get_t(g, t);
      auto beta_t = get_t(beta, t);
      array mask_t = has_mask ? get_t(mask, t) : array(true);

      auto state_prev = state;

      auto decay = (g_t.ndim() == 2)
          ? expand_dims(g_t, {-1, -2}, s) // [B,H,1,1]
          : expand_dims(g_t, -2, s); // [B,H,1,Dk]

      auto state_next = multiply(state_prev, decay, s);

      auto kv =
          sum(multiply(state_next, expand_dims(k_t, -2, s), s),
              -1,
              false,
              s); // [B,H,Dv]

      auto delta = subtract(v_t, kv, s);
      delta = multiply(delta, expand_dims(beta_t, -1, s), s);

      state_next =
          add(state_next,
              multiply(expand_dims(delta, -1, s), expand_dims(k_t, -2, s), s),
              s);

      if (has_mask) {
        auto state_mask = expand_dims(mask_t, {-1, -2, -3}, s);
        state = where(state_mask, state_next, state_prev, s);
      } else {
        state = state_next;
      }

      auto o_t = sum(multiply(state, expand_dims(q_t, -2, s), s), -1, false, s);

      if (has_mask) {
        auto out_mask = expand_dims(mask_t, {-1, -2}, s);
        o_t = where(out_mask, o_t, zero, s);
      }
      outputs.push_back(astype(o_t, out_dtype, s));
      if (state_step == T || t == state_step - 1) {
        states.push_back(state);
      }
    }
    auto out = stack(outputs, 1, s);
    if (state_step == 0) {
      return std::vector<array>{out, state};
    }
    if (state_step < T) {
      states.push_back(state);
    }
    return std::vector<array>{out, stack(states, 0, s)};
  };

  if (GatedDeltaUpdate::use_fallback(Hk, Dk, Hv, Dv, has_mask, s) ||
      config::get("MLX_GATED_DELTA_FALLBACK", 0)) {
    return fallback({q, k, v, g, beta, h0, mask});
  }

  Shape state_shape = {B, Hv, Dv, Dk};
  if (state_step > 0) {
    state_shape.insert(state_shape.begin(), state_step == T ? T : 2);
  }
  std::vector<array> inputs = {q, k, v, g, beta, h0};
  if (has_mask) {
    inputs.push_back(mask);
  }
  return array::make_arrays(
      {{B, T, Hv, Dv}, std::move(state_shape)},
      {out_dtype, float32},
      std::make_shared<GatedDeltaUpdate>(s, fallback, state_step),
      std::move(inputs));
}

std::vector<array> GatedDeltaUpdate::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  const int Hk = primals[0].shape(2);
  const int Dk = primals[0].shape(3);
  const int Hv = primals[2].shape(2);
  const int Dv = primals[2].shape(3);

  // The fused vjp takes the cotangent of the final state only.
  if (state_step_ > 0 || primals.size() != 6 ||
      GatedDeltaUpdateVJP::use_fallback(Hk, Dk, Hv, Dv, stream()) ||
      config::get("MLX_GATED_DELTA_VJP_FALLBACK", 0)) {
    return Custom::vjp(primals, cotangents, argnums, outputs);
  }

  if (primals.size() != 6) {
    throw std::runtime_error(
        "[GatedDeltaUpdate::vjp] expected 6 primals (q,k,v,g,beta,h0), got " +
        std::to_string(primals.size()));
  }
  if (cotangents.size() != 2) {
    throw std::runtime_error(
        "[GatedDeltaUpdate::vjp] expected 2 cotangents (out, state), got " +
        std::to_string(cotangents.size()));
  }

  std::vector<array> inputs = primals; // q,k,v,g,beta,h0  (indices 0..5)
  inputs.push_back(cotangents[0]); // cot_o -> index 6
  inputs.push_back(cotangents[1]); // cot_h -> index 7

  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  for (int i = 0; i < 6; ++i) {
    shapes.push_back(primals[i].shape());
    dtypes.push_back(i == 5 ? float32 : primals[i].dtype()); // dh is float32
  }

  auto vjps = array::make_arrays(
      std::move(shapes),
      std::move(dtypes),
      std::make_shared<GatedDeltaUpdateVJP>(stream(), fallback_),
      std::move(inputs));

  std::vector<array> returned_vjps;
  for (int arg : argnums) {
    returned_vjps.push_back(std::move(vjps[arg]));
  }
  return returned_vjps;
}

bool Quantize::is_equivalent(const Primitive& other) const {
  const Quantize& p_other = static_cast<const Quantize&>(other);
  return (
      p_other.group_size_ == group_size_ && p_other.bits_ == bits_ &&
      p_other.mode_ == mode_ && p_other.dequantize_ == dequantize_);
}

std::vector<Shape> Quantize::output_shapes(const std::vector<array>& inputs) {
  auto& w = inputs[0];
  if (dequantize_) {
    auto out_size = w.shape(-1) * 32 / bits_;
    auto out_shape = w.shape();
    out_shape.back() = out_size;
    return {std::move(out_shape)};
  } else {
    auto wq_shape = w.shape();
    wq_shape.back() = w.shape(-1) * bits_ / 32;
    auto sshape = w.shape();
    sshape.back() = w.shape(-1) / group_size_;
    if (inputs.size() == 2) {
      return {std::move(wq_shape), std::move(sshape)};
    } else {
      auto bshape = sshape;
      return {std::move(wq_shape), std::move(sshape), std::move(bshape)};
    }
  }
}

bool ConvertFP8::is_equivalent(const Primitive& other) const {
  const ConvertFP8& a_other = static_cast<const ConvertFP8&>(other);
  return to_fp8_ == a_other.to_fp8_;
}

namespace {

// Per-axis sampling parameters, matching nn.Upsample's linear mode.
struct AxisParams {
  int out_size;
  float step;
  float start;
};

AxisParams upsample_axis_params(int in_size, double scale, bool align_corners) {
  int out_size = static_cast<int>(scale * in_size);
  double step, start;
  if (align_corners) {
    step = static_cast<double>(in_size - 1) / std::max(out_size - 1, 1);
    start = 0.0;
  } else {
    step = 1.0 / scale;
    start = ((out_size - 1) * step - in_size + 1) / 2.0;
  }
  return {out_size, static_cast<float>(step), static_cast<float>(start)};
}

// Interpolate along one spatial axis with the same float32 arithmetic as the
// forward and backward kernels.
array upsample_axis(
    const array& x,
    int axis,
    int in_size,
    const AxisParams& p,
    StreamOrDevice s) {
  auto idx = subtract(
      multiply(arange(p.out_size, float32, s), array(p.step, float32), s),
      array(p.start, float32),
      s);
  idx = clip(idx, array(0.0f), array(static_cast<float>(in_size - 1)), s);
  auto idx_l = floor(idx, s);
  auto idx_r = ceil(idx, s);
  auto t = subtract(idx, idx_l, s);
  Shape t_shape(x.ndim(), 1);
  t_shape[axis] = p.out_size;
  t = reshape(t, t_shape, s);
  auto lo = take(x, astype(idx_l, uint32, s), axis, s);
  auto hi = take(x, astype(idx_r, uint32, s), axis, s);
  return add(
      multiply(lo, subtract(array(1.0f), t, s), s), multiply(hi, t, s), s);
}

} // namespace

array upsample_bilinear(
    const array& x,
    std::pair<double, double> scale_factor,
    bool align_corners /* = false */,
    StreamOrDevice s_ /* = {} */) {
  if (x.ndim() != 4) {
    std::ostringstream msg;
    msg << "[upsample_bilinear] Input must be 4D (B, H, W, C) but got input "
           "with "
        << x.ndim() << " dimensions.";
    throw std::invalid_argument(msg.str());
  }
  if (issubdtype(x.dtype(), complexfloating)) {
    throw std::invalid_argument(
        "[upsample_bilinear] Complex input is not supported.");
  }
  auto [scale_h, scale_w] = scale_factor;
  if (scale_h <= 0 || scale_w <= 0) {
    throw std::invalid_argument(
        "[upsample_bilinear] scale_factor must be positive.");
  }

  int H = x.shape(1);
  int W = x.shape(2);
  auto ph = upsample_axis_params(H, scale_h, align_corners);
  auto pw = upsample_axis_params(W, scale_w, align_corners);

  auto s = to_stream(s_);
  auto out_type = issubdtype(x.dtype(), floating) ? x.dtype() : float32;

  auto fallback =
      [ph, pw, H, W, out_type, s](const std::vector<array>& inputs) {
        auto y = astype(inputs[0], float32, s);
        y = upsample_axis(y, 1, H, ph, s);
        y = upsample_axis(y, 2, W, pw, s);
        return std::vector<array>{astype(y, out_type, s)};
      };

  int64_t out_elements =
      static_cast<int64_t>(x.shape(0)) * ph.out_size * pw.out_size * x.shape(3);
  bool large =
      x.size() >= (int64_t(1) << 31) || out_elements >= (int64_t(1) << 31);
  bool empty = x.size() == 0 || out_elements == 0;

  if (!large && !empty && !UpsampleBilinear::use_fallback(s)) {
    return array(
        {x.shape(0), ph.out_size, pw.out_size, x.shape(3)},
        out_type,
        std::make_shared<UpsampleBilinear>(
            s,
            fallback,
            ph.out_size,
            pw.out_size,
            ph.step,
            ph.start,
            pw.step,
            pw.start),
        {astype(x, out_type, s)});
  }
  return fallback({x})[0];
}

std::vector<array> UpsampleBilinear::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  if (argnums.size() != 1 || argnums[0] != 0) {
    throw std::invalid_argument(
        "[upsample_bilinear] vjp is only supported with respect to the "
        "input.");
  }
  auto& x = primals[0];
  auto s = stream();
  auto in_shape = x.shape();
  auto in_dtype = x.dtype();
  int in_h = in_shape[1];
  int in_w = in_shape[2];

  auto fwd_fallback = fallback_;
  auto vjp_fallback =
      [fwd_fallback, in_shape, in_dtype, s](const std::vector<array>& inputs) {
        auto zero_x = zeros(in_shape, in_dtype, s);
        auto [_, vjps] = mlx::core::vjp(fwd_fallback, {zero_x}, {inputs[0]});
        return vjps;
      };

  return {array(
      in_shape,
      in_dtype,
      std::make_shared<UpsampleBilinearVJP>(
          s, vjp_fallback, in_h, in_w, step_h_, start_h_, step_w_, start_w_),
      {astype(cotangents[0], in_dtype, s)})};
}

} // namespace mlx::core::fast
