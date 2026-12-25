// Copyright © 2024 Apple Inc.

#include <fmt/format.h>
#include <iostream>
#include <sstream>

#include "mlx/backend/common/compiled.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/transforms_impl.h"
#include "mlx/utils.h"

namespace mlx::core::fast {

namespace {

// Inputs with fewer elements are passed in the constant address space
constexpr int max_constant_array_size = 8;

Stream resolve_metal_kernel_stream(StreamOrDevice s) {
  if (metal::is_available()) {
    // Default an unspecified stream to the GPU rather than the global default
    // device. Other inputs go through to_stream so explicit streams, devices
    // and ThreadLocalStream are handled as before.
    auto stream = std::holds_alternative<std::monostate>(s)
        ? default_stream(Device::gpu)
        : to_stream(s);
    if (stream.device != Device::gpu) {
      throw std::invalid_argument("[metal_kernel] Only supports the GPU.");
    }
    return stream;
  }
  if (!detail::in_export_tracing()) {
    throw std::runtime_error("[metal_kernel] No Metal back-end.");
  }
  // Exporting without Metal: the kernel cannot run here but it can still be
  // recorded in the graph on a placeholder GPU stream. The importing process
  // remaps it to one of its own streams.
  auto* device = std::get_if<Device>(&s);
  auto* device_type = std::get_if<Device::DeviceType>(&s);
  auto* stream = std::get_if<Stream>(&s);
  auto* tl_stream = std::get_if<ThreadLocalStream>(&s);
  if ((device && *device != Device::gpu) ||
      (device_type && *device_type != Device::gpu) ||
      (stream && stream->device != Device::gpu) ||
      (tl_stream && tl_stream->device != Device::gpu)) {
    throw std::invalid_argument("[metal_kernel] Only supports the GPU.");
  }
  return Stream(-1, Device::gpu);
}

std::string write_signature(
    std::string func_name,
    const std::string& header,
    const std::string& source,
    const std::vector<std::string>& input_names,
    const std::vector<array>& inputs,
    const std::vector<std::string>& output_names,
    const std::vector<Dtype>& output_dtypes,
    const std::vector<std::pair<std::string, std::string>>& struct_inputs,
    const std::vector<std::pair<std::string, TemplateArg>>& template_args,
    const std::vector<std::string>& attributes,
    const std::vector<std::tuple<bool, bool, bool>>& shape_infos,
    bool atomic_outputs,
    int max_total_threads_per_threadgroup) {
  std::string kernel_source;
  kernel_source.reserve(header.size() + source.size() + 16384);
  kernel_source += header;
  // Auto-generate a function signature based on `template_args`
  // and the dtype/shape of the arrays passed as `inputs`.
  if (!template_args.empty()) {
    kernel_source += "template <";
    int i = 0;
    for (const auto& [name, arg] : template_args) {
      std::string param_type;
      if (std::holds_alternative<int>(arg)) {
        param_type = "int";
      } else if (std::holds_alternative<bool>(arg)) {
        param_type = "bool";
      } else if (std::holds_alternative<Dtype>(arg)) {
        param_type = "typename";
      }
      if (i > 0) {
        kernel_source += ", ";
      }
      kernel_source += param_type;
      kernel_source += " ";
      kernel_source += name;
      i++;
    }
    kernel_source += ">\n";
  }
  if (max_total_threads_per_threadgroup > 0) {
    kernel_source += fmt::format(
        "[[kernel, max_total_threads_per_threadgroup({})]] void {}(\n",
        max_total_threads_per_threadgroup,
        func_name);
  } else {
    kernel_source += fmt::format("[[kernel]] void {}(\n", func_name);
  }

  std::vector<std::string> params;
  int index = 0;
  // Add inputs
  for (int i = 0; i < inputs.size(); ++i) {
    const auto& name = input_names[i];
    const auto& arr = inputs[i];
    auto dtype = get_type_string(arr.dtype());
    const char* location =
        arr.size() < max_constant_array_size ? "constant" : "device";
    char ref = arr.ndim() == 0 ? '&' : '*';
    params.push_back(
        fmt::format(
            "  const {} {}{} {} [[buffer({})]]",
            location,
            dtype,
            ref,
            name,
            index++));
    // Add input shape, strides and ndim if present in the source
    if (arr.ndim() > 0) {
      if (std::get<0>(shape_infos[i])) {
        params.push_back(
            fmt::format(
                "  const constant int* {}_shape [[buffer({})]]",
                name,
                index++));
      }
      if (std::get<1>(shape_infos[i])) {
        params.push_back(
            fmt::format(
                "  const constant int64_t* {}_strides [[buffer({})]]",
                name,
                index++));
      }
      if (std::get<2>(shape_infos[i])) {
        params.push_back(
            fmt::format(
                "  const constant int& {}_ndim [[buffer({})]]", name, index++));
      }
    }
  }
  // Add outputs
  for (int i = 0; i < output_names.size(); ++i) {
    const auto& name = output_names[i];
    auto type_string = get_type_string(output_dtypes[i]);
    if (atomic_outputs) {
      params.push_back(
          fmt::format(
              "  device atomic<{}>* {} [[buffer({})]]",
              type_string,
              name,
              index++));
    } else {
      params.push_back(
          fmt::format(
              "  device {}* {} [[buffer({})]]", type_string, name, index++));
    }
  }
  // Add constant struct parameters (bound via setBytes)
  for (const auto& [name, c_type] : struct_inputs) {
    params.push_back(
        fmt::format(
            "  const constant {}* {} [[buffer({})]]", c_type, name, index++));
  }
  // Add Metal built-in attributes (including optional threadgroup_memory)
  for (const auto& attr : attributes) {
    params.push_back(attr);
  }
  for (size_t i = 0; i < params.size(); ++i) {
    kernel_source += params[i];
    kernel_source += (i + 1 < params.size()) ? ",\n" : ") {\n";
  }
  if (params.empty()) {
    kernel_source += ") {\n";
  }
  kernel_source += source;
  kernel_source += "\n}\n";
  return kernel_source;
}

std::string write_template(
    const std::vector<std::pair<std::string, TemplateArg>>& template_args) {
  std::ostringstream template_def;
  template_def << "<";
  int i = 0;
  for (const auto& [name, arg] : template_args) {
    if (i > 0) {
      template_def << ", ";
    }
    if (std::holds_alternative<int>(arg)) {
      template_def << std::get<int>(arg);
    } else if (std::holds_alternative<bool>(arg)) {
      template_def << std::get<bool>(arg);
    } else if (std::holds_alternative<Dtype>(arg)) {
      template_def << get_type_string(std::get<Dtype>(arg));
    }
    i++;
  }
  template_def << ">";
  return template_def.str();
}

} // namespace

std::string template_arguments_hash(
    const std::vector<std::pair<std::string, TemplateArg>>& template_args) {
  if (template_args.empty()) {
    return "";
  }

  std::string hash;
  hash.reserve(512);

  for (const auto& [name, arg] : template_args) {
    hash += "_";
    hash += std::to_string(name.size());
    hash += "_";
    hash += name;
    if (std::holds_alternative<int>(arg)) {
      std::string number = std::to_string(std::get<int>(arg));
      for (char& c : number) {
        if (c == '-') {
          c = '_';
        }
      }
      hash += "_";
      hash += number;
    } else if (std::holds_alternative<bool>(arg)) {
      hash += (std::get<bool>(arg)) ? "_t" : "_f";
    } else if (std::holds_alternative<Dtype>(arg)) {
      hash += "_";
      hash += get_type_string(std::get<Dtype>(arg));
    }
  }

  return hash;
}

CustomKernelFunction metal_kernel(
    const std::string& name,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& source,
    const std::string& header /* = "" */,
    bool ensure_row_contiguous /* = true */,
    bool atomic_outputs /* = false */,
    const CompileOptions& compile_options /* = {} */,
    int shared_memory /* = 0 */,
    int max_total_threads_per_threadgroup /* = 0 */,
    const std::vector<std::pair<std::string, std::string>>&
        struct_inputs /* = {} */) {
  if (output_names.empty()) {
    throw std::invalid_argument(
        "[metal_kernel] Must specify at least one output.");
  }
  if (shared_memory < 0) {
    throw std::invalid_argument("[metal_kernel] shared_memory must be >= 0.");
  }
  if (max_total_threads_per_threadgroup < 0) {
    throw std::invalid_argument(
        "[metal_kernel] max_total_threads_per_threadgroup must be >= 0.");
  }
  std::vector<std::tuple<bool, bool, bool>> shape_infos;
  for (auto& n : input_names) {
    std::tuple<bool, bool, bool> shape_info;
    std::get<0>(shape_info) = source.find(n + "_shape") != std::string::npos;
    std::get<1>(shape_info) = source.find(n + "_strides") != std::string::npos;
    std::get<2>(shape_info) = source.find(n + "_ndim") != std::string::npos;
    shape_infos.push_back(shape_info);
  }
  const std::vector<std::pair<std::string, std::string>> metal_attributes = {
      {"dispatch_quadgroups_per_threadgroup", "uint"},
      {"dispatch_simdgroups_per_threadgroup", "uint"},
      {"dispatch_threads_per_threadgroup", "uint3"},
      {"grid_origin", "uint3"},
      {"grid_size", "uint3"},
      {"quadgroup_index_in_threadgroup", "uint"},
      {"quadgroups_per_threadgroup", "uint"},
      {"simdgroup_index_in_threadgroup", "uint"},
      {"simdgroups_per_threadgroup", "uint"},
      {"thread_execution_width", "uint"},
      {"thread_index_in_quadgroup", "uint"},
      {"thread_index_in_simdgroup", "uint"},
      {"thread_index_in_threadgroup", "uint"},
      {"thread_position_in_grid", "uint3"},
      {"thread_position_in_threadgroup", "uint3"},
      {"threadgroup_position_in_grid", "uint3"},
      {"threadgroups_per_grid", "uint3"},
      {"threads_per_grid", "uint3"},
      {"threads_per_simdgroup", "uint"},
      {"threads_per_threadgroup", "uint3"},
  };

  std::vector<std::string> attributes;
  if (shared_memory > 0) {
    attributes.push_back(
        "  threadgroup uchar* threadgroup_memory [[threadgroup(0)]]");
  }
  for (const auto& [attr, dtype] : metal_attributes) {
    if (source.find(attr) != std::string::npos) {
      attributes.push_back(fmt::format("  {} {} [[{}]]", dtype, attr, attr));
    }
  }

  return [=,
          cache = std::make_shared<GeneratedSourceCache>(),
          shape_infos = std::move(shape_infos),
          attributes = std::move(attributes)](
             const std::vector<array>& inputs,
             const std::vector<Shape>& output_shapes,
             const std::vector<Dtype>& output_dtypes,
             std::tuple<int, int, int> grid,
             std::tuple<int, int, int> threadgroup,
             const std::vector<std::pair<std::string, TemplateArg>>&
                 template_args = {},
             std::optional<float> init_value = std::nullopt,
             bool verbose = false,
             const std::vector<std::string>& struct_arguments = {},
             StreamOrDevice s_ = {}) {
    auto check_size = [](size_t actual, size_t expected, const char* name) {
      if (actual == expected) {
        return;
      }
      std::ostringstream msg;
      msg << "[metal_kernel] Expected `" << name << "` to have size "
          << expected << " but got size " << actual << "." << std::endl;
      throw std::invalid_argument(msg.str());
    };
    check_size(inputs.size(), input_names.size(), "inputs");
    check_size(output_shapes.size(), output_names.size(), "output_shapes");
    check_size(output_dtypes.size(), output_names.size(), "output_dtypes");
    check_size(struct_arguments.size(), struct_inputs.size(), "structs");
    for (size_t i = 0; i < struct_arguments.size(); ++i) {
      if (struct_arguments[i].size() > 4096) {
        std::ostringstream msg;
        msg << "[metal_kernel] Struct argument `" << struct_inputs[i].first
            << "` has size " << struct_arguments[i].size()
            << " bytes, exceeding Metal's 4096-byte setBytes limit.";
        throw std::invalid_argument(msg.str());
      }
    }

    auto s = resolve_metal_kernel_stream(s_);

    std::string kernel_name =
        "custom_kernel_" + name + template_arguments_hash(template_args);
    if (max_total_threads_per_threadgroup > 0) {
      kernel_name += "_mtt" + std::to_string(max_total_threads_per_threadgroup);
    }

    // The generated source depends on the dtypes of the inputs and outputs
    // and on how each input is passed (see `write_signature`). Include them
    // in the kernel name so that a given name always maps to the same source.
    for (const auto& arr : inputs) {
      kernel_name += "_";
      kernel_name += get_type_string(arr.dtype());
      if (arr.ndim() == 0) {
        kernel_name += "s";
      } else if (arr.size() < max_constant_array_size) {
        kernel_name += "c";
      }
    }
    for (const auto& dtype : output_dtypes) {
      kernel_name += "_";
      kernel_name += get_type_string(dtype);
    }

    const auto& [kernel_source, source_hash] = cache->get(kernel_name, [&] {
      std::string kernel_source = write_signature(
          kernel_name,
          header,
          source,
          input_names,
          inputs,
          output_names,
          output_dtypes,
          struct_inputs,
          template_args,
          attributes,
          shape_infos,
          atomic_outputs,
          max_total_threads_per_threadgroup);

      if (!template_args.empty()) {
        std::string template_def = kernel_name + write_template(template_args);
        kernel_source += "\ntemplate [[host_name(\"";
        kernel_source += kernel_name;
        kernel_source += "\")]] [[kernel]] decltype(";
        kernel_source += template_def;
        kernel_source += ") ";
        kernel_source += template_def;
        kernel_source += ";\n";
      }
      return kernel_source;
    });

    if (verbose) {
      std::cout << "Generated source code for `" << name << "`:" << std::endl
                << "```" << std::endl
                << kernel_source << std::endl
                << "```" << std::endl;
    }

    return array::make_arrays(
        std::move(output_shapes),
        std::move(output_dtypes),
        std::make_shared<CustomKernel>(
            s,
            std::move(kernel_name),
            kernel_source,
            source_hash,
            grid,
            threadgroup,
            shape_infos,
            ensure_row_contiguous,
            init_value,
            std::vector<ScalarArg>{},
            false,
            shared_memory,
            compile_options.serialize(),
            struct_arguments),
        std::move(inputs));
  };
}

} // namespace mlx::core::fast
