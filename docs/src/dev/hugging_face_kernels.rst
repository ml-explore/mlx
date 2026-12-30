Sharing MLX Kernels on the Hugging Face Hub
===========================================

You can package a custom MLX Metal kernel with `Hugging Face Kernels
<https://huggingface.co/docs/kernels/>`_ and publish it on the
`Hugging Face Hub <https://huggingface.co/kernels>`_. Other users can then load
it with the ``kernels`` Python library.

.. code-block:: python

   # pip install -U kernels mlx
   from kernels import get_kernel

   kernel = get_kernel("namespace/mlx_kernel", version=1)

How it works
------------

Users write custom MLX kernels in Python using the
:func:`mlx.core.fast.metal_kernel` API.
MLX JIT-compiles a kernel on the user's Apple silicon machine the first time it runs,
so there are no binaries to precompile ahead of time.

The `Hugging Face Kernels <https://huggingface.co/docs/kernels/index>`_ project
supports packaging and distributing these pure Python MLX kernels directly.
`kernel-builder <https://huggingface.co/docs/kernels/en/builder/writing-kernels>`_
bundles the source and uploads it to the Hugging Face Hub, and the
`kernels <https://huggingface.co/docs/kernels/en/index>`_ library downloads
and loads it straight into a user's MLX workflow.

In this guide, we walk through the end-to-end process using a vector addition
kernel. The kernel itself is intentionally simple so the focus stays on packaging
and distribution.

For more information on writing Metal kernels, see :doc:`custom_metal_kernels`.

Prerequisites
-------------

* An Apple silicon Mac with macOS.
* `kernel-builder <https://huggingface.co/docs/kernels/en/builder/writing-kernels>`_
  and Nix. On macOS, enable Nix sandboxing as described in the
  `Nix setup guide <https://huggingface.co/docs/kernels/en/builder/nix>`_.
* A Hugging Face account with permission to publish kernels in your namespace.
  Install the `Hugging Face CLI <https://huggingface.co/docs/huggingface_hub/en/guides/cli>`_
  and authenticate with ``hf auth login`` before uploading.

The ``mlx-noarch`` build packages Python source and does not require an
ahead-of-time Metal compilation toolchain.

Create a project
----------------

Initialize a project with the Metal backend. Replace ``YOUR_NAMESPACE`` in
this guide with your Hugging Face account or organization name.

.. code-block:: shell

   kernel-builder init --name YOUR_NAMESPACE/vector-add-mlx --backends metal -- vector-add-mlx
   cd vector-add-mlx

Commit the generated files before continuing. This gives the Nix build a Git
revision to use.

The default template targets compiled Torch kernels. Remove its native Metal
and Torch files and create the MLX package directory:

.. code-block:: shell

   rm -rf vector_add_mlx_metal torch-ext
   mkdir -p mlx-ext/vector_add_mlx

The generated tests, benchmark, example, and card describe the Torch template.
Update them for the MLX kernel before publishing the project.

Configure the build
-------------------

Replace ``build.toml`` with the following configuration:

.. code-block:: toml

   [general]
   name = "vector-add-mlx"
   license = "Apache-2.0"
   backends = ["metal"]
   version = 1
   edition = 6

   [general.hub]
   repo-id = "YOUR_NAMESPACE/vector-add-mlx"

   [mlx-noarch]

The ``mlx-noarch`` section packages the Python source in
``mlx-ext/vector_add_mlx``. The ``repo-id`` sets the upload destination, and
``version`` sets the kernel's major version.

Write the kernel
----------------

Create ``mlx-ext/vector_add_mlx/ops.py``:

.. code-block:: python

   import mlx.core as mx

   _SOURCE = """
       uint elem = thread_position_in_grid.x;
       out[elem] = x[elem] + y[elem];
   """

   _vector_add_kernel = mx.fast.metal_kernel(
       name="vector_add",
       input_names=["x", "y"],
       output_names=["out"],
       source=_SOURCE,
   )

   def vector_add(x: mx.array, y: mx.array) -> mx.array:
       if x.shape != y.shape or x.dtype != y.dtype:
           raise ValueError("Inputs must have the same shape and dtype")
       if x.size == 0:
           return x
       return _vector_add_kernel(
           inputs=[x, y],
           grid=(x.size, 1, 1),
           threadgroup=(min(256, x.size), 1, 1),
           output_shapes=[x.shape],
           output_dtypes=[x.dtype],
       )[0]

Create ``mlx-ext/vector_add_mlx/__init__.py`` to expose the function:

.. code-block:: python

   from .ops import vector_add

   __all__ = ["vector_add"]

The kernel is created once at module scope so calls can reuse it. It accepts
arrays of the same shape and dtype, without broadcasting. MLX makes inputs
row-contiguous by default, so the Metal code can index them as flat arrays.
A custom Metal kernel does not have an automatic backward pass, so use
:func:`mlx.core.custom_function` to define one if needed.

Build and test locally
----------------------

Nix builds from Git-tracked files. Stage the configuration and source files
before building, including the changes to the generated template:

.. code-block:: shell

   git add -A
   kernel-builder check-config .
   kernel-builder build-and-copy .

Review the staged changes with ``git diff --cached``. You can test the local
build before committing these changes, but commit them before publishing.

Create ``check.py`` in the project root. Use the same repository ID as in
``build.toml``:

.. code-block:: python

   import mlx.core as mx
   from kernels import get_kernel

   kernel = get_kernel("YOUR_NAMESPACE/vector-add-mlx", version=1)
   x = mx.arange(10, dtype=mx.float16)
   y = mx.arange(10, dtype=mx.float16)
   result = kernel.vector_add(x, y)
   assert mx.allclose(result, x + y).item()
   print(result)

Run it in the test shell:

.. code-block:: shell

   kernel-builder testshell
   python check.py

The test shell sets ``LOCAL_KERNELS`` to load the local build for the project
repository ID. For details, see `Develop locally
<https://huggingface.co/docs/kernels/en/builder/local-dev>`_.

Upload to the Hub
-----------------

After committing the project, build and upload it:

.. code-block:: shell

   hf auth login
   kernel-builder build-and-upload .

The builder uploads the kernel to the repository specified by ``repo-id``.
Edit the generated ``CARD.md`` to document the kernel for its users.

.. image:: https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/kernels/mlx-kernel.png
   :alt: An MLX kernel repository on the Hugging Face Hub

Use the published kernel
------------------------

On an Apple silicon Mac, install the client and MLX:

.. code-block:: shell

   pip install -U kernels mlx

Then load and call the published kernel:

.. code-block:: python

   import mlx.core as mx
   from kernels import get_kernel

   kernel = get_kernel(
       "YOUR_NAMESPACE/vector-add-mlx",
       version=1,
       trust_remote_code=True,
   )
   x = mx.arange(10, dtype=mx.float16)
   y = mx.arange(10, dtype=mx.float16)
   print(kernel.vector_add(x, y))

Expected output:

.. code-block:: text

   array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18], dtype=float16)

Loading a kernel executes its Python code. For a repository outside the
client's trusted publishers, ``trust_remote_code=True`` allows this execution.
Use it only for repositories you trust. The returned function can also be
called inside an ``mlx.nn.Module``.

.. code-block:: python

   import mlx.core as mx
   import mlx.nn as nn
   from kernels import get_kernel

   kernel = get_kernel(
      "<your-namespace>/vector-add-mlx",
      version=1,
      trust_remote_code=True,
   )

   class ResidualMLP(nn.Module):
      def __init__(self, d_model: int = 1024, d_hidden: int = 4096):
         super().__init__()
         self.fc1 = nn.Linear(d_model, d_hidden)
         self.fc2 = nn.Linear(d_hidden, d_model)

      def __call__(self, x: mx.array) -> mx.array:
         return kernel.vector_add(x, self.fc2(nn.gelu(self.fc1(x))))

   mx.random.seed(0)
   x = mx.random.normal((8, 128, 1024))
   model = ResidualMLP()
   out = model(x)
   mx.eval(out)
   print(out.shape)

Further reading
---------------

* `Hugging Face Kernels documentation <https://huggingface.co/docs/kernels/>`_
* `kernel-builder CLI reference <https://huggingface.co/docs/kernels/en/builder-cli>`_
* `build.toml reference <https://huggingface.co/docs/kernels/en/builder/writing-kernels>`_
