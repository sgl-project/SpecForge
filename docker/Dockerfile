# syntax=docker/dockerfile:1.7
#
# SpecForge on NVIDIA GPUs (CUDA 13).
#
# The base is the SGLang v1.0.0 CUDA 13 release image whose Torch, Transformers
# and FlashInfer pins match pyproject.toml and the pinned SGLang revision, so
# its virtual environment (/opt/sglang) is reused as is. The image's SGLang
# checkout moves to the exact pinned revision on release/v1.0.0 and is rebuilt
# in place. SpecForge is cloned from GitHub and installs editable next to it
# with the capture plugin (also editable) and Mooncake.
#
#   docker build -t specforge:sgl1.0.0-cu130 - < docker/Dockerfile
#   docker run --rm -it --gpus all --ipc=host specforge:sgl1.0.0-cu130
#
ARG BASE_IMAGE=lmsysorg/sglang:v1.0.0-cu130
FROM ${BASE_IMAGE}

# SGLang revision with the capture extension APIs and its Rust toolchain. Both
# follow .github/workflows/test.yaml; tests/test_scripts/test_ci_dependencies.py
# fails when they drift.
ARG SGLANG_COMMIT=c19e9c7d19a873498c4fee1d789596c1a2b6e6f0
ARG RUST_TOOLCHAIN=1.92
ARG FLASHINFER_INDEX_URL=https://flashinfer.ai/whl
ARG FLASHINFER_CUDA=cu130

# uv installs into VIRTUAL_ENV, which the base image sets; stop early on a base
# whose python is not that environment's or whose CUDA Torch does not match
# FLASHINFER_CUDA, and record the base Torch version so later installs cannot
# silently replace it.
RUN test "$(python -c 'import sys; print(sys.prefix)')" = "${VIRTUAL_ENV:?}" \
 && python -c "import os, pathlib, torch; \
assert torch.version.cuda and 'cu' + torch.version.cuda.replace('.', '') == '${FLASHINFER_CUDA}', (torch.__version__, torch.version.cuda); \
(pathlib.Path(os.environ['VIRTUAL_ENV']) / '.base-torch-version').write_text(torch.__version__)"

# Editable like the base image's install, so /sgl-workspace/sglang is the code
# that runs. --no-build-isolation compiles the Rust extensions against the
# installed Torch; the Cargo target directory is a build cache and stays out of
# the image. FlashInfer's prebuilt kernels then follow the new flashinfer-python.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cache/cargo-target \
    cd /sgl-workspace/sglang \
 && git fetch --depth 1 origin ${SGLANG_COMMIT} \
 && git checkout --detach FETCH_HEAD \
 && git clean -ffdxq python rust \
 && rustup toolchain install ${RUST_TOOLCHAIN} --profile minimal \
 && uv pip install setuptools-rust setuptools-scm \
 && RUSTUP_TOOLCHAIN=${RUST_TOOLCHAIN} CARGO_TARGET_DIR=/root/.cache/cargo-target \
    uv pip install --no-build-isolation --prerelease=allow -e python \
 && flashinfer="$(python -c 'from importlib.metadata import version; print(version("flashinfer-python"))')" \
 && uv pip install "flashinfer-cubin==${flashinfer}" --index-url ${FLASHINFER_INDEX_URL} \
 && uv pip install "flashinfer-jit-cache==${flashinfer}" \
      --index-url ${FLASHINFER_INDEX_URL}/${FLASHINFER_CUDA}

# SpecForge is cloned rather than copied from a build context, so the image
# holds a git checkout and the build reads no local files. SPECFORGE_REF takes a
# branch, tag, commit or PR ref (refs/pull/<id>/head). Pass a commit SHA or bump
# SPECFORGE_CACHE_BUST to refresh a branch without rebuilding the SGLang layer.
ARG SPECFORGE_REPO=https://github.com/sgl-project/SpecForge.git
ARG SPECFORGE_REF=main
ARG SPECFORGE_CACHE_BUST=
RUN : "${SPECFORGE_CACHE_BUST}" \
 && git clone "${SPECFORGE_REPO}" /sgl-workspace/SpecForge \
 && cd /sgl-workspace/SpecForge \
 && case "${SPECFORGE_REF}" in \
      refs/*) git fetch origin "${SPECFORGE_REF}" && git checkout --detach FETCH_HEAD ;; \
      *) git checkout "${SPECFORGE_REF}" ;; \
    esac

WORKDIR /sgl-workspace/SpecForge

# Both SpecForge and the capture plugin are installed editable: `git pull` in
# the container, or a local checkout mounted over /sgl-workspace/SpecForge,
# updates both without a rebuild. The final check fails the build if the
# installs replaced the base image's CUDA Torch, either package is not editable,
# the capture plugin cannot find its SGLang APIs, or the cloned SpecForge pins a
# different SGLang revision than the one built above. Mooncake is checked via
# module spec and CLI entry point because importing it needs the driver's
# libcuda, absent during a build.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-build-isolation --prerelease=allow -e . \
      mooncake-transfer-engine-cuda13 \
 && uv pip install --no-deps --no-build-isolation -e ./plugins/sglang-spec-capture \
 && python -c "import importlib.metadata, importlib.util, os, pathlib, shutil, torch, specforge, specforge.cli, specforge_sglang_capture; \
from sglang.srt.model_executor.forward_observer import ForwardObserver; \
from sglang.srt.managers.deferred_output import ResponseCompletion; \
from specforge.checkpoint.formats.sglang import SGLANG_COMMIT; \
base_torch = (pathlib.Path(os.environ['VIRTUAL_ENV']) / '.base-torch-version').read_text(); \
assert torch.__version__ == base_torch, (torch.__version__, base_torch); \
assert SGLANG_COMMIT == '${SGLANG_COMMIT}', SGLANG_COMMIT; \
root = pathlib.Path('/sgl-workspace/SpecForge'); \
assert pathlib.Path(specforge.__file__).resolve().is_relative_to(root); \
assert pathlib.Path(specforge_sglang_capture.__file__).resolve().is_relative_to(root); \
assert any(ep.name == 'specforge_spec_capture' for ep in importlib.metadata.entry_points(group='sglang.srt.plugins')); \
assert importlib.util.find_spec('mooncake.store'); \
assert shutil.which('mooncake_master')"

CMD ["/bin/bash"]
