# syntax=docker/dockerfile:1
FROM lmsysorg/sglang:v0.5.18-cu130

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl git sudo tmux vim zsh && \
    rm -rf /var/lib/apt/lists/*

# Install uv somewhere the development user can execute it.
RUN curl --proto '=https' --tlsv1.2 -sSf https://astral.sh/uv/install.sh -o /tmp/install-uv.sh && \
    UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh /tmp/install-uv.sh && \
    rm /tmp/install-uv.sh

# Create non-root user with specified UID and GID
# NOTE: Replace with your own UID and GID. This is a workaround from https://github.com/microsoft/vscode-remote-release/issues/49#issuecomment-489060908.
ARG HOST_UID=1003
ARG HOST_GID=1003
RUN groupadd -g "$HOST_GID" devuser && \
    useradd -m -u "$HOST_UID" -g "$HOST_GID" -s /bin/zsh devuser

# Give devuser sudo access
RUN echo "devuser ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/devuser && \
    chmod 0440 /etc/sudoers.d/devuser

# Use a minimal shell configuration, without inherited SGLang activation.
RUN <<'SH'
set -eu
cat > /home/devuser/.zshenv <<'EOF'
export VIRTUAL_ENV=/opt/specforge-venv
export PATH="$VIRTUAL_ENV/bin:/home/devuser/.cargo/bin:$PATH"
EOF
cat > /home/devuser/.zshrc <<'EOF'
# Restore the project interpreter after any system-wide shell startup files.
source ~/.zshenv
autoload -Uz compinit
compinit
PROMPT='%n@%m:%~%# '
EOF
chown -R devuser:devuser /home/devuser
SH

# Set workspace directory and ownership
WORKDIR /sgl-workspace/specforge
RUN mkdir -p /opt/specforge-venv && \
    chown devuser:devuser /sgl-workspace/specforge /opt/specforge-venv

ENV HOME=/home/devuser
ENV VIRTUAL_ENV=/opt/specforge-venv
ENV PATH="/opt/specforge-venv/bin:/home/devuser/.cargo/bin:${PATH}"

# Switch to devuser
USER devuser

# The pinned SGLang revision requires Rust 1.92.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/install-rust.sh && \
    sh /tmp/install-rust.sh -y --profile minimal --default-toolchain 1.92 --no-modify-path && \
    rm /tmp/install-rust.sh

# Override these with --build-arg to move to another Torch build or SGLang
# revision. SGLANG_REV matches docs/sections/get_started/installation.md.
ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130
ARG SGLANG_REV=c19e9c7d19a873498c4fee1d789596c1a2b6e6f0

# Keep the isolated environment outside the workspace bind mount.
RUN uv venv --seed -p 3.11 "$VIRTUAL_ENV" && \
    uv pip install --python "$VIRTUAL_ENV/bin/python" \
        wheel setuptools setuptools-rust setuptools-scm psutil packaging ninja && \
    uv pip install --python "$VIRTUAL_ENV/bin/python" \
        "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX_URL"

# Only dependency metadata invalidates this expensive layer. Register the
# mounted source and capture plugin in postCreateCommand, not in the image.
COPY pyproject.toml /tmp/specforge-build/pyproject.toml
RUN /opt/specforge-venv/bin/python - <<'PY'
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from importlib.metadata import version

with open("/tmp/specforge-build/pyproject.toml", "rb") as metadata:
    project = tomllib.load(metadata)["project"]

# Torch already came from TORCH_INDEX_URL. Drop it from the project
# requirements and pin the installed build (local tag included, e.g.
# +cu130) so this install cannot swap in the default PyPI wheel.
installed_torch = version("torch")
dependencies = [
    requirement
    for requirement in project["dependencies"]
    if re.split(r"[\s<>=!~;\[(@]", requirement, maxsplit=1)[0].lower() != "torch"
]
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as constraints:
    constraints.write(f"torch=={installed_torch}\n")

subprocess.run(
    [
        "uv", "pip", "install", "--python", sys.executable,
        "--no-build-isolation", "--prerelease=allow",
        "--constraint", constraints.name,
        *dependencies,
        *project["optional-dependencies"]["dev"],
        "sglang @ git+https://github.com/sgl-project/sglang.git"
        f"@{os.environ['SGLANG_REV']}#subdirectory=python",
        "mooncake-transfer-engine-cuda13",
    ],
    check=True,
)
os.unlink(constraints.name)

if version("torch") != installed_torch:
    sys.exit(f"torch changed from {installed_torch} to {version('torch')}")
PY
