#!/usr/bin/env bash
# Manage dependency-keyed CI virtualenvs and zero-copy model cache symlinks.
#
# Subcommands:
#   dep-key  Print the deterministic dependency fingerprint for this checkout.
#   restore  Symlink ./cache and either reuse a ready keyed env or prepare staging.
#   commit   Atomically publish a staged env, link ./sf & ./sf-capture, and prune old envs.
set -euo pipefail

: "${SPECFORGE_CI_CACHE:?SPECFORGE_CI_CACHE must be set}"
: "${SGLANG_COMMIT:?SGLANG_COMMIT must be set}"
: "${FLASH_ATTN_VERSION:?FLASH_ATTN_VERSION must be set}"

TORCH_VERSION="${TORCH_VERSION:-2.14.1}"
MODEL_CACHE="${SPECFORGE_MODEL_CACHE:-/github/home/cache}"
MAX_KEPT_ENVS="${SPECFORGE_CI_MAX_ENVS:-2}"

compute_dep_key() {
    python3 - <<'PY'
import hashlib
import os
from pathlib import Path

h = hashlib.sha256()
for var in ("TORCH_VERSION", "SGLANG_COMMIT", "FLASH_ATTN_VERSION"):
    h.update(f"{var}={os.environ.get(var, '')}\n".encode())

paths = [
    Path("pyproject.toml"),
    Path(".github/workflows/scripts/ensure_flash_attention.sh"),
    Path(".github/workflows/scripts/ci_cache.sh"),
]
plugin_dir = Path("plugins/sglang-spec-capture")
if plugin_dir.is_dir():
    paths.extend(sorted(p for p in plugin_dir.rglob("*") if p.is_file()))

for path in paths:
    if path.is_file():
        h.update(f"FILE:{path.as_posix()}\n".encode())
        h.update(path.read_bytes())
        h.update(b"\n")

print(h.hexdigest()[:16])
PY
}

export_var() {
    local name=$1 value=$2
    if [ -n "${GITHUB_ENV:-}" ]; then
        printf '%s=%s\n' "$name" "$value" >> "$GITHUB_ENV"
    fi
}

list_ready_envs_newest_first() {
    local envs_root="$SPECFORGE_CI_CACHE/envs"
    [ -d "$envs_root" ] || return 0
    python3 - "$envs_root" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
ready = [p.parent for p in root.glob("*/.ready") if p.is_file()]
ready.sort(key=lambda d: (d / ".ready").stat().st_mtime, reverse=True)
for d in ready:
    print(d)
PY
}

seed_from_existing() {
    local staging=$1
    local newest_ready
    newest_ready=$(list_ready_envs_newest_first | head -1 || true)
    if [ -n "$newest_ready" ] && [ -d "$newest_ready/sf" ] && [ -d "$newest_ready/sf-capture" ]; then
        cp -a "$newest_ready/sf" "$staging/sf"
        cp -a "$newest_ready/sf-capture" "$staging/sf-capture"
        return 0
    fi
    # One-time migration from legacy unkeyed $SPECFORGE_CI_CACHE/{sf,sf-capture}.
    if [ -d "$SPECFORGE_CI_CACHE/sf" ] && [ -d "$SPECFORGE_CI_CACHE/sf-capture" ]; then
        cp -a "$SPECFORGE_CI_CACHE/sf" "$staging/sf"
        cp -a "$SPECFORGE_CI_CACHE/sf-capture" "$staging/sf-capture"
    fi
}

prune_old_envs() {
    local keep_dir=$1
    local envs_root="$SPECFORGE_CI_CACHE/envs"
    [ -d "$envs_root" ] || return 0

    # Remove any abandoned staging directories from crashed runs.
    find "$envs_root" -maxdepth 1 -type d -name '.staging.*' -exec rm -rf {} + 2>/dev/null || true

    # Keep the newest MAX_KEPT_ENVS ready environments (always preserving keep_dir).
    local kept=0
    while IFS= read -r dir; do
        [ -n "$dir" ] || continue
        kept=$((kept + 1))
        if [ "$dir" != "$keep_dir" ] && [ "$kept" -gt "$MAX_KEPT_ENVS" ]; then
            rm -rf "$dir"
        fi
    done < <(list_ready_envs_newest_first)
}

cmd_restore() {
    # Zero-copy symlink for model/dataset cache instead of copying multi-GB files in and out.
    local model_cache_parent
    model_cache_parent=$(dirname "$MODEL_CACHE")
    if [ -d "$model_cache_parent" ]; then
        mkdir -p "$MODEL_CACHE"
        rm -rf cache
        ln -s "$MODEL_CACHE" cache
    fi

    local key env_dir
    key=$(TORCH_VERSION="$TORCH_VERSION" compute_dep_key)
    env_dir="$SPECFORGE_CI_CACHE/envs/$key"

    if [ -f "$env_dir/.ready" ] && [ -d "$env_dir/sf" ] && [ -d "$env_dir/sf-capture" ]; then
        touch "$env_dir/.ready"
        rm -rf sf sf-capture
        ln -s "$env_dir/sf" sf
        ln -s "$env_dir/sf-capture" sf-capture
        export_var CI_ENV_HIT "1"
        export_var CI_ENV_DIR "$env_dir"
        export_var CI_VENV_ROOT "$env_dir"
        export_var CI_STAGING_DIR ""
        echo "[ci_cache] Reusing keyed environment: $env_dir"
    else
        mkdir -p "$SPECFORGE_CI_CACHE/envs"
        local staging
        staging=$(mktemp -d "$SPECFORGE_CI_CACHE/envs/.staging.XXXXXX")
        seed_from_existing "$staging"
        rm -rf sf sf-capture
        export_var CI_ENV_HIT "0"
        export_var CI_ENV_DIR "$env_dir"
        export_var CI_VENV_ROOT "$staging"
        export_var CI_STAGING_DIR "$staging"
        echo "[ci_cache] Cache miss for key $key; staging build in $staging"
    fi
}

cmd_commit() {
    if [ "${CI_ENV_HIT:-0}" = "1" ]; then
        echo "[ci_cache] Keyed environment unchanged; skipping snapshot copy."
        return 0
    fi

    : "${CI_ENV_DIR:?CI_ENV_DIR must be set}"
    : "${CI_STAGING_DIR:?CI_STAGING_DIR must be set}"

    if [ ! -d "$CI_STAGING_DIR/sf" ] || [ ! -d "$CI_STAGING_DIR/sf-capture" ]; then
        rm -rf "$CI_STAGING_DIR"
        echo "[ci_cache] Missing staged environments in $CI_STAGING_DIR" >&2
        return 1
    fi

    touch "$CI_STAGING_DIR/.ready"
    if [ -e "$CI_ENV_DIR" ]; then
        rm -rf "$CI_ENV_DIR"
    fi
    mv "$CI_STAGING_DIR" "$CI_ENV_DIR"
    rm -rf sf sf-capture
    ln -s "$CI_ENV_DIR/sf" sf
    ln -s "$CI_ENV_DIR/sf-capture" sf-capture
    export_var CI_VENV_ROOT "$CI_ENV_DIR"
    export_var CI_STAGING_DIR ""

    # Clean up legacy unkeyed cache directories once migrated.
    rm -rf "${SPECFORGE_CI_CACHE:?}/sf" "${SPECFORGE_CI_CACHE:?}/sf-capture"
    prune_old_envs "$CI_ENV_DIR"
    echo "[ci_cache] Published keyed environment: $CI_ENV_DIR"
}

case "${1:-}" in
    dep-key)
        TORCH_VERSION="$TORCH_VERSION" compute_dep_key
        ;;
    restore)
        cmd_restore
        ;;
    commit)
        cmd_commit
        ;;
    *)
        echo "Usage: $0 {dep-key|restore|commit}" >&2
        exit 1
        ;;
esac
