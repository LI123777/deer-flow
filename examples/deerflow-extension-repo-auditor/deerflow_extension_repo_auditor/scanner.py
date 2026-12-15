"""Static AST repository scanner that builds dependency-ordered multi-agent audit shards."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_IGNORED_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache", ".mypy_cache", "dist", "build"})


@dataclass(frozen=True, slots=True)
class ModuleShard:
    """One auditable module shard with dependency edges and matching pytest targets."""

    shard_id: str
    files: tuple[str, ...]
    depends_on: tuple[str, ...]
    test_files: tuple[str, ...]
    pytest_command: str | None
    recommended_explorer_tier: str
    recommended_fixer_tier: str


def _safe_resolve_under_root(root_dir: Path, subpath: str | None) -> Path:
    root = root_dir.resolve()
    if not subpath or subpath in {".", "./"}:
        return root
    candidate_raw = Path(subpath)
    if candidate_raw.is_absolute():
        raise ValueError("subpath must be relative to the configured workspace root")
    candidate = (root / candidate_raw).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("subpath escapes the configured workspace root")
    if not candidate.exists():
        raise FileNotFoundError(f"Target subpath does not exist: {subpath}")
    return candidate


def _iter_python_files(base: Path, *, root: Path, max_files: int) -> list[Path]:
    found: list[Path] = []
    for path in sorted(base.rglob("*.py")):
        if len(found) >= max_files:
            break
        if path.is_symlink():
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(root):
                    continue
            except OSError:
                continue
        rel_parts = path.relative_to(base).parts
        if any(part in _IGNORED_DIRS for part in rel_parts):
            continue
        found.append(path)
    return found


def _extract_imported_modules(py_file: Path) -> set[str]:
    try:
        source = py_file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(py_file))
    except (OSError, SyntaxError):
        return set()
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name:
                    imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    return imported


def _shard_name_for_source(rel: Path) -> str:
    parts = rel.parts
    if len(parts) >= 2:
        # e.g. pkg/auth/service.py -> pkg.auth, or src/billing.py -> billing
        if parts[0] in {"src", "app", "pkg", "lib"} and len(parts) >= 3:
            return f"{parts[1]}"
        if parts[0] in {"src", "app", "pkg", "lib"} and len(parts) == 2:
            return rel.stem
        return parts[0]
    return rel.stem


def _is_test_file(rel: Path) -> bool:
    parts = rel.parts
    if any(p in {"tests", "test"} for p in parts[:-1]):
        return True
    name = rel.name
    return name.startswith("test_") or name.endswith("_test.py")


def _topological_layers(deps: dict[str, set[str]]) -> list[list[str]]:
    """Group shards into parallelizable DAG layers (cycles broken deterministically)."""
    remaining = {k: set(v) for k, v in deps.items()}
    layers: list[list[str]] = []
    while remaining:
        ready = sorted(k for k, need in remaining.items() if not need)
        if not ready:
            # Cycle fallback: pick lexicographically first node with fewest unmet deps.
            ready = [min(remaining, key=lambda k: (len(remaining[k]), k))]
        layers.append(ready)
        for node in ready:
            remaining.pop(node, None)
        for need in remaining.values():
            need.difference_update(ready)
    return layers


def scan_repository_dag(
    root_dir: str | Path,
    *,
    subpath: str | None = None,
    max_files: int = 200,
    explorer_model_tier: str = "fast",
    fixer_model_tier: str = "strong",
) -> dict[str, Any]:
    """Scan a workspace directory into dependency-ordered multi-agent audit shards."""
    root = Path(root_dir).resolve()
    target = _safe_resolve_under_root(root, subpath)
    py_files = _iter_python_files(target, root=root, max_files=max(1, min(max_files, 1000)))

    source_shards: dict[str, list[Path]] = defaultdict(list)
    test_files: list[Path] = []
    module_to_shard: dict[str, str] = {}

    for py_file in py_files:
        rel = py_file.relative_to(target)
        if _is_test_file(rel):
            test_files.append(py_file)
            continue
        shard = _shard_name_for_source(rel)
        source_shards[shard].append(py_file)
        # Register dotted module stems so imports resolve back to shards.
        no_suffix = rel.with_suffix("")
        dotted = ".".join(p for p in no_suffix.parts if p != "__init__")
        if dotted:
            module_to_shard[dotted] = shard
        module_to_shard[rel.stem] = shard
        module_to_shard[shard] = shard

    # Compute shard-level dependencies & fan-in count to surface shared hot files.
    shard_deps: dict[str, set[str]] = {s: set() for s in source_shards}
    imported_by_shards: dict[str, set[str]] = defaultdict(set)
    for shard, files in source_shards.items():
        for py_file in files:
            for mod in _extract_imported_modules(py_file):
                matched_shard = None
                for candidate_mod in (mod, mod.split(".")[0], mod.split(".")[-1]):
                    if candidate_mod in module_to_shard:
                        matched_shard = module_to_shard[candidate_mod]
                        break
                if matched_shard and matched_shard != shard:
                    shard_deps[shard].add(matched_shard)
                    imported_by_shards[matched_shard].add(shard)

    # Match tests to shards via import analysis or filename stem match.
    shard_tests: dict[str, list[str]] = {s: [] for s in source_shards}
    for tf in test_files:
        rel_test = tf.relative_to(target).as_posix()
        imports = _extract_imported_modules(tf)
        matched: set[str] = set()
        for mod in imports:
            for part in (mod, mod.split(".")[0], mod.split(".")[-1]):
                if part in module_to_shard:
                    matched.add(module_to_shard[part])
        if not matched:
            for shard in source_shards:
                if shard.lower() in tf.stem.lower():
                    matched.add(shard)
        for shard in sorted(matched):
            shard_tests[shard].append(rel_test)

    layers = _topological_layers(shard_deps)
    shared_hot_shards = sorted(s for s, callers in imported_by_shards.items() if len(callers) >= 2)
    shared_hot_files = sorted(f.relative_to(target).as_posix() for s in shared_hot_shards for f in source_shards.get(s, ()))

    shards_out: list[dict[str, Any]] = []
    for layer_idx, layer_nodes in enumerate(layers):
        for shard in layer_nodes:
            rel_files = sorted(f.relative_to(target).as_posix() for f in source_shards[shard])
            rel_tests = sorted(dict.fromkeys(shard_tests[shard]))
            pytest_cmd = f"pytest {' '.join(rel_tests)} -q" if rel_tests else None
            shards_out.append(
                {
                    "shard_id": shard,
                    "layer": layer_idx,
                    "files": rel_files,
                    "depends_on": sorted(shard_deps[shard]),
                    "test_files": rel_tests,
                    "pytest_command": pytest_cmd,
                    "recommended_explorer_tier": explorer_model_tier,
                    "recommended_fixer_tier": fixer_model_tier,
                }
            )

    return {
        "target_path": target.relative_to(root).as_posix() if target != root else ".",
        "total_python_files": len(py_files),
        "source_shard_count": len(shards_out),
        "test_file_count": len(test_files),
        "dag_layers": layers,
        "shared_hot_shards": shared_hot_shards,
        "shared_hot_files": shared_hot_files,
        "shards": shards_out,
    }
