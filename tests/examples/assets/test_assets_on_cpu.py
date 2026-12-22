# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for examples.mirroropd.assets.{registry,manage}."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from examples.mirroropd import paths
from examples.mirroropd.assets import manage, registry
from verl.experimental.rollout_policy.identity import bind_policy, checkpoint_identity
from verl.experimental.rollout_policy.plan import RolloutPolicyConfig


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=manage.SCHEMA), path)


def make_tiny_model(folder: Path) -> None:
    """Save a real one-layer Qwen2 checkpoint and four-token fast tokenizer."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    folder.mkdir(parents=True, exist_ok=True)
    Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=4,
            hidden_size=4,
            intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=131072,
        )
    ).save_pretrained(folder)
    vocabulary = {"[UNK]": 0, "<eos>": 1, "1": 2, "+": 3}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="<eos>")
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    tokenizer.save_pretrained(folder)


@pytest.fixture
def model_layout(tmp_path: Path):
    revision = "a" * 40
    entry = {
        "id": f"org/teacher@{revision}",
        "aliases": ["teacher", f"model/old/{revision}"],
        "repo": "org/teacher",
        "revision": revision,
        "subfolder": None,
        "path": f"model/hub/org--teacher/{revision}",
    }
    manifest = tmp_path / "registry.json"
    manifest.write_text(json.dumps({"models": [entry]}), encoding="utf-8")
    root = tmp_path / "models with spaces"
    return root, manifest, entry


@pytest.fixture
def raw_math(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Supply tiny synthetic raw datasets with duplicate DAPO IDs and full AIME parts."""
    for name, count in (("DAPO", 2), ("MATH-500", 1), ("AMC23", 1)):
        monkeypatch.setitem(manage.DATASETS[name], "rows", count)
    raw = tmp_path / "raw"
    raw.mkdir()
    dapo_rows = [
        {
            "prompt": [{"role": "user", "content": manage.DAPO_PREFIX + "first" + manage.DAPO_SUFFIX}],
            "extra_info": {"index": 10},
            "reward_model": {"ground_truth": "37"},
        },
        {
            "prompt": [{"role": "user", "content": "discard repeated source ID"}],
            "extra_info": {"index": 10},
            "reward_model": {"ground_truth": "wrong"},
        },
        {
            "prompt": [{"role": "user", "content": "overlap-question"}],
            "extra_info": {"index": 11},
            "reward_model": {"ground_truth": "2"},
        },
    ]
    pq.write_table(pa.Table.from_pylist(dapo_rows), raw / "dapo-math-17k.parquet")
    (raw / "math500_test.jsonl").write_text(json.dumps({"problem": "overlap-question", "answer": "2"}) + "\n")
    pq.write_table(pa.Table.from_pylist([{"problem": "amc", "answer": 4}]), raw / "amc23.parquet")
    for part in ("I", "II"):
        (raw / f"aime2025-{part}.jsonl").write_text(
            "".join(json.dumps({"question": f"{part}-{index}", "answer": index}) + "\n" for index in range(15))
        )
    for name, spec in manage.AIME_FILES.items():
        filename, _, _, _, problem_key, answer_key, id_key = spec
        ids = (
            [f"2024-{part}-{i}" for part in ("I", "II") for i in range(1, 16)]
            if name == "AIME24"
            else list(range(1, 31))
        )
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        problem_key: f"{name} question {i}",
                        answer_key: i,
                        id_key: identifier,
                        "Solution": "must not leak",
                    }
                    for i, identifier in enumerate(ids)
                ]
            ),
            raw / filename,
        )
    return raw


def test_registry_delegates_roots_to_paths_and_supports_linked_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    shared_workspace = tmp_path / "shared-workspace"
    main_repo = shared_workspace / "MirrorOPD-verl"
    common_git = main_repo / ".git"
    worktree_git = common_git / "worktrees" / "wt-assets"
    worktree_git.mkdir(parents=True)
    (worktree_git / "commondir").write_text("../..", encoding="utf-8")
    linked_repo = tmp_path / "elsewhere" / "nested" / "wt-assets"
    linked_repo.mkdir(parents=True)
    (linked_repo / ".git").write_text(f"gitdir: {worktree_git}\n", encoding="utf-8")

    monkeypatch.delenv("MIRROROPD_WORKSPACE", raising=False)
    monkeypatch.delenv("MODEL_ROOT", raising=False)
    monkeypatch.setattr(paths, "REPO_ROOT", linked_repo)

    revision = "b" * 40
    manifest = tmp_path / "registry.json"
    manifest.write_text(
        json.dumps({"models": [{"id": f"org/m@{revision}", "aliases": ["m"], "path": f"model/hub/org--m/{revision}"}]}),
        encoding="utf-8",
    )
    assert registry.registered_model("m", registry_path=manifest) == shared_workspace / f"model/hub/org--m/{revision}"

    explicit_assets = tmp_path / "physical assets"
    monkeypatch.setenv("MIRROROPD_WORKSPACE", str(tmp_path / "override-workspace"))
    monkeypatch.setenv("MODEL_ROOT", str(explicit_assets))
    assert registry.registered_model("m", registry_path=manifest) == explicit_assets / f"hub/org--m/{revision}"


def test_hub_directory_validation_and_content_revisions(tmp_path: Path):
    root = tmp_path / "models with spaces"
    commit = "a" * 40
    content_rev = "content-" + "f" * 64
    assert (
        registry.hub_directory("org/model", commit, "step80", root=root) == root / "hub/org--model" / commit / "step80"
    )
    assert registry.hub_directory("org/model", content_rev, root=root) == root / "hub/org--model" / content_rev
    assert registry.hub_directory("org/model", commit, "step640", root=root) != registry.hub_directory(
        "org/model", commit, "step80", root=root
    )
    for bad_repo in ("../model", "org/../model", "org/..", "single", "a/b/c"):
        with pytest.raises(ValueError, match="organization/name"):
            registry.hub_directory(bad_repo, commit, root=root)
    for bad_rev in ("main", "A" * 40, "a" * 39, "content-" + "f" * 63):
        with pytest.raises(ValueError, match="immutable commit"):
            registry.hub_directory("org/model", bad_rev, root=root)
    for bad_sub in ("", ".", "../step80", "/abs", "a\\b"):
        with pytest.raises(ValueError, match="safe relative path"):
            registry.hub_directory("org/model", commit, bad_sub, root=root)


def test_available_model_prefers_canonical_and_warns_only_for_unpinned_flat(model_layout):
    root, manifest, entry = model_layout
    canonical = registry.registered_model("teacher", root=root, registry_path=manifest)
    assert registry.available_model("teacher", root=root, registry_path=manifest) == canonical
    assert not canonical.exists()

    flat = root / "teacher"
    flat.mkdir(parents=True)
    with pytest.warns(UserWarning, match="registered revision .* has not been verified"):
        assert registry.available_model("teacher", root=root, registry_path=manifest) == flat
    assert registry.registered_model("teacher", root=root, registry_path=manifest) == canonical
    assert registry.available_model(entry["id"], root=root, registry_path=manifest) == canonical
    assert registry.available_model(entry["aliases"][1], root=root, registry_path=manifest) == canonical
    assert not canonical.exists()


@pytest.mark.parametrize("canonical_kind", ["directory", "file", "broken-symlink"])
def test_existing_canonical_is_never_hidden_by_flat_fallback(model_layout, canonical_kind: str):
    root, manifest, _ = model_layout
    (root / "teacher").mkdir(parents=True)
    canonical = registry.registered_model("teacher", root=root, registry_path=manifest)
    canonical.parent.mkdir(parents=True)
    if canonical_kind == "directory":
        canonical.mkdir()
    elif canonical_kind == "file":
        canonical.write_text("invalid model directory", encoding="utf-8")
    else:
        canonical.symlink_to(root / "missing")
    assert registry.available_model("teacher", root=root, registry_path=manifest) == canonical


def test_subfolder_unlisted_basename_and_ambiguous_flat_fallback_rules(model_layout):
    root, manifest, entry = model_layout
    (root / "teacher").mkdir(parents=True)

    # Subfolder variants never fall back to the repository root.
    sub_entry = {**entry, "subfolder": "step80", "path": entry["path"] + "/step80"}
    manifest.write_text(json.dumps({"models": [sub_entry]}), encoding="utf-8")
    assert registry.available_model("teacher", root=root, registry_path=manifest) == registry.registered_model(
        "teacher", root=root, registry_path=manifest
    )

    # An alias whose repository basename is not in its aliases does not fall back.
    unlisted = {**entry, "aliases": ["short-alias"]}
    manifest.write_text(json.dumps({"models": [unlisted]}), encoding="utf-8")
    assert registry.available_model("short-alias", root=root, registry_path=manifest) == registry.registered_model(
        "short-alias", root=root, registry_path=manifest
    )

    # Ambiguous shared basename fails explicitly.
    second = {**entry, "id": "org/teacher@" + "c" * 40, "aliases": ["teacher", "other-teacher"]}
    manifest.write_text(json.dumps({"models": [entry, second]}), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        registry.available_model("other-teacher", root=root, registry_path=manifest)
    with pytest.raises(ValueError, match="exactly one"):
        registry.model_entry("nonexistent", registry_path=manifest)


def test_asset_name_resolves_registered_identity_and_ignores_legacy_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    work = tmp_path / "work"
    assets = tmp_path / "assets"
    monkeypatch.setenv("MIRROROPD_WORKSPACE", str(work))
    monkeypatch.setenv("MODEL_ROOT", str(assets))
    revision = "a" * 40
    relative = f"model/hub/org--teacher/{revision}/step80"
    manifest = tmp_path / "registry.json"
    manifest.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": f"org/teacher@{revision}/step80",
                        "aliases": ["step80"],
                        "repo": "org/teacher",
                        "revision": revision,
                        "subfolder": "step80",
                        "path": relative,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert (
        registry.asset_name(assets / f"hub/org--teacher/{revision}/step80", registry_path=manifest)
        == "teacher / step80"
    )
    assert registry.asset_name(work / relative, registry_path=manifest) == "teacher / step80"
    assert registry.asset_name(relative, registry_path=manifest) == "teacher / step80"
    assert registry.asset_name("/custom/weight-view", registry_path=manifest) == "weight-view"


def test_model_registry_parity_without_locations(tmp_path: Path):
    for removed in ("resolve_location", "require_current_location", "checkpoint_path", "production_checkpoints"):
        assert not hasattr(registry, removed)

    original = registry.registry()
    assert "locations" not in original
    for entry in original["models"]:
        assert "identity_evidence" not in entry
        assert "repo_correction_evidence" not in entry
        origin = entry.get("origin")
        if isinstance(origin, dict):
            assert "identity_evidence" not in origin
            assert "repo_correction_evidence" not in origin

    with_legacy_locations_path = tmp_path / "with_legacy_locations_registry.json"
    with_legacy_locations_path.write_text(
        json.dumps(
            {
                "schema_version": original.get("schema_version", 1),
                "models": original["models"],
                "locations": {"/legacy/model/old": "/legacy/model/new"},
            }
        ),
        encoding="utf-8",
    )

    root = tmp_path / "model-root"
    for alias in (
        "DeepSeek-R1-Distill-Qwen-1.5B",
        "deepseek-math-7b-base",
        "Qwen3-Base-AbsorptionProtocol",
        "step80",
    ):
        assert registry.registered_model(alias, root=root) == registry.registered_model(
            alias, root=root, registry_path=with_legacy_locations_path
        )
        assert registry.available_model(alias, root=root) == registry.available_model(
            alias, root=root, registry_path=with_legacy_locations_path
        )
        canonical = registry.registered_model(alias, root=root)
        assert registry.asset_name(canonical) == registry.asset_name(
            canonical, registry_path=with_legacy_locations_path
        )
    assert manage.selected_models(["all"]) == manage.selected_models(["all"], registry_path=with_legacy_locations_path)


def test_rollout_model_path_contract_and_bind_policy_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"synthetic manifest fixture")

    revision = "a" * 40
    entry = {
        "id": f"org/model@{revision}",
        "aliases": ["model"],
        "repo": "org/model",
        "revision": revision,
        "subfolder": None,
        "path": f"model/hub/org--model/{revision}",
    }
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("MIRROROPD_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(registry, "registry", lambda **kwargs: {"models": [entry]})

    cwd = tmp_path / "checkout"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {"model": {"path": str(model_dir)}, "rollout": {"top_p": 0.9}},
            "distillation": {"teacher_models": {}},
            "rollout_model_resolver": "examples.mirroropd.assets.registry.rollout_model_path",
        }
    )

    explicit_policy = RolloutPolicyConfig.parse({"model": {"kind": "checkpoint", "ref": str(model_dir)}})
    bindings, state = bind_policy(config, explicit_policy)
    assert bindings["model"].path == str(model_dir.resolve())
    assert state["semantics"]["bindings"]["model"]["sha256"] == checkpoint_identity(model_dir)

    alias_policy = RolloutPolicyConfig.parse({"model": {"kind": "checkpoint", "ref": "model"}})
    with pytest.warns(UserWarning, match="unversioned model directory"):
        alias_bindings, alias_state = bind_policy(config, alias_policy)
    assert alias_bindings["model"].path == str(model_dir.resolve())
    assert alias_state["semantics"]["bindings"]["model"]["sha256"] == checkpoint_identity(model_dir)

    for missing in (str(tmp_path / "missing"), "./missing", "~/definitely-missing-mirroropd-model"):
        with pytest.raises(FileNotFoundError, match="Local model directory does not exist"):
            registry.rollout_model_path(missing)

    with pytest.raises(ValueError, match="Rollout requires a local checkpoint directory"):
        registry.rollout_model_path(entry["id"])


def test_registry_cli_separates_local_loading_from_canonical_storage(tmp_path: Path):
    name = "Qwen3-1.7B-Base"
    flat = tmp_path / name
    flat.mkdir()
    command = [
        sys.executable,
        "-S",
        "-m",
        "examples.mirroropd.assets.registry",
        "--alias",
        name,
        "--model-root",
        str(tmp_path),
    ]
    local = subprocess.run(command, capture_output=True, text=True, check=True)
    canonical = subprocess.run([*command, "--canonical"], capture_output=True, text=True, check=True)
    assert local.stdout.strip() == str(flat)
    assert "has not been verified" in local.stderr
    assert canonical.stdout.strip() == str(registry.registered_model(name, root=tmp_path))
    assert not canonical.stderr


def test_manage_check_model_strict_safetensors_and_json_validation(tmp_path: Path):
    folder = tmp_path / "Qwen3-8B"
    make_tiny_model(folder)
    assert manage.check_model(folder, "Qwen3-8B")["weight_bytes"] > 0

    # Invalid JSON in required metadata files must fail.
    for meta in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        bad = tmp_path / f"bad-{meta}"
        make_tiny_model(bad)
        (bad / meta).write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ValueError):
            manage.check_model(bad, "bad")

    # Empty required file or empty shard must fail.
    empty_weight = tmp_path / "empty-weight"
    make_tiny_model(empty_weight)
    (empty_weight / "model.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        manage.check_model(empty_weight, "empty-weight")

    # Sharded layout: valid, missing shard, empty shard, empty weight_map, path traversal, absolute path.
    sharded = tmp_path / "sharded"
    make_tiny_model(sharded)
    (sharded / "model.safetensors").unlink()
    index = sharded / "model.safetensors.index.json"
    index.write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    (sharded / "model-00001-of-00002.safetensors").write_bytes(b"first")
    with pytest.raises(FileNotFoundError, match="model-00002"):
        manage.check_model(sharded, "sharded")
    (sharded / "model-00002-of-00002.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="model-00002"):
        manage.check_model(sharded, "sharded")
    (sharded / "model-00002-of-00002.safetensors").write_bytes(b"second")
    assert manage.check_model(sharded, "sharded")["weight_bytes"] == 11

    index.write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Empty weight map"):
        manage.check_model(sharded, "sharded")

    for malicious in (
        "../escape.safetensors",
        "sub/../../escape.safetensors",
        "/tmp/abs.safetensors",
        "a\\b.safetensors",
    ):
        index.write_text(json.dumps({"weight_map": {"w": malicious}}), encoding="utf-8")
        with pytest.raises(ValueError, match="inside the model directory"):
            manage.check_model(sharded, "sharded")


def test_manage_prepare_data_rebuild_import_check_and_overlap(
    raw_math: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_root = tmp_path / "data"
    manage.main(["prepare-data", "--raw-dir", str(raw_math), "--data-root", str(data_root)])
    manifest = json.loads((data_root / "math_manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "rebuild"
    assert manifest["data"]["DAPO"]["rows"] == 2
    assert manifest["data"]["AIME25"]["rows"] == 30
    assert "dapo-math-17k.parquet" in manifest["raw"]
    assert "aime2024.parquet" in manifest["raw"]

    # Overwrite protection when target already exists.
    with pytest.raises(FileExistsError):
        manage.main(["prepare-data", "--raw-dir", str(raw_math), "--data-root", str(data_root)])

    # Import prepared datasets into a second root via --source-root.
    imported_root = tmp_path / "imported"
    manage.main(["prepare-data", "--source-root", str(data_root), "--data-root", str(imported_root)])
    imported_manifest = json.loads((imported_root / "math_manifest.json").read_text(encoding="utf-8"))
    assert imported_manifest["mode"] == "import"
    assert imported_manifest["source_root"] == str(data_root.resolve())
    assert imported_manifest["raw"] == {}

    # Check data-only and verify overlap + missing tzdata fallback.
    def missing_zoneinfo(key: str):
        raise ZoneInfoNotFoundError(key)

    monkeypatch.setattr(manage, "ZoneInfo", missing_zoneinfo)
    manage.main(["check", "--data-only", "--data-root", str(imported_root)])
    report = json.loads((imported_root / "asset_check.json").read_text(encoding="utf-8"))
    assert report["checked_at"].endswith("+08:00")
    assert report["models"] == {}
    assert report["data"]["DAPO"]["rows"] == 2
    assert report["exact_train_validation_overlap"]["MATH-500"] == 1
    assert report["exact_train_validation_overlap"]["AMC23"] == 0

    # Bad rebuild must never clobber existing output.
    dapo_path = data_root / manage.DATASETS["DAPO"]["path"]
    previous = dapo_path.read_bytes()
    monkeypatch.setitem(manage.DATASETS["DAPO"], "rows", 3)
    with pytest.raises(ValueError, match="expected 3"):
        manage.main(["prepare-data", "--raw-dir", str(raw_math), "--data-root", str(data_root), "--overwrite"])
    assert dapo_path.read_bytes() == previous


@pytest.mark.parametrize("invalid", ["source", "answer", "role", "index", "columns", "type"])
def test_manage_check_data_rejects_invalid_rows_and_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
):
    monkeypatch.setitem(manage.DATASETS["DAPO"], "rows", 2)
    rows = [manage.make_row("question", "1", "DAPO", index) for index in range(2)]
    if invalid == "source":
        rows[0]["data_source"] = "dapo-typo"
    elif invalid == "answer":
        rows[0]["reward_model"]["ground_truth"] = "  "
    elif invalid == "role":
        rows[0]["prompt"][0]["role"] = "assistant"
    elif invalid == "index":
        rows[1]["extra_info"]["index"] = rows[0]["extra_info"]["index"]
    path = tmp_path / "invalid.parquet"
    write_rows(path, rows)
    if invalid == "columns":
        pq.write_table(pq.read_table(path).drop(["ability"]), path)
    elif invalid == "type":
        table = pq.read_table(path)
        bad_table = table.set_column(
            table.schema.get_field_index("ability"),
            "ability",
            pa.array([1, 2], type=pa.int64()),
        )
        pq.write_table(bad_table, path)
    with pytest.raises(ValueError):
        manage.check_data(path, "DAPO")


def test_manage_check_duplicates_and_token_lengths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from transformers import AutoTokenizer

    model_dir = tmp_path / "tiny"
    make_tiny_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    monkeypatch.setitem(manage.DATASETS["DAPO"], "rows", 2)
    path = tmp_path / "train.parquet"
    write_rows(path, [manage.make_row("1 + 1", "2", "DAPO", index) for index in range(2)])
    report, counts = manage.check_data(path, "DAPO", tokenizer=tokenizer, max_prompt_length=2)
    assert report["rows"] == 2
    assert report["duplicate_prompt_rows"] == 1
    assert counts["1 + 1"] == 2
    assert report["max_prompt_tokens"] == 3
    assert report["overlong_prompts"] == 2


def test_manage_canonical_type_and_raw_aime_guards(raw_math: Path):
    left = pa.struct([("b", pa.large_string()), ("a", pa.large_list(pa.large_string()))])
    right = pa.struct([("a", pa.list_(pa.string())), ("b", pa.string())])
    assert manage.canonical_type(left) == manage.canonical_type(right)

    for bad_answer in (None, float("nan")):
        with pytest.raises(ValueError, match="missing or nonfinite answer"):
            manage.make_row("question", bad_answer, "DAPO", 0)

    built = dict(manage.build_rows(raw_math, ["AIME24", "AIME26"]))
    assert set(built) == {"AIME24", "AIME26"}
    for name, items in built.items():
        assert len(items) == 30
        assert all("must not leak" not in row["prompt"][0]["content"] for row in items)
        assert all(row["data_source"] == name for row in items)

    aime26_path = raw_math / "aime2026.parquet"
    rows = pq.read_table(aime26_path).to_pylist()
    rows[0]["answer"] = 1000
    pq.write_table(pa.Table.from_pylist(rows), aime26_path)
    with pytest.raises(ValueError, match="invalid AIME integer answer"):
        list(manage.build_rows(raw_math, ["AIME26"]))


def test_manage_prepare_models_and_check_for_any_registered_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Pick a model outside the old hardcoded 22-model subset (deepseek-math-7b-base) plus a sharded model.
    chosen = ("deepseek-math-7b-base", "Qwen3-0.6B")
    source = tmp_path / "source"
    destination = tmp_path / "dest"

    first_src = registry.registered_model(chosen[0], root=source)
    make_tiny_model(first_src)
    (first_src / "generation_config.json").unlink()
    shared_weights = tmp_path / "shared.safetensors"
    (first_src / "model.safetensors").rename(shared_weights)
    (first_src / "model.safetensors").symlink_to(shared_weights)

    second_src = registry.registered_model(chosen[1], root=source)
    make_tiny_model(second_src)
    (second_src / "model.safetensors").rename(second_src / "model-00001-of-00001.safetensors")
    (second_src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )

    manage.main(
        [
            "prepare-models",
            "--source-root",
            str(source),
            "--model-root",
            str(destination),
            "--models",
            *chosen,
        ]
    )
    first_dst = registry.registered_model(chosen[0], root=destination)
    second_dst = registry.registered_model(chosen[1], root=destination)
    assert (first_dst / "model.safetensors").is_file()
    assert not (first_dst / "model.safetensors").is_symlink()
    assert not (first_dst / "generation_config.json").exists()
    assert (second_dst / "model.safetensors.index.json").is_file()
    assert (second_dst / "model-00001-of-00001.safetensors").is_file()
    assert not (destination / "model_manifest.json").exists()

    # Idempotent rerun validates existing models without recopying.
    manage.main(
        [
            "prepare-models",
            "--source-root",
            str(source),
            "--model-root",
            str(destination),
            "--models",
            *chosen,
        ]
    )

    # Check command works on non-legacy registered models with full tokenizer load.
    monkeypatch.setattr(manage, "DATASETS", {})
    report_file = tmp_path / "check_report.json"
    manage.main(
        [
            "check",
            "--model-root",
            str(destination),
            "--models",
            *chosen,
            "--report",
            str(report_file),
        ]
    )
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["models"][chosen[0]]["path"] == str(first_dst.resolve())
    assert report["models"][chosen[1]]["path"] == str(second_dst.resolve())


def test_manage_prepare_models_all_and_content_revision_download_guard(tmp_path: Path):
    rev_a = "1" * 40
    rev_b = "content-" + "2" * 64
    custom_registry = tmp_path / "custom_registry.json"
    custom_registry.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": f"org/alpha@{rev_a}",
                        "repo": "org/alpha",
                        "revision": rev_a,
                        "subfolder": None,
                        "aliases": ["alpha"],
                        "path": f"model/hub/org--alpha/{rev_a}",
                    },
                    {
                        "id": f"MirrorOPD/beta@{rev_b}",
                        "repo": "MirrorOPD/beta",
                        "revision": rev_b,
                        "subfolder": None,
                        "aliases": ["beta"],
                        "path": f"model/hub/MirrorOPD--beta/{rev_b}",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    source = tmp_path / "src"
    dest = tmp_path / "dst"
    for alias in ("alpha", "beta"):
        make_tiny_model(registry.registered_model(alias, root=source, registry_path=custom_registry))

    manage.main(
        [
            "prepare-models",
            "--registry",
            str(custom_registry),
            "--source-root",
            str(source),
            "--model-root",
            str(dest),
            "--models",
            "all",
        ]
    )
    for alias in ("alpha", "beta"):
        assert (
            registry.registered_model(alias, root=dest, registry_path=custom_registry) / "model.safetensors"
        ).is_file()

    with pytest.raises(ValueError, match="local content revision"):
        manage.main(
            [
                "prepare-models",
                "--registry",
                str(custom_registry),
                "--download",
                "--model-root",
                str(tmp_path / "dl-dst"),
                "--models",
                "beta",
            ]
        )

    # Atomic staging: failure on a later model must leave earlier targets untouched.
    partial_source = tmp_path / "partial-src"
    partial_dest = tmp_path / "partial-dst"
    make_tiny_model(registry.registered_model("alpha", root=partial_source, registry_path=custom_registry))
    with pytest.raises(FileNotFoundError):
        manage.main(
            [
                "prepare-models",
                "--registry",
                str(custom_registry),
                "--source-root",
                str(partial_source),
                "--model-root",
                str(partial_dest),
                "--models",
                "all",
            ]
        )
    assert not registry.registered_model("alpha", root=partial_dest, registry_path=custom_registry).exists()


def test_registry_cache_and_manage_hardlink_readonly_and_download_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. registry() caches JSON parse by stat metadata, returns isolated copies, and invalidates on modification.
    reg_file = tmp_path / "cached_registry.json"
    reg_file.write_text(json.dumps({"models": [{"id": "a"}]}), encoding="utf-8")
    parse_calls = 0
    real_loads = registry.json.loads

    def counting_loads(text: str):
        nonlocal parse_calls
        parse_calls += 1
        return real_loads(text)

    monkeypatch.setattr(registry.json, "loads", counting_loads)
    first = registry.registry(path=reg_file)
    second = registry.registry(path=reg_file)
    assert first == second and first is not second
    assert parse_calls == 1
    # Mutating a returned dict must NOT poison subsequent cached calls!
    first["models"].clear()
    assert len(registry.registry(path=reg_file)["models"]) == 1
    assert parse_calls == 1
    reg_file.write_text(json.dumps({"models": [{"id": "a"}, {"id": "b"}]}), encoding="utf-8")
    third = registry.registry(path=reg_file)
    assert len(third["models"]) == 2 and parse_calls == 2
    monkeypatch.setattr(registry.json, "loads", real_loads)

    # 2. model_registry.json historical source provenance is commit-prefixed (ff7b2ecd0:).
    live_reg = registry.registry()
    absorption = next(m for m in live_reg["models"] if "Qwen3-Base-AbsorptionProtocol" in m.get("aliases", ()))
    assert absorption["origin"]["sources"] == ["ff7b2ecd0:examples/mirroropd/assets/stage_protocols.py"]

    # 3. prepare_models(source_root=...) hardlinks weights WITHOUT mutating source_root file permissions!
    src_root = tmp_path / "src_models"
    dst_root = tmp_path / "dst_models"
    src_model = registry.registered_model("Qwen3-0.6B", root=src_root)
    make_tiny_model(src_model)
    manage.prepare_models(model_root=dst_root, models=["Qwen3-0.6B"], source_root=src_root)
    dst_model = registry.registered_model("Qwen3-0.6B", root=dst_root)
    assert (dst_model / "model.safetensors").stat().st_ino == (src_model / "model.safetensors").stat().st_ino
    assert ((src_model / "model.safetensors").stat().st_mode & 0o200) != 0
    assert (dst_model.stat().st_mode & 0o200) != 0

    # 3b. prepare_models(download=True) marks owned files read-only (0o444) while keeping directory writable (0o755).
    dl_root = tmp_path / "dl_models"
    fake_hub = type(sys)("huggingface_hub")

    def fake_snapshot_download(*, repo_id, revision, local_dir, allow_patterns):
        make_tiny_model(Path(local_dir))
        return str(local_dir)

    fake_hub.snapshot_download = fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    manage.prepare_models(model_root=dl_root, models=["Qwen3-0.6B"], download=True)
    dl_model = registry.registered_model("Qwen3-0.6B", root=dl_root)
    assert (dl_model.stat().st_mode & 0o200) != 0
    assert ((dl_model / "model.safetensors").stat().st_mode & 0o222) == 0
    paths.make_writable_tree(dl_model)

    # 4. _download_atomic passes timeout to urlopen and cleans up unique .part file on error.
    seen_timeouts: list[float] = []

    def failing_urlopen(url: str, *, timeout: float):
        seen_timeouts.append(timeout)
        raise OSError("simulated timeout")

    monkeypatch.setattr(manage.urllib.request, "urlopen", failing_urlopen)
    dl_dir = tmp_path / "dl"
    dl_dir.mkdir()
    with pytest.raises(OSError, match="simulated timeout"):
        manage._download_atomic("https://example.invalid/file.parquet", dl_dir / "file.parquet", timeout=15.0)
    assert seen_timeouts == [15.0]
    assert list(dl_dir.iterdir()) == []
