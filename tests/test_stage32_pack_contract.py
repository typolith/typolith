"""Tests for Stage 3.2 unified `.typolith-pack` contract and shared resource checks."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from typolith.cli import main as cli_main
from typolith.storage import pack_contract as pc
from typolith.storage import packs

REAL_ASSETS_MODELS = (
    Path(__file__).resolve().parents[1] / "src" / "typolith" / "assets" / "models"
)
ONNX_BYTES = b"\x08\x07onnx-bytes" * 50
SHARED_FILENAMES = (
    ("layout_model", "layout-v3", "typolith_layout_v3.onnx", "3.0"),
    ("restore_model", "restore-v2", "typolith_restore_v2.onnx", "2.0"),
    ("style_model", "style-v2", "typolith_style_v2.onnx", "2.0"),
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_demo_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    model = tmp_path / "demo.onnx"
    model.write_bytes(ONNX_BYTES)
    meta = tmp_path / "demo.typolith-model.json"
    meta.write_text(
        json.dumps({"script_profile": "latn", "languages": ["en"]}),
        encoding="utf-8",
    )
    lm = tmp_path / "demo.charlm.json.gz"
    lm.write_bytes(gzip.compress(b'{"ngrams": {}}'))
    return model, meta, lm


def _layout_ref() -> dict:
    return pc.build_shared_resource_ref(
        "layout_model",
        "layout-v3",
        "typolith_layout_v3.onnx",
        version="3.0",
        path=REAL_ASSETS_MODELS / "typolith_layout_v3.onnx",
    )


def _shared_refs() -> list[dict]:
    refs = []
    for role, asset_id, filename, version in SHARED_FILENAMES:
        refs.append(
            pc.build_shared_resource_ref(
                role,
                asset_id,
                filename,
                version=version,
                path=REAL_ASSETS_MODELS / filename,
            )
        )
    return refs


def _contract(
    model: Path,
    meta: Path,
    lm: Path,
    *,
    shared_resources: list[dict] | None = None,
) -> dict:
    file_hashes = {
        "models/demo.onnx": _sha(model.read_bytes()),
        "models/demo.typolith-model.json": _sha(meta.read_bytes()),
        "models/demo.charlm.json.gz": _sha(lm.read_bytes()),
    }
    components = {name: {"rev": 1} for name in pc.CONTRACT_COMPONENTS}
    for name in ("weights", "language_model", "calibrator"):
        components[name]["file_hashes"] = dict(file_hashes)
    return pc.build_pack_contract(
        components=components,
        shared_resources=shared_resources or [],
    )


def _build_pack(
    out: Path,
    *,
    model: Path,
    meta: Path,
    lm: Path,
    contract: dict | None = None,
    pack_id: str = "demo",
) -> dict:
    return packs.create_pack(
        out,
        pack_id=pack_id,
        name="Demo",
        version="1.0.0",
        ocr_model=model,
        ocr_meta=meta,
        charlm=lm,
        contract=contract,
    )


def _read_manifest(pack_path: Path) -> dict:
    with zipfile.ZipFile(pack_path, "r") as zf:
        return json.loads(zf.read("pack.json").decode("utf-8"))


def _rewrite_manifest(pack_path: Path, mutate) -> None:
    with zipfile.ZipFile(pack_path, "r") as zf:
        entries = {info.filename: zf.read(info) for info in zf.infolist()}
    manifest = json.loads(entries["pack.json"].decode("utf-8"))
    mutate(manifest)
    entries["pack.json"] = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    with zipfile.ZipFile(pack_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)


def _parse_json_output(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        assert start >= 0 and end > start, text
        return json.loads(text[start : end + 1])


def _planner_base(shared_resources: list[dict] | None = None) -> dict:
    components = {name: {"rev": 1} for name in pc.CONTRACT_COMPONENTS}
    return pc.build_pack_contract(
        components=components,
        shared_resources=shared_resources or [],
    )


def _change_component(base: dict, name: str, rev: int = 2) -> dict:
    components = copy.deepcopy(base["components"])
    components[name] = {"rev": rev}
    return pc.build_pack_contract(
        components=components,
        shared_resources=base["shared_resources"],
    )


def test_contract_round_trip_in_pack(tmp_path: Path) -> None:
    model, meta, lm = _write_demo_files(tmp_path)
    contract = _contract(model, meta, lm, shared_resources=[_layout_ref()])
    out = tmp_path / "demo.typolith-pack"
    _build_pack(out, model=model, meta=meta, lm=lm, contract=contract)

    assert packs.inspect_pack(out)["contract"] == contract
    assert packs.verify_pack(out)["ok"] is True
    assert packs.verify_pack_with_shared(out, shared_dirs=[REAL_ASSETS_MODELS])["ok"] is True

    models_dir = tmp_path / "models"
    packs_dir = tmp_path / "packs"
    packs.install_pack(out, models_dir, packs_dir, prewarm_lm=False)
    installed_pack = json.loads((packs_dir / "demo" / "pack.json").read_text(encoding="utf-8"))
    installed_record = json.loads(
        (packs_dir / "demo" / "installed.json").read_text(encoding="utf-8")
    )
    assert installed_pack["contract"] == contract
    assert installed_record["manifest"]["contract"] == contract

    legacy = tmp_path / "legacy.typolith-pack"
    _build_pack(legacy, model=model, meta=meta, lm=lm, pack_id="legacy")
    report = packs.verify_pack_with_shared(legacy, shared_dirs=[REAL_ASSETS_MODELS])
    assert report["ok"] is True
    assert report["contract_ok"] is True
    assert report["shared_ok"] is True


def test_contract_tamper_and_file_hash_mismatch_rejected(tmp_path: Path) -> None:
    model, meta, lm = _write_demo_files(tmp_path)
    contract = _contract(model, meta, lm, shared_resources=[_layout_ref()])
    out = tmp_path / "demo.typolith-pack"
    _build_pack(out, model=model, meta=meta, lm=lm, contract=contract)

    mutations = (
        ("digest", lambda m: m["contract"].__setitem__("contract_digest", "0" * 64)),
        ("component", lambda m: m["contract"]["components"]["weights"].__setitem__("rev", 99)),
    )
    for label, mutate in mutations:
        bad = tmp_path / f"{label}.typolith-pack"
        shutil.copy2(out, bad)
        _rewrite_manifest(bad, mutate)
        assert pc.validate_pack_contract(_read_manifest(bad)["contract"])
        assert packs.verify_pack(bad)["ok"] is False
        with pytest.raises(packs.PackError):
            packs.inspect_pack(bad)
        with pytest.raises(packs.PackError):
            packs.install_pack(
                bad,
                tmp_path / f"models_{label}",
                tmp_path / f"packs_{label}",
                prewarm_lm=False,
            )

    bad_components = copy.deepcopy(contract["components"])
    bad_components["weights"]["file_hashes"]["models/demo.onnx"] = "0" * 64
    bad_contract = pc.build_pack_contract(
        components=bad_components,
        shared_resources=contract["shared_resources"],
    )
    with pytest.raises(packs.PackError):
        _build_pack(
            tmp_path / "bad_hash.typolith-pack",
            model=model,
            meta=meta,
            lm=lm,
            contract=bad_contract,
        )

    manifest = _read_manifest(out)
    for entry in manifest["files"]:
        if entry["path"] == "models/demo.onnx":
            entry["sha256"] = "0" * 64
            break
    with pytest.raises(packs.PackError):
        packs._validate_manifest(manifest)


def test_shared_resource_verification(tmp_path: Path) -> None:
    contract = pc.build_pack_contract(
        components={"weights": {"rev": 1}},
        shared_resources=_shared_refs(),
    )

    healthy = pc.verify_shared_resources(contract, [REAL_ASSETS_MODELS])
    assert healthy["ok"] is True
    assert healthy["checked"] == 3
    assert healthy["missing"] == []
    assert healthy["mismatched"] == []

    missing = pc.verify_shared_resources(contract, [tmp_path / "missing"])
    assert missing["ok"] is False
    assert set(missing["missing"]) == {
        "layout_model:typolith_layout_v3.onnx",
        "restore_model:typolith_restore_v2.onnx",
        "style_model:typolith_style_v2.onnx",
    }

    bad_dir = tmp_path / "bad_models"
    bad_dir.mkdir()
    for _, _, filename, _ in SHARED_FILENAMES:
        shutil.copy2(REAL_ASSETS_MODELS / filename, bad_dir / filename)
    (bad_dir / "typolith_layout_v3.onnx").write_bytes(b"corrupted")
    corrupted = pc.verify_shared_resources(contract, [bad_dir])
    assert corrupted["ok"] is False
    assert "layout_model:typolith_layout_v3.onnx" in corrupted["mismatched"]


def test_recalibration_and_test_planner() -> None:
    base = _planner_base()

    only_calibrator = pc.plan_recalibration_and_tests(
        base, _change_component(base, "calibrator")
    )
    assert only_calibrator["changed_components"] == ["calibrator"]
    assert only_calibrator["affected_components"] == ["calibrator"]
    assert only_calibrator["needs_recalibration"] is True
    assert only_calibrator["needs_optical_retrain"] is False

    changed_lm = pc.plan_recalibration_and_tests(
        base, _change_component(base, "language_model")
    )
    assert {"language_model", "calibrator"} <= set(changed_lm["affected_components"])
    assert changed_lm["needs_recalibration"] is True
    assert changed_lm["needs_optical_retrain"] is False
    assert "tests/test_decoder.py" in changed_lm["recommended_tests"]

    changed_crop = pc.plan_recalibration_and_tests(
        base, _change_component(base, "crop_recipe")
    )
    assert {"crop_recipe", "weights", "calibrator"} <= set(
        changed_crop["affected_components"]
    )
    assert changed_crop["needs_optical_retrain"] is True
    assert changed_crop["needs_recalibration"] is True

    changed_codec = pc.plan_recalibration_and_tests(
        base, _change_component(base, "codec")
    )
    assert {"codec", "weights", "language_model", "calibrator"} <= set(
        changed_codec["affected_components"]
    )
    assert changed_codec["needs_optical_retrain"] is True

    changed_runtime = pc.plan_recalibration_and_tests(
        base, _change_component(base, "ort_runtime")
    )
    assert changed_runtime["needs_recalibration"] is False
    assert changed_runtime["needs_optical_retrain"] is False
    assert "tests/test_memory_budget_stage22.py" in changed_runtime["recommended_tests"]

    shared_base = _planner_base([_layout_ref()])
    updated_ref = pc.build_shared_resource_ref(
        "layout_model",
        "layout-v3",
        "typolith_layout_v3.onnx",
        version="3.0",
        sha256="0" * 64,
        size_bytes=123,
    )
    shared_new = pc.build_pack_contract(
        components=copy.deepcopy(shared_base["components"]),
        shared_resources=[updated_ref],
    )
    shared_plan = pc.plan_recalibration_and_tests(shared_base, shared_new)
    assert "layout_model:typolith_layout_v3.onnx" in shared_plan["changed_shared_resources"]
    assert {"layout_engine", "crop_recipe", "weights", "calibrator"} <= set(
        shared_plan["affected_components"]
    )


def test_cli_pack_contract(tmp_path: Path, capsys) -> None:
    model, meta, lm = _write_demo_files(tmp_path)
    contract = _contract(model, meta, lm, shared_resources=[_layout_ref()])
    pack_path = tmp_path / "cli.typolith-pack"
    _build_pack(pack_path, model=model, meta=meta, lm=lm, contract=contract)

    rc = cli_main(
        [
            "pack",
            "contract",
            str(pack_path),
            "--shared-dir",
            str(REAL_ASSETS_MODELS),
            "--json",
        ]
    )
    output = capsys.readouterr().out
    assert rc == 0
    assert _parse_json_output(output)["ok"] is True

    rc = cli_main(
        [
            "pack",
            "contract",
            str(pack_path),
            "--shared-dir",
            str(tmp_path / "missing_models"),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc == 2

    legacy_path = tmp_path / "legacy-cli.typolith-pack"
    _build_pack(legacy_path, model=model, meta=meta, lm=lm, pack_id="legacy")
    rc = cli_main(
        [
            "pack",
            "contract",
            str(legacy_path),
            "--shared-dir",
            str(REAL_ASSETS_MODELS),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc == 2

    second_contract = _change_component(contract, "calibrator")
    second_path = tmp_path / "cli-second.typolith-pack"
    _build_pack(
        second_path,
        model=model,
        meta=meta,
        lm=lm,
        contract=second_contract,
    )
    rc = cli_main(
        [
            "pack",
            "contract",
            str(pack_path),
            "--shared-dir",
            str(REAL_ASSETS_MODELS),
            "--diff-against",
            str(second_path),
            "--json",
        ]
    )
    output = capsys.readouterr().out
    assert rc == 0
    payload = _parse_json_output(output)
    assert "plan" in payload
    assert "needs_recalibration" in payload["plan"]
    assert "recommended_tests" in payload["plan"]
