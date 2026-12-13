from __future__ import annotations

import gzip
import importlib
import json
import pkgutil
from pathlib import Path

import typolith

from typolith.proofread import pass1_cache as pc


def _find_project_class() -> type:
    for name in ("typolith.project", "typolith.core.project", "typolith.models.project"):
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError:
            continue
        cls = getattr(mod, "TypolithProject", None)
        if cls is not None:
            return cls
    for info in pkgutil.walk_packages(typolith.__path__, typolith.__name__ + "."):
        try:
            mod = importlib.import_module(info.name)
        except Exception:
            continue
        cls = getattr(mod, "TypolithProject", None)
        if cls is not None:
            return cls
    raise ImportError("TypolithProject not found in typolith package")


TypolithProject = _find_project_class()


def _make_project(tmp_path: Path) -> TypolithProject:
    import inspect

    root = tmp_path / "proj"
    sig = inspect.signature(TypolithProject.create_project)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    ]
    kwargs: dict[str, object] = {}
    for p in params:
        if p.name in ("name", "title"):
            kwargs[p.name] = "proj"
        elif p.name in ("root", "path", "base_dir", "root_dir", "directory"):
            kwargs[p.name] = root
    if len(kwargs) == len([p for p in params if p.default is p.empty]):
        if kwargs:
            return TypolithProject.create_project(**kwargs)
    project = TypolithProject.create_project("proj", root)
    return project


def _rec(pred: str = "x", **extra: object) -> dict[str, object]:
    base: dict[str, object] = {
        "cascade_pred": pred,
        "tea_pred": pred,
        "tea_mean_conf": 0.9,
        "conf": 0.8,
        "status": "ok",
        "noise": "dropped",
    }
    base.update(extra)
    return base


def _write_legacy(project: TypolithProject, records: dict[str, object]) -> Path:
    path = pc.legacy_pass1_cache_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as fh:
        fh.write(json.dumps({"records": records}).encode("utf-8"))
    return path


def test_per_page_files_and_filtering(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    cache_dir = pc.pass1_cache_dir(project)

    assert pc.save_pass1_cache(project, "p0001", {"l1": _rec("a"), "l2": _rec("b")}) == 2
    assert pc.save_pass1_cache(project, "p0002", {"l1": _rec("c")}) == 1

    assert (cache_dir / "p0001.json.gz").is_file()
    assert (cache_dir / "p0002.json.gz").is_file()
    assert not pc.legacy_pass1_cache_path(project).exists()

    only = pc.load_pass1_cache(project, page_ids=["p0001"])
    assert set(only) == {"p0001::l1", "p0001::l2"}
    assert "noise" not in only["p0001::l1"]

    full = pc.load_pass1_cache(project)
    assert set(full) == {"p0001::l1", "p0001::l2", "p0002::l1"}
    assert pc.count_pass1_cache_lines(project) == 3

    assert pc.save_pass1_cache(project, "p0002", {"l1": _rec("d")}) == 1
    again = pc.load_pass1_cache(project)
    assert again["p0001::l1"]["cascade_pred"] == "a"
    assert again["p0002::l1"]["cascade_pred"] == "d"


def test_save_empty_records_writes_nothing(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    assert pc.save_pass1_cache(project, "p0001", {}) == 0
    assert pc.save_pass1_cache(project, "p0001", {"l1": {"noise": 1}}) == 0
    assert not pc.pass1_page_cache_path(project, "p0001").exists()


def test_page_id_path_traversal_is_contained(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    cache_dir = pc.pass1_cache_dir(project)
    assert pc.save_pass1_cache(project, "../../evil", {"l1": _rec()}) == 1

    files = [p for p in cache_dir.iterdir() if p.is_file()]
    assert len(files) == 1
    assert files[0].parent == cache_dir
    assert ".." not in files[0].name
    assert not (tmp_path / "evil.json.gz").exists()

    assert set(pc.load_pass1_cache_page(project, "../../evil")) == {"l1"}


def test_corrupt_page_file_is_preserved(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    path = pc.pass1_page_cache_path(project, "p0001")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not-a-gzip")

    assert pc.load_pass1_cache_page(project, "p0001") == {}
    corrupt = path.with_name(path.name + ".corrupt")
    assert corrupt.is_file()
    assert corrupt.read_bytes() == b"not-a-gzip"
    assert not path.exists()

    assert pc.save_pass1_cache(project, "p0001", {"l1": _rec()}) == 1
    assert path.is_file()
    assert corrupt.is_file()
    assert set(pc.load_pass1_cache_page(project, "p0001")) == {"l1"}


def test_corrupt_legacy_file_is_preserved(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    legacy = pc.legacy_pass1_cache_path(project)
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(b"broken-legacy")

    assert pc.load_pass1_cache(project) == {}
    corrupt = legacy.with_name(legacy.name + ".corrupt")
    assert corrupt.is_file()
    assert corrupt.read_bytes() == b"broken-legacy"
    assert not legacy.exists()


def test_legacy_transparent_read_and_priority(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    _write_legacy(
        project,
        {
            "p0001::l1": {"cascade_pred": "old1", "status": "ok"},
            "p0002::l1": {"cascade_pred": "old2", "status": "ok"},
        },
    )

    assert pc.load_pass1_cache_page(project, "p0001")["l1"]["cascade_pred"] == "old1"
    assert pc.count_pass1_cache_lines(project) == 2

    assert pc.save_pass1_cache(project, "p0001", {"l1": _rec("new1")}) == 1
    assert pc.load_pass1_cache_page(project, "p0001")["l1"]["cascade_pred"] == "new1"
    assert pc.load_pass1_cache_page(project, "p0002")["l1"]["cascade_pred"] == "old2"

    full = pc.load_pass1_cache(project)
    assert full["p0001::l1"]["cascade_pred"] == "new1"
    assert full["p0002::l1"]["cascade_pred"] == "old2"
    assert pc.count_pass1_cache_lines(project) == 2


def test_invalidate_only_target_pages(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    pc.save_pass1_cache(project, "p0001", {"l1": _rec(), "l2": _rec()})
    pc.save_pass1_cache(project, "p0002", {"l1": _rec()})
    pc.save_pass1_cache(project, "p0003", {"l1": _rec()})

    assert pc.invalidate_pass1_cache_page(project, "p0001") == 2
    assert not pc.pass1_page_cache_path(project, "p0001").exists()
    assert pc.pass1_page_cache_path(project, "p0002").exists()

    assert pc.invalidate_pass1_cache_pages(project, ["p0002", "p0003"]) == 2
    assert pc.load_pass1_cache(project) == {}
    assert pc.count_pass1_cache_lines(project) == 0


def test_invalidate_legacy_page_records(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    _write_legacy(
        project,
        {
            "p0001::l1": {"cascade_pred": "a"},
            "p0001::l2": {"cascade_pred": "b"},
            "p0002::l1": {"cascade_pred": "c"},
        },
    )

    assert pc.invalidate_pass1_cache_page(project, "p0001") == 2
    remaining = pc.load_pass1_cache(project)
    assert set(remaining) == {"p0002::l1"}



def test_project_structural_edits_and_delete_pages_invalidate_pass1_cache(tmp_path: Path) -> None:
    from PIL import Image

    project = _make_project(tmp_path)
    for idx in range(1, 3):
        img_p = tmp_path / f"p_{idx}.png"
        Image.new("RGB", (400, 200), color=(250, 248, 240)).save(img_p)
        project.import_source(img_p)

    pages = project.manifest.pages
    p1, p2 = pages[0], pages[1]

    ln1 = project.add_line(p1, [(10, 10), (380, 10), (380, 50), (10, 50)], text="слово перв")
    ln2 = project.add_line(p1, [(10, 60), (380, 60), (380, 100), (10, 100)], text="слово втор")

    pc.save_pass1_cache(project, p1, {ln1.id: _rec("a"), ln2.id: _rec("b")})
    pc.save_pass1_cache(project, p2, {"l1": _rec("c")})
    assert pc.pass1_page_cache_path(project, p1).is_file()

    # split_line invalidates only p1
    project.split_line(p1, ln1.id, axis="horizontal")
    assert not pc.pass1_page_cache_path(project, p1).exists()
    assert pc.pass1_page_cache_path(project, p2).is_file()

    # merge_lines invalidates p1
    pc.save_pass1_cache(project, p1, {ln1.id: _rec("a2")})
    pg1 = project.get_page(p1)
    first_id = pg1.regions[0].lines[0].id
    second_id = pg1.regions[0].lines[1].id
    project.merge_lines(p1, first_id, second_id)
    assert not pc.pass1_page_cache_path(project, p1).exists()

    # add_line invalidates p1
    pc.save_pass1_cache(project, p1, {first_id: _rec("a3")})
    added_ln = project.add_line(p1, [(10, 120), (380, 120), (380, 160), (10, 160)], text="трет")
    assert not pc.pass1_page_cache_path(project, p1).exists()

    # delete_line invalidates p1
    pc.save_pass1_cache(project, p1, {added_ln.id: _rec("a4")})
    project.delete_line(p1, added_ln.id)
    assert not pc.pass1_page_cache_path(project, p1).exists()

    # delete_pages invalidates p2
    assert pc.pass1_page_cache_path(project, p2).is_file()
    project.delete_pages([p2])
    assert not pc.pass1_page_cache_path(project, p2).exists()
