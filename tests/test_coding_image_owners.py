"""Owner remapping of saved task images for rootless Docker. No Docker needed."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

from evals.coding import image_owners

MPL_UID, MPL_GID = 197609, 197121  # owners in the SWE-bench matplotlib images


def _layer(entries) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for info, data in entries:
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return buffer.getvalue()


def _entry(name, *, kind=tarfile.REGTYPE, uid=0, gid=0, data=None, **fields):
    info = tarfile.TarInfo(name)
    info.type, info.uid, info.gid = kind, uid, gid
    info.mode, info.mtime = fields.pop("mode", 0o644), fields.pop("mtime", 1_600_000_000)
    for key, value in fields.items():
        setattr(info, key, value)
    if data is not None:
        info.size = len(data)
    return info, data


def _saved_image(path: Path, layers: list[bytes], *, compress_first=True) -> dict:
    """A `docker save` archive in the containerd image store's layout."""
    blobs = [gzip.compress(layers[0]) if compress_first else layers[0], *layers[1:]]
    config = {
        "architecture": "amd64",
        "history": [{"created_by": f"step {i}"} for i in range(len(layers))],
        "rootfs": {
            "type": "layers",
            "diff_ids": ["sha256:" + hashlib.sha256(raw).hexdigest() for raw in layers],
        },
    }
    config_blob = json.dumps(config).encode()
    files = {f"blobs/sha256/{hashlib.sha256(b).hexdigest()}": b for b in blobs}
    config_name = f"blobs/sha256/{hashlib.sha256(config_blob).hexdigest()}"
    files[config_name] = config_blob
    files["manifest.json"] = json.dumps([{
        "Config": config_name,
        "RepoTags": ["example/task:latest"],
        "Layers": [f"blobs/sha256/{hashlib.sha256(b).hexdigest()}" for b in blobs],
    }]).encode()
    with tarfile.open(path, "w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return {"config": config, "blobs": blobs}


def _extract(tar: tarfile.TarFile, name: str) -> bytes:
    member = tar.extractfile(name)
    assert member is not None
    return member.read()


def _read(path: Path):
    with tarfile.open(path) as tar:
        [manifest] = json.loads(_extract(tar, "manifest.json"))
        config = json.loads(_extract(tar, manifest["Config"]))
        layers = [_extract(tar, name) for name in manifest["Layers"]]
    return manifest, config, layers


def _members(raw: bytes) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        return {member.name: member for member in tar.getmembers()}


def test_only_out_of_range_owners_change_and_the_rest_is_kept(tmp_path):
    base = _layer([_entry("usr/bin/tool", uid=0, data=b"#!/bin/sh\n", mode=0o755)])
    build = _layer([
        _entry("testbed/build/qhull-2020.2", kind=tarfile.DIRTYPE, uid=MPL_UID, gid=MPL_GID,
               mode=0o755),
        _entry("testbed/build/qhull-2020.2/README.txt", uid=MPL_UID, gid=MPL_GID,
               data=b"qhull\n", mtime=1_599_000_000),
        _entry("testbed/build/qhull-2020.2/link", kind=tarfile.SYMTYPE, uid=MPL_UID,
               gid=MPL_GID, linkname="README.txt", mode=0o777),
        _entry("testbed/build/qhull-2020.2/hard", kind=tarfile.LNKTYPE, uid=MPL_UID,
               gid=MPL_GID, linkname="testbed/build/qhull-2020.2/README.txt"),
        # Large enough that the owner is stored in a PAX header.
        _entry("testbed/huge-uid", uid=3_000_000, gid=5, data=b"x"),
        _entry("testbed/caps", uid=1000, gid=1000, data=b"y",
               pax_headers={"SCHILY.xattr.security.capability": "cap"}),
        _entry("testbed/.wh.removed", data=b""),
    ])
    source = tmp_path / "saved.tar"
    original = _saved_image(source, [base, build])
    target = tmp_path / "fixed.tar"

    changed = image_owners.remap_archive(source, target, "example/task:latest")

    assert changed == {1: 5}
    manifest, config, layers = _read(target)
    assert manifest["RepoTags"] == ["example/task:latest"]
    # The unaffected layer is copied byte for byte, still compressed.
    assert layers[0] == original["blobs"][0]
    assert config["rootfs"]["diff_ids"][0] == original["config"]["rootfs"]["diff_ids"][0]
    assert config["rootfs"]["diff_ids"][1] == "sha256:" + hashlib.sha256(layers[1]).hexdigest()
    assert config["history"] == original["config"]["history"]

    before, after = _members(build), _members(layers[1])
    assert before.keys() == after.keys()
    assert all(m.uid <= 65535 and m.gid <= 65535 for m in after.values())
    qhull = "testbed/build/qhull-2020.2"
    assert (after[qhull].uid, after[qhull].gid, after[qhull].mode) == (0, 0, 0o755)
    assert after[f"{qhull}/link"].linkname == "README.txt"
    assert after[f"{qhull}/hard"].linkname == f"{qhull}/README.txt"
    assert after[f"{qhull}/README.txt"].mtime == 1_599_000_000
    assert (after["testbed/huge-uid"].uid, after["testbed/huge-uid"].gid) == (0, 5)
    assert after["testbed/caps"].uid == 1000
    assert after["testbed/caps"].pax_headers["SCHILY.xattr.security.capability"] == "cap"
    with tarfile.open(fileobj=io.BytesIO(layers[1])) as tar:
        assert _extract(tar, f"{qhull}/README.txt") == b"qhull\n"


def test_image_without_out_of_range_owners_is_left_alone(tmp_path):
    source = tmp_path / "saved.tar"
    _saved_image(source, [_layer([_entry("etc/nobody", uid=65534, gid=65534, data=b"")])])
    target = tmp_path / "fixed.tar"

    assert image_owners.remap_archive(source, target, "example/task:latest") == {}
    assert not target.exists()


def test_cli_previews_by_default_and_loads_only_changed_images(tmp_path, monkeypatch, capsys):
    calls = []
    loaded = []

    def fake_docker(command, **kwargs):
        calls.append(command[:3])
        if command[1:3] == ["image", "inspect"]:
            # Only the saved image is local; `docker pull` failed for the other.
            return subprocess.CompletedProcess(command, 0 if "local" in command[3] else 1)
        if command[1] == "save":
            uid = MPL_UID if "broken" in command[-1] else 0
            _saved_image(Path(command[3]), [_layer([_entry("f", uid=uid, data=b"")])])
        if command[1] == "buildx":
            assert kwargs["input"] == "FROM a/broken-remote:latest\n"
            dest = command[command.index("-o") + 1].removeprefix("type=docker,dest=")
            _saved_image(Path(dest), [_layer([_entry("f", uid=MPL_UID, data=b"")])])
        if command[1] == "load":
            loaded.append(_read(Path(command[3]))[0]["RepoTags"])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(image_owners.subprocess, "run", fake_docker)
    work = tmp_path / "work"
    assert image_owners.main(["--work-dir", str(work), "a/broken-local:latest"]) == 0
    assert calls == []
    assert json.loads(capsys.readouterr().out)["execute"] is False

    images = ["a/broken-local:latest", "a/fine-local:latest", "a/broken-remote:latest"]
    assert image_owners.main(["--work-dir", str(work), *images, "--execute"]) == 0
    assert [c[1] for c in calls] == [
        "image", "save", "load", "image", "save", "image", "buildx", "load",
    ]
    assert loaded == [["a/broken-local:latest"], ["a/broken-remote:latest"]]
    assert list(work.iterdir()) == []
