"""Make task images usable under rootless Docker by remapping file owners.

Rootless Docker maps only the user's subordinate ID range (usually 65536 IDs)
into containers. A layer containing a file owned by an ID outside that range
cannot be unpacked: ``docker run``, ``docker build`` and the official grader
all fail with ``failed to Lchown ... invalid argument``. The SWE-bench
matplotlib images ship ``/testbed/build/qhull-2020.2`` owned by 197609:197121.

This tool saves an image, rewrites only the layers that contain such owners
(those owners become root; every other part of each entry is kept), and loads
the result back under the same name, so the runner's image build and the
official grader both use it. Without ``--execute`` it only prints the plan.

    python -m evals.coding.image_owners --work-dir DIR IMAGE [IMAGE ...] --execute
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import BinaryIO

DEFAULT_MAX_ID = 65535
# Owner fields a PAX header can carry; they take priority over the ustar ones.
OWNER_PAX_KEYS = ("uid", "gid", "uname", "gname")


class _HashingWriter(io.RawIOBase):
    def __init__(self, raw: BinaryIO) -> None:
        self.raw = raw
        self.digest = hashlib.sha256()

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:  # type: ignore[override]
        self.digest.update(data)
        return self.raw.write(data)


def _out_of_range(member: tarfile.TarInfo, max_id: int) -> bool:
    return member.uid > max_id or member.gid > max_id


def remap_archive(
    source: Path, target: Path, tag: str, *, max_id: int = DEFAULT_MAX_ID
) -> dict[int, int]:
    """Write ``target``, a loadable copy of the ``docker save`` archive ``source``
    named ``tag``, with owners above ``max_id`` changed to root.

    Returns the number of entries changed per layer index; empty means the
    image needs no change and ``target`` is not written.
    """
    with tarfile.open(source) as outer:
        [manifest] = json.load(outer.extractfile("manifest.json"))  # type: ignore[arg-type]
        config = json.load(outer.extractfile(manifest["Config"]))  # type: ignore[arg-type]
        layers: list[str] = manifest["Layers"]
        affected = []
        for index, layer in enumerate(layers):
            with tarfile.open(fileobj=outer.extractfile(layer), mode="r|*") as inner:
                if any(_out_of_range(member, max_id) for member in inner):
                    affected.append(index)
        if not affected:
            return {}
        changed: dict[int, int] = {}
        names: list[str] = []
        with tarfile.open(target, "w") as out:
            for index, layer in enumerate(layers):
                if index not in affected:
                    out.addfile(outer.getmember(layer), outer.extractfile(layer))
                    names.append(layer)
                    continue
                scratch = target.with_name(f"{target.name}.layer{index}")
                count = 0
                try:
                    with scratch.open("wb") as raw:
                        hashing = _HashingWriter(raw)
                        with tarfile.open(
                            fileobj=outer.extractfile(layer), mode="r|*"
                        ) as inner, tarfile.open(
                            fileobj=hashing, mode="w|", format=tarfile.PAX_FORMAT
                        ) as rewritten:
                            for member in inner:
                                if _out_of_range(member, max_id):
                                    count += 1
                                    if member.uid > max_id:
                                        member.uid, member.uname = 0, "root"
                                    if member.gid > max_id:
                                        member.gid, member.gname = 0, "root"
                                    member.pax_headers = {
                                        key: value
                                        for key, value in member.pax_headers.items()
                                        if key not in OWNER_PAX_KEYS
                                    }
                                data = inner.extractfile(member) if member.isreg() else None
                                rewritten.addfile(member, data)
                    digest = hashing.digest.hexdigest()
                    name = f"{digest}.tar"
                    out.add(scratch, arcname=name)
                finally:
                    scratch.unlink(missing_ok=True)
                config["rootfs"]["diff_ids"][index] = f"sha256:{digest}"
                names.append(name)
                changed[index] = count
            for name, data in (
                ("config.json", json.dumps(config).encode()),
                (
                    "manifest.json",
                    json.dumps(
                        [{"Config": "config.json", "RepoTags": [tag], "Layers": names}]
                    ).encode(),
                ),
            ):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                out.addfile(info, io.BytesIO(data))
    return changed


def _archive_name(image: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in image)


def _export(image: str, archive: Path) -> None:
    """Write ``image`` as a `docker save` archive.

    A local image is saved. One that is not local is fetched by BuildKit and
    exported without unpacking: with the containerd image store `docker pull`
    unpacks at once, so it fails on these images and leaves nothing to save.
    """
    local = subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0
    if local:
        subprocess.run(["docker", "save", "-o", str(archive), image], check=True)
    else:
        subprocess.run(
            ["docker", "buildx", "build", "-o", f"type=docker,dest={archive}", "-"],
            input=f"FROM {image}\n", text=True, check=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("images", nargs="+", help="image names, e.g. repo:tag")
    parser.add_argument(
        "--work-dir", type=Path, required=True,
        help="room for two copies of the largest image",
    )
    parser.add_argument("--max-id", type=int, default=DEFAULT_MAX_ID)
    parser.add_argument("--execute", action="store_true", help="actually rewrite images")
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({"execute": False, "images": args.images,
                          "work_dir": str(args.work_dir), "max_id": args.max_id}, indent=2))
        return 0
    args.work_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for image in args.images:
        saved = args.work_dir / f"{_archive_name(image)}.tar"
        fixed = args.work_dir / f"{_archive_name(image)}.remapped.tar"
        try:
            _export(image, saved)
            changed = remap_archive(saved, fixed, image, max_id=args.max_id)
            if not changed:
                print(f"{image}: no owners above {args.max_id}; unchanged")
                continue
            subprocess.run(["docker", "load", "-i", str(fixed)], check=True)
            total = sum(changed.values())
            print(f"{image}: {total} entries in {len(changed)} layer(s) now owned by root")
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
            failed += 1
            print(f"{image}: not changed: {exc}", file=sys.stderr)
        finally:
            saved.unlink(missing_ok=True)
            fixed.unlink(missing_ok=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
