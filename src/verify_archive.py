from __future__ import annotations

import argparse
import re
import tarfile
from pathlib import Path, PurePosixPath


def verify_archive(path: Path) -> int:
    count = 0
    with tarfile.open(path, mode="r:gz") as archive:
        for member in archive.getmembers():
            name = member.name.replace("\\", "/")
            pure = PurePosixPath(name)
            if name.startswith("/") or re.match(r"^[A-Za-z]:", name) or ".." in pure.parts:
                raise ValueError(f"压缩包包含越界路径: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"压缩包包含链接成员: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"压缩包包含不支持的成员类型: {member.name}")
            count += 1
    if count == 0:
        raise ValueError("压缩包为空")
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 tgz 成员路径与类型")
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        count = verify_archive(args.archive)
    except (OSError, ValueError, tarfile.TarError) as exc:
        print(f"[ERROR] 压缩包安全检查失败: {exc}")
        return 2
    print(f"[OK] 压缩包安全检查通过: {count} 个成员")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
