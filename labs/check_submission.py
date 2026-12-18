# 对照提交包的 SHA-256 清单验证文件完整性。
# 用于检查解包后文件是否缺失或内容发生变化。
"""Verify the SHA-256 inventory of the extracted submission."""

from hashlib import sha256
from pathlib import Path
import sys


# 按清单逐个读取文件，限制路径落在包内，分块计算 SHA-256 后比较预期值。
# 返回 0 表示通过，返回 1 表示存在缺失或变化。
def main():
    root = Path(__file__).resolve().parent
    inventory = (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    failures = []
    for entry in inventory:
        expected, name = entry.split("  ", 1)
        path = (root / name).resolve()
        # `resolve()` 后再检查目录归属，清单中出现绝对外部路径或上级跳转时不会读取包外文件。
        if not path.is_relative_to(root) or not path.is_file():
            failures.append(name)
            continue
        digest = sha256()
        # 每次只读取 1 MiB，便于在不大量占用内存的情况下校验权重和归档。
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            failures.append(name)
    if failures:
        print("Missing or altered files:", *failures, sep="\n", file=sys.stderr)
        return 1
    print(f"SHA-256 OK: {len(inventory)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
