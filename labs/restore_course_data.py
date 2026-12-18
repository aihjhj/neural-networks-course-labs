# 从课程分享链接恢复原始分卷，按字节范围并行下载并记录已完成分段，以便出错后继续。
"""Restore the course archives using resumable HTTP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time

import requests


SHARE = "https://cloud.mail.ru/public/Qu6i/vSMNyyooY"
PART_SIZES = (2040109465,) * 5 + (1387104779,)


# 请求闭区间字节段，检查 HTTP 206、Content-Range 和实际字节数，再写入预分配文件的目标偏移。
# 失败时按退避策略重试。
def download_range(url, partial, start, stop, total, marker):
    if marker.is_file():
        return
    expected_range = f"bytes {start}-{stop}/{total}"
    for attempt in range(5):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(20, 60),
            ) as response:
                response.raise_for_status()
                # 服务器必须返回与请求完全匹配的范围，避免把整个响应或错误范围写入局部偏移。
                if (response.status_code, response.headers.get("Content-Range")) != (
                    206, expected_range
                ):
                    raise RuntimeError(f"Unexpected range response for {partial.name}: {expected_range}")
                # 各线程写入同一预分配文件的不同区段。
                # 仅在段长度完整匹配时创建完成标记。
                with partial.open("r+b", buffering=0) as output:
                    output.seek(start)
                    received = 0
                    for block in response.iter_content(1024 * 1024):
                        received += len(block)
                        if received > stop - start + 1:
                            raise RuntimeError(f"Oversized response for {partial.name}: {expected_range}")
                        output.write(block)
            if received != stop - start + 1:
                raise RuntimeError(f"Short download for {partial.name}: {expected_range}")
            marker.touch()
            print(f"{partial.name} {start}-{stop} saved", flush=True)
            return
        except (requests.RequestException, RuntimeError) as exc:
            if attempt == 4:
                raise
            print(f"Retry {partial.name} {start}-{stop}: {exc}", flush=True)
            time.sleep(2 ** attempt)


# 解析并发数量和分块大小，从分享页取得下载地址，预分配各分卷的临时文件并调度子任务。
# 所有块完成后再改为正式归档名。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-mib", type=int, default=32)
    args = parser.parse_args()
    output = Path(__file__).resolve().parent / "my_work" / "downloads"
    output.mkdir(parents=True, exist_ok=True)
    response = requests.get(SHARE, timeout=30)
    response.raise_for_status()
    link = re.search(r'"weblink_get":\{"count":"1","url":"([^"]+)"', response.text)
    if link is None:
        raise RuntimeError("The course share did not provide a download URL")
    base = link.group(1).rstrip("/")
    suffix = SHARE.split("/public/")[1]
    chunk_size = args.chunk_mib * 1024 ** 2
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = []
        for number, total in enumerate(PART_SIZES, start=1):
            archive = output / f"data.part{number}.rar"
            if archive.is_file() and archive.stat().st_size == total:
                continue
            # `.partial` 与进度标记共同用于续传。
            # 发现只剩标记而临时文件不存在时需要停止并报错。
            partial = archive.with_suffix(".partial")
            marker_dir = output / f"part{number}-{args.chunk_mib}MiB"
            marker_dir.mkdir(exist_ok=True)
            if not partial.exists():
                if any(marker_dir.iterdir()):
                    raise RuntimeError(f"Missing partial file for existing markers: {partial}")
                with partial.open("wb") as handle:
                    handle.truncate(total)
            url = f"{base}/{suffix}/{archive.name}"
            jobs.append((archive, partial, [executor.submit(
                download_range, url, partial, start, min(start + chunk_size, total) - 1,
                total, marker_dir / str(start),
            ) for start in range(0, total, chunk_size)]))
        # 等待某个分卷的全部 future 成功结束再发布，避免解包程序读取不完整数据。
        for archive, partial, parts in jobs:
            for part in parts:
                part.result()
            partial.replace(archive)
            print(f"Complete: {archive}", flush=True)


if __name__ == "__main__":
    main()
