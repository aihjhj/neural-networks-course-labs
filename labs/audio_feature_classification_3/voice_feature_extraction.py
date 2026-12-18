# 封装 Windows 上的 OpenSMILE 命令行程序。
# 每个录音生成独立的低层描述符 CSV，最后返回数值矩阵。
import os
import re
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd


# 管理 openSMILE 安装目录、配置文件和临时输出，供多个录音并行提取。
class OpenSMILE:
    # 展开并解析安装、配置和临时路径，寻找可执行文件并提前检查依赖。
    def __init__(self, root_dir, config_path, tmp_dir=None):
        self.opensmile_dir = Path(os.path.expanduser(str(root_dir))).resolve()
        self.opensmile_conf = Path(os.path.expanduser(str(config_path))).resolve()
        self.executable = self._find_executable()

        # 使用纯英文临时目录，避开 Windows 中文用户名路径导致 OpenSMILE 写文件失败
        if tmp_dir is not None:
            self.tmp_dir = Path(tmp_dir).resolve()
        else:
            project_root = Path(__file__).resolve().parent.parent
            self.tmp_dir = (
                project_root / "my_work" / "opensmile_required"
            )
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.verify_dependencies()

    # 先查常见 Win64/Win32 路径，再在安装目录中查找可用的 SMILExtract，找不到时给出明确错误。
    def _find_executable(self) -> Path:
        """自动兼容 Win64 / Win32 及不同命名的 SMILExtract 可执行文件。"""
        candidates = [
            self.opensmile_dir / "bin/Win64/SMILExtract_Release.exe",
            self.opensmile_dir / "bin/Win32/SMILExtract_Release.exe",
            self.opensmile_dir / "bin/Win64/SMILExtract.exe",
            self.opensmile_dir / "bin/Win32/SMILExtract.exe",
            self.opensmile_dir / "bin/SMILExtract_Release.exe",
            self.opensmile_dir / "bin/SMILExtract.exe",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand

        if self.opensmile_dir.exists():
            matches = sorted(self.opensmile_dir.rglob("*SMILExtract*.exe"))
            if matches:
                return matches[0]

        raise FileNotFoundError(
            f"在 {self.opensmile_dir} 下未找到 SMILExtract 可执行文件，请检查 bin/ 目录。"
        )

    # 检查安装和配置路径，执行帮助命令确认程序可启动，并从输出提取版本号。
    def verify_dependencies(self):
        """Check the OpenSMILE configuration and WAV extractor."""
        if not self.opensmile_dir.exists():
            raise FileNotFoundError(f"Can't find openSMILE home: {self.opensmile_dir}")
        if not self.opensmile_conf.is_file():
            raise FileNotFoundError(f"Can't find openSMILE config: {self.opensmile_conf}")

        try:
            output = subprocess.check_output(
                [str(self.executable), "-h"], stderr=subprocess.STDOUT
            )
        except Exception as e:
            raise RuntimeError(f"Can't run SMILExtract ({self.executable}): {e}")
        else:
            m = re.search(b"openSMILE version (.*)", output, re.MULTILINE)
            if m:
                print(
                    "openSMILE version:",
                    m.group(1).decode("utf-8", errors="ignore").strip(),
                    f"({self.executable.name})",
                )

    # 通过 `-lldcsvoutput` 抽取 WAV 的逐帧描述符。
    # 删除标识和时间列，转为 float32，对非有限值保留缺失标记。
    def process_frames(self, wav_path):
        wav_path = Path(wav_path).resolve()
        if not wav_path.is_file():
            raise FileNotFoundError(f"WAV file not found: {wav_path}")
        # 每个任务使用独立的临时目录，防止并行提取时使用同名 `out.csv` 互相覆盖。
        with TemporaryDirectory(prefix="run_", dir=self.tmp_dir) as temporary:
            output = Path(temporary) / "out.csv"
            subprocess.run(
                [str(self.executable), "-I", str(wav_path), "-C", str(self.opensmile_conf),
                 "-lldcsvoutput", str(output)],
                check=True,
                cwd=temporary,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            # openSMILE 的表以分号分隔。
            # 剩余矩阵为 `[声学帧数, 特征数]`，顺序与配置文件定义一致。
            table = pd.read_csv(output, sep=";")
            table = table.drop(columns=["name", "frameTime", "frameIndex"], errors="ignore")
            features = table.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            features[~np.isfinite(features)] = np.nan
            if min(features.shape) == 0:
                raise ValueError(f"No audio frames in {wav_path}")
            return features
