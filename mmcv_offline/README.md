# MMCV 本地源码

RTX 5060 使用 `mmcv-full-1.7.2.tar.gz`，本机文件 SHA-256 为 `aa276a2c68fa84db9bbcdcf6ae941e30f0cb4a7f175bd283516669e00bab3759`。原 Quadro 环境使用以下文件。

- `mmcv-full-1.6.0.tar.gz`：未修改的 PyPI 官方源码，554896 字节，约 542 KiB。
- 用途：需要时手动编译 MMCV 1.6.0 CUDA 算子；已有可用算子时不重复构建。
- 步骤见 [MMCV 1.6.0 手动编译](../docs/MMCV1.6.0_手动编译.md)。

下载来源：[PyPI 发布页](https://pypi.org/project/mmcv-full/1.6.0/)。交付端已按 [官方发布元数据](https://pypi.org/pypi/mmcv-full/1.6.0/json) 核对 SHA-256：

```text
2ac60fb2ff75ef93c53b68f10a095a4929d67aedbd95c02641e1e5258d12b874
```

旧 1.7.0 源码和 cu121 编译脚本已移至交付目录外的开发备份，不用于当前 Python 3.8 / Torch 1.11 / MMCV 1.6.0 基准。

这里仅是 MMCV 源码，不包含完整 Python 依赖、系统 CUDA Toolkit 或通用预编译 wheel；没有安装或修改目标机环境。
