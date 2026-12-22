# MEGUMI 科研复算资料

本版公开两篇工作论文的模拟数据、专用 CUDA 源码和 CPU 复算程序。论文仍在核对数值，尚未经过同行评审。

下载并解压 [完整复算包](https://github.com/qy-777/megumi-research/releases/download/replication-v0.5.0/megumi-replication-v0.5.0.zip)，在目录内运行 `python -I reproduce.py`。只需 Python 3.10 或更新版本。程序检查哈希和分片结构，按世界对 16 轮取均值，再比较制度。各实验的世界编号不能直接跨实验拼接。

研究一在 256 人、3% 探索下限的条件下，个人准确率提高 0.511 个百分点，集体错误率提高 0.988 个百分点。研究二中，联合派单的净福利在 4,096 个世界中有 2,827 个严格高于另两种派单规则。详见[复算结果](results.json)及[字段、种子和原稿差异说明](README.md)。本版验证了从逐世界统计到汇总的计算，未重新运行 GPU 模拟。
