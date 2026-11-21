# Zenodo IPPS 典型实例构建

本目录保存第一阶段生成的结构化实验实例和可复现转换脚本。

- 数据源：Zenodo DOI 10.5281/zenodo.15131252
- 选取工件：job_1、job_2、job_7、job_8、job_10
- 标准化实例：5 个工件、8 台机器、6 类工艺类别
- 路线：保留源网络转录得到的候选路线，并按确定性规则选择实验路线
- 资格：`B=1` 的模拟资格恢复扩展，不是Zenodo原始观测

运行：

```powershell
python -B work/zenodo_ipps_case/run_pipeline.py
python -B -m unittest tests.test_zenodo_ipps_case -v
```

本阶段仅进行数据转换、图谱构建和结构验证，不运行CP-SAT或KG-ALNS。源PDF和渲染图片未纳入Git；其MD5/SHA-256记录保存在 `data/original_operations.json` 和 `data/source_mapping.csv`。
