# Zenodo 九组实例构建与正式实验入口

本目录对应 Z1–Z9 固定订单矩阵。实例和确定性初始解已生成并通过独立可行性验证；正式180秒运行、kg_joint禁用消融和Z2/Z3/Z8预算敏感性运行必须以JSONL实际记录为准，未完成的记录不会写入正式统计。

## 订单矩阵

Z1=(1,1,1,1,1)，Z2=(2,2,2,2,2)，Z3=(3,3,3,3,3)，Z4=(3,3,2,1,1)，Z5=(1,1,2,3,3)，Z6=(5,5,2,2,1)，Z7=(1,2,2,5,5)，Z8=(4,4,4,4,4)，Z9=(6,6,4,2,2)。

## 运行入口

`work/zenodo_ipps_case/stage2/start_nine_formal.ps1` 支持独立PowerShell终端、即时追加JSONL和断点续跑。例如：

```powershell
& .\work\zenodo_ipps_case\stage2\start_nine_formal.ps1 -Mode b2 -Budget 1 -Seconds 180
```

`run_nine_formal.py` 以 `scenario|seed|mode|budget|seconds` 作为唯一任务键，已完成任务会跳过。

验证记录见 `work/zenodo_ipps_case/nine_cases/nine_case_validation.json`。
