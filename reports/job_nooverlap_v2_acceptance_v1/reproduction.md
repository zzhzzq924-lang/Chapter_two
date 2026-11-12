# 复现资料

运行目录：`D:\CODEX\2026-10-28\Chapter_two_job_nonoverlap_m01`

命令：

```powershell
python -B -m unittest tests.test_job_nonoverlap tests.test_job_nonoverlap_acceptance tests.test_joint_action_masks -v
python -B -m j_rqs.job_nonoverlap_random_acceptance
```

运行时 Python：`3.12`；CP-SAT 使用项目当前环境中已安装的 OR-Tools；本次未安装或升级依赖。输入夹具的实例、图谱和合法初始解位于 `fixtures/`，哈希见 `input_manifest.json` 与本报告的 `random_acceptance.csv`。

预实验运行时 HEAD 是 `73cd2c7d2a8fefa610226566d754728ce3a98354`；验收补充代码提交后 HEAD 为 `85dc71698f78e6bb0ea6106b8e0f9e0e3055e954`。两者差异是代码/报告提交时点差异，不是输入数据替换。
