# 第二章原始结果审计与M01—M08 NoJoint消融

本目录发布“1_论文采用版_最近版”代码对应的实验入口、历史结果审计和40组NoJoint结果。M系列使用论文采用的旧模型；不与后续工件级互斥模型的184条正式记录混合。本次上传没有重新运行求解算法。

## 数据及协议

- 历史代码基线：[`73cd2c7d2a8fefa610226566d754728ce3a98354`](https://github.com/zzhzzq924-lang/Chapter_two/tree/73cd2c7d2a8fefa610226566d754728ce3a98354)。上传分支从此版本创建，求解核心无修改。
- 运行时使用的归档代码字节哈希见[manifest.json](manifest.json)。Git检出会转换部分CRLF/LF，已确认现有核心源码经换行规范化后与实际执行归档一致；运行时字节哈希与Git检出字节哈希不可混淆。
- M01—M08，种子101—105，每组完整算法与NoJoint复用相同的冻结初始解。
- B=3；搜索180秒；单次CP-SAT局部修复上限2秒；workers=1；最大迭代10000。
- NoJoint由原完整B2配置仅移除`kg_joint`；`compute_associations=True`，其余六算子、B2多样性控制、奖励、接受机制及修复配置不变。[preflight.json](preflight.json)逐组保存实际参数、输入哈希和初始选择概率。
- 完整算法40条为历史运行，只读引用；NoJoint40条为本批新增。二者不是同批重跑。运行时限及随机数消费差异不保证相同随机轨迹。

## 完成及验证

40/40个任务完成，任务键唯一并完整覆盖预期集合；40个最终方案在运行后通过指定旧模型的独立验证器，资格恢复数量均不超过3。最终方案与完整Trace的源文件哈希全部检查通过。7项入口测试通过，测试未调用求解器。

完整算法相对NoJoint的字典序配对结果为**17胜、8平、15负**，先比较原始Cmax，再比较恢复资格数。没有用论文均值替代逐种子结果。

|算例|完整B2 Cmax均值±样本标准差|NoJoint Cmax均值±样本标准差|完整B2平均Nrec|NoJoint平均Nrec|
|---|---:|---:|---:|---:|
|M01|46.800±1.789|46.600±2.074|2.8|2.8|
|M02|34.000±0.000|34.000±0.000|2.4|2.2|
|M03|55.200±1.789|55.600±0.548|3.0|3.0|
|M04|26.200±0.447|25.800±0.837|1.2|1.2|
|M05|57.200±1.304|58.400±2.074|3.0|2.8|
|M06|56.000±3.808|55.800±3.701|3.0|3.0|
|M07|53.000±2.236|54.000±2.000|2.4|3.0|
|M08|35.200±1.924|36.600±4.561|3.0|3.0|

表中标准差使用ddof=1，不直接沿用旧论文表中可能使用的总体标准差。未四舍五入的数值见[m_ablation_statistics.csv](m_ablation_statistics.csv)。本报告不据此预先判定联合算子在所有实例中有效。

## 历史M/Z结果审计

[audit_inventory.csv](audit_inventory.csv)列出386个历史任务的记录是否存在，以及Cmax、Nrec、耗时和可行性字段是否可取得，预期任务无缺失。[audit_records.json](audit_records.json)保存逐记录指标及原始文件/行号引用；历史验证状态按源记录保留，不等同于此次重新验证所有历史解。

[audit_statistics.csv](audit_statistics.csv)使用有效记录重新计算均值及样本标准差。Z系列原始加工时间为毫秒，统计换算为秒。Z9 NoJoint样本标准差为47.120648348680426秒，完整B2为0.2683281573000358秒，分别可复算为47.12与0.27。

Z系列NoJoint参考的是`run_baseline_comparison.py:kgcfg`的六算子、知识关联开启方式。旧`run_nine_formal.py`的禁用分支会关闭知识关联，不用于本次M系列消融。

## 文件索引

- [nojoint_runs.jsonl](nojoint_runs.jsonl)：40条新运行指标、实际配置、初始解标识及哈希。
- [solutions/](solutions/)：40份完整最终调度解，逐字节复制，保留源SHA256。
- [paired_results.csv](paired_results.csv)：40组逐种子字典序配对。
- [summary.json](summary.json)：完成数和配对胜平负。
- [validation_report.json](validation_report.json)：任务覆盖、验证状态及复制哈希检查。
- [trace_manifest.json](trace_manifest.json)：40份完整Trace的哈希与迭代数；完整Trace继续保存在本地原输出目录，本次没有上传大型Trace。
- [publication_hashes.json](publication_hashes.json)：发布数据文件哈希。它不包含自身。

公开副本将本机绝对路径替换为`M_SOURCE_ROOT`、`Z_SOURCE_ROOT`、`ARCHIVE_CODE_ROOT`、`LOCAL_OUTPUT`及`PYTHON_EXECUTABLE`。这些是来源位置标签，不是伪造的数据文件。指标、配置数值和最终方案内容均保留；源文件与公开副本的差别及哈希在验证报告中列明。没有上传账户凭据、工作区整个work目录或无关历史结果。

## 入口与恢复

[实验入口](../../experiments/ch2_audit_ablation.py)调用已有`run_kg_alns`及独立验证器，不复制求解核心。入口中的`OLD`与`ZEN`为本机历史数据位置；在其他机器复现前，应将这两个数据源常量映射至真实的历史输入与原始记录，不能以新生成的初始解替代。所需数据路径和哈希见审计、预检清单；缺失或不一致时停止求解。

```powershell
python -B experiments/ch2_audit_ablation.py --help
python -B experiments/test_ch2_audit_ablation.py
python -B experiments/ch2_audit_ablation.py audit --output-dir work/ch2_audit_ablation_new
python -B experiments/ch2_audit_ablation.py run-no-joint --output-dir work/ch2_audit_ablation_new
python -B experiments/ch2_audit_ablation.py summarize --output-dir work/ch2_audit_ablation_new
```

后台入口为[启动脚本](../../experiments/start_ch2_audit_ablation.ps1)，顺序执行audit、run-no-joint、summarize；[进度脚本](../../experiments/show_ch2_audit_ablation.ps1)读取即时状态和日志。有效结果按任务键跳过，失败尝试保留，不覆盖历史文件。求解期间允许单独运行summarize。归档代码目录没有Git元数据，因此实际执行版本以manifest文件哈希记录；本次Git发布提交和历史算法基线分别记录，不冒充运行时Commit。
