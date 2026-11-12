# 测试结果

- `python -B -m unittest tests.test_job_nonoverlap -v`：6/6 通过。
- `python -B -m unittest tests.test_job_nonoverlap tests.test_cdr_scheduler tests.test_process_kg_route_reasoning -v`：35/35 通过。
- `python -B -m unittest tests.test_joint_action_masks tests.test_ga_vns_schedulers -v`：20 项通过，1 个错误；错误是隔离 Worktree 未复制 `work/phase6_medium_benchmark_v1/initial_solutions/KG_MED_M02_seed101.json`。
- 完整 `unittest discover`：280 项，3 failures、10 errors。失败均来自隔离 Worktree 中未提供的历史 M03--M08、phase5 外部数据/协议，另有依赖旧模型状态的 OPTIMAL 断言；没有将这些环境缺口伪装成算法通过。

完整原始输出保存在 Worktree 根目录的 `full_test_log.txt`，未纳入提交。
