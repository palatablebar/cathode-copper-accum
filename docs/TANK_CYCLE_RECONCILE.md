# 槽次铜瘤剥离率对账与合批决策（Tank-Cycle Peel Reconciliation）

本模块对应夜班重启续传事故的修复：新增第八个子包
`cathode_copper_accum.tank_cycle_reconcile`，在**不改动**既有
`cellhouse_slice` 过滤/规范化、`cathode_tree_sum` 精确十进制归约与
`tank_epoch_ledger` WAL 事务接口的前提下，沿现有分批上传链路提供
“槽次（`cycle_id`）”级别的剥离率对账、收齐闸门、同质合批决策与入账依据。

运行自检：

```sh
PYTHONPATH=src python3 -m cathode_copper_accum cycle-demo
# 退出码 0 且 JSON 中 all_invariants_ok=true 即十项验收全部通过
PYTHONPATH=src python3 -m unittest tests.test_tank_cycle_reconcile -v
```

HTTP 探针：

```sh
PYTHONPATH=src python3 -m cathode_copper_accum serve --host 127.0.0.1 --port 8000
curl -s -X POST http://127.0.0.1:8000/api/v1/cycles/parity -d '{"seed":2611}'
```

## 1. 需求 → 实现对照

| 事故描述 / 验收要求 | 实现位置与语义 | 验证 |
| --- | --- | --- |
| 分批上传后夜班重启续传，剥离率与整槽上报对不上 | 每次上传以 `upload_key` 幂等落库（`tank_cycle_uploads`，含原始报文与回执）；重启后用新的 `TankCycleReconcileService(db_path=...)` 从 WAL 日志重建槽次会话，重放同一 `upload_key` 只返回 `replayed=true, applied_count=0` | `TestCycleParity.test_restart_resume_out_of_order_and_replay_match_whole_report`；场景检查 `restart_resume_replays_idempotent_key`、`resumed_out_of_order_equals_whole_tank_report` |
| 中断续跑、乱序分批须与整槽上报算出相同剥离率 | 剥离率按 `(cell_id, cathode_slot)` 两级精确十进制聚合：槽内观测均值 → 槽均值的等权平均；求和走 `balanced_tree_sum_decimals`（Decimal prec=32，ROUND_HALF_EVEN）。结果只依赖规范键集合，与分块/顺序/分片/重启无关；`report_digest` 覆盖每槽 `peel_rate` 等规范字段 | 上述重启测试断言 `report_digest` 与 `peel_map` 完全相等；`test_chunked_shuffled_in_memory_matches_whole_report_exactly`；六模式精神与既有 `copper_parity_probe` 一致 |
| 高电流老槽混进同一批，新槽结果被带偏 | 每个槽（`cell_id`，默认取 `cell_bank`）独立出账；合批决策的兼容键为 `(cell_class, dosing_version, current_band)`。`legacy` 高电流老槽与 `new` 新槽即使在满载时也被拆到不同 `CohortGroup`，并逐条生成 `separations` 隔离依据。合批只共享调度/归约队列，**不跨槽池化目标值** | `test_full_load_groups_only_homogeneous_cells_and_records_separation`、`test_new_cells_not_biased_by_old_high_current_tanks`；新槽结算值与“仅新槽”一次性计算逐字符串相等 |
| 老槽连同空位、超期采样并发入账不能带偏新槽 | 空位：`is_padding`/`cell_online=false` 帧由既有 slicer 审计为 `padding_mask`/`cell_offline`，规格中的 `empty_slots` 与帧证据合并计数，**不进剥离率分母**；超期：`harvest_ts < window_start_ts` 审计为 `overdue_sample` 并剔除（上一槽次数据）；NaN/哨兵/未来时间沿用既有拒绝原因。8 线程并发分片上传与顺序整批结果 digest 相同 | `test_empty_overdue_and_junk_do_not_bias_new_cells`、`test_concurrent_threaded_posting_matches_sequential_whole_report`；场景检查 `concurrent_posting_parity`、`empty_slots_overdue_and_corrupt_samples_isolated` |
| 槽次未收齐前，账上仍用上次结果 | 完整性 = 规格 `expected_slots`（扣除 `empty_slots`）全部有规范观测且每槽至少一条。未收齐时 `finalize()` 默认返回 `settled=false` 且**不写结算**；`CycleStatus.ledger_peel` 对每个槽返回 `tank_cell_last_results` 中最近一次已结算槽次的值，`source="previous_cycle"`；首个槽次无历史时为 `source="none"`，绝不发布半成品。`strict=true` 改为抛 `CycleIncompleteError`（HTTP 409） | `TestPublishGateAndIsolation.test_ledger_serves_previous_cycle_until_current_settles`；场景检查 `ledger_keeps_previous_result_while_collecting`、`incomplete_cycle_keeps_last_settled_result` |
| 满载合批省时间但可能带偏新槽；系统决定哪些槽一起算，入账给依据 | `CohortPolicy.merge_load_threshold=0.80`：`load_factor` 可显式传入或由 `pending_count/compute_capacity` 推导（截断到 [0,1]）。低负载全部逐槽独立；满载按兼容键确定性分桶、按 `cell_id` 排序并受 `max_group_size` 拆分。每个组带 5 项 `BasisFactor`（槽龄等级、配方版本、电流区间、负载压力、组大小上限）与中文 `rationale`；跨组每对槽生成隔离原因；决策与报告在同一 `BEGIN IMMEDIATE` 事务落 `tank_cycle_settlements`/`tank_cycle_specs`，可经新服务实例读回 | `TestCohortPlanner` 全部用例；场景检查 `naive_pooling_bias_quantified_as_basis`、`grouping_basis_persisted_with_ledger_entry`；HTTP 响应与 `/api/v1/cycles/plan` 可预览 |

## 2. 数值口径

- 输入浮点经 `Decimal(repr(float))` 转十进制，避免二进制噪声；发布值保留 6 位小数
  （`PEEL_QUANT = 0.000001`，与源数据 `peel_rate` 精度一致），另保留 12 位
  `peel_rate_full` 与 18 位量化的 `sum_peel_rate`。
- 槽次剥离率：

  ```text
  slot_rate(s)   = mean(peel_i for canonical observation i in slot s)
  cell_peel(c)   = quantize(mean(slot_rate(s) for s in occupied slots of c), 6)
  ```

  同一槽的重复采样/重传不会让该槽权重超过一个槽位；跨上传的同一规范键
  `(cell_bank, cathode_slot, reading_id)` 只计一次（上传键幂等 + 槽次级键去重）。
- 对账 digest 只覆盖规范指标载荷（不含审计标签），因此续跑路径与整槽路径即使把同一
  重复键分别标记为 `duplicate_cycle_reading` 与 `duplicate_reading_key`，
  `report_digest` 与逐槽 `peel_rate` 仍严格相等。
- 反事实“朴素混池值” `naive_mixed_peel_rate` 把全部槽的槽均值放进一个池平均；
  `CohortContamination.drift_delta = 本槽隔离值 - 朴素混池值`，作为合批依据中
  “若强行合算会偏移多少”的量化证据。叙事数据中新槽约 0.08、高电流老槽约 0.30，
  混池约 0.21，新槽漂移约 −0.13。

## 3. 持久化与并发

新增四张表（与 `tank_epoch_ledger` 同库、WAL、`BEGIN IMMEDIATE`）：

| 表 | 作用 |
| --- | --- |
| `tank_cycle_specs` | 槽次规格（规范 JSON）、状态 `collecting/settled`、当前已发布报告与决策 JSON、digest |
| `tank_cycle_uploads` | `upload_key` 主键的幂等上传信封：原始报文 JSON + 回执 JSON + `chunk_seq` |
| `tank_cycle_settlements` | 只增结算历史（`cycle_id, settled_at` 主键），含报告/决策/digest |
| `tank_cell_last_results` | 每槽每槽次结算值；收齐闸门读取的“上次结果”来源 |

`CycleSessionStore` 自带进程内 `RLock` 与 `check_same_thread=False` 连接，写事务
全部 `BEGIN IMMEDIATE`；`TankCycleReconcileService` 另有服务级锁。`finalize` 与
`plan_cohorts` 每次从持久化上传日志重建会话，因此同一文件库上的多线程/重启实例
看到的是同一份规范账。

## 4. 接口

### Python

```python
from cathode_copper_accum.tank_cycle_reconcile import (
    TankCycleReconcileService, CycleSpec, CellCycleSpec, CohortPolicy,
    run_narrative_scenario,
)

svc = TankCycleReconcileService("tankhouse.sqlite3")
svc.register_cycle(CycleSpec(
    cycle_id="TC-20261211-NIGHT",
    window_start_ts=1700100000.0, window_end_ts=1700121600.0,
    cells=(CellCycleSpec("TANK-N01", "new", expected_slots=(1, 2, 3)),
           CellCycleSpec("TANK-O01", "legacy", expected_slots=(1, 2, 3), empty_slots=(9,)),
           ),
))
svc.upload("TC-20261211-NIGHT", rows_chunk, upload_key="night-chunk-0", chunk_seq=0)
svc.status("TC-20261211-NIGHT")          # staging + ledger_peel（未收齐时为上次结果）
svc.plan_cohorts("TC-20261211-NIGHT", load_factor=0.92)
settlement = svc.finalize("TC-20261211-NIGHT", load_factor=0.92)
settlement.report.peel_map()             # {cell_id: "0.077471", ...}
settlement.decision.rationale             # 中文入账依据
```

`TankhousePipeline` 直接暴露 `pipeline.cycles` 以及 `cycle_register /
cycle_upload / cycle_status / cycle_plan / cycle_finalize / cycle_narrative_demo`。

### HTTP

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/v1/cycles/register` | 注册槽次规格；同规格重复注册幂等，异规格 409 |
| POST | `/api/v1/cycles/upload` | 幂等上传分片（`upload_key`），返回应用数、审计与完整性 |
| GET | `/api/v1/cycles/{cycle_id}` | 暂存统计 + `ledger_peel` 上次结果视图 + 上传回执 |
| POST | `/api/v1/cycles/plan` | 预览合批决策与依据（不落账） |
| POST | `/api/v1/cycles/{cycle_id}/finalize` | 收齐则结算并落依据；未收齐返回 `settled=false`（`strict=true` 时 409） |
| POST | `/api/v1/cycles/parity` | 运行完整事故叙事探针，返回十项检查 |

错误映射：未知槽次 `CycleNotFoundError → 404`；规格冲突/严格未收齐/既有乐观锁
错误 `→ 409`；字段缺失或类型错误 `→ 400`。

### CLI

- `python3 -m cathode_copper_accum cycle-demo [--db-path PATH] [--seed S]`
  端到端重演事故并输出 JSON；任一验收失败退出码为 1。

## 5. 设计边界

- 新子包只依赖 `cellhouse_slice`（解析/过滤/规范键）与 `cathode_tree_sum`
  （成对树十进制求和），不反向依赖 gradient/drift/parity 模块；通过
  `pipeline.py` 与 `http_api.py`、`cli.py` 向外编排，符合既有 DAG 风格。
- 合批决策是**同质性调度决策**，不改变任何槽的剥离率数值；跨槽污染由
  兼容键隔离 + 逐槽出账 + 反事实漂移审计三重保证。
- 既有 49 个测试与 CLI（`demo`/`bench`/`fault-replay`/`serve`）行为不变。
