# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`、`cycle-demo`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

槽次剥离率对账事故演练（重启续传/乱序分批一致性、老槽-新槽隔离、收齐闸门、合批依据）：

```sh
PYTHONPATH=src python3 -m cathode_copper_accum cycle-demo
```

输出 JSON 中 `all_invariants_ok=true` 且进程退出码为 0 即十项验收全部通过；专项测试见 `tests/test_tank_cycle_reconcile.py`。
