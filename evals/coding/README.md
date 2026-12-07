# BirdCode 编程任务评测适配器

使用 SWE-bench Verified 的真实仓库问题，通过 BirdCode 正常的 `-p` 入口生成代码改动，再交给官方测试程序验收。

## 当前准备结果

本机任务包在 `/root/birdcode-evals/coding/verified-35-v1/`。

- 官方数据集为 `SWE-bench/SWE-bench_Verified`，来源 split 为 `test`。
- 固定数据版本为 `78f471bf655a3137b2e8a75af1501690ec009ec3`。
- 先按 `instance_id` 排序，再使用随机种子 42 打乱。前 5 题作为本地 `debug`，随后 30 题作为本地 `test`，两组题目互斥。这些是本项目划分，官方 Verified 原始数据全部属于 test。
- 任务包同时保存当前 BirdCode 源码和锁文件的快照。原始导出数据、快照、问题文本与评分数据的校验值用于识别配置漂移。
- 已在装有 Docker 的服务器上完成真实运行和官方评分，100 题的结果见[主 README](../../README.md#关键数据)。

## 数据与执行隔离

| 文件或目录 | 用途 |
| --- | --- |
| `manifest.json` | 数据版本、抽样规则、任务编号、分组和代码快照校验值 |
| `tasks/<instance_id>/prompt.txt` | 提供给 BirdCode 的问题与执行要求 |
| `build/` | BirdCode 源码、锁文件和 Dockerfile，作为容器构建上下文 |
| `evaluation.jsonl` | 官方完整任务记录，包含标准补丁及验收测试，仅由评分端读取 |

每题从官方任务镜像构建 BirdCode 执行镜像，保留仓库已有的测试依赖。BirdCode 使用单独的 Python 3.12 环境。执行前重置到题目指定版本，并重建仓库的 Git 历史，移除上游后续提交的可见性。

Agent 容器接收问题文件和专用模型配置。评分数据及宿主上的其他任务均保留在容器外。模型服务网络仍可访问，公开题目存在被模型预先见过的可能，应将结果表述为固定公开题集上的系统表现。

## 1. 准备数据和源码快照

适配器读取官方数据导出的 JSONL，完整字段应保留。可用独立的数据环境执行以下导出。

```python
import json
from datasets import load_dataset

revision = "78f471bf655a3137b2e8a75af1501690ec009ec3"
dataset = load_dataset("SWE-bench/SWE-bench_Verified", revision=revision, split="test")
with open("verified-source.jsonl", "x", encoding="utf-8") as stream:
    for row in dataset:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
```

在 `/root/birdcode` 中准备一个新的目录。

```bash
.venv/bin/python -m evals.coding.benchmark prepare \
  --input /root/birdcode-evals/coding/verified-source.jsonl \
  --output /root/birdcode-evals/coding/verified-35-v2 \
  --revision 78f471bf655a3137b2e8a75af1501690ec009ec3
```

已有目录会被拒绝覆盖。中断的准备目录缺少最终 manifest，应使用新目录重新准备。当前代码或配置发生变化后，应重新生成源码快照并记录新版本。

## 2. 预览运行

此命令读取固定任务清单，打印分组、镜像和 Docker 客户端是否存在。连接 Docker 引擎的检查在实际执行前进行。

```bash
.venv/bin/python -m evals.coding.benchmark run \
  --prepared /root/birdcode-evals/coding/verified-35-v1 \
  --output /root/birdcode-evals/coding/debug-run-01
```

默认组为 `debug`。使用 `--split test` 可预览随后 30 题。默认预览的模型调用数为 0，输出运行目录仅在实际执行时创建。

## 3. 后续执行入口

实际运行需要 Docker CLI、可访问的 Docker daemon、构建时的网络连接，以及一个只包含单个服务的专用 `providers.yaml`。该文件应包含模型、服务地址、协议和 API key，并按 0600 权限保存。运行记录只保留服务的非密钥字段。

以下命令带有 `--execute`，会启动真实 BirdCode 并产生模型调用费用，应在运行预算和时间安排确认后使用。

```bash
.venv/bin/python -m evals.coding.benchmark run \
  --prepared /root/birdcode-evals/coding/verified-35-v1 \
  --output /root/birdcode-evals/coding/debug-run-01 \
  --providers /absolute/path/providers.coding.yaml \
  --timeout 3600 \
  --execute
```

默认每题串行执行；`--workers N` 同时运行 N 题，每题仍在各自的一次性容器中，并发数记录在 `settings.json` 的 `workers` 中。题目之间互不共享状态，并发只改变完成顺序，`predictions.jsonl` 仍是每题一行。并发时按 Ctrl-C 会停止所有正在运行的容器，收集日志并删除容器，未完成的题记为 `cancelled`，尚未开始的题不再启动、计入未尝试。并发数受机器内存（每题 4 GiB）和模型服务限速约束，共用服务器上建议从 4 开始。每个容器限制为 4 GiB 内存、1024 个进程；不限制 CPU，因为评测服务器的 rootless Docker 没有 cpu cgroup 控制器，加 `--cpus` 容器无法启动。镜像构建超时为 1800 秒，模型任务时间上限单独计时。默认不限制模型调用次数，需要时用 `--max-model-calls` 设置；`--timeout`（默认 3600 秒）只是防止单题卡死的外层兜底。

rootless Docker 只能在容器里使用账号的从属 ID 范围（通常 65536 个）。SWE-bench 的 matplotlib 镜像里，`/testbed/build/qhull-2020.2` 下的文件属主是 197609:197121，超出这个范围，`docker pull`、`docker run`、镜像构建和官方评分都会报 `failed to Lchown ... invalid argument`。没有 root 权限时，用下面的命令把这些文件的属主改成 root，再以原名重新导入；只重写含越界属主的层，其他层原样保留。不加 `--execute` 时只打印计划。本机已经有这个镜像时用 `docker save` 导出，没有时（`docker pull` 已经失败）用 `docker buildx` 下载并导出，不经过解包。工作目录需要能放下两份最大的镜像。

```bash
.venv/bin/python -m evals.coding.image_owners --work-dir /path/with/space \
  swebench/sweb.eval.x86_64.matplotlib_1776_matplotlib-22871:latest --execute
```

有管理员权限时，更干净的做法是扩大 `/etc/subuid` 和 `/etc/subgid` 中该账号的范围，然后重启 rootless Docker。

Agent 在容器内使用题目自带的 conda `testbed` 环境：BirdCode 会从工具环境中过滤 `BASH_ENV`，镜像里 `/root/.bashrc` 中的 `conda activate testbed` 因此不会生效，所以运行器先读取激活后的 `PATH`，再通过 `docker exec --env PATH=...` 传给 Agent，并记录在 `record.json` 的 `task_path` 中。环境构建耗时与 Agent 执行耗时分开记录。

评测固定使用 `bypassPermissions`，文件和进程隔离由一次性 Docker 容器提供。这组配置用于测量该权限条件下的编程能力。BirdCode 权限和 Bubblewrap 的效果由原有 `evals/security/` 单独评测。

超时后先停止容器（结束 Agent 和它启动的所有命令），再重新启动空闲容器，导出截止时已有的修改作为补丁，状态记为 `timeout`，随后收集日志并删除容器。所有尝试，包括环境错误、模型错误、空补丁和超时，均保留在结果中。中断的运行可以在新输出目录重跑，保留原目录供复查。

任务仓库重建 Git 历史时保留原有已跟踪文件清单，确保 `.gitignore` 匹配的已跟踪文件仍能进入基线和最终补丁。日志截断在 UTF-8 字符中间时，保留前面完整行的用量并标记 `partial_event_log`。缺少结束记录的正常退出进程归为 `event_log_error`。

运行命令在环境错误、`event_log_error` 或容器清理失败时返回退出码 1，取消时返回 130。Agent 错误和超时分别记录在结果状态中，任务是否解决由官方评分确定。

## 4. 导出与官方验收

| 运行产物 | 内容 |
| --- | --- |
| `settings.json` | 数据、源码快照、模型、权限、预算和资源限制 |
| `<instance_id>/record.json` | 执行状态、补丁、调用与用量统计、清理情况 |
| `<instance_id>/events.jsonl` | 过程日志：模型调用的用量与耗时、工具调用、权限决定（长内容截断） |
| `<instance_id>/session.jsonl` | 会话记录：任务原文、模型回复、完整的工具参数与输出；删除容器前从 `/testbed/.birdcode/sessions/` 拷出，`record.json` 的 `session_log` 标明是否拿到 |
| `<instance_id>/agent.log` | Agent 终端输出 |
| `<instance_id>/patch.diff` | 相对固定初始代码的完整改动，覆盖已提交、暂存、新增和删除文件 |
| `predictions.jsonl` | Agent 产出的 `instance_id`、`model_name_or_path`、`model_patch`；评分时另存去掉官方测试文件后的副本（见第 4 节） |
| `summary.json` | 计划题数、未执行题数、是否完整结束、执行状态分布、已记录 Token 与调用数、耗时中位数 |

`completed` 表示进程正常结束且事件日志有结束记录。问题解决数量由独立的官方验收报告给出，执行汇总中的 `resolved` 在评分前为 `null`。

评分依赖 `swebench`，建议安装在单独的评分环境中。官方当前接口支持以本地 JSONL 作为任务来源，因此验收以准备时冻结的 `evaluation.jsonl` 为准，评分时另存一份限制了测试线程数的副本（见下文）。

下面命令先输出官方评分命令供查看。

```bash
.venv/bin/python -m evals.coding.benchmark grade \
  --prepared /root/birdcode-evals/coding/verified-35-v1 \
  --predictions /root/birdcode-evals/coding/debug-run-01/predictions.jsonl \
  --python /absolute/path/grader-venv/bin/python \
  --run-id birdcode-debug-01
```

评分前会把模型补丁里官方测试补丁也写入的文件去掉，另存为 `predictions.<run-id>.jsonl` 交给官方评分程序，去掉的文件按题记录在 `dropped-test-files.<run-id>.json`；`predictions.jsonl` 保持 Agent 产出的原样。原因是官方评测脚本先用一条 `git checkout <base> <测试文件>` 还原这些文件，再应用测试补丁；测试补丁新建文件时这条命令整体失败，模型自己版本的测试文件会挡住测试补丁，正确的修复也会被判失败。这些文件官方本来就会还原，去掉它们不改变被评分的源码改动。

评分用的题目数据另存为 `evaluation.<run-id>.jsonl`：在每题官方评测脚本的第一行之后加一行 `export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8`，其余字段和脚本内容不变；冻结的 `evaluation.jsonl` 不改。原因是 OpenMP 和 BLAS 默认按可见核数开线程，在多人共用的 80 核服务器上，`scikit-learn__scikit-learn-14710` 的官方测试跑满 1800 秒超时，同一份补丁限制为 8 线程后 7 秒通过全部 80 个测试。这一设置只改变这些库的线程数，和官方排行榜的评分环境不完全相同，对比公开数字时需要说明。Agent 答题阶段没有这项限制：BirdCode 的 Bash 工具只向命令传递最小的环境变量集合，容器上设置的线程变量传不到 Agent 运行的测试。

后续执行评分时追加 `--execute`。评分程序固定在 `predictions.jsonl` 所在的运行目录中执行，官方的每题结果写到该目录的 `logs/run_evaluation/<run-id>/<模型名>/<题号>/report.json`，汇总报告也写在该目录。换补丁或重跑时使用新的 `run-id`，避免复用官方评分缓存。应保留官方 `report.json`、`test_output.txt` 与执行日志，单独检查环境错误。

## 5. 汇总成功率、Bad Case 与费用

官方评分完成后，用同一个 `run-id` 合并结果：

```bash
.venv/bin/python -m evals.coding.benchmark report \
  --run-dir /root/birdcode-evals/coding/debug-run-01 \
  --run-id birdcode-debug-01 \
  --price-input 1.0 --price-cache-hit 0.1 --price-output 4.0
```

价格单位为美元/百万 Token，按运行时服务的实际价目表填写，示例数字仅作格式说明。三个价格需同时提供；`--price-cache-write` 可选，未提供时按输入价格计算。没有价格时费用为 `null`。

输出 `results.<run-id>.json`（完整数据）和 `report.<run-id>.md`（可读报告）。

- **成功率**：成功题数 ÷ 计划题数。成功只以官方 `resolved` 为准；未执行、环境错误、缺少评分的题都留在分母中，并单独统计“非 Agent 原因失败”。
- **结果分类**：每道计划题只归入一类，按以下顺序判定：

| 分类 | 含义 |
| --- | --- |
| `resolved` | 官方判定解决，即使 Agent 进程以错误结束 |
| `not_attempted` | 没有执行记录 |
| `environment_error` / `event_log_error` / `cancelled` | 执行环境、事件日志或人工取消导致 |
| `timeout` | 超过任务时间上限 |
| `model_call_limit` | 达到模型调用次数上限 |
| `agent_error` | 模型服务或运行时报错 |
| `empty_patch` | 正常结束但没有代码改动 |
| `grading_missing` / `grading_error` / `grading_infra_failure` | 缺少官方结果、结果无效或评分环境故障 |
| `patch_apply_failed` | 补丁无法应用到原始代码 |
| `regression` | 目标测试通过，但原有测试被改坏 |
| `tests_failed` | 目标测试未通过 |

- **诊断信号**（从主 Agent 事件日志计算）：工具调用数与报错率、同一工具同样参数的最多调用次数与最长连续次数、上下文压缩次数、重试次数、派生子 Agent 次数和错误信息。事件日志里的工具参数有长度截断，重复次数可能把只在截断部分不同的调用算成相同。
- **耗时**：Agent 执行耗时的中位数、平均值和最大值，不含镜像构建。
- **轨迹规则**：每题的过程日志按 `birdcode trace check` 的规则检查（先读再改、改完运行检查、重复失败、写出工作区等，说明见 [Agent 评测](../agent/README.md)），报告列出能检查的题数、过程合规的题数和每条规则涉及的题数。日志缺失或没有请求记录的题不参与。评测使用 `bypassPermissions`，`retried_denial` 基本不会出现。

两份日志可以合成一条时间线查看：

```bash
birdcode trace timeline <instance_id>/events.jsonl --session <instance_id>/session.jsonl
```

## 指标范围

- 当前事件日志的模型用量范围为主 Agent，子 Agent 的模型调用不写入该日志。题目提示要求主 Agent 执行；派生过子 Agent（`Agent`、`TeamCreate`）或日志不完整的题标记为 `usage_complete: false`，汇总报告其题数，这些题的 Token 与费用偏低。
- 缺失日志的用量为 `null`。汇总同时报告 `tasks_with_usage`，部分日志的数字只能作为已记录用量。
- `run` 产生的 `summary.json` 不含费用与成功率；两者由 `report` 根据官方结果和显式价格生成。
- SWE-bench 主要验证缺陷修复。功能开发、上下文压缩和中断恢复需要相应任务及单项对照，后续分别建立。
- 首轮 5 题用于调通，30 题在配置冻结后用于最终报告。输出应标明“Verified 固定 30 题子集”。

## 离线验证

```bash
.venv/bin/python -m pytest tests/test_coding_eval.py tests/test_coding_eval_report.py tests/test_events_jsonl.py -q
.venv/bin/python -m ruff check evals/coding
```

`test_coding_eval_report.py` 使用按 `swebench` 5.0.2 格式合成的官方每题报告，检查结果合并、计划题分母、缺失和无效评分、全部结果分类、价格参数、子 Agent 用量标记、重复调用统计以及评分程序的工作目录。

测试使用合成任务、本地 Git 仓库和模拟 Docker 返回值，检查命令入口、数据隔离、漂移校验、完整补丁、超时清理、失败题保留和统计口径。补丁测试覆盖被忽略的已跟踪文件，以及带空格、换行、方括号和前导连字符的文件名；异常测试覆盖截断的 UTF-8 日志、清理失败和命令退出码。

## 上游参考

任务定义及验收格式采用 SWE-bench 官方文档。Docker 任务镜像命名和 `BASH_ENV=/root/.bashrc` 的测试环境约定参考 mini-SWE-agent 的官方运行配置。本目录的批量适配代码为 BirdCode 实现。

- [SWE-bench Verified](https://www.swebench.com/verified.html)
- [数据字段](https://www.swebench.com/SWE-bench/guides/datasets/)
- [官方评分流程及结果解释](https://www.swebench.com/SWE-bench/guides/evaluation/)
- [mini-SWE-agent 批量运行](https://mini-swe-agent.com/latest/usage/swebench/)
