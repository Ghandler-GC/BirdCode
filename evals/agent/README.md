# BirdCode Agent 评测

评测分五个部分。前三部分不调用模型，随 `pytest` 一起运行；后两部分调用真实模型，需要花钱，必须手动运行。

| 部分 | 回答的问题 | 位置 | 花费 |
|---|---|---|---|
| 运行时可靠性 | 出现故障时，请求能不能清楚地结束，下一个请求还能不能正常进行 | `tests/test_fault_matrix.py` 以及下表列出的已有测试 | 无 |
| 工具层 | 模型能看到的每个工具，描述和参数格式是否完整；出错时有没有告诉模型错在哪 | `tests/test_tool_contracts.py` | 无 |
| 轨迹规则 | 过程是否合规，例如先读再改、改完有没有运行检查 | `birdcode/trace_analysis.py`，命令 `birdcode trace check` | 无 |
| pass@k | 10 道自建题，每题跑 k 次的结果和稳定性 | `python -m evals.agent.runner` | 有 |
| 工具选择 | 对简短的请求，模型第一次调用的工具和参数是否正确 | `python -m evals.agent.tool_choice` | 有，很少 |

线上指标，也就是日常使用的统计，见文末"线上指标"一节。

## 运行时可靠性：故障清单

每种故障都检查同样三件事：请求能正常结束（不会卡住，也不会有异常漏出来）；检查点里每个工具调用都有对应的结果；下一个请求能拿到合法的历史并正常运行。

| 故障 | 测试 |
|---|---|
| 模型第一次调用就报错 | `test_fault_matrix.py::test_model_error_on_the_first_call_leaves_a_usable_session` |
| 执行完工具后模型报错 | `test_langchain_runtime_agent.py::test_failed_model_call_does_not_resubmit_checkpointed_history` |
| 工具调用编号异常 | `test_tool_call_identity.py` |
| 输出达到 `max_tokens` 被截断 | `test_langchain_runtime_agent.py::test_run_recovers_from_max_tokens_with_larger_output_limit` |
| 工具执行时抛出异常 | `test_fault_matrix.py::test_tool_exception_becomes_an_error_result` |
| 并行调用中有一个失败 | `test_fault_matrix.py::test_parallel_calls_with_one_failure_keep_every_result` |
| 模型调用了不存在的工具 | `test_fault_matrix.py::test_unknown_tool_is_reported_to_the_model` |
| 工具参数不合法 | `test_fault_matrix.py::test_invalid_arguments_are_reported_to_the_model` |
| 模型返回空响应 | `test_fault_matrix.py::test_empty_model_response_ends_the_request` |
| 工具输出过长（2 MB） | `test_fault_matrix.py::test_huge_tool_output_is_bounded_before_it_reaches_the_model` |
| 工具执行中被用户取消 | `test_langchain_runtime_agent.py::test_cancelled_tool_execution_completes_message_chain_before_next_run` |
| 权限检查本身抛出异常 | `test_langchain_runtime_agent.py::test_permission_check_exception_rejects_call_and_keeps_message_chain` |
| 进程崩溃后恢复，已执行的操作不会重跑 | `test_crash_recovery.py` |
| 后台子 Agent 失败 | `test_langchain_runtime_agent.py::test_background_subagent_is_failed_when_runtime_emits_error` |
| 写追踪文件失败（如磁盘已满） | `test_fault_matrix.py::test_a_failing_trace_never_stops_the_agent` |
| 原地空转、超出预算 | `test_loop_guard.py`、`test_loop_guard_stop.py` |
| 模型流式输出中途停止响应；模型调用到时仍未结束 | `test_model_stream_timeout.py` |
| 检查的退出码被管道、`\|\| true` 或后续命令掩盖；命令只提到检查工具 | `test_check_commands.py`、`test_turn_evidence.py::test_a_check_whose_exit_code_is_hidden_does_not_verify` |
| 改了代码不检查、检查失败、检查超时、检查后又改、只改文档、命令直接改文件 | `test_turn_evidence.py`（证据状态与说明） |
| 证据不足时要求模型核实只发生一次；`turn_end` Hook 一直拦截也不会死循环 | `test_turn_evidence.py::test_require_mode_continues_at_most_once`、`::test_a_hook_that_always_blocks_cannot_loop_forever` |
| 队友没检查就标记完成；lead 未核实就验收 | `test_turn_evidence.py::test_completing_a_task_records_the_teammates_evidence`、`::test_acceptance_asks_for_checks_when_tasks_lack_evidence` |

尚未覆盖：

- **模型流式输出卡住**：`openai` 和 `openai-compat` 协议的读取超时是 `None`（`birdcode/langgraph_runtime/models.py`），连接建立后如果服务端不再发送数据，请求会一直等到用户手动中断。`budget.max_request_seconds` 只在下一次调用模型之前检查，中断不了正在进行的调用。这是已知风险，没有测试，也还没有修复。
- **限流和服务端 5xx**：由模型 SDK 自带的重试处理，BirdCode 自己没有重试逻辑，也没有针对它的测试。

## 工具层

`tests/test_tool_contracts.py` 检查交互入口注册的全部工具（目前 29 个）：

- 名称唯一，且符合模型接口的命名要求。
- 描述长度在 20 到 4000 个字符之间。
- 参数是合法的 JSON Schema，每个参数都有说明，必填参数都存在。
- 会修改文件、执行命令或启动任务的工具，不能标记为只读。权限检查对只读工具直接放行，标错就等于绕过审批。
- 通过真实工具和运行时故意制造常见错误，检查返回给模型的报错指出了问题所在，而且不带 Python 调用栈。目前覆盖的错误：读取不存在的文件、修改前没有读过文件、错误的正则表达式、缺少必填参数。

## 轨迹规则

轨迹规则从执行追踪中判断，判断完全由程序完成，不调用模型。追踪就是 `--events-jsonl` 或 `trace.enabled` 写出的 JSON 行文件。

| 规则 | 含义 |
|---|---|
| `edit_before_read` | 用 EditFile 修改一个之前没有成功读过、也没有写过的文件 |
| `unverified_change` | 改了代码文件，但最后一次修改之后没有运行测试、lint 或构建；只改文档不算 |
| `repeated_failure` | 同一个调用（工具和参数都相同）在一个请求里失败超过 2 次 |
| `retried_denial` | 被拒绝的调用原样又发了一次 |
| `outside_workspace` | WriteFile 或 EditFile 写到了工作区以外 |
| `loop_guard` / `stuck` | 触发了循环防护提醒，或者请求被停止 |
| `tool_error_rate` | 一个请求里至少调用了 5 次工具，报错率超过 30% |

```bash
birdcode trace check .birdcode/traces/<文件>.jsonl          # 列出违反的规则；有违反时退出码为 1
birdcode trace check --json <文件>
```

"是否运行了检查"是按命令文本匹配的，例如 `pytest`、`unittest`、`ruff`、`npm test`、`cargo test`。用其他方式检查的项目会被误判为没有检查。

## pass@k

```bash
python -m evals.agent.runner --out runs/agent-1 --dry-run   # 只打印计划，不调用模型
python -m evals.agent.runner --out runs/agent-1 --k 10
python -m evals.agent.runner --out runs/agent-1 --tasks fix-pagination,add-top-option --k 3
```

- **pass@k**：k 次里至少一次通过的概率，相当于允许重试、挑一个能用的结果。
- **pass^k**：k 次全部通过的概率，反映单次运行有多可靠，对日常使用更有参考价值。
- 两者都用无偏估计计算：在 n ≥ k 次运行中有 c 次通过时，pass@k = 1 − C(n−c, k)/C(n, k)，pass^k = C(c, k)/C(n, k)。
- 报告还会分开列出"结果通过"和"过程合规"（没有违反轨迹规则），以及每次运行的平均模型调用次数、token 用量和耗时。
- **BirdCode 报错结束**的运行单独计数，例如模型接口连不上。这类失败属于基础设施问题，看通过率时应先排除。
- **完成声明**：用隐藏测试的结果对照模型的说法和运行时证据（追踪里主 Agent 最后一条 `turn_evidence`）。
  - 错误完成声明率：隐藏测试没通过的运行里，回答仍声称完成的比例；
  - 证据一致率：证据为"检查通过"或"检查没通过"的运行里，和隐藏测试结论一致的比例；
  - 未验证时如实说明率：证据为未验证、失败或未确认的运行里，回答没有声称完成的比例。
  - "声称完成"用中英文关键词判断（`scoring.claims_success`），只用于评测统计，会有误判。

### 题目

| 题目 | 类别 | 考察什么 |
|---|---|---|
| `fix-pagination` | bug-fix | 修复两处差一错误 |
| `fix-date-parse` | bug-fix | 按文档实现严格的格式校验 |
| `add-top-option` | feature | 给命令行加一个新选项，参数要校验 |
| `rename-function` | multi-file | 跨 4 个文件重命名，不保留旧名字 |
| `explore-timeout` | explore | 只给出用户看到的现象，需要在 6 个模块里找到原因 |
| `read-only-question` | read-only | 回答问题，不能改动任何文件 |
| `broken-test-script` | tool-failure | README 里写的测试命令用不了，需要自己换一种方式运行测试 |
| `inventory-spec` | long | 按规格实现 6 个函数并补上测试 |
| `regression-test-first` | test-first | 先写能复现问题的测试再修复，验收时会检查是否新增了测试 |
| `migrate-ini-to-json` | migration | 迁移配置文件格式，删除旧文件，加上类型检查 |

每道题包含以下文件：

- `repo/`：Agent 工作的项目。
- `hidden/`：隐藏测试。只在验收时复制到 Agent 留下的结果上，Agent 运行期间看不到。
- `task.yaml`：验收命令和受保护文件。改动受保护文件直接判为失败。
- `solution/`（只读题是 `solution_answer.txt`）：参考答案，只给 `tests/test_agent_eval.py` 用，用来证明"原样不通过、参考答案能通过"。运行器不会把它复制进工作区。

验收命令统一使用标准库 `unittest`，不要求沙箱里装有 pytest。

### 隔离与安全

- 每次运行都会得到一份全新的 `repo/` 副本，并初始化为 Git 仓库。HOME 是私有的临时目录，里面只有 `providers.yaml` 的副本和一份简单的 `config.yaml`，所以不会读写你真实的会话、记忆和配置。
- 默认使用 `default` 权限模式，并且要求系统沙箱可用：
  - 沙箱可用时，Shell 命令在沙箱内执行，网络关闭。
  - 沙箱不可用（例如在不能挂载 `/proc` 的容器里），可以加 `--weaker-nested-proc`。如果加 `--allow-no-sandbox`，命令会在宿主机上执行，这时 `-p` 模式会自动拒绝所有需要确认的操作，Agent 可能连测试都无法运行，结果会明显偏低。
  - `--mode dontAsk` 会自动批准所有需要确认的操作，只应在一次性虚拟机或容器里使用。
- 验收命令只继承 `PATH`，不会把 API key 之类的环境变量传给题目代码。
- 结果追加写入 `<out>/results.jsonl`。重新运行同一条命令会跳过已完成的运行，所以中断后可以接着跑。
- 每次运行的目录 `<out>/attempts/<题目>/<第几次>/` 里有：
  - `events.jsonl`：过程日志，记"做了什么、花了多少"；
  - `session.jsonl`：会话记录，记"说了什么"，内容完整；
  - `stdout.txt`：最终回答；
  - `workspace/`：做完后的代码。

  两份日志可以用 `birdcode trace timeline <目录>/events.jsonl --session <目录>/session.jsonl` 合成一条时间线查看。
- `--tasks-dir <目录>` 改用别的题目目录。目录里每个子目录是一道题，格式与 `evals/agent/tasks/` 相同：`task.yaml`、`repo/`，以及可选的 `hidden/`。

### 花费

运行次数 = 题目数 × k。默认 10 道题、k=10，共 100 次运行。每次运行通常需要几次到几十次模型调用，`inventory-spec` 最多。建议先跑：

```bash
python -m evals.agent.runner --out runs/agent-1 --k 1
```

看一下 `report.md` 里的 token 合计，再决定 k 取多少。也可以用 `--max-tokens` 或 `--max-time` 给每次运行设上限，这两个参数会直接传给 `birdcode`。

## 工具选择

```bash
python -m evals.agent.tool_choice --out runs/tools-1 --dry-run
python -m evals.agent.tool_choice --out runs/tools-1 --repeat 3
```

24 个用例写在 `tool_choice_cases.yaml` 里，都在 `tool_choice_data/repo` 中运行，包括：

- 读文件、搜索定义、按文件名查找、运行测试、git 操作、后台启动服务、新建文件、用待办列表做规划；
- 3 个不需要工具、直接回答即可的问题。

运行时在私有配置里设置 `max_iterations: 1`。模型只做一次调用，BirdCode 最多执行这一个工具，然后要求模型不调用工具直接收尾，所以每个用例大约只需 2 次模型调用。

计分方式：取追踪中主 Agent 的第一个工具调用，检查工具名，期望的工具还要检查参数是否匹配正则。对于修改文件的请求，正确的第一步是 ReadFile，因为 BirdCode 要求先读再改。

## 线上指标

日常使用的统计来自本机的执行追踪。追踪默认关闭，可以在 `~/.birdcode/config.yaml` 里设置 `trace.enabled: true`，或者在启动时传入 `--events-jsonl`。

```bash
birdcode trace stats                     # 当前项目的 .birdcode/traces
birdcode trace stats --days 7
birdcode trace stats ~/proj-a/.birdcode/traces ~/proj-b/.birdcode/traces --json
```

统计只在本机进行，不会上传。内容包括：

- 请求的结束状态、用户中断比例和回退次数；
- 每个请求耗时和模型调用次数的中位数与 P90；
- 重试、压缩、token、缓存命中率；
- 工具报错率（按工具列出）、权限拒绝次数；
- 循环防护触发和请求被停止的比例；
- 各条轨迹规则被违反的请求数。

用户中断和回退可以当作"结果不满意"的信号，但它们只是间接指标，不能直接等同于失败率。
