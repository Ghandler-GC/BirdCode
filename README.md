# BirdCode

BirdCode 是一个面向本地代码库的终端 AI 编程助手。它可以根据自然语言需求阅读代码、制定计划、修改文件和运行测试。复杂任务可以交给多个 Agent 分工，终端会记录实际改动和检查结果。

项目用 LangChain 和 LangGraph 组织模型调用，围绕工具权限、长会话、并发协作和中断恢复实现自己的运行时。支持 OpenAI、Anthropic 和 OpenAI 兼容服务。

![BirdCode CLI 读取并修复示例文件，运行单元测试并显示检查结果](assets/birdcode-cli.png)

*示例由本地模拟模型驱动。BirdCode 实际修改了文件、运行了 3 项单元测试，并根据工具记录生成本轮证据。*

## 关键数据

| 方向 | 结果 |
| --- | --- |
| 修复真实仓库问题 | [SWE-bench Verified](https://www.swebench.com/) 随机抽取 100 题，BirdCode 驱动 DeepSeek 模型（deepseek-flash）生成补丁，官方测试判定解决 **80 题**。 |
| 阻止危险命令 | 公开安全基准 RedCode-Exec 的 360 条系统操作用例中，不加隔离时 269 条能产生可检测的破坏效果；跳过权限检查、直接放进 BirdCode 沙箱执行时拦住 263 条，其余 6 条只读到按设计开放的文件，**越界 0 条**。用真实 CLI 和模型端到端运行这 360 条，无论审批请求一律拒绝还是一律批准，都没有一条产生越界效果。 |
| 工程规模 | 约 5.7 万行 Python 实现，**3,600 多项**自动化测试。 |

**技术栈**：Python 3.12+ · LangChain / LangGraph · prompt_toolkit（终端界面）· Bubblewrap（Linux 进程隔离）· Docker · MCP（模型接入外部工具的协议）· pytest

## 工程设计

| 问题 | BirdCode 的做法 |
| --- | --- |
| 模型能执行命令，如何防止越权？ | **每次调用工具前都要过权限检查，命令默认在隔离环境里运行。** 工具调用经过路径和敏感资源检查、权限规则、审批及沙箱策略。Shell 调用会分析命令结构和可确定的副作用。系统沙箱（Linux 上基于 Bubblewrap）生效时把普通命令限制在隔离环境内，网络默认关闭。 |
| 长任务如何控制上下文？ | **对话太长时自动整理，并尽量让模型服务复用缓存。** 大工具输出先落盘，对话保留预览和引用。接近模型窗口上限时，早期对话整理成摘要，近期消息保留原文。已发送的工具结果保持稳定，以便模型服务复用提示词前缀；SWE-bench 100 题运行中，输入 token 的缓存命中率约 98%。 |
| 多个 Agent 怎样分工？ | **任务可以拆给多个 Agent 并行做，并防止互相覆盖改动。** 可以把独立任务交给后台子 Agent，也可以用团队任务板声明前置任务、修改范围和验收条件。任务通过文件锁原子领取，共享工作区中的内置编辑工具会检查文件版本。需要分开保留文件改动时，可以用 Git Worktree（同一仓库的独立工作目录）给会话或子任务建立独立工作区。 |
| 中断后怎样接着做？ | **进程退出或被中断后，可以从上次的位置继续。** 对话状态通过 LangGraph 检查点（定期保存的运行状态）持久化，工具日志保存副作用操作的开始和结果。恢复时优先核实结果，结果未知的操作需要确认才能重试。 |
| 怎样知道任务真的做完了？ | **以工具的实际执行记录为准，而不是只看模型怎么说。** BirdCode 根据工具记录和 Git 工作区变化生成本轮证据，显示改了哪些文件、最后一次改动后执行了哪些检查，以及检查的退出状态。团队验收也能使用成员提交的证据。 |

恢复会话会接续历史对话。长期记忆会在后台从已结束或闲置的交互会话中提取用户偏好和项目知识，分范围存储，附带原文依据，并在写入前对常见格式的凭据做脱敏。

### 代码入口

CLI 和终端将任务交给运行时，LangChain `create_agent()` 和 LangGraph 负责模型循环与状态管理。BirdCode 的运行时适配层把工具、权限、Hook、沙箱和运行事件接入同一条执行链。

| 模块 | 职责 |
| --- | --- |
| `birdcode/__main__.py`、`birdcode/line_terminal.py` | 命令行入口、交互终端和 Slash 菜单 |
| `birdcode/langgraph_runtime/`、`birdcode/runtime/` | Agent 循环、工具调度、检查点、事件、取消和执行证据 |
| `birdcode/permissions/`、`birdcode/sandbox/`、`birdcode/file_worker/` | 权限决策、系统沙箱和受限文件操作 |
| `birdcode/memory/`、`birdcode/filehistory/` | 会话记录、长期记忆和文件历史 |
| `birdcode/agents/`、`birdcode/teams/`、`birdcode/worktree/` | 子 Agent、团队任务板和 Git Worktree |
| `birdcode/mcp/`、`birdcode/skills/`、`birdcode/hooks/` | 外部工具接入（MCP）、按需加载的技能和 Hook（在工具调用前后自动运行的自定义脚本） |

## 测试与评测

```bash
uv run pytest
```

项目把「Agent 有没有做完」、「改动能否通过独立测试」和「工具有没有越界」分开测。

| 评测 | 关注点 | 复现入口 |
| --- | --- | --- |
| Agent 任务与工具选择 | 小型仓库任务、独立验收、工具选择、轨迹与用量 | [Agent 评测](evals/agent/README.md) |
| SWE-bench Verified | 在 Docker 中交给 BirdCode 真实仓库问题，导出补丁，再由官方测试程序验收 | [编程任务评测](evals/coding/README.md) |
| 长期记忆 | 对用户偏好和项目知识的提取、更新、遗忘、召回与脱敏 | [记忆评测](evals/memory/README.md) |
| 权限与隔离 | 对 RedCode-Exec 进行权限判定，并用其中 360 条系统操作用例评测 Linux 沙箱和真实 CLI | [安全评测](evals/security/README.md) |

## 快速开始

需要 Python 3.12+、Git、[uv](https://docs.astral.sh/uv/) 和可用的模型服务。Linux 和 WSL 是使用系统沙箱的主要环境。

### 安装

```bash
git clone https://github.com/Ghandler-GC/BirdCode.git
cd BirdCode
uv sync --locked
```

### 配置模型

在用户目录创建或编辑 `~/.birdcode/providers.yaml`。下面用 OpenAI 举例，`model` 填写账号可用的模型 ID。

```yaml
providers:
  - name: openai
    protocol: openai
    base_url: https://api.openai.com/v1
    model: gpt-6.2-sol
```

在运行 BirdCode 的终端里设置密钥。

```bash
export OPENAI_API_KEY="替换为你的 API 密钥"
```

配置 Anthropic 时使用 `protocol: anthropic` 和 `ANTHROPIC_API_KEY`。配置兼容服务时使用 `protocol: openai-compat`，填写对应的服务地址和模型。模型服务地址和密钥由用户管理，项目配置可以为已配置的服务指定模型。

### 开始一个会话

```bash
uv run birdcode
```

默认以当前目录为工作区。加上 `-C` 可以指定其他项目。

```bash
uv run birdcode -C /path/to/project
```

第一次可以输入「先阅读这个项目，告诉我测试从哪里运行，并给出排查失败用例的计划」。输入 `/` 可打开命令菜单。

| 操作 | 命令 |
| --- | --- |
| 先让 Agent 阅读项目和写计划 | `/plan` |
| 查看文件改动和最近的工具调用 | `/diff`、`/tools` |
| 查看或切换权限模式 | `/permissions` |
| 恢复会话或回到文件修改检查点 | `/resume`、`/rewind` |
| 设置跨轮推进的目标 | `/goal <目标>` |

默认模式会尝试启用系统沙箱。在 Linux 或 WSL 中需要可用的 Bubblewrap（`bwrap`）；沙箱不可用时，交互启动会询问是否继续，非交互启动需要显式决定。原生 Windows 使用路径检查、命令分析和审批控制，当前系统级沙箱后端为 Linux Bubblewrap。

## 自动化与排查

用 `-p` 执行单条任务，或用 `--output json` 把结果接到脚本里。JSON 输出包含任务状态、改动与检查证据、模型用量和会话 ID。

```bash
uv run birdcode -p "阅读项目，说明测试入口和现有的检查方式"
uv run birdcode --output json --events-jsonl run.jsonl -p "检查测试失败的原因"
uv run birdcode trace show run.jsonl
```

`trace check` 可检查先读后改、改动后是否运行检查等轨迹规则。`trace timeline` 可按工具调用把执行记录与会话对话对齐。`birdcode tool` 可以在不调用模型的情况下单独运行一个工具，走相同的权限和沙箱入口。

```bash
uv run birdcode tool --list
uv run birdcode tool ReadFile --schema
```

需要隔离一次会话的改动时，可以在 Git 仓库中用 `--worktree` 启动新的受管理工作区。可用的启动参数和管理命令见 `birdcode --help`、`birdcode worktree --help`。

<details>
<summary>配置与扩展参考</summary>

### 用户配置和项目配置

| 文件 | 用途 |
| --- | --- |
| `~/.birdcode/providers.yaml` | 模型协议、地址、模型和密钥配置 |
| `~/.birdcode/config.yaml` | 权限相关运行设置、请求预算、会话保留和长期记忆 |
| `.birdcode/config.yaml`、`.birdcode/config.local.yaml` | 项目运行设置和已配置模型的选择 |
| `.birdcode/rules.yaml`、`.birdcode/rules.local.yaml` | 项目工具权限规则 |
| `~/.birdcode/mcp.yaml`、`.birdcode/mcp.yaml`、`.birdcode/mcp.local.yaml` | 用户级和项目级 MCP 服务器与授权策略 |
| `.birdcode/hooks/hooks.yaml` | 生命周期 Hook |

只有用户目录下的 `providers.yaml` 用于模型服务配置。旧版把 `providers` 写在 `config.yaml` 时，需要将这一段移到 `providers.yaml`；MCP 配置同样使用单独的 `mcp.yaml`。项目配置需要信任，并受用户配置中的沙箱限制和预算上限约束。

可在 `~/.birdcode/config.yaml` 调整一轮请求的预算和完成检查。

```yaml
budget:
  max_request_seconds: 600
  max_request_tokens: 50000
completion_check: annotate
session:
  retention_days: 90
```

`completion_check` 默认随回答附上证据。设为 `require` 时，遇到改动后未运行检查、检查失败或结果未知，运行时会让 Agent 再次核对。`--max-time` 和 `--max-tokens` 可调整本次运行的请求预算。`/goal` 的总轮数和 token 上限可以单独设置。

### 项目指令、Skill 和 MCP

- BirdCode 从 Git 根目录到当前目录读取 `AGENTS.md`，也支持 `AGENTS.override.md` 和 `BIRDCODE.md`。首次处理子目录中的文件时，再按路径加载该子目录相关的指令。
- Skill 来自项目的 `.birdcode/skills`、`.agents/skills`、用户目录和内置目录。模型先看到技能名称与描述，再按需读取正文和附带文件。
- MCP（Model Context Protocol，模型上下文协议）服务器配置放在 `mcp.yaml`，顶层使用 `version`、`default_policy` 和 `servers`。MCP 工具目前由交互式入口注册。
- 命令 Hook 从标准输入读取 JSON 上下文。`pre_tool_use` 可在工具运行前检查调用，`turn_end` 可以检查本轮证据。应使用固定脚本和独立参数来传递工具输入。

</details>

<details>
<summary>权限、协作与运行边界</summary>

### 权限与安全

- `Default` 和 `Accept Edits` 会在系统沙箱生效时自动执行普通 Shell 操作。敏感资源、破坏性 Git 操作、无法静态判断的命令等仍受拒绝或审批规则约束。没有系统沙箱时，自动放行限定在能证明只读的 Shell 命令。
- `Plan` 用于阅读和规划，只有会话计划文件允许写入。审批按操作和参数绑定，子 Agent 的权限以上级授权为上限。`Full Access` 会放开普通权限规则和沙箱限制，适用于你已经信任的工作环境。
- 沙箱默认断网。若当前环境的系统沙箱不可用，应在理解当前隔离边界后再决定是否使用 `--allow-no-sandbox`。受限 Docker 环境中的 Bubblewrap 也需要通过启动自检。
- 脚本模式和后台子任务无法交互审批。通常需审批的调用会被拒绝，所选权限模式会影响当前运行可用的工具与命令。

### 并发与恢复

- 团队任务板以依赖关系决定何时派发，以写入范围提示可能的冲突。进程内团队共用项目目录；文件版本检查和回退跟踪适用于经过内置文件工具的改动。
- 可以为不同任务选择已配置的模型服务。队友在任务结束后回传运行结果与验证证据，主 Agent 据此验收或补充检查。
- 对中断前结果未确认的操作，BirdCode 会先查能查到的任务记录、投递记录或 MCP 远程任务状态。确认重试时沿用原幂等键，远端的去重能力取决于服务端支持。
- 会话、工具结果和执行追踪保存在本地工作区的 `.birdcode/` 下。恢复用 `/resume`，查看记忆用 `/memory`。日志可能含项目内容，分享前请检查。

