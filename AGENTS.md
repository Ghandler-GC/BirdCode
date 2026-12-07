# Project Instructions

## 沟通方式

- 默认使用简短、直接、准确的中文回答，先说结论，不重复用户的问题或结论。
- 优先使用通俗说法。必须使用专业术语、英文缩写或项目内部名称时，应在第一次出现时立即用一句人话解释其含义。
- 只提供理解当前问题和作出决定所必需的内容；除非用户要求详细说明，否则不展开背景、过程和无关细节。
- 解释复杂问题时，先说明它对用户有什么实际影响，再补充必要的技术细节。
- 需要修改代码时，必须先向用户说明准备如何修改、涉及哪些范围以及如何验证，并等待用户明确确认后再开始修改。未经确认，只能检查、分析和提出方案，不得改动代码。

## 项目概述

BirdCode 是一个使用 Python 开发的终端 AI Coding Agent。项目支持多模型接入、工具调用、权限控制、Hooks、MCP、子 Agent、团队协作、会话记忆和 Git Worktree。完整的功能、安装和配置说明以 `README.md` 为准；本文件只维护 Agent 修改项目时必须了解的上下文和约束。

核心执行链为：

```text
用户请求
  → LLM 响应
  → 工具调用解析
  → pre_tool_use Hook 与权限检查
  → 工具执行
  → post_tool_use Hook
  → 工具结果返回模型
```

修改项目时必须保证：

- 串行和并行工具调用具有一致的权限检查、Hook 和执行语义，不得新增绕过统一工具生命周期的直接执行路径。
- Shell 权限分析和实际命令执行必须使用相同的 `shell_dialect`。
- 系统沙箱强制生效（`SandboxManager.status.enforced` 为真）且处于 default 或 acceptEdits 模式时，Shell 命令默认在沙箱内直接执行；灾难命令、工作区内破坏性操作（递归或强制删除、`git reset --hard`、`git clean`、`git push` 等）、解析失败或要执行的命令在运行时才确定的情况，仍须拦截或请求用户确认。
- 系统沙箱未强制生效（包括原生 Windows、配置关闭沙箱、用户同意无沙箱运行）以及 Plan、dontAsk、custom 模式下，Shell 命令只有在完整 AST 中的所有节点都能证明为只读时才允许自动放行；解析失败、动态调用或无法证明安全时默认请求用户确认，路径无法静态确定时拒绝。
- 沙箱内会被宿主后续执行的位置必须保持只读：`.birdcode/`、`.git/config`、`.git/hooks/`，且 `.git` 不能被改名替换。
- 专用工具参数和 Shell AST 中提取的文件路径、环境变量等资源必须进入同一授权链；路径沙箱、敏感资源和 Plan 模式上限不得被安全命令快速路径或 allow 规则绕过。
- 不得默认信任整个系统临时目录；如果工具需要写入项目外的临时文件，应创建并仅授权本次会话的专用目录。
- 修复缺陷时优先添加能够稳定复现问题的失败测试，再修改实现并运行与风险相匹配的回归测试。
- 不处理与当前任务无关的已有改动；如果测试受到项目既有失败阻塞，应明确区分本次回归结果和基线问题。

## 主要开发环境

BirdCode 当前以本机 WSL2 中的 Linux 环境作为主要开发和验证环境；除非任务明确针对原生 Windows，否则默认在该环境中安装依赖、运行代码和执行测试。

- WSL 发行版为 `Ubuntu-24.04`，项目主仓库位于 WSL ext4 文件系统中的 `~/projects/birdcode`。
- 使用 WSL 内的 Linux Python 环境 `~/.venvs/birdcode`；`~/.local/bin/birdcode` 是当前用户的启动入口。不得在 WSL 中复用仓库内的 Windows `.venv`。
- WSL 已安装 Bubblewrap，用户配置 `~/.birdcode/config.yaml` 设置 `sandbox.enabled=true`、`sandbox.required=true`、`sandbox.network_access=false`。系统沙箱后端不可用或自检失败时必须失败关闭，不得静默降级为宿主进程执行。
- 运行 Python 测试时优先使用 `~/.venvs/birdcode/bin/python -m pytest ...`，并记录退出码和关键结果。
- Linux/WSL 是主要实现目标和完整回归环境，但项目仍需保持跨平台设计。涉及 PowerShell 方言、Windows 路径、编码、终端 UI 或子进程行为时，必须补充原生 Windows 定向验证。
- 原生 Windows 当前没有 restricted-token/ACL 或 AppContainer 运行时后端；Windows 上的路径检查和 Shell 静态分析不能被描述为 OS 级系统沙箱，也不能用 Linux Bubblewrap 测试结果代替 Windows 沙箱验证。
- 从 WSL 启动时必须使用 Linux 的 `python`/`birdcode`，不得调用 `python.exe` 等 Windows 可执行文件，否则平台会被识别为 Windows 并失去 Bubblewrap 强制隔离。

## 外部参考源码

`external-references/` 保存可供 BirdCode 设计、实现和安全分析参考的外部项目源码：

- `external-references/openai-codex/`：OpenAI Codex CLI 源码，可用于参考 Agent 执行链、审批策略、Shell 策略与系统沙箱等实现。
- `external-references/harness/`：Harness 源码，可用于参考 Agent harness、任务执行和相关基础设施设计。

这些目录不是 BirdCode 产品源码。默认只读，不直接修改，不把其中代码复制为本项目实现，也不纳入 BirdCode 的格式化、静态检查、测试、覆盖率统计或提交范围。引用其设计时，应结合 BirdCode 当前调用链和安全边界独立验证；描述行为差异时要明确区分外部项目与 BirdCode，不能把参考源码中的行为当作本项目已实现或已验证的事实。

## Git 提交策略

- 以功能模块或一个完整工程问题为基本提交单位。实现、测试、文档和风险验证基本完成后，Agent 应主动提醒用户是否需要提交。
- 未获得用户明确授权前不得创建提交或推送。用户授权提交后，默认把该模块相关的实现、测试和文档作为整体提交，不必为了保留过细的过程拆成多个提交。
- 当工作区同时包含多个已经完成的模块时，只有用户明确要求“一并提交”或等价表述后，才能把这些模块放进同一次提交；否则仍需排除与当前模块无关的用户改动。
- 提交前必须检查 `git status`、暂存差异和与风险相匹配的测试结果，提交信息应概括最终完成的模块。创建本地提交不等于授权 `git push`、创建 PR 或合并。
