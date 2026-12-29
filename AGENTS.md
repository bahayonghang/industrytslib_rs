<!-- TRELLIS:START -->
# mini-trellis

Use relevant project knowledge before proposing a design, changing behavior or explaining how the project works. When the current context leaves a gap, open the relevant entry in `.trellis/index.md` or use `mini-trellis-session-insight` for project documents and earlier decisions. Check the source's conditions against the current task. Handle ordinary requests directly.

When the user confirms or corrects a project rule, save it once in the document that owns it unless asked not to save. Use `mini-trellis-remember` (`/mini-trellis:remember` in Claude Code and OpenCode) for ordinary knowledge and project descriptions. Use `mini-trellis-update-spec` for durable contracts and their indexes. Keep conditions, source and implementation status together. Update affected descriptions when behavior changes. Keep task-only decisions and progress in the original plan. A journal entry is optional even with an older guide. Record one on request or for a milestone or handoff worth finding by date. Work with no new knowledge needs no research or journal entry.

Use `mini-trellis-plan` to create a mini task (使用 mini 创建任务) or design a plan. Revise an existing plan at its original path. Use `mini-trellis-task` to find a plan, check its status, or carry out authorized work. A request to find or check a task is read-only.

When the user confirms a choice or changes a plan's scope, update the original plan with the decision and its authorization limits. Verify that each affected request can be followed by name or ID to its work, status and acceptance check. If implementation is also requested, save the decision before or with the first implementation edit and continue within the agreed scope.

Managed by mini-trellis. Edits outside this block are preserved.
<!-- TRELLIS:END -->

## Agent skills

### Issue tracker

在本仓库的 GitHub Issues 跟踪迁移需求和任务。建单、拆分或关闭前读 [docs/agents/issue-tracker.md](docs/agents/issue-tracker.md)。

### Triage labels

分诊用五个默认状态标签，含义见 [docs/agents/triage-labels.md](docs/agents/triage-labels.md)。

### Domain docs

全仓库共用一份术语表和一组架构决策记录。探索代码前读 [docs/agents/domain.md](docs/agents/domain.md)。

## IndustryTSLib 迁移

按 [README](README.md) 中的 Python 基线核对原实现和测试。迁移模型时用清单 ID 区分别名和任务类型，分别记录加载、推理和训练的对照结果。调用 Python 或外部运行时的能力单独标明，不计入 Rust 原生覆盖。
