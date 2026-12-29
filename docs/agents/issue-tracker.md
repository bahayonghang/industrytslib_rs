# Issue tracker: GitHub

技能发布需求、规格或任务时，在 [bahayonghang/industrytslib_rs](https://github.com/bahayonghang/industrytslib_rs/issues) 创建 Issue。每次会话首次建单前运行 `gh repo view --json nameWithOwner`，目标不符时先确认，不向 Python 上游仓库发单。

## 操作

- 创建：`gh issue create --title "标题" --body "正文"`。多行正文用 `--body-file -` 从标准输入读取。
- 读取：`gh issue view <n> --json number,title,body,labels,comments`。
- 列表：`gh issue list --state open --json number,title,body,labels,comments`，按需加 `--label`。
- 分诊：`gh issue edit <n> --remove-label <旧状态> --add-label <新状态>`，按[标签表](triage-labels.md)选取状态。
- 关闭：先用 `gh issue comment <n> --body "原因和验证结果"` 留言，再用 `gh issue close <n>` 关闭。已关闭的 Issue 只留言。

## 父子关系与阻塞

用 GitHub 原生关系。gh 2.94 及以上建单时可加 `--parent <父编号>` 和 `--blocked-by <前置编号>`。已有任务用 `gh issue edit <父编号> --add-sub-issue <子编号>` 或 `gh issue edit <子编号> --add-blocked-by <前置编号>`。

用 `gh api repos/{owner}/{repo}/issues/<n> --jq .issue_dependencies_summary.blocked_by` 查询未关闭的前置任务数。只有结果为 0 才解除阻塞。

## Pull requests as a triage surface

**PRs as a request surface: no.**

默认只分诊 Issue。编号不明时用 `gh pr view <n>` 或 `gh issue view <n>` 核对类型。改为 `yes` 后，外部 PR 沿用同一套状态，用 `gh pr view`、`gh pr diff`、`gh pr comment`、`gh pr edit` 和 `gh pr close` 处理。

## Wayfinding operations

`/wayfinder` 用一个带 `wayfinder:map` 标签的 Issue 记录探索过程。子任务按类型标记 `wayfinder:research`、`wayfinder:prototype`、`wayfinder:grilling` 或 `wayfinder:task`。

用 `gh api --paginate repos/{owner}/{repo}/issues/<父编号>/sub_issues` 按顺序找第一个未关闭、无人认领且无阻塞的子任务。先用 `gh issue edit <n> --add-assignee @me` 认领。完成后留言并关闭，在父任务的 `Decisions so far` 下补上结论和链接。
