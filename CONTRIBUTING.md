# 代码编写与 GitHub 协作流程

适用项目：`xinyi33-luo/shredded-document-reconstruction`（碎纸文档重建）。

本文是供团队采用的协作约定。编写时（2026-11-16），本地仓库只有 `README.md` 和 Python `.gitignore`，当前分支为 `main`，尚无代码、依赖清单、测试和 CI 配置。下文的目录与工具属于建议，不能视为已经安装或启用；远端分支保护设置尚未核实。

## 1. 是否需要各自创建分支？

**建议需要：每位成员为每项任务创建一个短期分支，完成后通过 Pull Request（PR，合并请求）合入 `main`。** Git 本身不强制这样做，但团队应把它作为日常约定。

- `main`：保存团队已审查、可运行和可复现的版本，不直接在上面开发或推送日常改动。
- 任务分支：一个分支解决一个明确问题，例如图像预处理、边缘匹配、算法评估或文档修订。
- 不必为每个人维护永久的 `alice`、`bob` 分支，也暂不需要增加长期 `develop` 分支。
- 同一成员做两个互不相关的任务，应分别建分支、开 PR；合并后的分支不再用于新任务。

流程：`同步 main → 创建任务分支 → 开发与检查 → commit → push → PR → 同伴审查 → 合并 → 同步 main`。这种协作方式参考 [GitHub Flow 官方说明](https://docs.github.com/en/get-started/using-github/github-flow)。

分支命名采用 `类型/成员名-任务简述`，使用小写英文和连字符：

| 类型 | 用途 | 示例 |
| --- | --- | --- |
| `feat` | 新功能、算法 | `feat/alice-edge-matching` |
| `fix` | 修复错误 | `fix/bob-fragment-order` |
| `docs` | 文档 | `docs/alice-usage-guide` |
| `refactor` | 保持行为不变的重构 | `refactor/bob-cost-matrix` |
| `test` | 测试 | `test/alice-empty-input` |
| `chore` | 依赖、配置、工具 | `chore/bob-dev-tools` |
| `exp` | 探索性实验 | `exp/alice-simulated-annealing` |

Codex 创建的分支可使用 `codex/任务简述`，遵循相同的审查与合并流程。探索性实验也要先审查，再决定是否进入主分支。

## 2. 开工前先明确任务边界

1. 在 GitHub Issue 或团队讨论中写清楚：要解决什么问题、负责人是谁、怎样算完成。
2. 提前约定共同接口，例如碎片编号、图像数组形状、代价矩阵方向、排列输出格式。
3. 尽量按模块分工。若两人需要修改同一核心文件，先约定修改范围和合并顺序。
4. PR 尽量小而完整；新增算法、全仓库格式化和依赖升级应分开提交。

## 3. 代码编写约定

### 3.1 Python 代码风格

根据现有 `.gitignore`，本文暂按 Python 项目约定；实际技术栈确定后再统一调整。

- 使用 UTF-8、4 空格缩进；格式化工具统一后，由工具决定排版。
- 模块、函数、变量使用 `snake_case`；类使用 `PascalCase`；常量使用 `UPPER_SNAKE_CASE`。
- 使用有含义的英文标识符；注释和文档可用中文，重点解释算法假设、设计原因和边界条件。
- 公共函数应说明参数、返回值、异常和数组形状，适当添加类型标注。
- 一个函数完成一件明确的事。将数据读取、预处理、代价计算、优化求解、评估分别组织。
- 不写死个人电脑绝对路径；使用项目相对路径、`pathlib` 和配置参数。
- 模块导入时不自动跑实验；脚本入口使用 `if __name__ == "__main__":`。
- 不用空的 `except` 或无条件吞掉异常；报错信息应便于定位输入或参数问题。
- 公共接口或依赖有变化时，同步更新说明和调用方。

### 3.2 建议目录（按需建立，目前尚不存在）

```text
shredded-document-reconstruction/
├── README.md               # 环境安装、运行方法、项目介绍
├── CONTRIBUTING.md         # 本协作规范
├── pyproject.toml          # 确定工具后集中管理项目与检查配置
├── src/                    # 可复用的核心算法代码
├── scripts/                # 数据处理、运行实验等入口
├── tests/                  # 小型测试与必要的测试样例
├── configs/                # 可复现实验配置
├── notebooks/              # 探索性分析
├── docs/                   # 算法、数据与实验说明
├── data/                   # 本地数据；按规则忽略大文件
└── outputs/                # 运行生成的结果；默认不入库
```

Notebook 中稳定的算法应提取为模块；提交前清理无关输出，并验证从头顺序执行能够复现结果。无需为了凑目录提前创建空文件夹。

### 3.3 数据、依赖与实验复现

- 团队统一 Python 版本、依赖管理方式和依赖清单；引入新依赖时说明用途，并同步环境安装步骤。
- 不提交 `.venv`、缓存、密钥、访问令牌或个人 IDE 配置。确需共享的 IDE 配置由团队明确选择。
- 原始扫描图、大规模碎片数据、中间结果和批量输出默认不提交；在引入这些目录时补充 `.gitignore`。现有 `.gitignore` 并没有自动忽略所有 `data/`、`outputs/` 或 IDE 文件。
- 可提交体积小、授权明确的测试样例；数据说明应提供来源、获取方式、目录结构及必要校验信息。大文件确需版本管理时，先商定外部存储或 Git LFS 方案。
- `.gitignore` 对已被跟踪的文件不生效，提交前仍需检查暂存区。
- 每次关键实验记录：代码提交号、数据版本、参数、随机种子、运行命令、依赖环境和指标定义；比较运行时间时注明硬件。
- 明确碎片方向、编号、是否允许旋转、代价矩阵 `cost[i, j]` 的含义，以及评价指标是相邻关系正确率还是完整排列正确率。
- 算法对比使用相同数据和评价口径；随机算法记录多次运行的统计结果，避免只报告最好一次。

## 4. 第一次加入项目

有仓库写权限的成员直接使用同一仓库的不同分支。没有写权限时，先请维护者添加协作者，或使用 Fork 后向原仓库发起 PR；后文命令按有写权限、`origin` 指向合作仓库编写。

尚未克隆项目时，在目标父目录执行一次：

```powershell
git clone https://github.com/xinyi33-luo/shredded-document-reconstruction.git
cd shredded-document-reconstruction
```

已经在本地项目目录中时，跳过克隆。设置本仓库的提交身份（替换示例内容；不加 `--global` 以免影响其他项目）：

```powershell
git config user.name "你的名字"
git config user.email "你的 GitHub 已验证邮箱或 GitHub 提供的 noreply 邮箱"
git remote -v
git status
```

提交身份与 GitHub 登录凭据是两回事；推送需具备相应权限并完成 GitHub 身份验证。

## 5. 每项任务的标准操作

以下分支名和文件路径是示例，请替换为本次实际名称；各步骤依次执行，遇到失败先处理，不要继续粘贴后续命令。

### 第一步：同步主分支并创建任务分支

确认工作区干净。若有未提交工作，先保存在对应任务分支的提交中，或按第 8 节临时暂存。

```powershell
git status
git switch main
git pull --ff-only origin main
git switch -c feat/alice-edge-matching
```

`--ff-only` 会在本地与远端历史分叉时停止，避免产生意外合并。若失败，先检查本地提交，不要用强制推送或硬重置解决。

### 第二步：开发并检查

完成改动后，运行与本次变更相关的检查：

- 算法：小规模已知答案、空输入、单碎片、非法尺寸等适用边界；验证输出不遗漏、不重复碎片，并能完成一次最小重建。
- Bug 修复：提供能复现旧问题、验证修复的样例或测试。
- 随机优化：固定测试种子，检查输出合法性；不要依赖偶然达到某个最优分数。
- 文档：检查命令、路径和链接是否与当前项目一致。

建议后续统一采用 Ruff 做静态检查与格式化、pytest 做测试。**当前尚未配置；以下命令仅在开发依赖、工具配置和测试已建立后使用。** 在此之前，应在 PR 中写明实际运行的验证步骤。

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

需要格式化时运行 `python -m ruff format .` 并检查差异；避免顺带修改大量与任务无关的文件。没有测试时不要把“未运行测试”记为“测试通过”。

### 第三步：检查差异，创建本地提交

`commit` 保存本地历史，`push` 上传分支，PR 用于请求合并；三者是不同操作。

```powershell
git status --short
git diff
git add src/edge_matching.py tests/test_edge_matching.py
git diff --cached
git diff --cached --check
git commit -m "feat(matching): 实现碎片边缘匹配代价计算"
```

`git add` 只指定本次任务实际涉及的文件；较复杂的修改可用 `git add -p` 分块暂存。提交前确认没有数据大文件、临时输出或凭据。一个提交表达一个完整的逻辑变化，必要的代码与对应测试可以一起提交。

### 第四步：推送任务分支

```powershell
git push -u origin feat/alice-edge-matching
```

首次使用 `-u` 设置跟踪关系，此后在该分支上提交新改动后运行 `git push` 即可。

### 第五步：创建 PR 并审查

在 GitHub 仓库创建 Pull Request，确认 **base 为 `main`，compare 为本次任务分支**。尚未完成、但需要提前讨论时可以创建 Draft PR。

PR 标题按第 6 节提交格式填写，正文可复制以下模板：

```markdown
## 解决的问题
背景、预期行为；关联 Issue（有则填写，例如 Closes #12）。

## 主要改动
- 改了哪些模块，为什么这样做。

## 验证
- 实际执行的命令、样例与结果。
- 算法变更注明数据、参数、随机种子与关键指标。
- 未执行的检查及原因。

## 影响与注意事项
接口、依赖、数据格式是否变化；已知限制；需要协作者如何配合。
```

至少请另一位成员审查。审查重点是逻辑正确性、接口一致性、实验可复现性和改动范围；重要算法还应检查目标函数与约束。审查意见通过后才能合并。

根据意见继续在原分支修改、提交和推送，PR 会更新；改动影响原审查结论时，请审查者重新确认。

### 第六步：同步最新主分支并处理冲突

若开发期间 `main` 有更新，在自己的任务分支、工作区干净时执行：

```powershell
git switch feat/alice-edge-matching
git fetch origin
git merge origin/main
```

有冲突时，打开 Git 提示的文件，结合双方改动整理出正确内容，移除 `<<<<<<<`、`=======`、`>>>>>>>` 冲突标记。不要只因文件属于自己就全部选某一方。

```powershell
git status
git add src/edge_matching.py
git diff --cached --check
git merge --continue
```

上面的 `git add` 应列出所有实际解决的冲突文件；`git merge --continue` 只在存在待完成的合并时执行。解决后重新运行相关检查，再 `git push`。若暂时无法判断如何合并，在本次合并开始前工作区干净的前提下，可用 `git merge --abort` 取消此次合并，再与相关成员确认。

团队默认用 merge 同步主分支，不要求新手 rebase。不要对多人共用的分支重写历史，也不要对 `main` 强制推送。若推送被拒绝，先检查远端新增提交并协调，不要直接加 `--force`。

### 第七步：合并并开始下一项任务

满足审查要求、解决冲突、实际检查通过后，由约定的维护者在 GitHub 合并。建议采用 **Squash and merge**，把一个 PR 汇总为 `main` 上的一次逻辑提交；合并标题仍遵循第 6 节。

合并后在 GitHub 删除已完成的远端任务分支，本地执行：

```powershell
git switch main
git pull --ff-only origin main
git fetch --prune origin
git branch -d feat/alice-edge-matching
```

Squash 合并会生成新提交，`git branch -d` 可能提示原分支未合并。此时先确认 PR 已合并、最终改动已进入 `main`，且任务分支没有 PR 合并后新增的未保存工作；确认后才可用 `git branch -D feat/alice-edge-matching` 删除本地分支。拿不准时保留分支即可。

新任务从最新 `main` 创建新分支，不继续使用已合并的旧分支。

## 6. Commit 信息约定

使用 `类型(可选模块): 简短说明`。类型用英文，说明可以用中文，突出具体变化。

| 类型 | 含义 | 示例 |
| --- | --- | --- |
| `feat` | 新增功能 | `feat(solver): 添加贪心重建基线` |
| `fix` | 修复问题 | `fix(io): 修复灰度图读取维度错误` |
| `docs` | 修改文档 | `docs: 补充环境安装步骤` |
| `refactor` | 不改变行为的重构 | `refactor(cost): 拆分代价矩阵计算逻辑` |
| `test` | 测试 | `test(solver): 覆盖单碎片输入` |
| `perf` | 性能优化 | `perf(cost): 向量化边缘距离计算` |
| `chore` | 工具与维护 | `chore: 配置 Ruff 检查规则` |

避免 `update`、`修改一下`、`final` 等无法判断内容的信息。较复杂的提交在正文解释原因和影响；不兼容的接口变化必须在 PR 中明确说明。

## 7. 仓库维护者的一次性配置

这些是建议设置，本文不会自动修改 GitHub 配置：

- 为 `main` 配置分支保护或规则集，要求通过 PR 合并，至少一名其他成员批准。
- 要求审查讨论解决；实质性改动后要求重新审查；限制绕过规则，禁止强制推送和删除主分支。
- 团队配置并验证 CI 后，再将实际存在的检查设为合并条件；不要要求尚不存在的检查。
- 约定使用 Squash 合并，可开启合并后自动删除任务分支。
- 在首个环境配置 PR 中统一 Python 版本、依赖清单、Ruff/pytest 配置及最小运行命令。

分支保护的可用范围受仓库可见性及 GitHub 方案影响，由维护者核对；暂时不能配置时，仍按人工审查约定执行。功能与限制见 [GitHub 分支保护官方说明](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)。

## 8. 常见情况处理

**在 `main` 上写了代码，但尚未提交：** 直接运行 `git switch -c feat/你的名字-任务`，通常可将当前工作区改动带到新分支，再按正常流程检查、提交。

**暂时需要切换任务，但改动尚未完成：** 可在原分支运行 `git stash push -u -m "临时保存任务说明"`；切回该分支后，用 `git stash list` 找到对应记录，再用 `git stash apply 'stash@{0}'` 恢复（将编号替换为实际记录）。`-u` 包含未跟踪文件，但不包含被忽略文件。确认恢复完整后才删除对应 stash；发生冲突时先解决，不要重复 apply。

**`main` 已有误提交，或 `pull --ff-only` 失败：** 先运行 `git log --oneline --graph --decorate -15` 检查历史，并为需要保留的提交建立备份分支；与维护者确认后再处理。不要直接运行 `reset --hard` 或强制推送。

**已经合并到 `main` 的代码有问题：** 建立修复分支或撤销 PR，通过审查后合并，保留共享历史。对单个普通提交可在新分支使用 `git revert 提交号`；合并提交的撤销应由维护者确认处理方式。

**另一个任务依赖尚未合并的改动：** 优先先合并共同接口或基础模块，再从更新后的 `main` 开工；确需基于他人分支开发时，在 PR 中明确依赖关系和合并顺序。

## 9. 提交与合并前速查

- [ ] 当前在正确的任务分支，改动只解决本次任务。
- [ ] 已检查差异和暂存区，没有个人路径、凭据或不应入库的大文件。
- [ ] 相关代码检查、样例和必要测试已执行，结果写入 PR；未执行项如实说明。
- [ ] 算法变更记录了可复现配置及适用指标。
- [ ] 接口、依赖与用法变化已同步更新文档。
- [ ] PR 目标为 `main`，同伴审查通过，冲突已解决。
- [ ] 合并后同步本地 `main`，下一项任务新建分支。
