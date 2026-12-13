# GitHub 过程维护规范

## 目的

我用这个仓库保存“演讲之镜”从需求确认、数据处理、算法实现到实验和最终提交的可追溯过程。GitHub 记录必须对应真实工作：每次提交都应说明完成了什么、验证了哪些结果、仍有哪些风险。提交历史不能代替实验报告，也不能用空提交或无关改动制造连续开发记录。

## 当前仓库基线

本地仓库于 2026-12-11 初始化，默认分支为 `main`。2026-12-13 的当前检查显示仓库已经关联私人远程：

```text
origin  https://github.com/mm0823-hue/github-process-maintenance.git
```

`main` 已跟踪 `origin/main`。此前的项目提交已经推送。2026-12-13 曾因 GitHub 连接重置和 443 端口超时导致维护提交暂时只在本地；网络恢复后已完成同步，`6435594` 和 `3ede188` 分别保存第3～5项网页修复与五项验收记录。

文档更新时会先检查 `git status` 和 `git log`，再由统筹会话统一验证与推送，避免多个并行方向同时改写远程历史。

本地仓库由当前用户和 Codex 运行账户之间的所有权名称不一致，Git 最初报告 `dubious ownership`。维护时通过逐条命令传入安全的仓库目录，不改动项目文件所有权。正式提交的姓名、邮箱和认证由我确认；提交前检查作者信息和远程目标。

## 分支和提交

- `main` 保存通过基本检查、可继续开发的版本。
- 较大的独立功能可以使用短生命周期分支，但一周项目不强制制造复杂分支流程。
- 提交信息采用可读前缀，例如 `docs:`、`feat:`、`fix:`、`exp:`、`report:`、`release:`。
- 一个提交只处理一个连贯目标。数据处理、模型训练、网页界面和报告素材分别提交。
- 修改后先运行与改动直接相关的检查，再提交；没有实际进展时不提交。

建议的真实工作提交序列如下，只有对应内容完成后才使用：

| 阶段 | 建议提交 | 主要内容 | 完成条件 |
| --- | --- | --- | --- |
| 基线 | `docs: initialize project requirements and process` | README、忽略规则、老师和选题材料、过程文档 | 仓库结构可读，CK+ 大文件未入库 |
| 数据 | `feat: add CK+ parser and face visualization` | 标签/序列解析、统计、固定划分、人脸框与关键点样例 | 统计可复现，划分按受试者隔离 |
| 基础算法 | `feat: add quality preprocessing and HOG-SVM baseline` | 质量检测、预处理、HOG、SVM、置信度 | 输出分类指标和可复现模型 |
| 强度 | `feat: add weak-supervised intensity evaluation` | 弱标签、强度基线、融合与评价 | 在 CK+ 测试集输出强度代理指标 |
| 时序 | `feat: add personal baseline and temporal events` | 基线、稳健归一化、事件与可靠性门控 | 一条真实视频可生成时间轴 |
| 应用 | `feat: integrate Streamlit application` | 图片、视频、实时训练和评价页面 | 通过界面完成主要输入和输出 |
| 实验 | `exp: add ablations and failure analysis` | 分类、强度、时序消融和失败案例 | 表格可由脚本重新生成 |
| 报告 | `report: add final report and demo assets` | 报告、图表、Demo 说明 | 数据和结论可追溯 |
| 提交 | `release: finalize submission package` | 最终说明、版本检查与提交包 | 全新路径启动验证通过 |

## 数据与大文件

CK+ 原始数据只保留在本地 `CK+/data/`，不删除、不移动，也不提交 GitHub。该目录的主压缩包约 1.67 GB。`.gitignore` 同时排除数据目录、常见大型压缩包、视频、缓存、虚拟环境和临时输出。

本地摄像头录像和中间视频可以用于实验，但不进入版本库。最终 Demo 视频作为课程提交附件单独保存和交付。必要的统计 CSV、受试者划分、混淆矩阵、实验配置和小模型可以提交，但必须能用脚本重新生成或能解释其来源。

## 每次提交前检查

1. 查看 `git status --short`，确认没有把其他并行工作的未完成文件混入当前提交。
2. 查看 `git diff` 与 `git diff --cached`，检查内容、路径和引用是否准确。
3. 确认暂存区不包含 `CK+/data/`、大型视频、缓存或凭据。
4. 确认新增结果表有对应脚本、配置或说明。
5. 运行与当前改动相关的测试或最小复现命令，并在过程日志记录结果。
6. 检查报告文字中的外部代码、模型、数据和论文是否标明来源。
7. 只暂存本次目标文件，再提交。

建议的只读检查命令：

```powershell
git status --short
git diff --stat
git diff --cached --stat
git diff --cached --name-only
git ls-files
```

如果仓库再次触发 Git 的可疑所有权检查，可以在不修改全局配置的前提下使用：

```powershell
git -c safe.directory="C:/Users/honor/Desktop/大二上/数字图像处理" status
```

## 远程推送

当前远程已经配置为私人仓库 `github-process-maintenance`。后续推送前先检查：

```powershell
git remote -v
git status --short --branch
git log --oneline -5
```

确认暂存内容和远程目标后执行：

```powershell
git push origin main
```

推送成功后，在项目过程总日志补充对应提交范围。认证必须由我本人完成，不在文档、命令或仓库中保存 Token。

本次推送失败的现场记录是：第一次 `Connection was reset`，后两次连接 `github.com:443` 超时；第三次额外使用 HTTP/1.1 仍未成功。恢复网络后先确认本地分支领先状态，再重试：

```powershell
git status --short --branch
git log --oneline -3
git push origin main
```

如果远端在等待期间增加提交，应先检查差异并安全同步，禁止使用强制推送覆盖远程历史。

后续网络恢复后的重试已经成功，远端由 `bd996c6` 更新到 `3ede188`，本地 `main` 与 `origin/main` 同步。这个结果以实际 `git push` 输出和推送后的跟踪分支状态为准。

## 最终提交包

课程材料按“实验报告、源代码、Demo 视频”整理。提交包不包含 CK+ 原始数据、大型中间视频、虚拟环境和缓存。压缩包内附 GitHub 仓库地址，邮件主题按老师要求使用“姓名+班级+学号”。

最终检查包括：

- [ ] 五种主要输入路径按实际完成情况演示：CK+、生活场景图片、本地上传图片/视频、摄像头；
- [ ] 人脸框、关键点、类别、置信度、强度和 CK+ 强度评价可见；
- [ ] 个人基线、表情强度时序、问题事件和可靠性说明可见；
- [ ] 失败案例覆盖暗光、侧脸、遮挡和置信度不足等情况；
- [ ] 传统方法弊端、外部模型边界、引用和参考文献完整；
- [ ] AI 使用记录与实际交流一致，并由本人复核；
- [ ] README 的安装、训练、实验和启动命令都经过实际运行；
- [ ] Demo 视频展示真实上传、处理和结果生成过程；
- [ ] Git 工作区干净，大文件未入库；
- [ ] 最终压缩包可在另一路径解压并完成最小启动检查。
