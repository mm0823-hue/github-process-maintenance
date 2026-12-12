# 演讲之境：GitHub与过程维护

> 主题：怎样让一段工作过程被保存、追溯并持续维护
>
> 建议时长：8～10 分钟
>
> 演示环境：Windows PowerShell、Git、GitHub

## 一、演讲目标

这次演讲不把 GitHub 只当作“存放代码的网站”，而是把它理解为一种记录工作过程的方法。

演讲结束后，听众应当能够回答三个问题：

1. GitHub 仓库、Git 和本地文件夹之间是什么关系？
2. 一次修改怎样变成一条可追溯的历史记录？
3. 为什么过程记录也值得像项目成果一样被维护？

## 二、开场

大家好，今天分享的主题是《GitHub 与过程维护》。

很多同学第一次接触 GitHub 时，会把它理解为“程序员上传代码的地方”。但这次我从零创建一个仓库后发现，GitHub 更像一本可以回看的项目工作日志。

它不仅保存最后的结果，也保存我们怎样到达这个结果：创建了哪些文件、修改了什么、遇到了什么问题，以及后来如何解决。

今天的分享会围绕一条真实的过程展开：从安装 Git，到创建仓库，再到提交、推送和继续维护。

## 三、先分清三个概念

### 1. 本地文件夹

本地文件夹是实际编辑内容的地方。例如，这次演讲文档保存在：

```text
C:\Users\honor\Desktop\github-process-maintenance
```

### 2. Git

Git 是一个版本管理工具。它负责记录本地文件在不同时间点的变化。

一次完整的本地记录通常包含：

```text
修改文件 → git add → git commit
```

- `git add`：选择准备记录的修改。
- `git commit`：把这次选择的变化保存成一个版本。

### 3. GitHub

GitHub 是保存 Git 仓库的在线平台。它让版本记录能够备份到云端，也方便在不同设备上继续工作。

把本地提交同步到 GitHub 的命令是：

```text
git push
```

因此三者的关系可以概括为：

```text
本地文件夹负责编辑
Git 负责记录版本
GitHub 负责在线保存与协作
```

## 四、为什么要做过程维护

只保留最终版本存在三个问题：

1. 忘记为什么做某项修改。
2. 遇到以前解决过的问题时，又要重新排查。
3. 无法判断两个版本之间究竟发生了什么。

过程维护的价值在于：

- **可追溯**：每次提交都有时间、说明和具体变更。
- **可恢复**：需要时可以回到历史版本。
- **可复盘**：能看见问题是怎样被发现和解决的。
- **可协作**：其他人能理解项目是怎样一步步形成的。

一个简洁的过程维护模型是：

```text
记录现状 → 整理变化 → 提交版本 → 写明原因 → 定期回顾
```

## 五、现场演示流程

### 第一步：检查 Git

```powershell
git --version
```

确认 Git 已经安装，并且 PowerShell 能找到它。

### 第二步：配置提交身份

```powershell
git config --global user.name "GitHub用户名"
git config --global user.email "GitHub注册邮箱"
```

这里配置的是每次提交所显示的身份，不需要在每次提交时重复填写。

### 第三步：创建并克隆仓库

在 GitHub 网页创建仓库后，把它克隆到本地：

```powershell
cd C:\Users\honor\Desktop
git clone https://github.com/mm0823-hue/github-process-maintenance.git
cd github-process-maintenance
```

### 第四步：编辑内容

这次演讲使用 Markdown 记录内容。Markdown 本质上仍是纯文本，但可以用标题、列表、链接和代码块组织信息。

例如：

```markdown
# 一级标题

## 二级标题

- 列表项目
```

### 第五步：检查并提交

```powershell
git status
git diff
git add .
git commit -m "docs: add presentation content"
```

提交说明应当写清楚这次变化做了什么。例如 `docs: add presentation content` 表示新增了演讲正文。

### 第六步：推送到 GitHub

```powershell
git push
```

推送完成后再次运行：

```powershell
git status
```

如果显示 `working tree clean`，说明本地修改已经全部提交，并且本地分支与远程仓库同步。

## 六、本次真实过程记录

### 1. 安装与配置 Git

最初下载了 Git 安装包，但 PowerShell 仍提示：

```text
git : The term 'git' is not recognized
```

原因是安装尚未完成，或者旧 PowerShell 窗口没有刷新环境变量。完成安装并重新打开 PowerShell 后，执行：

```powershell
git --version
```

成功显示 Git 版本，随后配置了用户名和邮箱。

### 2. 创建 GitHub 仓库

仓库采用私人可见性，并勾选 README 初始化文件。这样仓库一开始就有一条提交记录，也可以直接克隆。

创建过程中曾出现 `Couldn't check availability` 和通用的“出了点问题”提示。经过检查，仓库名的填写是正确的；这些问题主要与网络连接和页面提交过程有关。

### 3. 克隆仓库

克隆时浏览器完成了 GitHub 身份认证：

```text
info: please complete authentication in your browser...
Receiving objects: 100% done.
```

本地随后出现 `github-process-maintenance` 文件夹，`git status` 显示工作区干净。

### 4. 发现“已经提交但没有正文”

第一次创建 Markdown 文件后，界面显示：

```text
1 file changed, 0 insertions(+), 0 deletions(-)
```

这说明文件虽然已经被 Git 记录，但内容仍是空的。原因是记事本中已经有文字，却没有保存到磁盘。

按 `Ctrl + S` 保存后，Git 显示文件被修改。再次提交时显示：

```text
1 file changed, 48 insertions(+)
```

这说明正文已经被真正写入版本记录。

### 5. 中文字符的显示问题

Git 默认可能把中文文件名显示成一组数字转义：

```text
docs/\346\274...md
```

这不是文件损坏。执行下面命令后，路径会正常显示为中文：

```powershell
git config --global core.quotePath false
```

### 6. README 的格式问题

如果 README 中出现了 `\##`、`\-`、`\[` 这样的反斜杠，它们会被当作普通字符显示，而不会被识别为 Markdown 标题、列表或链接。

正确的 Markdown 应写成：

```markdown
## 文档

- [演讲内容](docs/演讲之境-GitHub与过程维护.md)
```

## 七、过程维护的具体方法

### 1. 每次提交只完成一件事

例如，不要在同一次提交中同时完成“修改演讲内容、整理图片、调整 README”三件互不相关的事情。

### 2. 提交说明写结果

不推荐只写：

```text
update
```

更清晰的写法是：

```text
docs: add presentation outline
fix: correct broken README link
docs: add troubleshooting notes
```

### 3. 提交前先检查

```powershell
git status
git diff
```

这样可以确认哪些文件会进入本次版本，以及具体修改了什么。

### 4. 定期推送

本地提交不会自动出现在 GitHub 上。完成一组修改后，应执行：

```powershell
git push
```

### 5. 保留未完成过程

过程记录不需要只写成功结果。失败、误判、排查和修正同样是项目历史的一部分，也能帮助下一次更高效地解决问题。

## 八、最终成果

本次实践完成了以下内容：

- 安装并配置 Git。
- 创建私人 GitHub 仓库 `github-process-maintenance`。
- 将仓库克隆到本地。
- 创建 Markdown 演讲文档。
- 完成首次提交与推送。
- 记录安装、网络、空文件和中文路径等问题。
- 建立可重复使用的维护流程。

仓库地址：

```text
https://github.com/mm0823-hue/github-process-maintenance
```

## 九、总结

GitHub 的价值不止是“把文件放到网上”。它把一次工作拆成许多可回看的版本，让结果与过程同时被保存。

当我们在修改后检查变化，在提交时写明原因，在推送前确认内容，我们已经不只是在使用 Git 命令，而是在建立一种可追溯、可复盘、可持续的工作方法。

这就是过程维护：让每一步都留下痕迹，也让下一次工作能够从已有的经验继续前进。

## 十、演示前检查清单

- [ ] PowerShell 中能运行 `git --version`
- [ ] GitHub 网页能正常登录
- [ ] 本地仓库位于正确目录
- [ ] `git status` 中没有意外修改
- [ ] README 的文档链接可以点击
- [ ] 现场演示使用的内容已经提前打开
- [ ] 不在截图中展示密码、Token 或私人信息
