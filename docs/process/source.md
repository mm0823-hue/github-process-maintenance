# 源码与实验过程记录

以下内容由我在 2026-12-11 的实际检查、运行输出和代码修改整理而成。没有把计划中的结果写成已完成结果。

## 1. 我先核对了哪些材料

我阅读了：

- `选题一_演讲之镜_一周项目执行方案.md`
- `数字图像处理课程底座.md`
- `期末大作业要求.docx`
- `CK+/README.md`
- 网页侧 `web/CORE_CONTRACT.md`、`web/contracts.py` 和 `web/core_adapter.py`

课程要求中实际写入正文的重点是：报告要写思路、立场和失败过程；要用 GitHub 做过程管理；要讨论传统处理弊端；要标注他人工作并引用；最后列参考文献；要说明如何与 AI 交流。

网页接口要求核心模块为 `src.app_service`，至少提供：

```text
service_info()
analyze_image(image_rgb, context=None, progress_callback=None)
analyze_video(video_path, progress_callback=None, sample_fps=2.0)
```

因此我的实现按这个契约返回 RGB 视觉结果、类别、置信度、强度、质量、可靠性、时间序列和事件。

## 2. Python 环境排查与失败

我先确认默认解释器是 Python 3.7.6。直接导入 scikit-learn 时，SciPy 在 `scipy.optimize._nnls` 导入阶段报：

```text
ImportError: DLL load failed: 找不到指定的模块。
```

这与任务书中记录的问题一致。`D:\anaconda3` 是 Python 3.14.6，没有 OpenCV；任务书明确不建议把 3.14 作为本项目环境，所以我没有用它替代。

我尝试用 conda 在项目 `.venv` 创建 Python 3.10。中间遇到并确认了以下问题：

1. 第一次创建时 conda 使用 Windows `cp1252` 编码打印中文项目路径，触发 `UnicodeEncodeError`。
2. 禁用插件后，默认的 libmamba 求解器不可用；切到 classic 后又遇到 `conda-launchers` 的 `cli-64.exe` 查找失败。
3. `cli-64.exe` 文件实际存在，但全局 Anaconda 的 conda 元数据里 `paths_data` 为空，新 conda 无法识别这个文件。
4. 直接下载 Python 官方 embed 包时网络速度长期低于 20 KB/s，没有继续等待。
5. conda 安装数值依赖时，在下载 155.9 MB 的 `mkl-2023.1.0` 处出现 HTTP 000 连接失败。

最终我通过项目内 conda 环境建立了 Python 3.10，并从国内 PyPI 镜像安装 Windows wheels。实际导入成功的版本如下：

| 组件 | 实际版本 |
| --- | --- |
| Python | 3.10.22 |
| NumPy | 1.26.4 |
| SciPy | 1.11.4 |
| scikit-learn | 1.3.2 |
| OpenCV | 4.9.0（headless） |
| scikit-image | 0.22.0 |
| dlib | 19.24.6，来自预编译包 `dlib-bin` |
| pytest | 7.4.4 |

验证脚本是 `experiments/validate_environment.py`，结果保存在 `experiments/results/environment.json`。

## 3. CK+ 数据检查

源数据保持为 `CK+/data/*.zip`，程序直接读取压缩包，不复制 1.67 GB 原图。实际索引结果为：

- 123 位受试者；
- 593 个序列；
- 10708 张图片；
- 327 个七类表情序列；
- 266 个无表情类别标签的序列；
- 327 个表情标签文件；
- 593 个 FACS 文件；
- 所有 10708 帧都有 CK+ 提供的 68 点标注。

七类序列数量：

| 类别 | 序列数 |
| --- | ---: |
| anger | 45 |
| contempt | 18 |
| disgust | 59 |
| fear | 25 |
| happy | 69 |
| sad | 28 |
| surprise | 83 |

读取 FACS 时，我遇到一个由非文本二进制行导致的 `ValueError`。我修改读取器，让它跳过无法转成 AU 编号和 0～5 强度的行，并保留其余合法记录；没有因此丢弃整个序列。

我按受试者划分 80%/10%/10%。118 位有表情标签的受试者被完整分到训练、验证或测试，互不重叠；另外 5 位只有无标签序列，因此不进入分类训练划分。固定种子 42 的实际划分为 94/12/12 位受试者、256/36/35 个表情序列。

表情强度没有直接真值。我使用序列位置弱标签：

```text
(当前帧编号 - 序列首帧编号) / (峰值帧编号 - 序列首帧编号)
```

并截断到 `[0, 1]`。FACS 的最大 AU 强度除以 5 只作为另一个代理指标，不称为真实连续强度。

预览标签 `1～7` 的开放字段已复核为：

```text
1 anger, 2 contempt, 3 disgust, 4 fear, 5 happy, 6 sad, 7 surprise
```

## 4. 首张 CK+ 图片跑通过程

我选择的第一个表情序列是 `S005/001`，类别为 disgust，共 11 帧。程序读取第 11 帧 `S005_001_00000011.png`，不先解压整个图片包。

第一次人脸检测看起来失败。进一步检查发现 dlib 的 HOG 检测器本身能检测到人脸，真正错误是 dlib 无法打开包含中文目录的绝对模型路径：

```text
RuntimeError: Unable to open ...\shape_predictor_68_face_landmarks.dat
```

同一模型换成 Windows 短路径后可以加载。我增加短路径转换后重新运行，得到以下实际结果：

- 人脸框：`[205, 99, 322, 322]`；
- 检测来源：dlib HOG+SVM；
- 关键点来源：dlib 68 点回归树预测器；
- 眼部连线角度：约 `-2.658°`；
- 对齐人脸尺寸：`160 × 160`；
- 运行关键点相对 CK+ 官方 68 点标注的平均误差：约 `0.04848` 个眼距；
- 本次单图总耗时：约 `1.07 s`。

生成文件在 `experiments/results/first_ckplus_image/`：

- `01_face_box.png`
- `02_landmarks.png`
- `03_aligned_face.png`
- `result.json`

我看过生成图：框覆盖完整人脸，蓝色点覆盖眉毛、眼睛、鼻部和脸轮廓，红色点覆盖嘴部，对齐图保持正面人像。

在 SVM 尚未训练的第一轮运行中，`prediction.label`、`confidence`、`probabilities` 和 `intensity` 返回空值，可靠性原因明确写出“模型尚未训练”。我没有为了页面好看而填入随机值、常数或固定概率。后来训练完成后，我重新运行了这个脚本，结果见下一节。

## 5. 当前源码分工

目前实现的传统算法模块包括：

- `src/ckplus.py`：压缩包索引、标签、FACS、68 点、弱标签、按受试者划分；
- `src/quality.py`：亮度、对比度、过曝/欠曝、熵、Laplacian 模糊、人脸区域质量；
- `src/preprocess.py`：人脸裁剪、双眼仿射对齐、双线性插值；
- `src/face_pipeline.py`：dlib HOG+SVM 人脸框、dlib 回归树 68 点、Haar 回退；
- `src/features.py`：HOG、LBP、嘴/眼/眉几何特征；
- `src/classifier.py`：SVM 训练、保存、概率输出与“不确定”判定；
- `src/intensity.py`：FACS/序列弱标签、概率和几何强度代理、平滑；
- `src/reliability.py`：基于可观察信号的高/中/低可靠性门控；
- `src/temporal.py`：个人基线、低表达和数据不可靠区间；
- `src/app_service.py`：网页稳定接口和本地视频抽帧。

训练入口 `train/train_classifier.py` 和 `train/train_intensity.py` 已写好。分类实验已实际运行；强度实验尚未运行，所以本文暂时没有 Mean Spearman 数值。

## 6. 分类实验与失败排查

我第一次按 256 个训练峰值帧和 35 个测试峰值帧训练 RBF SVM，得到 Accuracy 0.400、Macro-F1 0.243。检查混淆矩阵时，我先发现类别名 `sadness` 与网页契约 `sad` 不一致，导致测试支持数只显示 31。统一为 `sad` 后，支持数恢复为 35，但 Accuracy 仍是 0.400。

随后我编写 `experiments/tune_classifier.py`，只在 36 个验证序列上比较：

- HOG；
- HOG + 几何；
- HOG + LBP + 几何；
- linear 核 C=0.01、0.1、1；
- RBF 核 C=1、5、10。

验证集选择结果是 HOG + 几何、RBF、C=10，验证 Accuracy 0.4444、Macro-F1 0.3518。之后把训练集与验证集合并，测试集只评价一次，测试结果为：

- Accuracy：0.4000；
- Macro-F1：0.2505；
- 测试序列：35；
- 无受试者重叠。

这些数字保存在 `experiments/results/classifier/` 和 `experiments/results/classifier_tuning/tuning_metrics.json`。结果偏低是当前真实状态，我没有改成按帧随机划分或反复根据测试集选参数来抬高数字。

把调参模型接回首图时又发现一个包装器错误：模型使用 HOG+几何的 8108 维特征，首图服务固定提取 HOG+LBP+几何的 8118 维特征，报错为：

```text
X has 8118 features, but SVC is expecting 8108 features as input.
```

我让分类器读取模型元数据中的 `feature_mode`，按模型要求截取特征后重新运行。首图七类概率最高的是 disgust，置信度 0.24048，但低于 0.40 不确定性阈值，因此界面标签仍是 `uncertain`，不是强行展示正确答案。概率与几何融合得到的弱强度代理值为 0.195006。图像质量“中”、可靠性“中”，证据与门控理由均被保留。

## 7. 下一步

1. 运行 `train/prepare_ckplus.py` 已生成 `data/processed/` 清单和划分；
2. 运行 `train/train_intensity.py`，按测试受试者序列计算 Mean Spearman；
3. 针对当前的 0.400 分类测试结果做 HOG 参数、CLAHE/光照归一化和多帧训练的验证集消融；
4. 再做固定阈值、平滑、个人基线、可靠性门控的对比实验。
