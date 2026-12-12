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
- `src/intensity.py`：FACS/序列弱标签、概率和几何强度代理、随机森林模型加载、森林不确定度、平滑；
- `src/reliability.py`：基于可观察信号的高/中/低可靠性门控；
- `src/temporal.py`：个人基线、低表达和数据不可靠区间；
- `src/app_service.py`：网页稳定接口和本地视频抽帧。

训练入口 `train/train_classifier.py` 和 `train/train_intensity.py` 均已实际运行。网页核心 `src.app_service` 已实际加载分类和强度两个模型，不再只使用概率与几何经验式。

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

我让分类器读取模型元数据中的 `feature_mode`，按模型要求截取特征后重新运行。较早的 HOG+几何基线在首图上把 disgust 排为最高类，置信度 0.24048，但低于 0.40 不确定性阈值，因此界面标签仍是 `uncertain`，不是强行展示正确答案。概率与几何融合得到的弱强度代理值为 0.195006。

在后续验证集分类消融后，保存的模型变为 `HOG+几何 -> SelectKBest(512) -> StandardScaler -> RBF SVM`。用这个模型重新运行首图时，最高类仍是 disgust，置信度约 0.21153；SVM 仍输出 `uncertain`。随机森林估计强度为 0.69745、森林标准差 0.21120，概率、几何与随机森林融合后的强度代理为 0.38585。由于分类置信度和森林一致性都偏低，可靠性最终降到“低”，原因中明确写出“表情分类置信度偏低”和“随机森林对当前强度估计的分歧较大”。

## 7. 弱监督强度实验

我实际运行了：

```powershell
& .\.venv\python.exe -m train.train_intensity
```

这次训练使用 256 个训练受试者序列的帧级 HOG+LBP+CK+ 几何特征，模型是 160 棵树的随机森林，max_depth=16，min_samples_leaf=4，随机种子 42。训练和本次测试共提取了约 5000 多帧；在本机约运行 25 分钟。训练阶段观察到进程内存约 280 MB，没有出现内存错误。

测试只包含 12 位测试受试者的 35 个表情序列。实际结果：

| 指标 | 数值 |
| --- | ---: |
| 有限 Spearman 序列数 | 35 / 35 |
| Mean Spearman | 0.6536785651 |
| Median Spearman | 0.8823529412 |
| Min Spearman | -1.0 |
| Max Spearman | 1.0 |
| Mean pairwise consistency | 0.7830601458 |

我另外读取保存的 35 行结果独立重算平均值，结果与脚本一致。最低值为 -1、最高值为 1，说明只看平均值会隐藏失败序列；后续必须保留最差序列分析。

结果文件：

- `models/intensity_rf.pkl`
- `experiments/results/intensity/intensity_metrics.json`
- `experiments/results/intensity/sequence_metrics.csv`
- `experiments/results/intensity/intensity_summary.json`

强度真值仍然是序列位置弱标签，不是人工连续强度标注，也不是真实心理紧张度。`Metrics` 中的相关只能解释为对弱代理目标的排序一致性。

## 8. 网页双模型验证

我将刚训练的随机森林接入 `src.app_service`。现在单图返回：

- 七类 SVM 概率及其和；
- 随机森林强度值；
- 160 棵树之间的标准差；
- 概率、几何、随机森林三个分量；
- 强度模型是否加载；
- 质量与综合可靠性。

通过现有 `web/core_adapter.py` 调用首图，结果为：

```text
core=True
label=uncertain
confidence=0.21152787
intensity=0.38585
probabilities sum≈1.0
classifier_status=loaded
intensity_model_status=loaded
face_box shape=(490, 640, 3)
landmarks shape=(490, 640, 3)
aligned_face shape=(160, 160, 3)
```

新增的 `tests/test_model_contract.py` 会检查概率和、强度范围、三个视觉数组和两个模型加载状态。当前共 6 项测试通过。

## 9. 分类继续尝试与结果

在验证集范围内，我比较了 HOG、HOG+几何、完整特征，以及 standardize、L2 normalize、PCA、SelectKBest、线性/RBF 等变体。测试脚本是 `experiments/evaluate_classifier_variants.py`。

验证集上最好的是 HOG+几何、SelectKBest(512)、StandardScaler、RBF SVM：

- 验证 Accuracy：0.5277778；
- 验证 Macro-F1：0.4323308；
- 原验证基线：Accuracy 0.4444444、Macro-F1 0.3518377。

按预先确定的验证集选择规则，我把它在训练+验证集上重训，然后只做一次测试。最终测试结果：

- Accuracy：0.4000；
- Macro-F1：0.2456114；
- 支持数：35。

这比原来的测试 Macro-F1 0.2504638 略低，因此我不能声称分类指标已经提升。验证集提升没有泛化到测试集，可能是受试者身份、类别不平衡和小样本共同造成的。结果保存在 `experiments/results/classifier_improvement/classifier_improvement.json`，并且没有根据测试集结果反向挑选模型。

SelectKBest 运行时还报告：

```text
UserWarning: Features [8107] are constant.
RuntimeWarning: invalid value encountered in divide
```

对应的是几何特征中的 `geometry_available` 常数列。它没有导致训练失败，但说明后续应直接去掉这一标志列；本次没有为了消除警告而修改已经评价过的测试结果。

## 10. 时序最小消融

我用 35 个 CK+ 测试序列的弱强度目标做了最小消融。这里的低状态 F1 是帧级代理指标，不是自录演讲视频上的事件 F1。

固定阈值为 0.25，平滑窗口为 5 帧，个人基线取每条序列前 20% 的强度中位数，森林置信度阈值为 0.35：

| 方法 | 有限 ρ 序列 | Mean Spearman | Median Spearman | 低状态 F1 | 平均状态切换 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定原始预测 | 35 | 0.5452 | 0.7144 | 0.1765 | 1.5143 |
| 固定阈值+平滑 | 35 | 0.6537 | 0.8824 | 0.1410 | 0.3714 |
| 个人基线 | 35 | 0.7009 | 0.9100 | 0.6276 | 0.7429 |
| 个人基线+可靠性门控 | 18 | 0.5028 | 0.8113 | 0.4670 | 0.2857 |

平滑显著减少状态切换，但低状态 F1 反而下降；个人基线对排序和低状态判定都有改善；可靠性门控进一步减少切换，但大量曲线被保持为常数，Spearman 只有 18 条可定义，不能把 18 条的平均值与 35 条的方法直接等同比较。

运行过程中出现了真实警告：

```text
ConstantInputWarning: An input array is constant; the correlation coefficient is not defined.
```

我没有把常数曲线的 ρ 填成 0 或 1，而是保留未定义状态并保存有效条数。结果在 `experiments/results/temporal_ablation/`。

## 11. 下一步

1. 对分类低结果补充 CLAHE/光照归一化、多帧训练和 HOG 参数消融，全部只在验证集选择；
2. 采集自录演讲视频并人工标注可见事件，才能计算真正的事件 Precision/Recall/F1；
3. 用真实视频检查个人基线的 20～30 秒校准、可靠性门控和恢复时间；
4. 在报告中明确区分 CK+ 弱代理、序列指标和演讲事件指标。

需要特别说明的误差来源是：旧分类实验和当前强度实验使用了数据集提供的 68 点标注做对齐，而网页运行时使用 dlib 预测的 68 点。旧分类指标不能直接等同于真实图片的在线精度。后续我专门补充了 dlib 域一致分类实验，强度模型的域差异仍保留为待评估项。

## 12. 真实自拍域差异与 happy 误判改进

在学校 CK+ 测试指标只有 Accuracy 0.400、Macro-F1 0.2456 的情况下，我又观察到网页真实自拍中的 happy 容易落入 disgust 或 surprise。我没有对个人照片硬编码类别，也没有根据单张照片改预测，而是先检查训练和推理的域差异。

旧分类训练使用 CK+ 提供的 68 点做双眼对齐，网页运行时却使用 dlib 预测的 68 点。两者虽然都是 68 点，但眼睛、嘴角的位置误差会直接改变几何特征和 HOG 的局部布局。因此我新增了与网页完全相同的峰值帧缓存流程：

1. 读取 CK+ 图像；
2. 使用 dlib HOG+SVM 检测人脸；
3. 使用 dlib 回归树预测 68 点；
4. 使用双眼中心的相似变换和双线性插值生成 160×160 人脸。

实际缓存 327/327 个表情峰值帧，全部走 `eye_similarity`，没有框回退或失败，耗时约 57.85 秒。缓存和清单位于：

- `data/processed/dlib_runtime_peak_frames.npz`
- `experiments/results/domain_aligned_classifier/cache_manifest.json`

我保留了修改前的模型和指标：

- `models/baselines/expression_svm_20261212_before_domain_alignment.pkl`
- `experiments/results/baseline_classifier_20261212/current_model_metrics.json`
- `experiments/results/baseline_classifier_20261212/current_confusion_matrix.csv`

我没有删除旧的 0.400/0.2456 结果。

## 13. 增强嘴部与眼部几何

在原有基础几何上，我增加了 15 项可解释的归一化特征：

- 嘴宽、张口和嘴宽/张口比；
- 上下唇距离；
- 嘴角相对嘴中心的抬高量；
- 左右嘴角高度差；
- 嘴部轮廓面积；
- 左右眼开合比和双眼不对称；
- 眉眼距离；
- 鼻唇距离、鼻宽/嘴宽；
- 嘴中心偏移和下半脸距离。

这些特征与 happy、disgust、surprise 的可见差异有关：happy 常见嘴角抬高与嘴宽增加，surprise 常见张口增加，disgust 则更多依赖鼻唇和嘴部细纹，后者仍由 HOG 补充。实现位于 `src/features.py`，并增加了合成几何点测试。

## 14. 域一致分类实验

分类器结构保持传统方法：

```text
HOG + 增强几何
-> SelectKBest(512)
-> StandardScaler
-> RBF SVM
```

所有候选只在 36 个验证序列上选择，测试集只在选定后评价一次。

| 验证变体 | Accuracy | Macro-F1 | happy Recall | disgust Recall | surprise Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| CK+ 标注点旧特征 | 0.5278 | 0.4323 | 0.6250 | 0.8333 | 0.5556 |
| dlib 对齐+基础几何 | 0.8889 | 0.8499 | 1.0000 | 0.8333 | 1.0000 |
| dlib 对齐+增强几何 | 0.8611 | 0.6979 | 1.0000 | 0.8333 | 1.0000 |
| dlib 对齐+增强几何+16×16 HOG | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

增强几何并非单独一定有效：`dlib 对齐+增强几何` 的 Macro-F1 0.6979 反而低于基础几何的 0.8499。它的失败是细节 HOG 与新增几何共同造成特征维度/尺度变化。最终胜出的是更粗的 16×16 HOG 单元与增强几何的组合，说明减少身份细节并保留嘴眼结构在验证集上更合适。

验证集只有 36 个序列，因此 100% 不能理解为泛化保证，也不能说明所有真实自拍都会正确。它只是本轮预先定义协议下的选择依据。

最终在 35 个无受试者重叠测试序列上只评价一次：

| 指标 | 旧模型 | 新模型 |
| --- | ---: | ---: |
| Accuracy | 0.4000 | 0.9429 |
| Macro-F1 | 0.2456 | 0.9189 |
| happy Recall | 0.8571 | 1.0000 |
| disgust Recall | 0.2000 | 1.0000 |
| surprise Recall | 0.7500 | 1.0000 |

旧混淆矩阵：

```text
[[1,1,3,0,0,0,2],
 [1,0,0,1,0,0,0],
 [0,0,1,1,2,1,0],
 [0,0,0,0,1,0,1],
 [0,0,0,0,6,0,1],
 [1,0,1,0,1,0,1],
 [0,1,1,0,0,0,6]]
```

新混淆矩阵：

```text
[[6,0,1,0,0,0,0],
 [0,2,0,0,0,0,0],
 [0,0,5,0,0,0,0],
 [0,0,0,1,1,0,0],
 [0,0,0,0,7,0,0],
 [0,0,0,0,0,4,0],
 [0,0,0,0,0,0,8]]
```

新模型测试只剩 2 个错误：一个 anger 被判成 disgust，一个 fear 被判成 happy。happy、disgust、surprise 的测试召回都达到 1.0。由于测试集每类样本很少，这仍然不等于真实自拍准确率为 94.29%。

结果保存在：

- `experiments/results/domain_aligned_classifier/domain_alignment_experiment.json`
- `experiments/results/domain_aligned_classifier/validation_variants.csv`
- `experiments/results/domain_aligned_classifier/selected_test_confusion_matrix.csv`

候选模型先保存为 `models/expression_svm_domain_aligned.pkl`，再按验证集选择结果部署到 `models/expression_svm.pkl`。没有按测试错误样本修改预测。

## 15. 部署后实际样例

CK+ 首图 `S005/001` 末帧重新返回：

```text
top_label = disgust
label = disgust
confidence = 0.9675106625
uncertain = false
classification_status = confident
alignment_method = eye_similarity
```

融合强度代理值为 0.650444。低置信度机制仍然保留，只是该样例已经高于 0.40 阈值。

在留出的测试受试者中，我实际运行了 happy 序列 `S010/006`：

```text
top_label = happy
confidence = 0.9719946152
uncertain = false
classification_status = confident
quality = 高
reliability = 高
```

这是 CK+ 留出样例，不是用户个人自拍，因此只能证明当前 dlib 推理链在同类 happy 姿态上有效，不能声称已经验证所有个人照片。

部署模型会记录训练域和 HOG/几何配置，`src.app_service` 分别提取分类模型配置和旧强度模型配置，避免破坏随机森林的 8118 维输入契约。新增测试锁定 `top_label/label/classification_status/uncertain/confidence/probabilities` 和部署模型配置。目前完整测试为 11 passed。

## 12. 低置信度类别语义和对齐异常修正

我在真实自拍联调时发现，网页虽然需要显示老师要求的具体表情类别，核心却把低置信度标签直接替换成了字符串 `uncertain`。这会把“分类结果”和“结果是否可信”混成一个字段，导致页面无法同时完成类别展示和可靠性门控。

我随后调整了核心输出语义：

- `label` 和 `top_label` 始终返回七类概率最大的类别；
- `confidence` 仍是该最大类别的概率；
- `uncertain` 单独表示是否低于 0.40 阈值；
- `classification_status` 返回 `confident` 或 `uncertain`，并附带中文状态；
- `probabilities` 继续返回完整七类概率。

兼容说明是：网页优先读取 `top_label` 和 `classification_status`；如果旧核心没有这些键，可以从 `probabilities` 推导最大类别，并把 `label=uncertain` 的旧语义视为低置信度状态而不是类别名。现有网页文件由网页对话维护，本次没有修改 `web/`。

对齐异常排查中，我确认旧实现把左右眼和“左眼向下移动 1 像素”的三个点一起交给 `estimateAffinePartial2D`。后两点构成近共线三角形，第三点没有提供稳定约束，异常关键点时可能得到退化或错误映射。我改为只用双眼点估计相似变换，并新增检查：关键点必须有限、双眼距离不能过小、矩阵必须有限且非退化、双眼映射误差不能超过 1.5 像素、输出不能是近似常数图像。检查失败时回退到人脸框裁剪；回退结果仍无效就明确报错，不再把纯色异常图送入特征和 SVM。

实现过程中，OpenCV 4.9 拒绝对双眼两点使用 `estimateAffinePartial2D(method=0)`，提示不支持该估计方法。我改为根据双眼中心、尺度和旋转角直接计算 2×3 相似变换矩阵；这样既保留传统几何变换原理，也避免鲁棒估计器在小样本和近共线点上的退化。正常 CK+ 首图实际走 `eye_similarity`，对齐图为 `160×160×3`，灰度标准差约 42.74，不是纯色图。

我还增加退化双眼测试：人为把两组眼睛点设为同一点，函数安全进入 `box_fallback`，返回非纯色有效图像并记录回退原因。另一个单元测试直接构造低置信度七类概率，确认 `label=top_label=anger`，同时 `uncertain=true`、`classification_status=uncertain`。首图重新生成后也保持相同语义，完整七类概率和融合强度不变。全部 9 项测试通过。

## 16. 部署后的匿名自拍复核

新模型部署后，网页对话从用户提供的户外微笑照片应用截图中裁出照片预览作为临时本地测试，不把个人图片提交仓库。旧模型对该样例曾显示厌恶；戴耳机近景自拍看到过惊讶误判，但本轮没有重新裁剪复核。截图经过界面缩放和压缩，因此我只把它当作部署后方向性复核，不写入正式测试指标。

最新 dlib 对齐模型在户外微笑截图裁剪上实际返回：

```text
top_label = happy
confidence = 0.44411865
classification_status = confident
quality = 低
reliability = 低
```

这次类别倾向从旧模型的厌恶变为快乐，但可靠性仍因截图质量低和随机森林分歧而保持低。它不能证明所有真实照片都会变准，只能说明本轮域一致训练与几何特征对这类误判有改善，而且网页在低可靠性时仍保留真实类别和风险提示。
