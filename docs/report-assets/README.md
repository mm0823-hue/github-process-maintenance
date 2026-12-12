# 报告资产登记

报告资产统一放在本目录。每项资产必须能追溯到数据文件、脚本输出或真实界面截图。

| 文件 | 内容 | 来源 | 生成方式 |
| --- | --- | --- | --- |
| `system_flow.png` | 系统总体流程图 | 执行方案与当前源码任务 | `report/build_report.py` 生成 |
| `ckplus_emotion_counts.png` | CK+ 七类序列数量 | `CK+/data/Emotion_labels.zip`；类别编号依据 CK+ 原始论文 | `report/build_report.py` 从压缩包只读统计后生成 |
| `first_ckplus_pipeline.png` | 首图人脸框、68 点与对齐结果 | `experiments/results/first_ckplus_image/` 中的三张真实输出 | `report/build_report.py` 组合，不改变像素内容 |
| `classifier_confusion_matrix.png` | 旧模型与 dlib 域一致模型测试混淆矩阵对比 | `experiments/results/baseline_classifier_20261212/`、`experiments/results/domain_aligned_classifier/` | `report/build_report.py` 读取两轮测试矩阵后绘制 |
| `intensity_spearman_distribution.png` | 35 条测试序列的 Spearman 分布 | `experiments/results/intensity/sequence_metrics.csv` | `report/build_report.py` 排序后绘制 |
| `temporal_ablation.png` | 固定预测、平滑、个人基线和门控对比 | `experiments/results/temporal_ablation/temporal_ablation.json` | `report/build_report.py` 读取四种变体后绘制 |
| `code_quality.png` | 图像质量统计与 Laplacian 检测源码 | `src/quality.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `code_face_align.png` | 人脸检测、68 点检测与对齐源码 | `src/face_pipeline.py`、`src/preprocess.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `code_features.png` | HOG、LBP 与几何特征源码 | `src/features.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `code_classifier.png` | SVM 推理与置信度门控源码 | `src/classifier.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `code_intensity.png` | 弱标签、随机森林和强度融合源码 | `train/train_intensity.py`、`src/intensity.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `code_temporal_reliability.png` | 个人基线与可靠性门控源码 | `src/temporal.py`、`src/reliability.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `web_image_result.png` | 图片分析页实机截图 | `http://127.0.0.1:8519` 当前 Streamlit 应用 | 浏览器运行 CK+ 示例并加载域一致新模型后截取 |
| `web_speech_result.png` | 演讲训练页实机截图 | `http://127.0.0.1:8519` 当前 Streamlit 应用 | 浏览器上传 CK+ 短测试视频后截取 |
| `web_evaluation_result.png` | CK+ 评价页实机截图 | `http://127.0.0.1:8519` 当前 Streamlit 应用 | 浏览器打开域一致模型当前结果后截取 |
| `web_methods_result.png` | 方法与失败案例页实机截图 | `http://127.0.0.1:8519` 当前 Streamlit 应用 | 浏览器打开方法页后截取 |
| `ai_interaction.png` | AI 协作交流摘录 | “演讲之镜：实验报告”对话及当前审核对话 | `report/capture_report_evidence.py` 根据记录整理并截图 |

后续新增图片时，应同时记录原始输入、生成脚本、生成日期和对应报告章节。网页截图必须是真实运行界面，不得用示意图代替结果截图。
