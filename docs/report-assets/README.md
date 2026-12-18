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
| `code_final_annotation.png` | 最终人脸标注绘制与文本面板源码 | `web/annotations.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `code_intensity.png` | 弱标签、随机森林和强度融合源码 | `train/train_intensity.py`、`src/intensity.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `code_temporal_reliability.png` | 个人基线与可靠性门控源码 | `src/temporal.py`、`src/reliability.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `code_camera.png` | 连续摄像头权限、`MediaRecorder` 与 CCv2 注册源码 | `web/camera_recorder.py` | `report/capture_report_evidence.py` 截取当前源码行号 |
| `ai_selection.png` | 参与选题和解释边界决策的原始对话截图 | 用户提供的 `C:\Users\honor\Desktop\截图` 目录 | 去除截图空白边缘并纵向拼接，未改写对话文字 |
| `ai_spearman.png` | 强度指标选择与 Mean Spearman 讨论的原始对话截图 | 用户提供的 `C:\Users\honor\Desktop\截图` 目录 | 去除截图空白边缘并纵向拼接，未改写对话文字 |
| `ai_dlib.png` | dlib 来源、兼容性和项目分工讨论的原始对话截图 | 用户提供的 `C:\Users\honor\Desktop\截图` 目录 | 去除截图空白边缘并纵向拼接，未改写对话文字 |
| `ai_issue_confidence.png` | 低置信度类别与状态混用问题咨询 | 用户提供的 `C:\Users\honor\Desktop\截图` 目录 | 去除截图空白边缘 |
| `ai_issue_domain.png` | 真实照片误判、训练推理域差异和修复方向咨询 | 用户提供的 `C:\Users\honor\Desktop\截图` 目录 | 去除截图空白边缘 |
| `ai_issue_annotation.png` | 图片中缺少类别、置信度和强度标注的问题咨询 | 用户提供的 `C:\Users\honor\Desktop\截图` 目录 | 去除截图空白边缘 |
| `ai_issue_small_face.png` | 小脸视频导致可靠性为低的问题咨询 | 用户提供的 `C:\Users\honor\Desktop\截图` 目录 | 只使用不含个人画面的 JSON 诊断截图 |
| `ai_issue_camera.png` | 单张摄像头与图片分析重复、改连续录像的咨询 | 用户提供的 `C:\Users\honor\Desktop\截图` 目录 | 排除含个人画面的第一张截图 |
| `web_image_result.png` | 图片分析页实机截图 | `http://127.0.0.1:8519` 当前 Streamlit 应用 | 浏览器运行 CK+ 示例并加载域一致新模型后截取 |
| `web_speech_result.png` | 演讲训练页的短测试视频分析截图 | 当前 Streamlit 应用 | 浏览器上传 CK+ 短测试视频后截取；不是连续摄像头截图 |
| `web_evaluation_result.png` | CK+ 评价页实机截图 | `http://127.0.0.1:8519` 当前 Streamlit 应用 | 浏览器打开域一致模型当前结果后截取 |
| `web_methods_result.png` | 方法与失败案例页实机截图 | `http://127.0.0.1:8519` 当前 Streamlit 应用 | 浏览器打开方法页后截取 |
| `ai_interaction.png` | 旧版 AI 协作整理图，当前报告不再使用 | “演讲之镜：实验报告”对话及当前审核对话 | 保留作历史资产，不作为最终报告证据 |

后续新增图片时，应同时记录原始输入、生成脚本、生成日期和对应报告章节。网页截图必须是真实运行界面，不得用示意图代替结果截图。

连续摄像头练习已通过离屏 Edge 假摄像头链路验证，用户随后也在物理摄像头上完成了连续录制，确认录制、回放和后续视频分析链路可以运行。报告没有保存录制画面或用户物理摄像头截图；其他电脑的权限、驱动、编码格式和更长录制时间仍需现场确认。
