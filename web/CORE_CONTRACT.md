# 网页与核心算法接口约定

## 1. 接入方式

网页默认导入 `src.app_service`，也接受候选模块 `src.core_api`。如需临时指定其他模块，可设置环境变量：

```powershell
$env:SPEECH_MIRROR_CORE_MODULE="src.my_service"
```

网页只调用接口，不复制或改写核心算法。若模块不存在或接口导入失败，页面保留输入预览并显示缺失项，不生成占位数值。

## 2. 必需接口

```python
def service_info() -> dict:
    """可选：返回模型、版本、外部检测器和已知限制。"""


def analyze_image(
    image_rgb,
    context=None,
    progress_callback=None,
) -> dict:
    """输入 uint8 RGB ndarray，返回单图完整结果。"""


def analyze_video(
    video_path,
    progress_callback=None,
    sample_fps=2.0,
) -> dict:
    """输入本地视频路径，返回序列、基线、事件、可靠性与摘要。"""
```

`progress_callback(fraction, message)` 中 `fraction` 应位于 `0.0～1.0`，`message` 是当前步骤的简短中文说明。

## 3. 单图输出

推荐键名如下。视觉字段必须是网页可直接显示的 RGB ndarray、PIL Image 或编码后的 PNG/JPEG bytes。

```text
{
  "visuals": {
    "face_box": <带人脸框的图像>,
    "landmarks": <带关键点的图像>,
    "aligned_face": <对齐后的 RGB 人脸>,
    "original": <可选，原图>
  },
  "prediction": {
    "top_label": "<七类中概率最大的类别，例如 happy>",
    "label": "<兼容字段；也应为首选类别>",
    "classification_status": "<confident 或 uncertain>",
    "uncertain": <布尔值>,
    "confidence": <0..1>,
    "probabilities": {
      "anger": <0..1>,
      "contempt": <0..1>,
      "disgust": <0..1>,
      "fear": <0..1>,
      "happy": <0..1>,
      "sad": <0..1>,
      "surprise": <0..1>
    }
  },
  "intensity": {
    "value": <融合强度 0..1>,
    "parts": {
      "probability": <分类概率强度>,
      "geometry": <关键点几何强度>,
      "model": <随机森林强度>,
      "forest_std": <随机森林树间标准差>,
      "model_confidence": <森林一致度>
    },
    "target_type": "weak proxy"
  },
  "quality": {
    "brightness": <数值>,
    "laplacian_var": <数值>,
    "overexposed_ratio": <0..1>,
    "face_ratio": <0..1>,
    "roll_deg": <数值>,
    "quality_level": "<高/中/低>"
  },
  "reliability": {
    "level": "<高/中/低>",
    "reasons": ["<可观察原因>"],
    "score": <可选数值>
  },
  "elapsed_s": <可选>,
  "meta": {
    "face": {
      "box": [<x>, <y>, <width>, <height>]
    }
  }
}
```

兼容说明：网页可读取顶层 `label`、`confidence`、`probabilities`、`aligned_face` 等旧键，也兼容直接返回数值的 `intensity`。新实现应优先使用上述结构，并分别保留随机森林强度、树间标准差与融合强度，避免只显示一个无法解释的分数。

网页的“最终人脸标注图”只使用核心实际返回的 `meta.face.box` 和预测字段绘制。框坐标缺失时不会猜测人脸位置，也不会用其他样例替代，只显示降级说明并保留原始输入与已有中间图。

## 4. 视频输出

```text
{
  "series": [
    {
      "time_s": <秒>,
      "intensity": <0..1>,
      "confidence": <0..1>,
      "label": "<类别>",
      "reliability": "<高/中/低>"
    }
  ],
  "baseline": {
    "<基线参数名>": <数值或描述>
  },
  "events": [
    {
      "start_s": <秒>,
      "end_s": <秒>,
      "type": "<持续低表达/短时快速变化/恢复缓慢/数据不可靠>",
      "reliability": "<高/中/低>",
      "evidence": "<可观察证据>"
    }
  ],
  "reliability": {
    "level": "<高/中/低>",
    "reasons": ["<原因>"]
  },
  "summary": {
    "processed_frames": <整数>,
    "reliable_frame_ratio": <0..1>,
    "mean_intensity": <0..1>,
    "event_count": <整数>
  },
  "meta": {}
}
```

时序页只把 `intensity` 解释为可见表情强度代理值。低可靠性片段不升级为心理状态结论。

## 5. 集成检查

1. `service_info()` 可调用，或至少存在两个主函数。
2. `analyze_image()` 对一张 CK+ PNG 返回完整字典。
3. `analyze_video()` 对一段短视频返回时间序列。
4. 视觉数组为 RGB 顺序；若核心内部采用 OpenCV BGR，应在 `src.app_service` 边界转换。
5. 概率与置信度位于 `0～1`；强度位于 `0～1`。
6. 缺失结果时使用 `None` 或省略键，不填随机值、常数或固定样例。

## 6. 页面验收

- 图片页同时显示：输入预览、人脸框、关键点、对齐人脸、类别、置信度、概率、强度、图像质量、可靠性。
- 视频页显示：输入预览、处理进度、个人基线、强度曲线、问题片段、可靠性、时间轴和训练摘要。
- 图片分析页保留单张拍照；演讲训练页支持浏览器连续摄像头录制，并将录制视频复用现有视频时序分析链路。
- 所有结果可导出；无输入或核心缺失时页面不崩溃。
