# MaterialInspect AI 后续开发护栏

## 一、项目定位

MaterialInspect AI 是金属表面缺陷智能质检辅助系统，用于缺陷检测、分割、几何量化、启发式风险排序、材料解释和辅助质检报告生成。

## 二、系统边界

- 只用于辅助质检和复检优先级排序。
- 不作为企业最终接收或拒收依据。
- 不预测材料强度、疲劳寿命、腐蚀速率等材料性能。
- 不做确定性工艺追溯。
- 没有真实标尺或成像分辨率时，几何量只能使用像素尺度或归一化面积占比。
- 材料解释必须使用谨慎措辞，例如“可能”“提示”“建议进一步验证”。

## 三、开发规则

- 不要随意修改 results/ 下已有实验结果。
- 不要修改模型权重文件。
- 不要伪造预测结果。
- 不要生成随机 mask 来冒充模型输出。
- 不要为上传图片编造风险等级或材料解释。
- 缺少权重或模型结构时，必须清楚提示用户，而不是假装完成推理。
- 保留现有 Sample Gallery 和 Inspection Report 功能。
- 新功能优先写成 src/services/ 下的小模块，不要把所有逻辑堆进 app/streamlit_app.py。
- Streamlit UI 使用中文。
- 代码注释要简洁、技术化。

## 四、后续测试命令

每次改动后至少运行：

```powershell
python scripts/health_check.py
python -m compileall app src scripts
```
