# 课程提交材料包说明

本包用于课程提交与材料审阅，按“组别-报告题”命名，**不超过 20MB**。
它不包含 API Key、.venv、模型基础权重或原始数据，不是可直接启动的演示运行包。

## 包含

- 最终 **14 页**课堂 PPT：`第25组-少样本开放意图识别与智能客服.pptx`
- 项目报告：`第25组-少样本开放意图识别与智能客服.pdf`（同名 DOCX 可编辑版）
- 核心源码：`src/`、`tests/`
- 客服 Agent 工作台与启动脚本：`app_gate8.py`、`app_demo.py`、`preflight_demo.py`、`start_full_demo.ps1`
- `requirements.txt`、`configs/demo_api.env.example`
- `README_SUBMISSION.md`、`README_FULL.md`
- `RELEASE_MANIFEST.json` 与 `SHA256SUMS.txt`

## 明确不包含

- `configs/demo_api.env`：**真实 API Key 不在提交包中**
- 演示访问令牌
- `.venv/`、`data/raw`、`data/model_cache`、模型 head/adapter/embedding 缓存
- 完整结果 CSV、图表源文件、历史预测、session DB 和临时日志

## 运行说明

本包是**报告 + PPT + 核心源码**提交包，不承诺解压后直接运行。完整运行需要原项目工作目录中的 `.venv`、基础 Qwen/GTE 模型缓存（约 1.94GB）以及可选 API 配置。
如需运行，请在原项目仓库或具备模型缓存的环境中执行；DeepSeek 增强模式需要用户自行创建 `configs/demo_api.env`。

## 说明

主项目仓库：

https://github.com/KeZhong214/clinc150-open-intent-pilot/tree/demo-release-final

主实验的冻结结果、阈值和测试集没有被重新训练或改写。API 仅用于受限翻译和中文润色，不决定业务工具权限。
