# 课程提交材料包说明

本包用于课程提交与材料审阅，不是含 API Key 的本地演示包。

## 包含

- 最终 **14 页**课堂 PPT：`第25组-少样本开放意图识别与智能客服.pptx`
- 项目报告：`第25组-少样本开放意图识别与智能客服.pdf`（同名 DOCX 可编辑版）
- 完整客服 Agent 工作台：`app_gate8.py`
- 课堂演示入口与启动脚本：`app_demo.py`、`start_full_demo.ps1`
- 完整源码：`src/`
- 模型配置、所选 heads、Plain42 adapter、embedding 缓存、30 条虚构政策
- 本地 Python 虚拟环境 `.venv/`（Windows 平台；由原机 `.venv` 直接打包）
- 核心结果 CSV、最终分析图、测试、报告与操作卡
- 数据集支持集和必要 manifest
- `RELEASE_MANIFEST.json` 与 `SHA256SUMS.txt`

## 明确不包含

- `configs/demo_api.env`：**真实 API Key 不在提交包中**
- 演示访问令牌
- `data/raw`、session DB、旧 Streamlit 界面、旧截图、历史全量预测 CSV
- 基础 Qwen/GTE 模型权重（本机 `data/model_cache`，约 1.94 GB）

## 本地运行

需要本机已有基础模型缓存；本包已带原机 Windows `.venv`，但 `.venv` 内的解释器路径仍指向原机 Python 安装位置，跨机器运行可能需要重建环境。

```powershell
cd <解压目录>
.\start_full_demo.ps1
```

该启动器默认要求 `configs/demo_api.env`。提交包为了避免 Key 泄露没有包含它；如需启用 DeepSeek 增强模式，请从 `configs/demo_api.env.example` 复制并填入自己的 Key。

如果只做代码审阅或离线演示，可直接使用已有离线路由；离线中文固定短句和完整运行边界见 `docs/DEMO_OPERATIONS_FULL.md`。

## 说明

主项目仓库：

https://github.com/KeZhong214/clinc150-open-intent-pilot/tree/demo-release-final

主实验的冻结结果、阈值和测试集没有被重新训练或改写。API 仅用于受限翻译和中文润色，不决定业务工具权限。
