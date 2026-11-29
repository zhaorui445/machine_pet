# 小满对话模型

机器宠物“小满”的本地对话模型、桌面软件、训练与审核工具。仓库地址保留为 `zhaorui445/machine_pet`，项目名称统一为《小满对话模型》。本次发布日期：2026-11-29。

## 当前软件和模型

- Windows 桌面入口：`virtual_pet/desktop.pyw`；当前桌面快捷方式使用 `--candidate`，对应 `_snapshots/actor-capability-r5-20261128/candidate/virtual_pet/`。主软件与该候选目录均已收录。
- 实际运行底座：`Qwen/Qwen3-4B-Instruct-2507`，固定版本 `cdbee75f17c01a7cc42f958dc650907174af0554`，使用本地 NF4 推理缓存。历史 PetLM 从零训练实验也保留代码，但不能把当前 Qwen 底座描述为从零训练成果。
- 最新训练产物：R53 LoRA 第一个短块。原报告认定未达到发布门槛，仅在私人模型归档中保存，未替换当前运行底座。
- 软件包含儿童/成人对话、记忆与提醒、时钟计时及可选公开信息查询。真实电机与导航尚未接入。运行限制详见 [软件说明](virtual_pet/README.md)。

## 文件分类

| 位置 | 内容 |
|---|---|
| `petlm/`、`configs/`、`tests/` | 最新训练、推理、评估代码与测试 |
| `virtual_pet/`、`_snapshots/actor-capability-r5-20261128/` | 软件主目录、当前候选软件和说明 |
| `data/petlm/` | 允许公开的小型审核数据、清单和必要加载脚本 |
| `manifests/` | 发布校验、最新模型角色、归档范围及历史数据目录索引 |
| OneDrive 的 `小满对话模型/2026-11-29/` | 权重、最新数据、软件依赖、私有审核材料与源码备份 |

## 启动

1. 安装 Python 3.11，并创建项目 `.venv`；按 `requirements-gpu.txt`、`requirements-training.txt` 和 `requirements.txt` 配置原有环境。当前 Qwen 额外依赖随私人归档保存，完整版本记录见 `requirements-runtime-lock.txt`。
2. 按 [归档与恢复说明](docs/归档与恢复.md) 恢复模型、数据与依赖到仓库根目录。仅克隆 GitHub 不能运行完整本地模型。
3. Windows 下双击 `启动小满.cmd`，或执行：

```powershell
.\.venv\Scripts\pythonw.exe -X utf8 virtual_pet/desktop.pyw --candidate
```

首次加载会校验模型；缺少归档文件时请先恢复。无需模型的网页演示可运行 `python virtual_pet/app.py`。

## 数据与记录

[数据发布说明](DATA_RELEASE.md) · [最新审核数据](data/petlm/dialogue/xiaoman-r53-approved-public/manifest.json) · [历史开发起点](docs/历史开发起点.md)

归档只保存版本与证据，不改变审核结论，不自动触发训练。冻结盲测、用户聊天数据库、账号配置及密钥未放入公开仓库。第三方模型与语料沿用各自原许可。

[存储与查重记录](docs/存储与清理记录.md)
