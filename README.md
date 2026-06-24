# AI 医学影像辅助诊断系统

<p align="center">
  <strong>AI Medical Imaging Auxiliary Diagnosis System</strong><br/>
  基于深度学习的医学影像辅助诊断原型 · 教学 / 毕业设计 / 技术演示
</p>

<p align="center">
  <a href="#快速开始"><img src="https://img.shields.io/badge/Quick%20Start-README-brightgreen" alt="Quick Start"/></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Streamlit-1.28%2B-ff4b4b" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/FastAPI-0.104%2B-009688" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/License-Academic%20Use-lightgrey" alt="License"/>
</p>

---

## 目录

- [项目简介](#项目简介)
- [功能特性](#功能特性)
- [技术架构](#技术架构)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [数据说明](#数据说明)
- [数据来源与引用](#数据来源与引用)
- [训练与迭代学习](#训练与迭代学习)
- [常见问题](#常见问题)
- [免责声明](#免责声明)

---

## 项目简介

本系统面向 **医学信息学教学、毕业设计与科研演示**，模拟医院辅助诊断流程：

```text
患者录入 → 影像上传 → AI 分析 → 诊断建议 → 医生审核 → 报告生成 → 结果存储
```

系统覆盖 **胸部 CT、腹部 B 超、头颅 MRI、X 光片** 四类检查，支持 **24 种常见病种** 的影像辅助分析。AI 推理采用 **ResNet18 影像分类 + TextCNN 文本分析 + 临床推理 + 医学知识库 + 典型案例检索** 的多源融合方案。

> **重要说明**：本系统为辅助诊断原型，**不替代** 持证医生的专业判断，**不可用于真实临床诊疗**。

---

## 功能特性

| 模块 | 说明 |
|------|------|
| **七步诊疗工作流** | 医生端完整流程，患者端报告查询与审核状态跟踪 |
| **AI 多模态分析** | 影像为主（78%）、文本为辅（22%）的概率融合；高置信影像结果可锁定诊断 |
| **医学知识库** | 24 病种影像特征、诊断标准、治疗原则（中文展示，外文来源双语标注） |
| **典型案例库** | 约 200 条案例，支持关键词 / 病种 / 检查类型检索 |
| **医生审核闭环** | 医生纠正后自动迭代知识库与案例库 |
| **报告导出** | HTML / PDF / 打印报告，含 AI 分析附图 |

**演示账号（默认）**

| 角色 | 用户名 | 密码 |
|------|--------|------|
| 医生 | `doctor` | `123456` |
| 患者 | `patient` | `123456` |

---

## 技术架构

```text
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit 前端 (8501)                     │
│  首页 · 患者档案 · 医学知识库 · 案例库 · AI分析 · 统计 · 报告  │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP
┌───────────────────────────▼─────────────────────────────────┐
│                   FastAPI 后端 (8000)                        │
│  ResNet18 影像推理 │ TextCNN 文本分析 │ 临床推理 │ 案例检索   │
└───────────────────────────┬─────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
   SQLite 数据库      知识库 / 案例库        模型权重 (.pth)
```

| 层级 | 技术选型 |
|------|----------|
| 前端 | Streamlit |
| API | FastAPI + Uvicorn |
| 影像模型 | ResNet18（PyTorch） |
| 文本模型 | TextCNN + jieba |
| 数据库 | SQLite |
| 报告 | ReportLab |

---

## 快速开始

### 环境要求

- **操作系统**：Windows 10/11（推荐）；Linux / macOS 可手动执行等效命令
- **Python**：3.10 及以上
- **硬件**：建议 8 GB+ 内存；NVIDIA GPU 可加速模型训练

### 1. 克隆仓库

```bash
git clone https://github.com/LANawa/AI-Medical-Imaging-Diagnosis.git
cd AI-Medical-Imaging-Diagnosis
```

### 2. 安装依赖

```bash
py -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 3. 准备知识库与案例库（首次运行）

仓库已包含 **整理后的训练数据集**（`data/数据集/`）与 **预训练模型权重**（`models/`）。首次使用需构建知识库与案例库：

```bash
venv\Scripts\python.exe scripts\download_medical_resources.py --total-cases 200
venv\Scripts\python.exe scripts\learn_knowledge.py
venv\Scripts\python.exe scripts\learn_cases.py --rebuild
```

### 4. 启动系统

```bash
start.bat
```

| 服务 | 地址 |
|------|------|
| 前端 | http://127.0.0.1:8501 |
| API | http://127.0.0.1:8000 |

停止服务：`stop.bat`

### 5. 重新训练（可选）

```bash
train.bat
```

支持从已有权重续训，最优检查点保存至 `models/image_resnet.pth`。

---

## 项目结构

```text
AI-Medical-Imaging-Diagnosis/
├── frontend/              # Streamlit 页面与组件
├── api/                   # FastAPI 服务、ResNet / TextCNN 推理
├── models/                # 模型定义与预训练权重
├── knowledge/             # 知识库、案例库、概率融合、临床推理
├── nlp/                   # 文本预处理
├── agent/                 # 诊断建议生成
├── database/              # SQLite 数据访问
├── scripts/               # 下载、训练、学习脚本
├── data/
│   ├── 数据集/            # 四类检查训练图片（已整理入库）
│   ├── 医学知识库/        # 病种知识 JSON
│   ├── 典型案例库/        # 案例 JSONL
│   └── 文档数据集/        # MultiCaRe 等元数据
├── start.bat              # 一键启动
├── train.bat              # 一键训练
├── stop.bat               # 停止服务
└── requirements.txt
```

---

## 数据说明

### 仓库内已包含

| 内容 | 路径 | 规模（参考） |
|------|------|--------------|
| 训练影像 | `data/数据集/` | 约 2.9 万张，4 类检查 × 24 病种 |
| 预训练权重 | `models/*.pth` | ResNet18 + TextCNN |
| 医学知识 | `data/医学知识库/` | 24 病种 |
| 典型案例 | `data/典型案例库/` | 约 200 条 |
| 文档元数据 | `data/文档数据集/` | MultiCaRe 标注等 |

### 未纳入仓库（运行时生成 / 可重新下载）

| 内容 | 说明 |
|------|------|
| `data/下载暂存/` | 原始下载缓存，运行 `download_datasets.py` 可重新拉取 |
| `database/medical.db` | 运行时 SQLite，首次启动自动初始化 |
| `database/uploads/` | 用户上传的影像 |
| `venv/` | Python 虚拟环境 |

> **GitHub 体积提示**：含训练集后仓库约 **1 GB**。若推送失败，可考虑 [Git LFS](https://git-lfs.github.com/) 或将 `data/数据集/` 改为 Release 附件 / 网盘分发，README 中保留下载脚本说明。

---

## 数据来源与引用

训练数据由多源公开医学影像数据集经脚本下载、清洗、按 **检查类型 / 病种** 归类后汇入 `data/数据集/`。医学知识库中文特征为项目内置整理；展示外文来源时采用 **「中文（English）」** 双语格式。

### 主要训练数据来源

| 数据集 | 来源 | 检查类型 | 链接 |
|--------|------|----------|------|
| MedMNIST v2 | 国外 | X 光、腹部 B 超 | [HuggingFace](https://huggingface.co/datasets/albertvillanova/medmnist-v2) |
| NIH ChestX-ray14 | 国外 | X 光、胸部 CT | [HuggingFace](https://huggingface.co/datasets/arudaev/chest-xray-14) |
| Chest X-Ray Pneumonia | 国外 | X 光 | [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |
| MURA | 国外 | X 光 | [HuggingFace](https://huggingface.co/datasets/eliaskhl/are-mura) |
| RSNA Pneumonia Detection | 国外 | X 光 | [HuggingFace](https://huggingface.co/datasets/kmader/rsna-pneumonia-detection) |
| 天池医学影像 | **国内** | 多模态 | [天池数据集](https://tianchi.aliyun.com/dataset) |

**国内镜像加速 HuggingFace**：https://hf-mirror.com

**补充下载脚本**：

```bash
venv\Scripts\python.exe scripts\download_datasets.py --list    # 查看列表
venv\Scripts\python.exe scripts\download_datasets.py --quick   # 快速下载
venv\Scripts\python.exe scripts\download_datasets.py --all     # 全量下载
```

### 知识库 / 案例库来源

| 数据 | 来源 | 链接 |
|------|------|------|
| MultiCaRe 影像描述 | 国外 | [Zenodo 10404371](https://zenodo.org/records/10404371) |
| 项目内置中文医学知识 | 作者整理 | 仓库内 `knowledge/` |

### 引用建议（答辩 / 论文）

- MultiCaRe: Zenodo Record 10404371
- MedMNIST: Yang et al., *MedMNIST*
- NIH ChestX-ray14: Wang et al., CVPR 2017
- MURA: Rajpurkar et al., *MURA*

---

## 训练与迭代学习

```bash
# 影像模型训练（ResNet18）
train.bat

# 文本模型训练（TextCNN，按检查类型）
venv\Scripts\python.exe scripts\train_textcnn.py

# 医生纠正后的迭代学习
venv\Scripts\python.exe scripts\iterative_learn.py
```

训练中断不影响演示：`models/image_resnet.pth` 保存验证集最优权重，可直接 `start.bat` 启动。

---

## 常见问题

**Q：训练到一半关机，系统还能用吗？**  
A：可以。已保存的最优权重可直接用于推理与演示。

**Q：克隆后还需要下载训练图片吗？**  
A：不需要。`data/数据集/` 已随仓库提供；若你自行精简了仓库体积，可用 `scripts/download_datasets.py` 重新拉取原始数据。

**Q：能否用于真实临床诊断？**  
A：**不能。** 仅供教学、毕业设计与技术演示。

**Q：推送 GitHub 时提示文件过大？**  
A：检查是否有超过 100 MB 的单个文件；大体积数据建议使用 Git LFS 或外部存储 + 脚本下载方案。

---

## 免责声明

本项目仅供 **课程设计、毕业设计、学术研究及技术演示** 使用，**不构成医疗建议**，**不用于真实临床诊断**。使用公开医学数据集时请遵守各数据集的许可协议与引用要求。因使用本项目产生的任何医疗或法律后果，作者不承担责任。

**License**：代码部分可按所选开源协议发布；**医学影像数据集版权归原作者所有**，请遵循各数据集官方许可，勿将受版权保护的数据违规再分发。

---

## 作者

**LANawa** — 课程设计 / 毕业设计项目 · AI 医学影像辅助诊断系统

- 仓库：[github.com/LANawa/AI-Medical-Imaging-Diagnosis](https://github.com/LANawa/AI-Medical-Imaging-Diagnosis)
- 问题反馈：[Issues](https://github.com/LANawa/AI-Medical-Imaging-Diagnosis/issues)
