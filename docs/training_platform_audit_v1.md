# 训练平台 V1 现状审计

审计日期：2026-07-17。审计方式为仓库文件读取、图片 SHA-256 split 核验、配置读取、SQLite `mode=ro` 查询和运行环境探测。本轮没有执行训练、评估、模型加载/激活或数据库写入。

## 1. 数据资产

| 资产 | 实际状态 | 能力 | 缺口与风险 |
| --- | --- | --- | --- |
| `data/gc10-det` | 2,292 图、2,292 标签；train/val/test=1600/456/236 | YOLO格式完整；同名和同SHA跨split均为0 | 与平台副本使用不同split，无法用版本号解释差异 |
| `storage/datasets/yolo_defect` | 2,292 图、2,292 标签；1831/226/235 | 当前平台注册路径；无缺标签、无跨split同SHA | 只是可变目录，没有item manifest、来源哈希或冻结记录 |
| `yolo_defect_industrial_aug` | 4,502 图；train含2,210增强图，val/test保持原图 | 仅增强train；当前未发现跨split同SHA | 只有汇总JSON，没有逐增强图到原图的lineage manifest |
| `yolo_defect_industrial_light_aug` | 4,123 图；train含1,831增强图 | 同上 | 同上；两套增强集及多次训练无法关联到统一DatasetVersion |
| `data/severstal` | 12,568 图；train/val=10,054/2,514 | 固定CSV split；ImageId交集为0 | 没有独立test；只有U-Net二分类训练，DeepLabV3+仍是占位 |
| KSDD2 PatchCore冻结集 | 40样本；train/validation/test=20/10/10；SHA重复0 | manifest含图像SHA、感知哈希、人工整图标签、质量和GT摘要 | 40张许可证均为`license_unknown`，正式inclusion均为`excluded`，只能隔离实验 |
| PatchCore样本库 | SQLite 64行：30 good、10 anomaly、24 archived | 有SHA、感知哈希、来源、质量、人工审核、事件、用途建议 | 64行许可证均未知且正式排除；用途建议不等于正式DatasetSplit |
| 上传与业务资产 | `storage/uploads` 85文件，含20检测原图和64 PatchCore样本 | 来源记录可追踪到业务ID | 项目实际使用`storage/uploads`，并不存在任务描述中的`runtime/uploads`业务目录 |
| 案例/候选/复核 | 当前`cases`、`case_candidates`、`review_tasks`均0行 | Schema和工作流已存在 | 当前没有可用于构建正式训练版本的真实案例样本 |
| 训练/评估产物 | `storage/models` 289文件、约506MB；21个YOLO训练/评估目录；PatchCore完整数值产物 | 存在best/last、曲线、混淆矩阵、评估摘要 | 无统一run ID、artifact清单、retention和发布关系；部分失败目录不完整 |
| 旧结果目录 | `results` 279文件、约112MB | GC10和Severstal基线可复核 | 与`storage/models/training_runs`并存，产物所有权和保留策略重复 |

实际训练目录中没有发现名称含mask、overlay、heatmap、result、report或pred的图片混入四个YOLO训练split；该检查不能替代未来基于`asset_role`的强制准入。

## 2. 训练与数据脚本

| 链路 | 当前实现 | 恢复/设备/确定性 | 主要风险 |
| --- | --- | --- | --- |
| YOLO基础训练 | `src/detection/train_yolo_gc10.py` | CPU/CUDA；无显式seed、deterministic或resume | 直接引用目录；`exist_ok=True`；训练后立即对同一配置val |
| YOLO工业训练 | `scripts/train_yolov8n_industrial.py` | CPU/CUDA；seed；deterministic默认false；无统一resume run | 默认可复制`best.pt`覆盖正式`gc10_yolov8n_best.pt`；训练脚本自行评估test并部署 |
| GC10准备 | `src/detection/prepare_gc10_yolo.py`与`scripts/prepare_gc10_yolo_dataset.py` | 均支持seed和copy | 两套实现产生了不同split；后一脚本的flat YOLO路径把传入seed写死为20260706 |
| YOLO增强 | `build_yolov8n_industrial_aug_dataset.py` | seed；只增强train | 可`--overwrite`重写目录；缺逐样本lineage与manifest SHA |
| Severstal分割 | `train_unet_severstal.py` | CPU/CUDA；seed；每epoch last/best；无resume | 不保存optimizer；无CUDA确定性快照；训练类与`unet_model.py`重复 |
| DeepLabV3+ | 只有状态和占位adapter | 不可训练/不可推理 | 不能宣称当前实际支持DeepLabV3+训练 |
| PatchCore | `train_patchcore.py` | CPU/CUDA；seed；dry-run；数值型产物SHA | 无resume；`--overwrite`替换同ID目录；不属于统一run体系 |
| KSDD2实验 | `run_patchcore_experiment.py` | 冻结、训练、标定、评估、报告、可选注册一体化 | 单脚本职责过多；默认manifest硬编码到用户Desktop；只适用于隔离实验 |
| YOLO评估 | `evaluation_service.py`、`evaluate_yolo.py`和训练脚本内评估 | CPU/CUDA由Ultralytics决定 | API请求进程同步运行重评估并写DB；多处重复；公开结果返回绝对路径 |

当前没有统一CLI Schema、job/run/event、资源租约、取消、checkpoint恢复或环境锁文件。`requirements.txt`只有包名没有版本/哈希。

## 3. 模型管理

当前`models`共5行：

- active detection：`gc10_yolov8n_baseline`，权重文件存在，但`validated=0`；
- segmentation：DeepLabV3+计划项和U-Net fallback；
- anomaly：PatchCore计划项与KSDD2实验项，二者均未active；实验项保持`validated=0`；
- 配置中`active_anomaly_detector=null`。

已有能力：PatchCore注册限制在`storage/models`下，验证数值产物和SHA，实验/许可证未知/provisional模型禁止激活；PatchCore激活使用短`BEGIN IMMEDIATE`事务且有单active唯一索引。YOLO、U-Net和PatchCore均有进程内模型缓存。

缺口：

1. detection激活只检查权重存在，不要求artifact SHA、独立评估或审批；
2. detection先提交数据库事务，再写`model_config.yaml`，两者不能原子回滚；
3. 激活前不预加载候选并做健康检查，加载失败时没有受控release回滚；
4. 没有ModelCandidate、ModelRelease或显式rollback API；
5. YOLO工业脚本可绕过模型管理直接覆盖active权重文件；缓存键只使用路径，覆盖同路径后旧进程可能继续持有旧模型；
6. API/前端会显示artifact路径，YOLO评估响应还会返回服务器绝对路径。

## 4. 数据库审计

SQLite文件为`storage/materialinspect.sqlite3`，读取时大小806,912字节。相关行数：datasets 2、models 5、evaluation_records 6、patchcore_experiment_runs 1、patchcore_samples 64、patchcore_sample_events 264、operation_logs 52；训练任务、训练运行、训练事件、DatasetVersion和发布实体均不存在。

`datasets`只有逻辑名称、可变`dataset_path`和计数，不是Dataset V1。`patchcore_experiment_runs`是单图实验推理记录，不能复用为TrainingRun。`evaluation_records`只存扁平metrics JSON，缺split冻结身份、环境、evaluator版本和validated语义。

SQLite当前为`journal_mode=delete`、`foreign_keys=0`、`busy_timeout=5000`、`user_version=0`。连接按查询短开短关，适合当前MVP，但无迁移版本、外键强制或高吞吐事件能力。任何训练都不得持有连接；事件需按epoch或时间节流写入。

## 5. 运行环境

- Windows，Python 3.11.15；启动脚本使用PATH中的`python`，没有项目固定虚拟环境；
- PyTorch 2.5.1+cu121，torchvision 0.20.1+cu121，Ultralytics 8.4.82，OpenCV 4.13.0，Pillow 12.2.0；
- NVIDIA GeForce RTX 2060，6,144MiB，compute capability 7.5，单GPU，CUDA可用；
- 6GB显存适合YOLO小模型、小batch、256×512分割和PatchCore基线，不适合默认并发重训练；OOM降batch/尺寸必须形成新的配置快照，不能静默改变；
- Windows下DataLoader默认应保守使用`num_workers=0`；Linux/SCNET/天翼云必须复用同一adapter和契约，但环境快照要分别记录；
- requirements未锁版本、CUDA轮子、系统依赖或哈希，无法复现现有环境。

## 6. 前端审计（只读，本轮未修改）

- 数据中心展示可变datasets表、YOLO目录检查和hard cases，并可直接创建空数据集；没有版本、manifest、冻结或许可证视图；
- 模型中心可直接激活检测模型并显示路径；PatchCore管理安全边界更完整；
- 模型评估页会直接触发同步YOLO评估；历史缺少status时页面显示`mock`，容易与真实旧指标混淆；
- PatchCore实验室明确隔离且不伪造缺失指标；
- 没有训练中心、Worker、真实TrainingRun日志或进度；当前没有虚假训练进度条。

## 7. 现状能力—缺口—风险矩阵

| 领域 | 现状能力 | V1缺口 | 风险等级 |
| --- | --- | --- | --- |
| 来源追踪 | PatchCore较完整，检测/案例有业务ID | 通用DatasetItem lineage | 高 |
| 数据冻结 | KSDD2实验有manifest | 通用不可变DatasetVersion | 高 |
| split | 当前文件级split无同SHA泄漏 | group/batch/case/增强血缘强制隔离 | 高 |
| 许可证 | PatchCore未知许可证会排除 | YOLO/Severstal许可证未进入实体 | 高 |
| 训练执行 | 多个离线脚本可运行 | Job/Run/Worker/lease | 高 |
| 取消恢复 | 部分last checkpoint | 请求式取消、新run恢复、optimizer状态 | 高 |
| 产物 | 有best/last/图表 | 类型、SHA、retention、公开边界 | 高 |
| 评估 | YOLO和PatchCore已有指标 | 独立EvaluationRun、冻结test、baseline比较 | 高 |
| 发布 | PatchCore有安全激活雏形 | Candidate/审批/staged/health/rollback | 高 |
| 审计 | operation_logs和PatchCore事件 | 结构化TrainingEvent sequence | 中 |
| SQLite | 短连接MVP | WAL/外键/迁移/队列边界 | 中 |
| 前端 | 已有数据/模型/评估占位 | 真实版本与run UI | 中 |

## 8. 重复实现与重点风险

重复实现包括两套GC10准备、训练脚本内/独立/API三套YOLO评估、两份U-Net类、`results`与`storage/models/training_runs`两套产物根目录，以及PatchCore训练与KSDD2一体化实验的部分重复。

数据泄漏重点不是当前发现了同SHA跨split，而是系统尚不能证明未来不会发生：没有通用lineage/batch/case约束、增强图缺逐项父ID、两套GC10 split没有版本身份、test已被多次用于脚本选择和报告、YOLO/Severstal许可证缺失。

安全重点：同步重任务可阻塞FastAPI；dataset API可登记用户提供的本地路径；评估服务接受绝对路径并向API返回；检测权重未经SHA/类型/审批即可激活；PyTorch/Ultralytics权重存在pickle反序列化面；无认证情况下模型激活和评估端点不应暴露给非管理员。

