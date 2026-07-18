# 模型候选、发布与回滚 V1 契约

## Candidate

TrainingRun succeeded只允许创建pending_review candidate。Candidate固定关联run、独立EvaluationRun、task/model family和比较baseline。promotion_eligibility只表示规则预检，不替代人工审批；数据许可证、独立test、指标完整性、环境兼容、artifact SHA或限制不满足时必须blocked。

任务指标独立：detection要求precision、recall、mAP50、mAP50-95、per-class AP与混淆矩阵；segmentation要求IoU、Dice、pixel precision/recall和per-class IoU；PatchCore要求image/pixel AUROC/AUPRC、独立threshold calibration、specificity、region overlap及independent test。classification保留独立指标契约。

## Release

Release只能来自approved candidate，版本在target_environment内唯一。staged流程：

1. 从受控artifact store解析相对路径；
2. 校验允许的artifact类型、size、SHA和manifest；
3. 在隔离进程按固定adapter加载，禁止任意pickle或用户脚本；
4. 对固定健康样本运行兼容性检查，不生成业务记录；
5. 短事务比较expected active release并切换release指针；
6. 提交后刷新对应模型缓存，再做发布健康检查；
7. 成功才标active，旧release标superseded。

权重路径、脚本、shell、环境变量和YAML命令不能由普通用户提交。API不得返回服务器绝对路径或日志中的密钥。实验产物与生产artifact根目录、release target和权限必须隔离。

## 失败与回滚

候选预加载或事务前检查失败：release=failed，旧active不变。事务后健康失败：以明确rollback_target_release_id执行反向切换，成功后新release=rolled_back，旧release恢复active；回滚本身写独立事件和health结果。回滚失败不得伪造恢复成功，应进入人工故障处置并保留上一个可加载artifact。

检测、分割和PatchCore分别维护active release，不相互清零。禁止训练脚本直接覆盖active路径；生产加载使用release不可变artifact ID/SHA，而不是“固定文件名最新内容”。

## SQLite MVP与测试设计

SQLite下发布只允许单实例管理，使用短`BEGIN IMMEDIATE`和expected row_version；模型加载在事务外完成。模型缓存刷新也不能放在事务内。多节点发布迁移PostgreSQL/协调服务。

验收测试：未审批candidate不能stage；缺指标/许可证/SHA阻断；恶意路径/pickle/配置键拒绝；预加载失败旧active不变；并发activate只有一个成功；提交后健康失败自动回滚；rollback target缺失拒绝；三类任务active隔离；API和日志不含绝对路径/secret；历史release与artifact不可被清理任务删除。

