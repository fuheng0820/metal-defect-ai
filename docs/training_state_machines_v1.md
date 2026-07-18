# 训练平台 V1 状态机

代码真值位于`backend/app/schemas/training_contracts.py`，本文件解释转换语义。所有更新必须带expected `row_version`；冲突返回409并由调用方刷新，不能覆盖。

## TrainingJob

- draft → queued / blocked / cancelled
- blocked → queued / cancelled
- queued → cancelled（仅在尚无不可取消run时）
- cancelled为终态

Job表达用户意图，不承载epoch、错误栈或artifact。cancel_requested是请求信号；存在run时以Run状态为执行真值。

## TrainingRun

- queued → preparing / cancelling / cancelled / failed
- preparing → running / cancelling / failed / interrupted / orphaned
- running → evaluating / succeeded / cancelling / failed / interrupted / orphaned
- evaluating → succeeded / cancelling / failed / interrupted / orphaned
- cancelling → cancelled / failed / interrupted / orphaned
- succeeded、failed、cancelled、interrupted、orphaned均为终态

取消不是立即完成：API只设置Job.cancel_requested并追加`CANCEL_REQUESTED`；Worker在安全点保存允许的checkpoint，随后进入cancelled。异常退出为interrupted；heartbeat与lease同时超时由调度器判orphaned。不能把旧run改回running。

恢复必须创建attempt更高的新run，填写resume_from_run_id；job_id和dataset_manifest_sha256必须相同。环境或配置允许改变的字段必须完整记录并重新验证，原run和最后有效产物不得覆盖。不无限重试，最大attempt属于Job策略。

## DatasetVersion

- building → validating / invalid
- validating → frozen / invalid
- frozen → archived
- invalid → archived
- archived为终态

frozen后不得增加、删除或替换item，不得改变split、preprocessing、augmentation、taxonomy或manifest。修订必须创建新版本并指向parent_version_id。

## ModelCandidate

- pending_review → approved / rejected / archived
- approved → archived
- rejected → archived
- archived为终态

训练成功不能跳过pending_review；promotion_eligibility=blocked必须给blocking_reasons。审批需要reviewed_by、reviewed_at和note。

## ModelRelease

- staged → active / failed
- active → superseded / rolled_back / failed
- superseded → rolled_back
- rolled_back、failed为终态

staged必须先做产物SHA、类型、数据版本、配置、加载和健康检查。只有显式PromotionDecision批准后才能active。激活失败不修改旧active；发布后健康失败创建rolled_back状态并引用明确rollback_target_release_id。

## 结构化事件

事件按run内sequence单调递增且append-only：JOB_QUEUED、RUN_CLAIMED、DATASET_VERIFIED、ENVIRONMENT_VERIFIED、TRAINING_STARTED、EPOCH_COMPLETED、CHECKPOINT_SAVED、EVALUATION_STARTED、EVALUATION_COMPLETED、RUN_SUCCEEDED、RUN_FAILED、CANCEL_REQUESTED、RUN_CANCELLED、RUN_INTERRUPTED、RUN_ORPHANED。

核心状态不能通过解析stdout推断。stdout可作为training_log产物；数据库事件按epoch或固定间隔批量/节流，禁止每batch写SQLite。

## 测试设计

1. 对每个合法边运行表驱动测试，对每个终态回跳断言失败；
2. 两个并发expected row_version更新只能一个成功；
3. cancel在queued、running、checkpoint写入和Worker崩溃点分别验证最终语义；
4. resume更换dataset manifest必须失败，原run/artifact不变；
5. heartbeat超时但lease未到期不重复调度，二者满足策略后标记orphaned；
6. release加载失败、健康失败和DB切换冲突均保持旧active。

