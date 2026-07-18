# DatasetVersion 冻结流程 V1

## 状态和不变性

`building → validating → frozen` 是成功路径；验证 hard conflict 时进入 `invalid`。building 可重建 split；validating 禁止普通编辑；frozen 和 archived 的 version item 由 SQLite trigger 禁止 INSERT/UPDATE/DELETE。任何数据变化都创建带 parent 的新版本。

`dataset_version_items` 不是实时外键视图，而是图片/标注 SHA、标签、元数据、来源引用和 group 的完整冻结快照。后续 DatasetItem 修改不会改变旧快照或 manifest。

## 冻结步骤

1. 以 expected row version 检查 validating 状态和成功 validation result。
2. 在数据库事务之外读取受控相对路径，重新计算图片和标注 SHA；缺失或变化立即失败。
3. 刷新版本项快照并按 `(split,item_id)` 稳定排序。
4. 生成 UTF-8、固定键序、紧凑分隔符的规范 JSON；`generated_at` 使用版本创建时间，因此重试不会仅因时钟改变 SHA。
5. 在 manifest 根目录写同目录临时文件。
6. 开启短事务，再次核对 row version/status，写 `VERSION_FREEZE_STARTED`。
7. 使用原子 rename 发布文件，更新统计、manifest SHA、frozen 时间/操作者和 Dataset latest version，写 `VERSION_FROZEN` 并提交。
8. 发布或提交失败时回滚数据库，并删除临时文件和本次已发布目标。

## 文件系统与数据库一致性

SQLite 事务和文件系统 rename 无法构成真正的跨资源原子事务。当前顺序将普通异常补偿掉，但进程在 rename 后、数据库提交前被强制终止，仍可能留下 orphan manifest。启动期 recovery 应在后续任务扫描“文件存在但数据库没有 frozen+SHA 引用”的文件并隔离/清理；不能把 orphan 文件自动认定为冻结成功。

`verify_frozen_manifest` 先验证 manifest 自身 SHA，再可选重算源图片 SHA。源文件变化只生成 mismatch，不更新快照或 manifest。

