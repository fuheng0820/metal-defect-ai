# 训练配置 Schema V1

## Adapter 白名单

- detection + yolo → `yolo-v1`
- segmentation + deeplabv3plus → `deeplabv3plus-v1`
- anomaly_detection + patchcore → `patchcore-v1`
- classification → unsupported

白名单不包含函数或脚本路径，不执行 adapter。DeepLabV3+ 目前即使可以创建合法队列意图，也不代表已有可运行实现；12D 必须再次做 capability 校验。

## Schema

通用配置包含版本、task、family、base model registry ID、image size、batch、epochs、seed、device preference、precision、workers、checkpoint/evaluation policy 和 extensions。

YOLO、DeepLabV3+、PatchCore 使用不同的 `extra=forbid` Schema。数值设置安全上下界；未知字段默认拒绝。默认值在 extensions 中标记 `project_baseline_provisional`，不是工业标准。

禁止 command、shell、script、Python module、环境变量、API key、Authorization、secret、token、password、SSH 和 path 字段；字符串不能包含绝对路径、路径穿越或命令替换。base model、pretrained source 和 family 都是注册表标识符。

资源请求只允许 device type、0/1 GPU、最低显存、CPU、系统内存、磁盘和最大运行时。它只是请求快照，不分配 GPU，也不接受 CUDA_VISIBLE_DEVICES、服务器设备路径或云密钥。

