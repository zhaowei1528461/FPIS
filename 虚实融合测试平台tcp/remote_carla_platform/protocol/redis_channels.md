# Redis 通信协议 2.0

默认按配置在频道前加 `nanhu.dev.`，Redis DB 编号只作用于键。旧通道迁移需要依据车端的实际报文验证，默认隔离通信可和旧程序并行运行。

| 频道基础名 | 发布方 | 消费方 | 类型 |
|---|---|---|---|
| xpcontrolchannel | FastAPI | Agent、Worker | TASK_DISPATCH / TASK_START / TASK_PAUSE / TASK_RESUME / TASK_STOP |
| STATUSResult | Agent、Worker | FastAPI、监视工具 | TASK_STATUS |
| xpdatachannel | Agent | Worker、FastAPI | EGO_STATE |
| xpbackgroundchannel | Worker | Agent、FastAPI | BACKGROUND_STATE |

每个任务及车辆帧带 `protocol_version`、`type`、`task_id`、`vehicle_id`、`seq`、`timestamp`。任务下发的 `seq` 是任务指令版本。车辆帧及状态附带 `command_seq` 来表明所属版本。状态按 `source=VEHICLE/CARLA` 记录。GPS 为 WGS84、米和 m/s，航向为正北顺时针的度数。文件里可能缺失的转向量用 null，单位和信号类型以车端采集文档为准。

每条任务指令先原子写入任务与当前指令快照，再在同一事务内发布通知。参与方重连后重新读取当前指令。只有双方确认停止或自然完成时才释放实例。每个版本的状态按来源更新。实时车辆帧附带序号和时间戳，收到更早帧、重复帧或旧任务指令版本时舍弃。背景车帧是完整快照，使用 Actor ID 匹配车辆前后状态。当前任务历史按配置保留最新一段帧并可通过 HTTP 查询。

CARLA–SUMO 任务使用 `background.generation_mode=sumo`。联仿 Worker 发布的背景车帧带 `scene=cosim`，每辆车的 `id` 是 CARLA Actor ID，`sumo_id` 是真实 SUMO 车辆 ID，`route_id` 是下发给 SUMO 的预定义路线 ID。

固定服务端模式先发布 `TASK_DISPATCH`，此时 `desired=ARMED`，允许上传定位预览。真实规控通过 `POST /api/tasks/{task_id}/control-ready` 提交任务下发版本，服务端确认定位仍有效后发布新版本的 `TASK_START`。

| 字段 | 记录点 |
|---|---|
| timestamp | 自车源采样时刻或背景车帧生成时刻 |
| received_timestamp | 发布端提交 Redis 事务前记录的应用时间，用于近似入库时刻 |
| recorded_timestamp | CSV 原始采集时刻，供追溯 |
| ego_seq / ego_timestamp | 背景帧关联的最近自车样本 |
| carla_received_timestamp | CARLA Worker 接收该自车样本时刻 |
| sim_frame | 关联 CARLA 仿真帧 |
| redis_publish_timestamp | Worker 提交背景车帧前取得的 Redis 服务器时间 |
| link_latency.ego_publish_ms | Agent 上一次自车位置写入获得提交确认的本机往返耗时 |
| link_latency.obstacle_receive_ms | 从背景车帧提交前到 Agent 读到该帧的单程估算 |
| link_latency.obstacle_background_seq / clock_probe_rtt_ms | 同一测量的背景帧序号与 Redis 时钟探测往返耗时 |
| web_timestamp | FastAPI 发送 WebSocket 快照前的时刻 |

通过 `GET /api/tasks/{id}/history?limit=18000` 可获取任务帧。Agent 使用本机单调时钟测量发布往返，并每 5 秒以 Redis TIME 往返中点校准单程估算的时钟基准。Agent 收到背景车频道通知后读取最新帧，固定频率轮询可在漏通知时补读。单程估算精度受网络上下行不对称影响。
