# 南湖 SUMO/CARLA Dreamer 环境

用户要求：仅使用网页调试显示；参考 dreamer_huifang_10_21/embodied/envs 封装真实联合仿真的RL环境，以支持后续Dreamer训练。用户确认动作沿用一维期望车速。

接口决定：core提供reset()->(obs,info)、step(action)->(obs,reward,terminated,truncated,info)，不强制依赖gym；新增embodied.Env适配器，action shape(1,)范围[-1,1]映射0–6m/s，保留state(31,)、reward/cost/is_first/is_last/is_terminal，并新增route(32,)路线观测。reset返回首帧，不额外执行一次策略动作；step先规划并apply控制，再恰好推进指定的仿真步，返回新状态。goal/collision/offroad是terminal，时间预算与停滞超时是truncated。异常连接或出生错误抛异常，不伪装为训练数据。

state：自车速度/10，加最近6辆车的ego坐标x/100、y/100、速度分量/10、相对航向/pi，每车5维。零填缺失槽位。route：8项自车/路线信息，加6个前视站点各4项ego系位置、航向和曲率。新增schema有明确字段与量纲，不声称可直接复用旧地图模型权重。

结构：rl_config/rl_features/rl_env负责配置、奖励观测与生命周期；simulation_session负责真实CARLA/SUMO以及可测试bicycle后端。真实后端复用现有XODR、出生稳定、碰撞记录、同步、读场景和清理。默认no_rendering_mode=True、SUMO GUI=False；网页面板可开关，训练不强制实时等待。仅支持独占CARLA端点，同进程不同时运行多个全局TraCI会话；并行worker使用独立进程与独立CARLA RPC端口，资源锁失败需显式报错。

课程：按500场景manifest加载XY/背景cfg/seed，支持顺序/随机、指定场景和重复轮次。每回合重新生成全局路线和规控状态；离线后端仅允许空场课程和显式测试障碍物，不能把未运行SUMO的交通当作已验证。web面板复用当前只读遥测与轮角显示。

奖励初版：进度、速度、时间与横向误差/动作变化惩罚，以及goal奖励和collision/offroad惩罚；cost包含碰撞/出界和可配置前向TTC风险，分项入info。奖励为此新地图的可配置初版，不照抄旧地图硬编码路段与危险挖掘器。

Dreamer集成：新增embodied/envs/nanhu_cosim.py，train.py新suite cosim，configs.yaml新env键和nanhu_cosim overlay，不修改旧SUMO环境。发现现有 embodied/run/train.py为空、没有导出train；因此文档使用已有train_eval路径，训练/eval各独立CARLA端口2000/3000及进程。此处不重写算法训练循环。

- [x] 核心env动作、推进、reset、终止/截断、观测和奖励失败测试。
- [x] 真实与离线后端、无渲染及独占资源生命周期。
- [x] 网页面板、CLI测试脚本、日志与课程切换。
- [x] Embodied适配器、真实Space/BatchEnv/Driver及进程worker契约验证和训练注册。
- [x] 全回归、独立审查、离线交互验证、文档及跨电脑补丁。

本机无CARLA API；不会声称真实物理env已跑通或已开始Dreamer训练。

验证：10类路线在新RL环境下使用固定5m/s策略均到达；随机动作2回合均正确time_limit截断；真实网页读到RL策略动作、期望速度、reward/cost。Embodied真实Space/CheckSpaces/BatchEnv/Driver和进程式工厂4测试通过。

审查修正：IMU精确帧栅栏、碰撞同锁finalize与终止额外等待；极迟回调及初始化动态接触显式报错并在reset/close仍检查，写invalid_episodes而非静默恢复。不存在跨流“无碰撞ACK”的保证，已在说明中标明。日志错误使用finally释放会话，reset导出放在受保护范围；端口按解析IP规范化，并让旧调试入口也使用租约。增加错误物理dt、状态读取期间外部tick检测。终止网页显示动作后的最终位置。

交付验证：当前联仿全套106测试、Dreamer真实接口4测试通过。新目录解压完整包并覆盖补丁后，21项RL测试通过；对复制出的原始式train.py/configs.yaml应用备份式安装器，四项真实Embodied/进程测试再次通过，重复安装无改动，CLI载入正常。未安装/更换模型依赖，也未运行模型训练。
