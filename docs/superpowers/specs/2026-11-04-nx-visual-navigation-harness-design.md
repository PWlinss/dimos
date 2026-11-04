# NX 视觉导航 Agent 完整改造设计与执行计划

日期：2026-11-04（Asia/Shanghai）
状态：软件实现与隔离测试已完成；待实测相机标定及现场运动验收。
基线：`feat/go2-nx-onboard-dimos` / `3a45649`。
开发分支：`feat/nx-visual-navigation-harness`。

## 1. 目标与问题

将“用户目标 → 当前观察 → 按需历史检索 → 可行观察目标 → 短程导航 → 新画面与真实结果 → 继续/恢复/完成”作为一次完整改造交付，不按周拆分。

现有 `navigate_with_text` 把任务创建和历史地点/CLIP检索绑定；历史观察位姿不是当前对象的位置。NX尚未接入经核实的相机标定和光学TF。工具图像与异步任务结果的消息关联薄弱，失败后可能重复观察、误读 idle、重试旧任务。`3a45649` 有部分循环约束，但不能替代视觉定位。

## 2. 方案比较与选定

| 方案 | 优点 | 局限 | 决策 |
| --- | --- | --- | --- |
| 只改提示词与观察次数 | 改动小 | 无法产生当前对象的空间目标 | 只作基础修复 |
| 在现有NX链路移植SuperNav几何工具与NavHarness编排规则 | 保留已验证地图和控制链，补齐缺失能力 | 需要适配相机标定和接口 | 采用 |
| 整体切换最新DimOS/SuperNav runtime | 上游能力完整 | 框架、Python和相机部署差异大，扩大迁移范围 | 不采用 |

优先复用现有基础类、消息、TF、A*和costmap；不引入另一套机器人控制器、代理框架或模型服务。

## 3. 范围与执行边界

- 保留当前Qwen云端配置、Wi-Fi通信、height_cost、A*、速度参数及 `/dimos/cmd_vel → relay → UDP → Sport`。
- 当前可见对象使用视觉入口；命名地点优先精确查找；不可见历史对象才按需CLIP召回并查看候选图片。
- 仅现有前置相机与内置LiDAR，不新增深度相机或四路GoPro。
- 本次包含代码、mock/replay、静态几何预览和部署准备。真实运动需要用户在场授权；未经授权不启动导航、不切换gate、不重启网关。
- 不覆写NX旧checkout本地修改、不安装共享依赖、不push GitHub。验证通过后按项目约束提交并合并本地主开发分支。
- 模型推断不能产生可信的度量深度；缺少有效标定、图像时刻TF、已知自由空间或路径时拒绝下发。

## 4. 任务与工具契约

### 4.1 独立任务与观察

`start_navigation_task(goal)` 只创建任务并提供新观察，不触发检索或运动。任务保存 `task_id`、用户目标、阶段、预算、候选、尝试记录、终态。图像保存 `observation_id`、源时间戳、接收时刻、分辨率与捕获位姿。模型识别对象和选择入口，程序执行状态、有效性和预算约束；不使用关键词正则替代视觉理解。

正常每段结果自带新图，不需要再调用observe。只允许读取有效新观察，不能重复同一帧驱动无限决策；观察不应依赖先做历史检索。每个新任务重置导航上下文，保留必要对话显示和外部记忆。取消和旧回调不能创建新任务。

### 4.2 入口

- 当前视觉：`navigate_to_visual_point(observation_id, point=[u,v])`，归一化坐标须绑定该帧；程序完成投影与观察位姿生成，不接受模型臆测对象XYZ。
- 历史检索：复用/拆分现有检索，保留候选ID与来源、图片、场景信息。候选图片需交给模型确认，不以CLIP分数冒充概率。旧 `navigate_with_text` 保留兼容但不作为强制入口。
- 地点/历史候选执行：复用 `navigate_to_candidate(candidate_id)`，最终进入与视觉目标相同的执行器。
- 状态、停止与任务完成保留现有工具，完成声明与核验结论分别记录。

### 4.3 视觉几何

移植SuperNav的图像点投影、局部ROI搜索、前表面选择与可达性诊断；保留来源版权和固定上游提交。适配 `odom`、现有全局点云与costmap。明确支持rectified/pinhole与fisheye各自的K/D约束，不能将plumb_bob的D5输入OpenCV fisheye接口。

校准配置保存相机模型、实际图像尺寸、K/D和base_link→camera_optical外参，明确 `verified` 状态；默认未验证。使用图像源时间戳TF，不回退最新位姿冒充同步。机器人在观察后已移动/转向时旧点失效。点云投影到该帧，选取可靠目标表面，再生成留有可配置standoff的自由观察位姿。

缺少映射点、投影失败、相机尺寸不一致、过期TF、目标遮挡或无路径时返回明确诊断。不可把未知空间或blocked当作到达。上游contact_goal是接近表面，不直接继承其接触目标语义。

### 4.4 统一执行与进展

复用A* planner的可行路径和目标提交；分段沿可行路径累计弧长选取中间点，不按欧氏直线截断。规划接口若暂不能提供路径，完整目标交给已有planner，执行器监控进展，不伪造障碍中的中间点。

单任务同一时刻只允许一个执行段。结果包含 `task_id/segment_id/status/reason/start_pose/final_pose/path_progress/remaining_distance/observation_id/allowed_next_actions`。终态回调恰好一次；总预算耗尽也要发出终态，不因抑制过期回调而失联。

无进展以实际路径推进/目标距离改善为依据，正常对齐转向有有限宽限；不把持续接收图像计作移动进展。同一失败目标不能原样重试；仅新观察支持不同可行目标时允许有限恢复，恢复仍计入原任务预算。取消、gate拒绝、定位失效不自动恢复。

### 4.5 完成核验与记忆

命名地点以有效地点位姿的几何到达为准。对象任务必须同时满足可行观察位置到达、观察距离和新画面目标语义确认。独立核验上下文只接收用户目标、执行事实和新图，不把导航Agent的成功断言当证据，输出 `confirmed/rejected/uncertain`。核验失败不能升级成功；可随时停止，但停止不等于完成。

任务记录区分“尝试过/有证据排除/仍不确定”，保留候选ID、失败原因和观察引用。记录按场景资产/会话命名空间隔离；无有效场景匹配的历史位姿不能直接用于当前导航。已认证信息与模型自述分开，不用未确认失败覆盖原地图或地点。

### 4.6 Agent消息与界面

工具图像尽可能随关联的工具结果返回，避免独立HumanMessage伪装新用户请求；异步段结果按task/segment去重和关联。只向模型保留必要的近期图像，保留文本执行事实。普通聊天保持兼容。

Command Center显示任务ID、阶段、目标来源、执行段、实际结果、恢复原因和完成核验。状态来自任务快照，不能仅用Agent自然语言或agent_idle作为导航状态。不得破坏现有相机、地图、gate、姿态与场景资产界面。

## 5. 实现工作包与所有权

| 工作包 | 文件范围 | 交付与直接验证 |
| --- | --- | --- |
| A 几何定位 | 新增 `dimos/navigation/nx_visual_goal.py` 及聚焦测试，校准读取与静态TF辅助 | 合成点云/图像投影，模型和时间约束，安全观察位姿，错误原因；无真实运动 |
| B 任务执行 | `dimos/agents/skills/nx_closed_loop.py`、相关测试，必要任务记录辅助 | 起任务不检索，候选/视觉统一执行，无进展与有限恢复，取消/过期终态，新图绑定 |
| C Agent集成 | `dimos/agents/agent.py`、NX closed-loop蓝图和prompt、脚本配置 | 正确图像工具关联、新任务上下文、几何模块接线、核验调用，旧工具兼容 |
| D 网页与运行验证 | `dimos/web/websocket_vis/agent_memory.py`及其页面文件、相关测试 | 真实任务快照和阶段显示，现有功能兼容，浏览器无实机mock验证 |
| E 集成与交付 | 本计划、启动配置示例、必要验证脚本与验收记录 | 聚焦mock/replay、Linux环境定向测试、主代理审查、功能提交与主分支合并 |

代码由 `gpt-6.1-terra` High子智能体实现，主代理审查。并行只改独立文件；公共契约先确认；不并行修改同一核心文件。以实际文件和接口为准调整路径，不为凑表创建空模块。

## 6. 验收矩阵

1. 可见“前方冰箱”启动时得到当前图像，视觉入口不调用历史检索。
2. `home`精确地点导航和历史候选检索兼容；候选错误/歧义可拒绝。
3. 合成几何投影及可达目标通过；无标定、尺寸不符、TF过期、旧图、无点云或障碍时拒绝运动。
4. 分段结果能触发一次后续决策；错误/超时/无新图均有明确终态。
5. 正常转向不立即误判停滞；原地无推进不能无限重复。恢复不能清零预算。
6. 用户停止优先，旧任务/旧候选/旧回调不能继续运动。
7. `idle`、看见目标、到达历史观察点或blocked不能单独证明对象任务成功。
8. 独立语义核验与几何事实共同决定确认状态；不确定如实显示。
9. 网页与任务状态快照一致；保留地图、相机、gate和场景资产功能。
10. 软件离线通过与真实几何标定/监督运动验证分别记账。“只转向不前进”的底层原因必须由真实执行遥测确认，不能宣称提示词修好即已解决。

## 7. 验证与交付边界

优先局部pytest、编译/语法检查和无运动mock；Windows缺少ROS/LCM/Open3D时使用已有Pusai/NX Python环境的隔离目录，不重建运行环境。先采样核实当前远端版本与修改，不覆盖部署checkout。共享分支集成前由主代理审查实际diff，测试通过才合并。

标定未知时完成代码和合成/回放验证，准备只读采集与预览工具；标记“待实机标定”，不编造参数或将其列为已通过。真实运动需用户现场配合，验收前不宣称完整实机功能已完成。

## 8. 复用来源

- DimOS官方通用prompt与图像点云关联：<https://github.com/dimensionalOS/dimos/tree/6c5624a4771221f10c3e88fc2d034edc5573f5db/dimos/agents>
- SuperNav固定提交：<https://github.com/zju3dv/SuperNav/tree/c73678b4e9d974888ecde0df109c743f781f45f9/robots/go2/supernav/overlay/dimos>
- SuperNav真机规则：`agents/skills/go2-pixelgoal/SKILL.md`、`global-navigation-pixelgoal/SKILL.md`。
- NavHarness固定提交：<https://github.com/billzhao1030/NavHarness/tree/9a4c12f820631b6a17576651180a5cbddd079264/core/harnesses/navh>
- NavHarness复用：`prompts.py`、`orchestrator/orchestrator.py`、recovery与judge协议。进展计数和第二次关闭请求的处理不直接复制。

## 9. 执行记录

- 2026-11-04：已读取最新全局与项目约束；用户批准完整方案并要求落档执行。从干净`3a45649`创建功能分支与工作树；尚未修改实机。
- 工作包A—D已实现：当前观察入口、标定视觉投影、统一A*执行、真实路程分段、有限恢复、独立核验、任务上下文与网页快照。沿用现有`unitree-go2-nx-closed-loop`蓝图，不增加第二条运动控制链。
- 主代理审查并修复：旧图晚到冒充新观察、最终段预算未终结、地点完成时未重新检查位姿、网页Stop未取消任务，以及历史视点到达后直接宣称对象成功的问题。
- NX隔离目录`/tmp/nx-visual-nav-test-bXVp1i`使用既有Python 3.11环境运行6个相关测试文件：**56 passed，8.50秒**。所有传感器、TF、导航器和完成核验均由测试数据/mock提供；未连接执行器。Windows缺少`dimos_lcm`，未将Windows语法检查冒充pytest通过。
- 前端TypeScript检查与Vite构建通过；快照接口正常/不可用和Stop接线检查通过。尚未进行新版页面的真实浏览器验收。
- 使用NX既有Qwen配置做一次合成图片的工具消息兼容性测试：`qwen3.7-flash-2026-07-15`对红色测试图返回`Red`。此结果仅证明工具消息图片可被当前模型读取，不代表真实导航已验收。
- 终态任务记录按场景哈希和唯一会话保存JSONL，含目标、执行尝试、结果和核验；默认保存在所选场景记忆目录的`navigation_tasks/`，无场景时为`~/.local/state/dimos/navigation_tasks/`。可用`DIMOS_NX_NAVIGATION_LOG_DIR`指定根目录，不写入图片base64或凭据。
- 当前没有可确认适用于Go2内置前置相机的实测K/D与安装外参。示例`dimos/navigation/nx_visual_calibration.example.json`保持`verified=false`，不能用于真实目标定位；`navh_rgbd__camera.yaml`是另一套RealSense启动配置，不能替代本相机标定。
- 本次只在NX的`/tmp`隔离目录测试，未覆盖部署checkout、未重启DimOS/网关、未操作运动门、未下发真实运动，也未push GitHub。此前“持续转向但几乎不前进”的底层原因仍待真实执行遥测验证。

## 10. 启动准备与下一步验收

启动入口仍为`scripts/start_nx_closed_loop.sh`；`--help`列出视觉参数。完成实测标定后，将JSON保存在NX持久配置目录，并在启动前export `DIMOS_NX_VISUAL_CALIBRATION`；观察距离由`DIMOS_NX_VISUAL_STANDOFF_M`配置（默认1.0米），几何可达性检查使用`DIMOS_NX_VISUAL_FOOTPRINT_RADIUS_M`（默认0.35米）。其余模型、通信、速度、gate和场景配置沿用原入口。

先使用`scripts/demo_nx_visual_projection.py CALIB.json IMAGE.jpg CLOUD.npy ODOM_FROM_BASE.npy OUTPUT.png`检查静态投影。输入点云为odom坐标Nx3数组，位姿为图像时间戳对应的4x4 odom-from-base矩阵；确认投影与物体轮廓吻合后，才进入用户在场的运动测试。不能只把示例的verified改成true绕过标定。

现场依次验收：可见冰箱不触发CLIP强制检索；历史对象先到观察点、再用新图定位；home地点准确到达；无进展有限恢复；Stop立即取消；独立核验不确定时不报成功。重点采集实际cmd_vel、gate、里程计与规划结果，以确认此前只转向的问题是否仍存在。
