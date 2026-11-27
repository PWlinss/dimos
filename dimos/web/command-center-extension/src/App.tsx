/// <reference types="vite/client" />
import * as React from "react";
import brandLogo from "./go2-navigation-logo.png";

import Connection from "./Connection";
import ExplorePanel from "./ExplorePanel";
import GpsButton from "./GpsButton";
import Button from "./Button";
import KeyboardControlPanel from "./KeyboardControlPanel";
import NavigationView from "./components/NavigationView";
import VisualizerWrapper from "./components/VisualizerWrapper";
import LeafletMap from "./components/LeafletMap";
import AgentMemoryPanel from "./AgentMemoryPanel";
import PromptEditor from "./PromptEditor";
import { AppAction, AppState, ChatMessage, LatLon, MemoryRecord, MotionGateReply, MotionGateStatus, NavigationSnapshot } from "./types";
import "./command-center.css";

function appReducer(state: AppState, action: AppAction): AppState {
  switch (action.type) {
    case "SET_COSTMAP": return { ...state, costmap: action.payload };
    case "SET_ROBOT_POSE": return { ...state, robotPose: action.payload };
    case "SET_GPS_LOCATION": return { ...state, gpsLocation: action.payload };
    case "SET_GPS_TRAVEL_GOAL_POINTS": return { ...state, gpsTravelGoalPoints: action.payload };
    case "SET_PATH": return { ...state, path: action.payload };
    case "SET_CAMERA_FRAME": return { ...state, cameraFrame: action.payload };
    case "SET_AGENT_MESSAGE":
      return state.agentMessages.some((message) => message.id === action.payload.id)
        ? state
        : { ...state, agentMessages: [...state.agentMessages, action.payload].slice(-200) };
    case "SET_AGENT_IDLE": return { ...state, agentIdle: action.payload };
    case "RESET_AGENT_CONNECTION":
      return action.payload
        ? { ...state, socketConnected: true }
        : { ...state, socketConnected: false, navigationTaskSupported: null, agentAvailable: null, agentCancelSupported: false, memoryAvailable: null, agentStateReady: false,
          agentIdle: null, agentModel: null, agentResponseDurationSeconds: null };
    case "SET_MEMORY":
      return { ...state, memoryRecords: action.payload.records, memoryLocations: action.payload.locations, memoryStats: action.payload.stats };
    case "SET_MEMORY_RECORDS": return { ...state, memoryRecords: action.payload };
    case "SET_FULL_STATE": {
      const messages = action.payload.agentMessages
        ? [...new Map([...state.agentMessages, ...action.payload.agentMessages].map((message) => [message.id, message])).values()].slice(-200)
        : state.agentMessages;
      const agentAvailable = action.payload.agentAvailable;
      const memoryAvailable = action.payload.memoryAvailable;
      return {
        ...state,
        ...action.payload,
        agentMessages: messages,
        agentStateReady: typeof agentAvailable === "boolean" && action.payload.agentIdle !== undefined,
        agentPanelSeen: state.agentPanelSeen || agentAvailable === true || memoryAvailable === true,
        agentPanelAgentVisible: agentAvailable ?? state.agentPanelAgentVisible,
        agentPanelMemoryVisible: memoryAvailable ?? state.agentPanelMemoryVisible,
      };
    }
    default: return state;
  }
}

function latestResponseDuration(messages: ChatMessage[]): number | null {
  const finalIndices = messages.flatMap((message, index) =>
    message.role === "ai" && message.tool_calls.length === 0 && message.content.trim()
      ? [index]
      : [],
  );
  if (finalIndices.length === 0) return null;
  const finalIndex = finalIndices[finalIndices.length - 1]!;
  const message = messages[finalIndex]!;
  const previousFinalIndex = finalIndices.length > 1 ? finalIndices[finalIndices.length - 2]! : -1;
  const human = messages.slice(previousFinalIndex + 1, finalIndex).reverse().find((candidate) =>
    candidate.role === "human" && !candidate.content.startsWith("This is the artefact for the '")
  );
  return human ? Math.max(0, message.ts - human.ts) : null;
}

function formatDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "--";
  if (seconds < 60) return `${seconds.toFixed(1)} 秒`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes} 分 ${Math.floor(seconds % 60)} 秒`;
}

function navigationSummary(task: NavigationSnapshot | null, connected: boolean) {
  if (!connected) return { status: "未连接", tone: "neutral", goal: "--", detail: "等待连接" };
  if (!task) return { status: "等待状态", tone: "neutral", goal: "--", detail: "等待任务状态" };
  if (!task.task_id) return { status: "空闲", tone: "neutral", goal: "--", detail: "暂无导航任务" };
  const tone = task.phase === "completed" ? "completed" : task.phase === "failed" ? "failed"
    : task.phase === "cancelled" ? "cancelled" : task.active ? "active" : "neutral";
  const status = { completed: "已完成", failed: "失败", cancelled: "已取消", active: "执行中", neutral: "已结束" }[tone];
  const completed = Array.isArray(task.patrol_reports) ? task.patrol_reports.length : null;
  const patrol = Array.isArray(task.patrol_places) && task.patrol_places.length > 0;
  const result = task.last_result && typeof task.last_result === "object" ? task.last_result as Record<string, unknown> : {};
  const reasonLabel = (value: unknown): string | null => {
    if (typeof value !== "string") return null;
    const reasons: [RegExp, string][] = [
      [/fresh.*odometry|odometry.*(unavailable|expired)/i, "定位数据不可用或已过期"],
      [/no fresh.*camera image|fresh.*camera image is required/i, "无法获取最新相机画面"],
      [/模型调用失败|结果格式无效/, "巡检模型调用失败或结果格式无效"],
      [/task deadline expired/i, "任务超时"], [/exploration budget exhausted/i, "探索次数已用尽"],
      [/step budget exhausted/i, "导航步数已用尽"], [/odometry frame mismatch/i, "里程计坐标系不匹配"],
      [/non-finite odometry/i, "里程计数据无效"], [/navigation interface rejected segment/i, "导航路线被拒绝"],
      [/navigation interface error/i, "导航接口出错"], [/replaced by new task/i, "已被新任务替换"],
      [/user cancelled|^cancelled$|^stopped$/i, "任务已取消"],
    ];
    return reasons.find(([pattern]) => pattern.test(value))?.[1] ?? null;
  };
  const plainReason = (value: unknown): string | null => {
    if (typeof value !== "string" || !/[\u4e00-\u9fff]/.test(value)) return null;
    if (/[\r\n{}\[\]<>]/.test(value) || /(?:报告|巡检结果|task[_ -]?id|segment[_ -]?id|candidate[_ -]?id|observation[_ -]?id|https?:\/\/|[a-f0-9]{16,})/i.test(value)) return null;
    return value.trim() || null;
  };
  const reason = reasonLabel(result.terminal_reason) || reasonLabel(result.reason) || reasonLabel(task.recovery_reason)
    || plainReason(result.reason) || plainReason(task.recovery_reason);
  let detail = tone === "failed" || tone === "cancelled" ? reason || (tone === "failed" ? "任务未完成" : "任务已取消")
    : tone === "completed" ? "导航完成" : tone === "active" ? "正在导航" : "任务已结束";
  if (patrol && completed !== null) {
    const count = tone === "completed" && completed > 0 ? `${completed}/${completed} 站` : `已完成 ${completed} 站`;
    detail = tone === "failed" || tone === "cancelled" ? `${count} · ${detail}` : count;
  } else if (!patrol && tone === "active" && Number.isFinite(task.steps) && Number.isFinite(task.max_steps) && task.max_steps > 0) {
    detail = `导航进度 ${task.steps}/${task.max_steps}`;
  }
  return { status, tone, goal: task.goal || "--", detail };
}

function gateLabel(value: boolean | null): string {
  return value === null ? "未知" : value ? "开启" : "关闭";
}

function postureLabel(state: string | null): string {
  if (!state) return "未知";
  const labels: Record<string, string> = {
    stand: "空闲（姿态未知）",
    estimated_lying: "估计趴卧",
    estimated_standing: "估计站立",
    idle: "空闲（姿态未知）",
    balance_stand: "平衡站立模式",
    pose: "姿态控制",
    locomotion: "运动中",
    lying: "趴卧模式",
    joint_lock: "关节锁定",
    damping: "阻尼模式",
    recovery_stand: "恢复站立模式",
    sit: "坐姿模式",
    unknown: "未知",
  };
  return labels[state] || `未知（${state}）`;
}

function sportModeLabel(mode: number | null): string {
  if (mode === null) return "未知";
  const labels: Record<number, string> = {
    0: "空闲", 1: "平衡站立", 2: "姿态控制", 3: "运动中", 5: "趴卧模式",
    6: "关节锁定", 7: "阻尼模式", 8: "恢复站立", 10: "坐姿模式",
  };
  return labels[mode] || `未知（${mode}）`;
}

const initialState: AppState = {
  costmap: null, robotPose: null, gpsLocation: null, gpsTravelGoalPoints: null, path: null, cameraFrame: null,
  socketConnected: false, navigationTaskSupported: null, agentAvailable: null, agentCancelSupported: false, agentStateReady: false, memoryAvailable: null,
  agentPanelSeen: false, agentPanelAgentVisible: false, agentPanelMemoryVisible: false, agentIdle: null,
  agentMessages: [], agentModel: null, agentResponseDurationSeconds: null,
  memoryRecords: [], memoryLocations: [], memoryStats: {},
};

export default function App(): React.ReactElement {
  const [state, dispatch] = React.useReducer(appReducer, initialState);
  const [navigation, setNavigation] = React.useState<NavigationSnapshot | null>(null);
  const [isGpsMode, setIsGpsMode] = React.useState(false);
  const [cameraMode, setCameraMode] = React.useState<"camera" | "navigation" | "path">("camera");
  const [cameraFit, setCameraFit] = React.useState<"fill" | "full">("fill");
  const [sidebarCollapsed, setSidebarCollapsed] = React.useState(false);
  const [agentDraft, setAgentDraft] = React.useState("");
  const [agentTab, setAgentTab] = React.useState<"chat" | "memory">("chat");
  const [sceneName, setSceneName] = React.useState("");
  const [scenes, setScenes] = React.useState<string[]>([]);
  const [selectedScene, setSelectedScene] = React.useState("");
  const [sceneBusy, setSceneBusy] = React.useState(false);
  const [sceneError, setSceneError] = React.useState<string | null>(null);
  const [sceneNotice, setSceneNotice] = React.useState<string | null>(null);
  const [motionGate, setMotionGate] = React.useState<MotionGateStatus & { updatedAt: number | null; checking: boolean; error: string | null }>({
    relay: null, gateway: null, updatedAt: null, checking: false, error: null,
  });
  const [gateToken, setGateToken] = React.useState("");
  const [gateChanging, setGateChanging] = React.useState(false);
  const [posture, setPosture] = React.useState<{ state: string | null; mode: number | null; updatedAt: number | null; checking: boolean; changing: boolean; error: string | null }>({
    state: null, mode: null, updatedAt: null, checking: false, changing: false, error: null,
  });
  const connectionRef = React.useRef<Connection | null>(null);
  const gateStatusBusyRef = React.useRef(false);
  const gateChangeBusyRef = React.useRef(false);
  const postureBusyRef = React.useRef(false);
  const [postureSubmission, setPostureSubmission] = React.useState<string | null>(null);

  React.useEffect(() => {
    connectionRef.current = new Connection(dispatch);
    return () => connectionRef.current?.disconnect();
  }, []);

  React.useEffect(() => {
    if (!state.socketConnected) {
      setNavigation(null);
      return;
    }
    let cancelled = false;
    let timer: number;
    const refresh = async () => {
      try {
        const snapshot = await connectionRef.current!.fetchNavigationSnapshot();
        if (!cancelled) setNavigation(snapshot);
      } catch {
        if (!cancelled) setNavigation(null);
      }
      if (!cancelled) timer = window.setTimeout(() => void refresh(), 2000);
    };
    void refresh();
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [state.socketConnected]);

  React.useEffect(() => {
    if (!state.socketConnected) return;
    void connectionRef.current!.listScenes().then((reply) => {
      setScenes(Array.isArray(reply.scenes) ? reply.scenes : []);
      setSelectedScene(typeof reply.selected === "string" ? reply.selected : "");
      setSceneError(null);
    }).catch((error: unknown) => setSceneError(error instanceof Error ? error.message : "读取场景列表失败。"));
  }, [state.socketConnected]);

  const handleSceneSave = React.useCallback(async () => {
    const name = sceneName.trim();
    if (!name || sceneBusy) return;
    setSceneBusy(true);
    setSceneError(null);
    setSceneNotice(null);
    try {
      const reply = await connectionRef.current!.saveScene(name);
      if (Array.isArray(reply.scenes)) setScenes(reply.scenes);
      setSceneName("");
      setSceneNotice(`已保存场景“${name}”。${reply.warning || ""}`);
    } catch (error) {
      setSceneError(error instanceof Error ? error.message : "保存场景失败。");
    } finally {
      setSceneBusy(false);
    }
  }, [sceneBusy, sceneName]);

  const handleSceneSelect = React.useCallback(async (name: string) => {
    if (!name || sceneBusy) return;
    setSceneBusy(true);
    setSceneError(null);
    setSceneNotice(null);
    try {
      const reply = await connectionRef.current!.selectScene(name);
      setSelectedScene(typeof reply.selected === "string" ? reply.selected : name);
      if (Array.isArray(reply.scenes)) setScenes(reply.scenes);
      setSceneNotice(name === "__new__"
        ? "已选择新建空白场景；重启后生效，启动时不会加载旧地图或记忆。"
        : `已选择“${name}”作为下次启动场景；重启后生效。${reply.warning || ""}`);
    } catch (error) {
      setSceneError(error instanceof Error ? error.message : "选择场景失败。");
    } finally {
      setSceneBusy(false);
    }
  }, [sceneBusy]);

  const handleWorldClick = React.useCallback((worldX: number, worldY: number) => connectionRef.current?.worldClick(worldX, worldY), []);
  const handleStartExplore = React.useCallback(() => connectionRef.current?.startExplore(), []);
  const handleStopExplore = React.useCallback(() => connectionRef.current?.stopExplore(), []);
  const handleGpsGoal = React.useCallback((goal: LatLon) => connectionRef.current?.sendGpsGoal(goal), []);
  const handleSendMoveCommand = React.useCallback((linear: [number, number, number], angular: [number, number, number]) => {
    connectionRef.current?.sendMoveCommand(linear, angular);
  }, []);
  const handleStopMoveCommand = React.useCallback(() => connectionRef.current?.stopMoveCommand(), []);
  const handleReturnHome = React.useCallback(() => connectionRef.current?.worldClick(0, 0), []);
  const handleStop = React.useCallback(() => {
    connectionRef.current?.stopExplore();
    if (state.navigationTaskSupported === false && state.robotPose) {
      connectionRef.current?.worldClick(state.robotPose.coords[0]!, state.robotPose.coords[1]!);
    }
  }, [state.navigationTaskSupported, state.robotPose]);
  const handleAgentCancel = React.useCallback(() => connectionRef.current!.cancelAgent(), []);
  const handleAgentSend = React.useCallback((text: string) => connectionRef.current!.sendAgentMessage(text), []);
  const handleUsePrompt = React.useCallback((prompt: string) => {
    setAgentDraft((draft) => draft.trim() ? `${draft.trim()}\n\n${prompt}` : prompt);
    setAgentTab("chat");
  }, []);
  const handleMemoryRefresh = React.useCallback(async () => {
    const snapshot = await connectionRef.current!.fetchMemory();
    dispatch({ type: "SET_MEMORY", payload: snapshot });
  }, []);
  const handleMemorySearch = React.useCallback(async (query: string): Promise<MemoryRecord[]> => {
    const records = await connectionRef.current!.searchMemory(query);
    dispatch({ type: "SET_MEMORY_RECORDS", payload: records.slice(0, 3) });
    return records.slice(0, 3);
  }, []);
  const refreshMotionGate = React.useCallback(async () => {
    if (!state.socketConnected) {
      setMotionGate({ relay: null, gateway: null, updatedAt: null, checking: false, error: null });
      return;
    }
    if (gateStatusBusyRef.current || gateChangeBusyRef.current) return;
    gateStatusBusyRef.current = true;
    setMotionGate((current) => ({ ...current, checking: true, error: null }));
    try {
      const status = await connectionRef.current!.getMotionGateStatus();
      setMotionGate({
        relay: status.relay, gateway: status.gateway, updatedAt: Date.now(), checking: false,
        error: status.ok ? null : status.error || "状态读取不完整；仍可请求关闭已知开启的 gate。",
      });
    } catch (error) {
      setMotionGate({
        relay: null, gateway: null, updatedAt: null, checking: false,
        error: error instanceof Error ? error.message : "读取运动门状态失败；状态未知。",
      });
    } finally {
      gateStatusBusyRef.current = false;
    }
  }, [state.socketConnected]);

  React.useEffect(() => {
    if (!state.socketConnected) {
      setMotionGate({ relay: null, gateway: null, updatedAt: null, checking: false, error: null });
      return;
    }
    void refreshMotionGate();
    const interval = window.setInterval(() => void refreshMotionGate(), 10000);
    return () => window.clearInterval(interval);
  }, [state.socketConnected, refreshMotionGate]);

  const refreshPosture = React.useCallback(async () => {
    if (!state.socketConnected || postureBusyRef.current) {
      if (!state.socketConnected) setPosture((current) => ({ ...current, state: null, updatedAt: null, checking: false }));
      return;
    }
    setPosture((current) => ({ ...current, checking: true, error: null }));
    try {
      const response = await connectionRef.current!.getPostureStatus();
      setPosture((current) => ({ ...current, state: response.state, mode: response.mode ?? null, updatedAt: Date.now(), checking: false, error: response.ok ? null : response.error || "姿态状态读取不完整。" }));
    } catch (error) {
      setPosture((current) => ({ ...current, state: null, updatedAt: null, checking: false, error: error instanceof Error ? error.message : "读取姿态状态失败。" }));
    }
  }, [state.socketConnected]);

  React.useEffect(() => {
    if (!state.socketConnected) {
      setPosture((current) => ({ ...current, state: null, updatedAt: null, checking: false }));
      return;
    }
    void refreshPosture();
    const interval = window.setInterval(() => void refreshPosture(), 5000);
    return () => window.clearInterval(interval);
  }, [state.socketConnected, refreshPosture]);

  const handlePostureChange = React.useCallback(async (action: "stand" | "sit") => {
    if (!gateToken.trim() || postureBusyRef.current) return;
    const label = action === "stand" ? "站立" : "趴下";
    if (!window.confirm(`即将使机器人${label}。请确认机器人周边安全，并确认继续。`)) return;
    postureBusyRef.current = true;
    setPostureSubmission(null);
    setPosture((current) => ({ ...current, changing: true, error: null }));
    try {
      await connectionRef.current!.setPosture(action, gateToken);
      setPostureSubmission(`${label}命令已提交；执行情况尚未确认，请观察姿态状态。`);
      try {
        const actual = await connectionRef.current!.getPostureStatus();
        setPosture((current) => ({ ...current, state: actual.state, mode: actual.mode ?? null, updatedAt: Date.now(), changing: false, error: actual.ok ? null : actual.error || "命令已回执；状态复核不完整。" }));
      } catch (error) {
        setPosture((current) => ({ ...current, state: null, updatedAt: null, changing: false, error: `命令已回执，但无法确认实际姿态：${error instanceof Error ? error.message : "状态未知。"}` }));
      }
    } catch (error) {
      setPosture((current) => ({ ...current, state: null, updatedAt: null, changing: false, error: error instanceof Error ? error.message : `${label}命令失败；实际姿态未知。` }));
    } finally {
      postureBusyRef.current = false;
    }
  }, [gateToken, refreshPosture]);

  const handleGateChange = React.useCallback(async () => {
    const fullyKnown = typeof motionGate.relay === "boolean" && typeof motionGate.gateway === "boolean";
    const consistent = fullyKnown && motionGate.relay === motionGate.gateway;
    const partiallyActive = motionGate.relay === true || motionGate.gateway === true;
    if (!gateToken.trim() || (!consistent && !partiallyActive) || gateChangeBusyRef.current || gateStatusBusyRef.current) return;
    const enabled = motionGate.relay === false && motionGate.gateway === false;
    if (enabled && !window.confirm("开启运动门后，现有导航和速度指令会实际作用于机器人。请确认周边安全，并确认要继续开启。")) return;

    gateChangeBusyRef.current = true;
    setGateChanging(true);
    setMotionGate((current) => ({ ...current, error: null }));
    try {
      let before: MotionGateReply;
      try {
        before = await connectionRef.current!.getMotionGateStatus();
        setMotionGate({
          relay: before.relay, gateway: before.gateway, updatedAt: Date.now(), checking: false,
          error: before.ok ? null : before.error || "状态读取不完整。",
        });
      } catch (error) {
        setMotionGate({
          relay: null, gateway: null, updatedAt: null, checking: false,
          error: `切换前无法核对实际状态，未执行切换：${error instanceof Error ? error.message : "状态未知。"}`,
        });
        return;
      }
      const stillSafeToEnable = enabled && before.ok && before.relay === false && before.gateway === false;
      const stillSafeToDisable = !enabled && (before.relay === true || before.gateway === true);
      if (!stillSafeToEnable && !stillSafeToDisable) {
        setMotionGate((current) => ({
          ...current,
          error: `${before.ok ? "实际状态已变化" : before.error || "状态读取不完整"}，未执行切换；请确认当前状态后重试。`,
        }));
        return;
      }
      await connectionRef.current!.setMotionGate(enabled, gateToken);
      try {
        const confirmed = await connectionRef.current!.getMotionGateStatus();
        setMotionGate({
          relay: confirmed.relay, gateway: confirmed.gateway, updatedAt: Date.now(), checking: false,
          error: confirmed.ok ? null : confirmed.error || "状态复核不完整；已显示可读到的 gate 状态。",
        });
      } catch (error) {
        setMotionGate({
          relay: null, gateway: null, updatedAt: null, checking: false,
          error: `切换请求已回执，但状态复核失败：${error instanceof Error ? error.message : "状态未知。"}`,
        });
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : "运动门切换失败。";
      try {
        const actual = await connectionRef.current!.getMotionGateStatus();
        setMotionGate({
          relay: actual.relay, gateway: actual.gateway, updatedAt: Date.now(), checking: false,
          error: `切换未确认：${message}${actual.ok ? "" : `；状态回读：${actual.error || "不完整"}`}`,
        });
      } catch (refreshError) {
        setMotionGate({
          relay: null, gateway: null, updatedAt: null, checking: false,
          error: `${message}；重新读取状态也失败：${refreshError instanceof Error ? refreshError.message : "状态未知。"}`,
        });
      }
    } finally {
      gateChangeBusyRef.current = false;
      setGateChanging(false);
    }
  }, [gateToken, motionGate.gateway, motionGate.relay]);
  const dataStatus = (available: boolean) => !state.socketConnected ? "DISCONNECTED" : available ? "DATA AVAILABLE" : "WAITING";
  const statusClass = (available: boolean) => !state.socketConnected ? "is-disconnected" : available ? "has-data" : "is-waiting";
  const agentStatus = !state.socketConnected ? "未连接"
    : !state.agentStateReady ? "等待状态"
      : state.agentAvailable !== true ? "不可用"
        : state.agentIdle === false ? "运行中"
          : state.agentIdle === true ? "空闲" : "未知";
  const navigationInfo = navigationSummary(navigation, state.socketConnected);
  const responseDuration = state.agentIdle === true
    ? latestResponseDuration(state.agentMessages) ?? state.agentResponseDurationSeconds
    : state.agentResponseDurationSeconds;

  return (
    <div className="command-center">
      <header className="command-header">
        <img className="brand-mark" src={brandLogo} alt="" />
        <div className="brand-copy"><strong>Command Center</strong><span>Robot operations</span></div>
        <div className="header-status" role="status">
          <span className={`status-dot ${state.socketConnected ? "is-online" : ""}`} />
          {state.socketConnected ? "Connected" : "Waiting for connection"}
        </div>
      </header>

      <div className="command-body">
        <aside className={`control-sidebar ${sidebarCollapsed ? "is-collapsed" : ""}`} aria-label="Robot controls">
          <div className="sidebar-heading">
            {!sidebarCollapsed && <span>Controls</span>}
            {sidebarCollapsed && <button type="button" className="collapsed-stop" onClick={handleStop} aria-label="Stop robot">Stop</button>}
            <button type="button" className="collapse-button" aria-label={sidebarCollapsed ? "Expand controls" : "Collapse controls"}
              aria-expanded={!sidebarCollapsed} onClick={() => setSidebarCollapsed((collapsed) => !collapsed)}>
              {sidebarCollapsed ? "›" : "‹"}
            </button>
          </div>
          <div className="sidebar-content" aria-hidden={sidebarCollapsed} hidden={sidebarCollapsed}>
              <section className="control-section scene-section" aria-label="场景资产">
                <h2>场景资产</h2>
                <label className="sr-only" htmlFor="scene-name">新场景名称</label>
                <input id="scene-name" className="scene-input" value={sceneName} maxLength={64}
                  onChange={(event) => setSceneName(event.target.value)} placeholder="输入场景名称" />
                <button type="button" className="scene-button" onClick={() => void handleSceneSave()}
                  disabled={!sceneName.trim() || !state.socketConnected || sceneBusy}>保存当前场景</button>
                <label className="scene-label" htmlFor="scene-select">下次启动使用</label>
                <select id="scene-select" className="scene-select" value={selectedScene}
                  onChange={(event) => void handleSceneSelect(event.target.value)} disabled={!state.socketConnected || sceneBusy}>
                  <option value="">{scenes.length ? "选择已有场景" : "暂无已保存场景"}</option>
                  <option value="__new__">新建空白场景</option>
                  {scenes.map((scene) => <option key={scene} value={scene}>{scene}</option>)}
                </select>
                <small className="scene-note">选择需重启后生效；空白场景不会加载旧地图或记忆。恢复时机器人需位于原建图启动位置，朝向也需一致。</small>
                <small className="scene-note">保存快照前请确保机器人静止。地图与记忆分别生成快照，不构成同一事务。</small>
                {sceneBusy && <small className="scene-note" role="status">场景操作中…</small>}
                {sceneNotice && <small className="scene-note" role="status">{sceneNotice}</small>}
                {sceneError && <small className="motion-gate-error" role="alert">{sceneError}</small>}
              </section>
              <section className="control-section navigation-task" aria-label="导航任务状态">
                <h2>导航任务</h2>
                <div className="navigation-summary" aria-live="polite">
                  <div><span className={`navigation-status is-${navigationInfo.tone}`}>{navigationInfo.status}</span></div>
                  <div title={navigationInfo.goal}>目标：{navigationInfo.goal}</div>
                  <div title={navigationInfo.detail}>{navigationInfo.detail}</div>
                </div>
              </section>
              <section className="control-section">
                <h2>Navigation</h2>
                <div className="control-stack">
                  <GpsButton onUseGps={() => setIsGpsMode(true)} onUseCostmap={() => setIsGpsMode(false)} />
                  <ExplorePanel onStartExplore={handleStartExplore} onStopExplore={handleStopExplore} />
                </div>
              </section>
              <section className="control-section">
                <h2>Robot</h2>
                <div className="control-stack">
                  <Button onClick={handleReturnHome} isActive={false}>Go Home</Button>
                  <Button onClick={handleStop} isActive={false}>Stop</Button>
                </div>
              </section>
              <section className="control-section keyboard-section">
                <h2>Keyboard</h2>
                <KeyboardControlPanel onSendMoveCommand={handleSendMoveCommand} onStopMoveCommand={handleStopMoveCommand} />
              </section>
              <section className="control-section motion-gate-section" aria-label="运动门">
                <h2>运动门</h2>
                <div className="motion-gate-status" aria-live="polite">
                  <span>Relay <strong>{gateLabel(motionGate.relay)}</strong></span>
                  <span>Gateway <strong>{gateLabel(motionGate.gateway)}</strong></span>
                  <small>状态更新时间：{motionGate.updatedAt ? new Date(motionGate.updatedAt).toLocaleTimeString() : "未知"}</small>
                </div>
                <label className="sr-only" htmlFor="motion-gate-token">运动门密钥</label>
                <input id="motion-gate-token" className="motion-gate-token" type="password" value={gateToken}
                  onChange={(event) => setGateToken(event.target.value)} placeholder="输入运动门密钥" autoComplete="new-password" />
                <button type="button" className="motion-gate-button" onClick={() => void handleGateChange()}
                  disabled={!gateToken.trim() || gateChanging || motionGate.checking || gateStatusBusyRef.current ||
                    !((typeof motionGate.relay === "boolean" && typeof motionGate.gateway === "boolean" && motionGate.relay === motionGate.gateway) ||
                      motionGate.relay === true || motionGate.gateway === true)}>
                  {gateChanging ? "切换中…" : motionGate.relay === false && motionGate.gateway === false ? "开启运动门" : motionGate.relay === true || motionGate.gateway === true ? "关闭运动门" : "运动门状态未知"}
                </button>
                {motionGate.checking && <small className="motion-gate-note" role="status">正在读取实际状态…</small>}
                {motionGate.error && <small className="motion-gate-error" role="alert">{motionGate.error}</small>}
              </section>
              <section className="control-section posture-section" aria-label="机器人姿态">
                <h2>姿态控制</h2>
                <div className="posture-status" aria-live="polite">
                  <span>姿态估计 <strong>{postureLabel(posture.state)}</strong></span>
                  <span>运动模式 <strong>{sportModeLabel(posture.mode)}</strong></span>
                  <small>更新时间：{posture.updatedAt ? new Date(posture.updatedAt).toLocaleTimeString() : "未知"}</small>
                </div>
                <div className="posture-buttons">
                  <button type="button" onClick={() => void handlePostureChange("stand")} disabled={!gateToken.trim() || posture.changing || !state.socketConnected || motionGate.relay !== true || motionGate.gateway !== true}>站立</button>
                  <button type="button" onClick={() => void handlePostureChange("sit")} disabled={!gateToken.trim() || posture.changing || !state.socketConnected || motionGate.relay !== true || motionGate.gateway !== true}>趴下</button>
                </div>
                {(motionGate.relay !== true || motionGate.gateway !== true) && <small className="motion-gate-note">需先同时开启 Relay 和 Gateway。</small>}
                {(posture.checking || posture.changing) && <small className="motion-gate-note" role="status">{posture.changing ? "姿态切换中…" : "正在读取姿态…"}</small>}
                {postureSubmission && <small className="motion-gate-note" role="status">{postureSubmission}</small>}
                {posture.error && <small className="motion-gate-error" role="alert">{posture.error}</small>}
              </section>
          </div>
          <PromptEditor onUsePrompt={handleUsePrompt} />
        </aside>

        <main className="command-main">
          <div className="agent-card">
            <div className="agent-card-heading">
              <svg className="agent-panel-logo" viewBox="0 0 40 40" role="img" aria-label="Robot Agent">
                <g fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.7">
                  <path d="M20 5v4M18.5 5h3" />
                  <rect x="8" y="10" width="24" height="21" rx="7" />
                  <path d="M13 18h.01M27 18h.01M15 24c1.3 1.5 2.9 2.2 5 2.2s3.7-.7 5-2.2M4.5 18v6M35.5 18v6M13 34h14" />
                </g>
              </svg>
              <div className="agent-heading-copy"><h1>Agent &amp; Memory</h1><span>Dialogue and spatial memory</span></div>
              <div className="agent-metadata" aria-label="Agent 状态信息">
                <span><small>模型</small>{state.agentModel || "未知"}</span>
                <span><small>状态</small>{agentStatus}</span>
                <span><small>整轮耗时（含工具）</small>{formatDuration(responseDuration)}</span>
              </div>
            </div>
            <AgentMemoryPanel connected={state.socketConnected} agentVisible={state.agentPanelAgentVisible} memoryVisible={state.agentPanelMemoryVisible}
              agentEnabled={state.agentStateReady && state.agentAvailable === true} memoryEnabled={state.memoryAvailable === true}
              agentIdle={state.agentIdle} cancelSupported={state.agentCancelSupported} navigationActive={navigation?.active === true} onCancel={handleAgentCancel} tab={agentTab} draft={agentDraft} onDraftChange={setAgentDraft} onTabChange={setAgentTab}
              messages={state.agentMessages} records={state.memoryRecords} locations={state.memoryLocations}
              stats={state.memoryStats} onSendMessage={handleAgentSend} onRefreshMemory={handleMemoryRefresh} onSearchMemory={handleMemorySearch} />
          </div>

          <div className="workspace-grid">
            <section className="view-card map-card" aria-label={isGpsMode ? "GPS map" : "Costmap"}>
              <header className="card-heading"><div><h1>{isGpsMode ? "GPS Map" : "Live Map"}</h1><span>{isGpsMode ? "Select a destination on the map" : "Click the map to set a navigation goal"}</span></div>
                <span className={`view-status ${statusClass(isGpsMode ? state.gpsLocation !== null : state.costmap !== null)}`}>
                  <i /> {dataStatus(isGpsMode ? state.gpsLocation !== null : state.costmap !== null)}
                </span>
              </header>
              <div className="map-view">
                {isGpsMode ? <LeafletMap gpsLocation={state.gpsLocation} gpsTravelGoalPoints={state.gpsTravelGoalPoints} onGpsGoal={handleGpsGoal} />
                  : <VisualizerWrapper data={state} onWorldClick={handleWorldClick} />}
              </div>
            </section>

            <section className="view-card camera-card" aria-label="Go2 live camera">
              <header className="card-heading"><div><h1>Live Camera</h1><span>Robot video feed</span></div>
                <div className="camera-heading-actions">
                  <div className="camera-fit-controls" role="group" aria-label="View mode">
                    {(["camera", "navigation", "path"] as const).map(mode => <button key={mode} type="button" aria-pressed={cameraMode === mode} onClick={() => setCameraMode(mode)}>{mode === "camera" ? "Camera" : mode === "navigation" ? "Navigation" : "3D path"}</button>)}
                  </div>
                  {cameraMode === "camera" && <div className="camera-fit-controls" role="group" aria-label="Camera image display">
                    <button type="button" aria-pressed={cameraFit === "fill"} onClick={() => setCameraFit("fill")}>Fill</button>
                    <button type="button" aria-pressed={cameraFit === "full"} onClick={() => setCameraFit("full")}>Full image</button>
                  </div>}
                  <span className={`view-status ${statusClass(state.cameraFrame !== null)}`}><i /> {dataStatus(state.cameraFrame !== null)}</span>
                </div>
              </header>
              {cameraMode !== "camera" ? <NavigationView mode={cameraMode} frame={state.cameraFrame} path={state.path} connected={state.socketConnected} /> : <div className={`camera-view ${cameraFit === "fill" ? "is-filled" : "is-full"}`}>
                {state.cameraFrame ? <img src={state.cameraFrame.src} alt="Live Go2 camera" /> :
                  <div className="camera-placeholder"><span className="camera-placeholder-icon">▣</span><span>Waiting for camera feed</span></div>}
              </div>}
            </section>
          </div>

        </main>
      </div>
    </div>
  );
}
