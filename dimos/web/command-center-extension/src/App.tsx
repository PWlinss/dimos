/// <reference types="vite/client" />
import * as React from "react";
import brandLogo from "./go2-navigation-logo.png";

import Connection from "./Connection";
import ExplorePanel from "./ExplorePanel";
import GpsButton from "./GpsButton";
import Button from "./Button";
import KeyboardControlPanel from "./KeyboardControlPanel";
import VisualizerWrapper from "./components/VisualizerWrapper";
import LeafletMap from "./components/LeafletMap";
import AgentMemoryPanel from "./AgentMemoryPanel";
import PromptEditor from "./PromptEditor";
import { AppAction, AppState, ChatMessage, LatLon, MemoryRecord, MotionGateReply, MotionGateStatus } from "./types";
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
        : { ...state, socketConnected: false, agentAvailable: null, memoryAvailable: null, agentStateReady: false,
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

function gateLabel(value: boolean | null): string {
  return value === null ? "未知" : value ? "开启" : "关闭";
}

const initialState: AppState = {
  costmap: null, robotPose: null, gpsLocation: null, gpsTravelGoalPoints: null, path: null, cameraFrame: null,
  socketConnected: false, agentAvailable: null, agentStateReady: false, memoryAvailable: null,
  agentPanelSeen: false, agentPanelAgentVisible: false, agentPanelMemoryVisible: false, agentIdle: null,
  agentMessages: [], agentModel: null, agentResponseDurationSeconds: null,
  memoryRecords: [], memoryLocations: [], memoryStats: {},
};

export default function App(): React.ReactElement {
  const [state, dispatch] = React.useReducer(appReducer, initialState);
  const [isGpsMode, setIsGpsMode] = React.useState(false);
  const [cameraFit, setCameraFit] = React.useState<"fill" | "full">("fill");
  const [sidebarCollapsed, setSidebarCollapsed] = React.useState(false);
  const [agentDraft, setAgentDraft] = React.useState("");
  const [agentTab, setAgentTab] = React.useState<"chat" | "memory">("chat");
  const [motionGate, setMotionGate] = React.useState<MotionGateStatus & { updatedAt: number | null; checking: boolean; error: string | null }>({
    relay: null, gateway: null, updatedAt: null, checking: false, error: null,
  });
  const [gateToken, setGateToken] = React.useState("");
  const [gateChanging, setGateChanging] = React.useState(false);
  const connectionRef = React.useRef<Connection | null>(null);
  const gateStatusBusyRef = React.useRef(false);
  const gateChangeBusyRef = React.useRef(false);

  React.useEffect(() => {
    connectionRef.current = new Connection(dispatch);
    return () => connectionRef.current?.disconnect();
  }, []);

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
    if (state.robotPose) connectionRef.current?.worldClick(state.robotPose.coords[0]!, state.robotPose.coords[1]!);
  }, [state.robotPose]);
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
              agentIdle={state.agentIdle} tab={agentTab} draft={agentDraft} onDraftChange={setAgentDraft} onTabChange={setAgentTab}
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
                  <div className="camera-fit-controls" role="group" aria-label="Camera image display">
                    <button type="button" aria-pressed={cameraFit === "fill"} onClick={() => setCameraFit("fill")}>Fill</button>
                    <button type="button" aria-pressed={cameraFit === "full"} onClick={() => setCameraFit("full")}>Full image</button>
                  </div>
                  <span className={`view-status ${statusClass(state.cameraFrame !== null)}`}><i /> {dataStatus(state.cameraFrame !== null)}</span>
                </div>
              </header>
              <div className={`camera-view ${cameraFit === "fill" ? "is-filled" : "is-full"}`}>
                {state.cameraFrame ? <img src={state.cameraFrame.src} alt="Live Go2 camera" /> :
                  <div className="camera-placeholder"><span className="camera-placeholder-icon">▣</span><span>Waiting for camera feed</span></div>}
              </div>
            </section>
          </div>

        </main>
      </div>
    </div>
  );
}
