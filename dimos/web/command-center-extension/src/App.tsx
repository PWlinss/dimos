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
import { AppAction, AppState, LatLon, MemoryRecord } from "./types";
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
        : { ...state, socketConnected: false, agentAvailable: null, memoryAvailable: null, agentStateReady: false, agentIdle: null };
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

const initialState: AppState = {
  costmap: null, robotPose: null, gpsLocation: null, gpsTravelGoalPoints: null, path: null, cameraFrame: null,
  socketConnected: false, agentAvailable: null, agentStateReady: false, memoryAvailable: null,
  agentPanelSeen: false, agentPanelAgentVisible: false, agentPanelMemoryVisible: false, agentIdle: null,
  agentMessages: [], memoryRecords: [], memoryLocations: [], memoryStats: {},
};

export default function App(): React.ReactElement {
  const [state, dispatch] = React.useReducer(appReducer, initialState);
  const [isGpsMode, setIsGpsMode] = React.useState(false);
  const [cameraFit, setCameraFit] = React.useState<"fill" | "full">("fill");
  const [sidebarCollapsed, setSidebarCollapsed] = React.useState(false);
  const connectionRef = React.useRef<Connection | null>(null);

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
  const handleMemoryRefresh = React.useCallback(async () => {
    const snapshot = await connectionRef.current!.fetchMemory();
    dispatch({ type: "SET_MEMORY", payload: snapshot });
  }, []);
  const handleMemorySearch = React.useCallback(async (query: string): Promise<MemoryRecord[]> => {
    const records = await connectionRef.current!.searchMemory(query);
    dispatch({ type: "SET_MEMORY_RECORDS", payload: records.slice(0, 3) });
    return records.slice(0, 3);
  }, []);
  const dataStatus = (available: boolean) => !state.socketConnected ? "DISCONNECTED" : available ? "DATA AVAILABLE" : "WAITING";
  const statusClass = (available: boolean) => !state.socketConnected ? "is-disconnected" : available ? "has-data" : "is-waiting";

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
          </div>
        </aside>

        <main className="command-main">
          <div className="agent-card">
            <div className="agent-card-heading"><div><h1>Agent &amp; Memory</h1><span>Dialogue and spatial memory</span></div></div>
            <AgentMemoryPanel connected={state.socketConnected} agentVisible={state.agentPanelAgentVisible} memoryVisible={state.agentPanelMemoryVisible}
              agentEnabled={state.agentStateReady && state.agentAvailable === true} memoryEnabled={state.memoryAvailable === true}
              agentIdle={state.agentIdle} messages={state.agentMessages} records={state.memoryRecords} locations={state.memoryLocations}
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
