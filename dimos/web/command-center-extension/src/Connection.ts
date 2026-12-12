import { io, Socket } from "socket.io-client";

import {
  AppAction,
  ChatMessage,
  CameraFrame,
  Costmap,
  EncodedCostmap,
  EncodedPath,
  EncodedVector,
  FullStateData,
  LatLon,
  MemoryRecord,
  MemorySnapshot,
  MotionGateReply,
  MotionGateStatus,
  NavigationSnapshot,
  Path,
  TwistCommand,
  Vector,
} from "./types";

function agentContextToken(): string | undefined {
  // getRandomValues also works when the local NX panel is served over HTTP.
  const key = "dimos-agent-context";
  try {
    const saved = sessionStorage.getItem(key);
    if (saved && /^[0-9a-f]{64}$/.test(saved)) return saved;
  } catch {
    // Storage may be blocked. Use an in-memory token for this connection.
  }
  if (!globalThis.crypto?.getRandomValues) return undefined;
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const token = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  try {
    sessionStorage.setItem(key, token);
  } catch {
    // Socket.IO retains the token for reconnects.
  }
  return token;
}

export default class Connection {
  socket: Socket;
  dispatch: React.Dispatch<AppAction>;

  constructor(dispatch: React.Dispatch<AppAction>) {
    this.dispatch = dispatch;
    this.socket = io({ auth: { agentContext: agentContextToken() } });

    this.socket.on("connect", () => {
      this.dispatch({ type: "RESET_AGENT_CONNECTION", payload: true });
    });
    this.socket.on("disconnect", () => {
      this.dispatch({ type: "RESET_AGENT_CONNECTION", payload: false });
    });

    this.socket.on("costmap", (data: EncodedCostmap) => {
      const costmap = Costmap.decode(data);
      this.dispatch({ type: "SET_COSTMAP", payload: costmap });
    });

    this.socket.on("robot_pose", (data: EncodedVector) => {
      const robotPose = Vector.decode(data);
      this.dispatch({ type: "SET_ROBOT_POSE", payload: robotPose });
    });

    this.socket.on("gps_location", (data: LatLon) => {
      this.dispatch({ type: "SET_GPS_LOCATION", payload: data });
    });

    this.socket.on("gps_travel_goal_points", (data: LatLon[]) => {
      this.dispatch({ type: "SET_GPS_TRAVEL_GOAL_POINTS", payload: data });
    });

    this.socket.on("path", (data: EncodedPath) => {
      const path = Path.decode(data);
      this.dispatch({ type: "SET_PATH", payload: path });
    });

    this.socket.on("camera_frame", (frame: CameraFrame) => {
      this.dispatch({ type: "SET_CAMERA_FRAME", payload: frame });
    });

    this.socket.on("full_state", (data: FullStateData) => {
      const state: Partial<{
        costmap: Costmap;
        robotPose: Vector;
        gpsLocation: LatLon;
        gpsTravelGoalPoints: LatLon[];
        path: Path;
        navigationTaskSupported: boolean;
        agentAvailable: boolean;
        agentCancelSupported: boolean;
        memoryAvailable: boolean;
        agentIdle: boolean | null;
        agentMessages: ChatMessage[];
        agentModel: string | null;
        agentResponseDurationSeconds: number | null;
        cameraFrame: CameraFrame;
      }> = {};

      if (data.costmap != undefined) {
        state.costmap = Costmap.decode(data.costmap);
      }
      if (data.robot_pose != undefined) {
        state.robotPose = Vector.decode(data.robot_pose);
      }
      if (data.gps_location != undefined) {
        state.gpsLocation = data.gps_location;
      }
      if (data.path != undefined) {
        state.path = Path.decode(data.path);
      }
      state.navigationTaskSupported = data.navigation_task_supported ?? false;
      state.agentCancelSupported = data.agent_cancel_supported === true;
      if (data.agent_available != undefined) state.agentAvailable = data.agent_available;
      if (data.memory_available != undefined) state.memoryAvailable = data.memory_available;
      if (data.agent_idle !== undefined) state.agentIdle = data.agent_idle;
      if (data.agent_messages != undefined) state.agentMessages = data.agent_messages;
      if (data.agent_model !== undefined) state.agentModel = data.agent_model;
      if (data.agent_response_duration_seconds !== undefined) {
        state.agentResponseDurationSeconds = data.agent_response_duration_seconds;
      }
      if (data.camera_frame != undefined) state.cameraFrame = data.camera_frame;

      this.dispatch({ type: "SET_FULL_STATE", payload: state });
    });

    this.socket.on("agent_message", (message: ChatMessage) => {
      this.dispatch({ type: "SET_AGENT_MESSAGE", payload: message });
    });
    this.socket.on("agent_idle", (idle: boolean) => {
      this.dispatch({ type: "SET_AGENT_IDLE", payload: idle });
    });
  }

  listScenes(): Promise<SceneReply> {
    return this.requestScene("scene_list", {});
  }

  saveScene(name: string): Promise<SceneReply> {
    return this.requestScene("scene_save", { name });
  }

  selectScene(name: string): Promise<SceneReply> {
    return this.requestScene("scene_select", { name });
  }

  private requestScene(event: "scene_list" | "scene_save" | "scene_select", payload: Record<string, string>): Promise<SceneReply> {
    return new Promise((resolve, reject) => {
      if (!this.socket.connected) {
        reject(new Error("连接已断开，请重新连接后重试。"));
        return;
      }
      const timeout = window.setTimeout(() => reject(new Error("场景请求超时，请检查场景列表后再重试。")), event === "scene_save" ? 180000 : 12000);
      this.socket.emit(event, payload, (response: SceneReply) => {
        window.clearTimeout(timeout);
        if (typeof response?.ok !== "boolean") {
          reject(new Error("场景回执格式无效。"));
          return;
        }
        if (!response.ok) {
          reject(new Error(response.error || "场景请求失败。"));
          return;
        }
        resolve(response);
      });
    });
  }

  worldClick(worldX: number, worldY: number): void {
    this.socket.emit("click", [worldX, worldY]);
  }

  startExplore(): void {
    this.socket.emit("start_explore");
  }

  stopExplore(): void {
    this.socket.emit("stop_explore");
  }

  sendMoveCommand(linear: [number, number, number], angular: [number, number, number]): void {
    const twist: TwistCommand = {
      linear: {
        x: linear[0],
        y: linear[1],
        z: linear[2],
      },
      angular: {
        x: angular[0],
        y: angular[1],
        z: angular[2],
      },
    };
    this.socket.emit("move_command", twist);
  }

  sendGpsGoal(goal: LatLon): void {
    this.socket.emit("gps_goal", goal);
  }

  sendAgentMessage(text: string): Promise<void> {
    return this.request("agent_send", { text });
  }

  cancelAgent(): Promise<void> {
    return new Promise((resolve, reject) => {
      if (!this.socket.connected) {
        reject(new Error("连接已断开，请重新连接后重试。"));
        return;
      }
      this.socket.timeout(135000).emit("agent_cancel", {}, (error: Error | null, response: { ok?: boolean; error?: string }) => {
        if (error) reject(new Error("停止请求超时或连接断开，请重试。"));
        else if (!response?.ok) reject(new Error(response?.error || "停止失败。"));
        else resolve();
      });
    });
  }

  fetchNavigationSnapshot(): Promise<NavigationSnapshot | null> {
    return this.request("navigation_snapshot", {});
  }

  fetchMemory(): Promise<MemorySnapshot> {
    return this.request("memory_snapshot", {});
  }

  searchMemory(query: string): Promise<MemoryRecord[]> {
    return this.request("memory_search", { query });
  }

  getMotionGateStatus(): Promise<MotionGateReply> {
    return this.requestMotionGate("gate_status");
  }

  setMotionGate(enabled: boolean, token: string): Promise<MotionGateStatus> {
    return this.requestMotionGate("gate_set", { enabled, token }).then((response) => {
      if (!response.ok) throw new Error(response.error || "运动门切换失败；正在重新读取实际状态。");
      return { relay: response.relay, gateway: response.gateway };
    });
  }

  getPostureStatus(): Promise<{ ok: boolean; state: string; mode?: number; error?: string }> {
    return this.requestPosture("posture_status");
  }

  setPosture(action: "stand" | "sit", token: string): Promise<{ ok: boolean; state: string; mode?: number; error?: string }> {
    return this.requestPosture("posture_set", { action, token }).then((response) => {
      if (!response.ok) throw new Error(response.error || "姿态切换失败。");
      return response;
    });
  }

  private requestPosture(event: "posture_status" | "posture_set", payload: unknown = {}): Promise<{ ok: boolean; state: string; mode?: number; error?: string }> {
    return new Promise((resolve, reject) => {
      if (!this.socket.connected) {
        reject(new Error("连接已断开，请重新连接后重试。"));
        return;
      }
      const timeout = window.setTimeout(() => reject(new Error("姿态请求超时；状态未知，请检查连接后重试。")), event === "posture_set" ? 60000 : 20000);
      this.socket.emit(event, payload, (response: { ok?: boolean; state?: string; mode?: number; error?: string }) => {
        window.clearTimeout(timeout);
        if (typeof response?.ok !== "boolean" || typeof response.state !== "string") {
          reject(new Error("姿态回执格式无效；状态未知。"));
          return;
        }
        resolve({ ok: response.ok, state: response.state, ...(typeof response.mode === "number" ? { mode: response.mode } : {}), ...(response.error ? { error: response.error } : {}) });
      });
    });
  }

  private requestMotionGate(event: "gate_status" | "gate_set", payload: unknown = {}): Promise<MotionGateReply> {
    return new Promise((resolve, reject) => {
      if (!this.socket.connected) {
        reject(new Error("连接已断开，请重新连接后重试。"));
        return;
      }

      const timeoutMs = event === "gate_status" ? 20000 : 60000;
      const timeout = window.setTimeout(() => reject(new Error("运动门请求超时；状态未知，请检查连接后重试。")), timeoutMs);
      this.socket.emit(event, payload, (response: {
        ok?: boolean;
        relay?: boolean | null;
        gateway?: boolean | null;
        error?: string;
      }) => {
        window.clearTimeout(timeout);
        if (typeof response?.ok !== "boolean") {
          reject(new Error("运动门回执格式无效；状态未知。"));
          return;
        }
        if (![response.relay, response.gateway].every((value) => typeof value === "boolean" || value === null)) {
          reject(new Error("运动门回执格式无效；状态未知。"));
          return;
        }
        resolve({
          ok: response.ok,
          relay: response.relay ?? null,
          gateway: response.gateway ?? null,
          ...(response.error ? { error: response.error } : {}),
        });
      });
    });
  }

  private request<T>(event: string, payload: unknown): Promise<T> {
    return new Promise((resolve, reject) => {
      if (!this.socket.connected) {
        reject(new Error("连接已断开，请重新连接后重试。"));
        return;
      }

      const timeout = window.setTimeout(() => reject(new Error("请求超时，请重试。")), 12000);
      this.socket.volatile.emit(event, payload, (response: { ok: boolean; data?: T; error?: string }) => {
        window.clearTimeout(timeout);
        if (!response?.ok) reject(new Error(response?.error || "请求失败。"));
        else resolve(response.data as T);
      });
    });
  }

  stopMoveCommand(): void {
    const twist: TwistCommand = {
      linear: { x: 0, y: 0, z: 0 },
      angular: { x: 0, y: 0, z: 0 },
    };
    this.socket.emit("move_command", twist);
  }

  disconnect(): void {
    this.socket.disconnect();
  }
}

export type SceneReply = { ok: boolean; error?: string; warning?: string; scenes?: string[]; selected?: string | null };
