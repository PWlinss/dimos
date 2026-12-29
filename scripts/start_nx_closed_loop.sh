#!/usr/bin/env bash
set -euo pipefail

# Motion-capable: start only with on-site supervision and a clear test area.
ACTION="${1:-status}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DIMOS_WORKTREE="${DIMOS_WORKTREE:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
DIMOS_VENV="${DIMOS_VENV:-${DIMOS_WORKTREE}/.venv}"
CONDA_SH="/home/unitree/.local/share/dimos-nx-onboard/miniforge3/etc/profile.d/conda.sh"
GOMP_LIBRARY="${DIMOS_VENV}/lib/libgomp.so.1"
QWEN_ENV_FILE="${HOME}/.config/dimos/qwen.env"
GATE_ENV_FILE="${HOME}/.config/dimos/nx-gate.env"
CLI="${DIMOS_VENV}/bin/python"

case "${ACTION}" in
  -h|--help)
    cat <<'EOF'
Usage: start_nx_closed_loop.sh [start|status|stop|logs]

Visual navigation environment (export before starting):
  DIMOS_NX_VISUAL_CALIBRATION       Path to calibration JSON (default: user defaults if present, otherwise unverified Go2 candidate).
  DIMOS_NX_VISUAL_FOOTPRINT_RADIUS_M  Collision clearance radius in metres (default 0.35).
  DIMOS_NX_VISUAL_STANDOFF_M       Distance from target surface in metres (default 1.0).
  DIMOS_NX_MAP_PUBLISH_INTERVAL   Global map publication interval in seconds (default 0.5).
  DIMOS_NX_MAP_UPDATE_RADIUS_M   Limit normal NX map updates to this XY radius in meters (default 0: disabled; try 5). Corrected navigation uses a separate shadow mapper.
  DIMOS_NX_WEB_MAP_INTERVAL       Web costmap update interval in seconds (default 0.5).
  DIMOS_NX_WEB_CAMERA_INTERVAL    Minimum web frame interval in seconds (default 0 compressed, 0.16 raw).
  DIMOS_NX_WEB_CAMERA_WIDTH       Maximum raw-path web frame width (default 1280).
  DIMOS_NX_WEB_CAMERA_HEIGHT      Maximum raw-path web frame height (default 720).
  DIMOS_NX_SEMANTIC_EXPLORATION Set to 0 to disable semantic frontier ranking and area memory (default: on).
  DIMOS_NX_AGENT_CONTEXT_MEMORY  Set to 1 for session-scoped context and named-scene task memory (default: off).
  DIMOS_NX_AGENT_TRACE           Context mode text diagnostics (default: 1, set 0 to disable).

Without verified calibration, visual movement is refused. User-accepted defaults
are not measured calibration. The 640x360 Go2 candidate is for preview only and has not been measured
on this robot. A 720p candidate is available, but current CPU testing does not
support continuous 720p use. The example calibration
in dimos/navigation/nx_visual_calibration.example.json is unverified and contains
no hardware measurements. These settings do not require an additional secret.

Offline projection preview from existing files (no robot connection):
  python scripts/demo_nx_visual_projection.py CALIB.json IMAGE.jpg CLOUD.npy ODOM_FROM_BASE.npy OUTPUT.png
The cloud is an odom-frame Nx3 array and the pose is the 4x4 odom-from-base
transform at the image timestamp. Add --candidate-preview for unverified calibration.
EOF
    exit 0
    ;;
  start|status|stop|logs) ;;
  *) echo "Usage: $0 [start|status|stop|logs]" >&2; exit 2 ;;
esac

[[ -r "${CONDA_SH}" ]] || { echo "Conda setup missing: ${CONDA_SH}" >&2; exit 1; }
[[ -f "${GOMP_LIBRARY}" ]] || { echo "OpenMP preload missing: ${GOMP_LIBRARY}" >&2; exit 1; }
set +u
source "${CONDA_SH}"
conda activate "${DIMOS_VENV}"
set -u
cd "${DIMOS_WORKTREE}"
unset PYTHONPATH ROS_DOMAIN_ID
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="${DIMOS_NX_DDS_URI:-file:///home/unitree/cyclonedds_ws/cyclonedds.xml}"
export LD_PRELOAD="${GOMP_LIBRARY}" CI=1
export LCM_DEFAULT_URL="udpm://239.255.76.67:7791?ttl=0"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DIMOS_NX_LIDAR_TOPIC=/dimos/registered_scan DIMOS_NX_ODOM_TOPIC=/dimos/odom
export DIMOS_NX_WORLD_FRAME_ID="${DIMOS_NX_WORLD_FRAME_ID:-odom}"
export DIMOS_NX_COLOR_IMAGE_TOPIC=/dimos/color_image
export DIMOS_NX_WEB_COMPRESSED_CAMERA="${DIMOS_NX_WEB_COMPRESSED_CAMERA:-1}"
export DIMOS_NX_MAP_PUBLISH_INTERVAL="${DIMOS_NX_MAP_PUBLISH_INTERVAL:-0.5}"
export DIMOS_NX_WEB_MAP_INTERVAL="${DIMOS_NX_WEB_MAP_INTERVAL:-0.5}"
if [[ "${DIMOS_NX_WEB_COMPRESSED_CAMERA}" == "1" ]]; then
  export DIMOS_NX_WEB_CAMERA_INTERVAL="${DIMOS_NX_WEB_CAMERA_INTERVAL:-0}"
else
  export DIMOS_NX_WEB_CAMERA_INTERVAL="${DIMOS_NX_WEB_CAMERA_INTERVAL:-0.16}"
fi
export DIMOS_NX_WEB_CAMERA_WIDTH="${DIMOS_NX_WEB_CAMERA_WIDTH:-1280}" DIMOS_NX_WEB_CAMERA_HEIGHT="${DIMOS_NX_WEB_CAMERA_HEIGHT:-720}"
if [[ -z "${DIMOS_NX_VISUAL_CALIBRATION:-}" && -f "${HOME}/.config/dimos/go2-camera-user-defaults.json" ]]; then
  DIMOS_NX_VISUAL_CALIBRATION="${HOME}/.config/dimos/go2-camera-user-defaults.json"
fi
export DIMOS_NX_VISUAL_CALIBRATION="${DIMOS_NX_VISUAL_CALIBRATION:-${DIMOS_WORKTREE}/dimos/navigation/nx_visual_calibration.go2_official_candidate.json}"
export DIMOS_NX_CMD_VEL_TOPIC="${DIMOS_NX_CMD_VEL_TOPIC:-/dimos/cmd_vel}"
export DIMOS_CLIP_MODEL_PATH="${DIMOS_CLIP_MODEL_PATH:-${DIMOS_WORKTREE}/data/models_clip/model.onnx}"
export DIMOS_NX_VOXEL_SIZE="${DIMOS_NX_VOXEL_SIZE:-0.1}"
export DIMOS_NX_COSTMAP_ALGO="${DIMOS_NX_COSTMAP_ALGO:-height_cost}"
export DIMOS_NX_COSTMAP_MARK_FREE_RADIUS="${DIMOS_NX_COSTMAP_MARK_FREE_RADIUS:-0.25}"
export DIMOS_NX_PLANNER_LINEAR_SPEED="${DIMOS_NX_PLANNER_LINEAR_SPEED:-0.5}"
export DIMOS_NX_PLANNER_ANGULAR_SPEED="${DIMOS_NX_PLANNER_ANGULAR_SPEED:-1.2}"

if [[ "${ACTION}" == start ]]; then
  scene_paths="$("${CLI}" -m dimos.mapping.nx_scenes)" || { echo "场景加载准备失败" >&2; exit 1; }
  if [[ -n "${scene_paths}" ]]; then
    export DIMOS_NX_SCENE_MAP="${scene_paths%%$'\n'*}"
    export DIMOS_NX_SCENE_MEMORY="${scene_paths#*$'\n'}"
  fi
  [[ -f "${DIMOS_CLIP_MODEL_PATH}" ]] || { echo "CLIP model missing: ${DIMOS_CLIP_MODEL_PATH}" >&2; exit 1; }
  [[ -f "${DIMOS_WORKTREE}/dimos/web/command-center-extension/dist-standalone/index.html" ]] || { echo "Command Center build missing." >&2; exit 1; }
  [[ -r "${QWEN_ENV_FILE}" ]] || { echo "Qwen env file missing: ${QWEN_ENV_FILE}" >&2; exit 1; }
  set -a
  source "${QWEN_ENV_FILE}"
  if [[ -r "${GATE_ENV_FILE}" ]]; then
    source "${GATE_ENV_FILE}"
  fi
  set +a
  unset DIMOS_NX_TRACE_RUN
  if [[ "${DIMOS_NX_AGENT_CONTEXT_MEMORY:-0}" == 1 && "${DIMOS_NX_AGENT_TRACE:-1}" == 1 ]]; then
    DIMOS_NX_TRACE_RUN="$(date +%Y%m%d-%H%M%S)-$$"
    export DIMOS_NX_TRACE_RUN
    echo "Agent trace: ${HOME}/.local/state/dimos/agent-traces/${DIMOS_NX_TRACE_RUN}.jsonl"
  fi
  export OPENAI_API_KEY="${QWEN_API_KEY:-${OPENAI_API_KEY:-}}"
  export OPENAI_BASE_URL="${QWEN_BASE_URL:-${QWEN_API_BASE_URL:-${OPENAI_BASE_URL:-}}}"
  [[ -n "${OPENAI_API_KEY}" && -n "${OPENAI_BASE_URL}" ]] || { echo "Qwen env must define an API key and base URL." >&2; exit 1; }
fi
case "${ACTION}" in
  start) exec "${CLI}" -m dimos.robot.cli.dimos --viewer none run unitree-go2-nx-closed-loop --daemon ;;
  status) exec "${CLI}" -m dimos.robot.cli.dimos status ;;
  stop) exec "${CLI}" -m dimos.robot.cli.dimos stop ;;
  logs) exec "${CLI}" -m dimos.robot.cli.dimos log -f ;;
esac
