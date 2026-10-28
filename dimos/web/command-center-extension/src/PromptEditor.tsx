import * as React from "react";

const PRESETS = {
  "室内场景观察": "请根据当前可见画面和已提供的地图/定位信息，观察【巡检区域】。整理可直接观察到的设备外观、可辨认标识、通道状态和需要人工复核的事项。只报告画面或数据中有依据的内容；无法看清或无法确认时请明确说明，不要推断电压、温度、带电状态或其他未提供的传感器数据。",
  "未来电力巡检": "请协助整理【巡检区域】的巡检观察：记录可见设备与可读标识、周边通行情况、遮挡或异常外观，并给出需要人工复核的问题。请区分直接观察与不确定判断；不得根据外观推断电压、温度、运行参数或带电状态。",
  "障碍与危险迹象": "请检查当前可见区域中的通道阻挡、地面杂物、积水、破损、烟雾、明火或其他可见危险迹象，逐项描述位置线索和画面依据。没有观察到也请说明。不要靠近或触碰可疑物体，不要推断设备内部状态、电压、温度或带电状态；请提示由现场人员确认。",
  "到已保存点（先确认）": "我想前往已保存地点【目标地点名称】。请先确认该名称是否存在于已提供的地点列表，并向我说明匹配结果；若无法确认，请询问我。此消息只用于核对目标和准备路线，未收到我后续明确确认前，不要调用导航或运动操作。",
} as const;

type PresetName = keyof typeof PRESETS;

interface Props {
  onUsePrompt: (prompt: string) => void;
}

export default function PromptEditor({ onUsePrompt }: Props): React.ReactElement {
  const [expanded, setExpanded] = React.useState(false);
  const [preset, setPreset] = React.useState<PresetName>("室内场景观察");
  const [prompt, setPrompt] = React.useState<string>(PRESETS["室内场景观察"]);

  return (
    <section className="prompt-editor" aria-label="Prompt Editor">
      <button type="button" className="prompt-editor-toggle" aria-expanded={expanded} onClick={() => setExpanded((value) => !value)}>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m14 5 5 5M4 20l4.5-1 10-10a2.1 2.1 0 0 0-3-3l-10 10L4 20Z" /></svg>
        <span>Prompt Editor</span><span className="prompt-editor-chevron" aria-hidden="true">{expanded ? "−" : "+"}</span>
      </button>
      {expanded && <div className="prompt-editor-content">
        <label htmlFor="prompt-preset">巡检预设</label>
        <select id="prompt-preset" value={preset} onChange={(event) => {
          const next = event.target.value as PresetName;
          setPreset(next);
          setPrompt(PRESETS[next]);
        }}>
          {Object.keys(PRESETS).map((name) => <option key={name} value={name}>{name}</option>)}
        </select>
        <label htmlFor="prompt-text">可编辑内容</label>
        <textarea id="prompt-text" value={prompt} onChange={(event) => setPrompt(event.target.value)} rows={7} maxLength={4000} />
        <button type="button" className="prompt-editor-use" onClick={() => onUsePrompt(prompt)} disabled={!prompt.trim()}>
          填入对话草稿并切换到对话
        </button>
        <small>只追加到现有草稿，不会发送消息或触发机器人动作。</small>
      </div>}
    </section>
  );
}
