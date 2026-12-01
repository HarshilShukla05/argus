export const style = `
:host { display: block; }
* { box-sizing: border-box; }
.demo {
  color: var(--fg); background: var(--bg); border: 1px solid var(--border);
  font: 13px/1.5 var(--font-mono, ui-monospace, monospace); padding: 16px;
  color-scheme: light dark;
}
p { margin: 0; }
.disclosure { color: var(--fg-dim); max-width: 72ch; margin-bottom: 14px; }
.controls, .inputs, .readout { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.controls { margin-bottom: 12px; }
.inputs { margin-bottom: 12px; }
button, select, .file-label {
  font: inherit; color: var(--fg); background: var(--bg-raised);
  border: 1px solid var(--border); border-radius: 4px; min-height: 34px; padding: 5px 9px;
}
button, select, .file-label { cursor: pointer; }
.file-label:focus-within, :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
button:disabled, select:disabled { color: var(--fg-muted); cursor: default; }
.action { border-color: var(--accent); }
.status { color: var(--fg-dim); min-height: 1.5em; }
.columns { display: grid; grid-template-columns: minmax(0, 1fr) minmax(235px, 31%); gap: 12px; }
.monitor { min-width: 0; }
.viewport { background: var(--bg-dim); border: 1px solid var(--border); }
.readout {
  align-content: center; justify-content: space-between; min-height: 43px;
  padding: 6px 10px; border-bottom: 1px solid var(--border);
}
.tier { font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; }
.clock, .details, .caption, .chart-summary { color: var(--fg-dim); }
.recent { padding: 6px 10px; color: var(--fg-dim); border-top: 1px solid var(--border); }
.reason { min-height: 42px; padding: 8px 10px; border-top: 1px solid var(--border); }
.view, .chart { display: block; width: 100%; height: auto; }
.view { aspect-ratio: 960 / 620; object-fit: contain; }
.chart { height: 80px; background: var(--bg-dim); }
.chart-summary { padding: 4px 8px; }
.chart-legend { display: flex; gap: 4px 10px; flex-wrap: wrap; list-style: none; margin: 0; padding: 4px 8px; }
.chart-legend li { border-left: 3px solid var(--pair-color); padding-left: 5px; }
.privacy { margin-bottom: 9px; }
aside { border: 1px solid var(--border); background: var(--bg-raised); min-width: 0; padding: 12px; }
h2 { font-size: inherit; margin: 0 0 8px; }
h2:not(:first-child) { margin-top: 14px; }
.pairs { max-height: 155px; overflow: auto; }
.pair-row { display: grid; grid-template-columns: 1fr 1fr auto; padding: 4px 3px; border-bottom: 1px solid var(--border); gap: 5px; }
.pair-row small { grid-column: 1 / -1; color: var(--fg-dim); }
.pair-row[data-focus=true] { color: var(--accent); }
dl { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 3px 8px; margin: 0; }
dt { overflow-wrap: anywhere; color: var(--fg-dim); }
dd { margin: 0; font-variant-numeric: tabular-nums; }
.catches-box { border: 1px solid var(--border); background: var(--bg-raised); padding: 12px; margin-top: 12px; }
.catches { list-style: none; margin: 8px 0 0; padding: 0; display: grid; gap: 8px; }
.catches li { display: grid; grid-template-columns: 192px minmax(0, 1fr); gap: 10px; align-items: start; border-top: 1px solid var(--border); padding-top: 8px; }
.catches canvas { width: 192px; height: auto; border: 1px solid var(--border); background: var(--bg-dim); }
.catches div { display: grid; gap: 2px; }
.catches small { color: var(--fg-dim); }
@media (max-width: 670px) { .catches li { grid-template-columns: 120px minmax(0, 1fr); } .catches canvas { width: 120px; } }
.foot { display: flex; flex-wrap: wrap; column-gap: 12px; row-gap: 6px; justify-content: space-between; margin-top: 12px; }
.foot label { color: var(--fg-dim); }
.visually-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
[hidden] { display: none !important; }
@media (max-width: 670px) {
  .columns { grid-template-columns: minmax(0, 1fr); }
  .demo { padding: 10px; }
}
`;
