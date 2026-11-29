CSS = r"""
:root { --demo-ink:#1c3046; --demo-muted:#687b90; --demo-line:#e4eaf0; }
body { margin:0; background:#f3f6fa; }
.gradio-container { max-width:1440px !important; margin:auto !important; padding:16px 24px !important; font-family:Inter,"PingFang SC","Microsoft YaHei",sans-serif !important; }
footer { display:none !important; }
#app-header { align-items:center; flex-wrap:nowrap; margin-bottom:12px; }
.brand { display:flex; align-items:center; gap:12px; }
.brand-mark { background:#204c73; color:white; padding:10px 12px; border-radius:12px; font-size:17px; font-weight:700; }
.brand h1 { margin:0; color:var(--demo-ink); font-size:22px; font-weight:700; }
.brand p { margin:3px 0 0; color:var(--demo-muted); font-size:12px; }
#new-chat { flex:none; min-width:124px !important; border-radius:10px; }
#workspace { flex-wrap:nowrap; align-items:stretch; gap:18px; }
#chat-column { min-width:0 !important; background:white; border:1px solid var(--demo-line); border-radius:16px; padding:14px; }
#conversation { border:none !important; border-radius:12px; background:#fff !important; }
#conversation .message { font-size:15px; line-height:1.75; }
#conversation .message p { line-height:1.75; }
#status { min-height:24px; padding:0 6px; color:var(--demo-muted); font-size:13px; }
#status p { margin:0; font-size:13px; }
#composer { align-items:center; gap:10px; flex-wrap:nowrap; }
#input-box { min-width:0 !important; }
#input-box textarea { font-size:15px; border-radius:10px; }
#send-button { min-width:80px !important; flex:none; border-radius:10px; }
#feedback-row { align-items:center; gap:8px; padding-top:10px; border-top:1px solid var(--demo-line); }
#feedback-row button { min-width:72px !important; }
#feedback-result p { font-size:12px; margin:0; }
#dev-column { min-width:340px !important; max-width:430px; }
#dev-panel { border:1px solid var(--demo-line); border-radius:16px; background:#fff; }
#dev-panel > .label-wrap { padding:14px; }
#dev-content { max-height:calc(100dvh - 180px); overflow:auto; padding:2px; }
.dev-empty { padding:24px 12px; line-height:1.8; color:var(--demo-muted); font-size:14px; }
.decision-meta { padding:8px 3px 14px; color:var(--demo-muted); font-size:12px; }
.module-card { border:1px solid var(--demo-line); border-radius:12px; margin-bottom:12px; padding:13px; background:#fff; font-size:13px; color:var(--demo-ink); }
.module-card header { display:flex; gap:8px; align-items:center; margin-bottom:10px; }
.module-card header small { margin-left:auto; color:var(--demo-muted); }
.module-num { color:#3976a5; background:#edf5fc; border-radius:6px; padding:3px 5px; font-size:11px; }
.module-card p { font-size:13px; line-height:1.65; margin:8px 0; overflow-wrap:anywhere; }
.tags { display:flex; gap:6px; flex-wrap:wrap; }
.tags span { font-size:11px; background:#eff4f8; border-radius:5px; padding:4px 7px; }
details { margin-top:9px; }
summary { cursor:pointer; color:#3c607e; font-size:12px; line-height:1.7; }
pre { white-space:pre-wrap; overflow-wrap:anywhere; background:#f6f8fb; border-radius:8px; padding:10px; font-size:12px; line-height:1.7; max-height:340px; overflow:auto; }
.muted { color:var(--demo-muted); font-size:12px; }
.trace-table { overflow:auto; }
.trace-table table { width:100%; border-collapse:collapse; font-size:12px; }
.trace-table td, .trace-table th { text-align:left; padding:8px; border-bottom:1px solid var(--demo-line); }
#example-row { gap:6px; }
#example-row button { font-size:12px; min-width:0 !important; border-radius:20px; }
#mock-banner { background:#fff6df; border:1px solid #f2dca3; border-radius:8px; padding:6px 12px; }
@media (min-width: 901px) { #chat-column { height:calc(100dvh - 125px); min-height:520px; overflow:auto; } #conversation { flex:1 1 auto !important; height:0 !important; min-height:200px; } #composer, #status, #feedback-row, #example-row { flex-shrink:0; } }
@media (max-width: 900px) { .gradio-container { padding:12px !important; } #workspace { flex-wrap:wrap; } #dev-column { max-width:none; min-width:0 !important; width:100%; } #conversation { height:52dvh !important; min-height:250px; } .brand h1 { font-size:18px; } #app-header { gap:8px; } }

.execution-summary { border:1px solid #dbe9f3; background:#f4f9fd; border-radius:12px; padding:12px; margin-bottom:14px; font-size:13px; }
.execution-summary ol { margin:9px 0 0; padding-left:22px; }
.execution-summary li { padding:4px 0; line-height:1.6; overflow-wrap:anywhere; }
.tree-widget { margin-top:10px; border:1px solid #dbe7dc; border-radius:10px; overflow:hidden; background:#f6faf7; }
.tree-toolbar { display:flex; align-items:center; justify-content:space-between; gap:6px; padding:8px; color:#536b5a; font-size:11px; }
.tree-toolbar button { cursor:pointer; color:#215a83; background:white; padding:5px 8px; border:1px solid #d3dee8; border-radius:6px; font-size:12px; }
.tree-preview { height:210px; cursor:zoom-in; }
.tree-widget:not(.tree-ready) .tree-preview { display:none; }
.tree-ready .tree-fallback { display:none; }
.tree-caption { margin:0 !important; padding:8px; border-top:1px solid #dbe7dc; font-size:10px !important; color:#6c7e70; }
.tree-overlay { position:fixed; inset:0; z-index:9999; display:flex; align-items:center; justify-content:center; background:rgba(16,32,48,.45); padding:3vh 3vw; font-family:Arial,"Microsoft YaHei",sans-serif; color:#243c50; }
.tree-overlay * { box-sizing:border-box; }
.tree-dialog { width:94vw; height:92dvh; max-width:1800px; display:flex; flex-direction:column; background:white; border-radius:16px; box-shadow:0 20px 80px #10203044; overflow:hidden; }
.tree-dialog-header { display:flex; justify-content:space-between; align-items:center; gap:12px; padding:16px 22px; border-bottom:1px solid #e2e9ef; }
.tree-dialog-header h2 { margin:0; font-size:21px; font-weight:700; }
.tree-dialog-header p { margin:4px 0 0; font-size:12px; color:#657b8b; }
.tree-dialog-toolbar { display:flex; flex-wrap:wrap; align-items:center; gap:8px; padding:10px 20px; }
.tree-action { cursor:pointer; border:1px solid #d2dde7; border-radius:7px; padding:7px 11px; background:white; font-size:13px; color:#2d526d; }
.tree-action:hover { background:#edf4fa; }
.tree-action:focus-visible, .tree-svg-node:focus-visible { outline:3px solid #2563eb; outline-offset:3px; }
.tree-zoom { width:42px; text-align:center; font-size:12px; color:#668; }
.tree-legend { display:flex; flex-wrap:wrap; gap:8px 18px; padding:0 20px 10px; font-size:12px; color:#536c5d; }
.tree-legend .available { color:#498137; }
.tree-legend .recommended { color:#2563eb; }
.tree-dialog-body { display:flex; flex:1; min-height:0; border-top:1px solid #dfe7e1; }
.tree-canvas { flex:1; min-width:0; min-height:200px; overflow:hidden; background-color:#f6faf7; background-image:radial-gradient(#cddacf 1px,transparent 1px); background-size:22px 22px; cursor:grab; touch-action:none; }
.tree-canvas.dragging { cursor:grabbing; }
.tree-canvas svg, .tree-preview svg { display:block; user-select:none; }
.tree-svg-node { cursor:pointer; }
.tree-svg-node:hover circle, .tree-svg-node:hover rect { filter:drop-shadow(0 2px 3px #1d3d5522); }
.tree-dimension-label { fill:#20394b; font-size:14px; font-weight:600; }
.tree-toggle { fill:#486576; font-size:18px; }
.tree-edge-label { fill:#415c4c; font-size:13px; }
.tree-case-label { fill:#274d2a; font-size:14px; font-weight:600; }
.tree-case-subtitle { fill:#496149; font-size:12px; }
.tree-case-meta { fill:#2e6290; font-size:11px; }
.tree-node-details { width:300px; flex-shrink:0; padding:18px; overflow:auto; background:white; border-left:1px solid #dfe7e1; }
.tree-node-details h3 { font-size:16px; margin:0 0 12px; overflow-wrap:anywhere; }
.tree-node-details h4 { font-size:13px; margin:15px 0 6px; }
.tree-node-details p, .tree-node-details li { font-size:13px; line-height:1.8; white-space:pre-wrap; overflow-wrap:anywhere; }
.tree-node-details ul { padding-left:20px; }
.tree-node-details pre { font-size:12px; white-space:pre-wrap; overflow-wrap:anywhere; }
.tree-case-detail { border:1px solid #dce5dc; border-radius:8px; padding:10px; margin:10px 0; }
.tree-case-detail summary { font-size:13px; color:#2b6084; cursor:pointer; line-height:1.6; overflow-wrap:anywhere; }
.tree-case-detail small { color:#627684; font-size:11px; }
.tree-dialog-footer { padding:9px 20px; color:#617666; background:#f6faf7; font-size:11px; border-top:1px solid #dfe7e1; }
@media (max-width:800px) { .tree-dialog { width:96vw; height:94dvh; } .tree-overlay { padding:2vh 2vw; } .tree-dialog-body { flex-direction:column; } .tree-canvas { flex:1; min-height:220px; } .tree-node-details { width:100%; max-height:28vh; border-left:0; border-top:1px solid #dfe7e1; padding:12px; } .tree-dialog-header { padding:12px; } .tree-dialog-toolbar { padding:8px; gap:5px; } .tree-legend { padding:0 10px 8px; font-size:10px; } }
"""
