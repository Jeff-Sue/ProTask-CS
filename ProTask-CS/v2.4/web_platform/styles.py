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
.knowledge-tree { padding-left:12px; }
.knowledge-tree ul { padding-left:18px; border-left:1px solid #d5e1ec; }
.knowledge-tree li { margin:8px 0; list-style:none; font-size:12px; }
.knowledge-tree small { display:block; color:var(--demo-muted); overflow-wrap:anywhere; }
.trace-table { overflow:auto; }
.trace-table table { width:100%; border-collapse:collapse; font-size:12px; }
.trace-table td, .trace-table th { text-align:left; padding:8px; border-bottom:1px solid var(--demo-line); }
#example-row { gap:6px; }
#example-row button { font-size:12px; min-width:0 !important; border-radius:20px; }
#mock-banner { background:#fff6df; border:1px solid #f2dca3; border-radius:8px; padding:6px 12px; }
@media (min-width: 901px) { #chat-column { height:calc(100dvh - 125px); min-height:520px; overflow:auto; } #conversation { flex:1 1 auto !important; height:0 !important; min-height:200px; } #composer, #status, #feedback-row, #example-row { flex-shrink:0; } }
@media (max-width: 900px) { .gradio-container { padding:12px !important; } #workspace { flex-wrap:wrap; } #dev-column { max-width:none; min-width:0 !important; width:100%; } #conversation { height:52dvh !important; min-height:250px; } .brand h1 { font-size:18px; } #app-header { gap:8px; } }
"""
