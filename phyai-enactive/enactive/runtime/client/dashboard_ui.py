"""HTML/CSS/JS template for the live deployment operator dashboard."""

_PAGE = """<!doctype html><html lang=zh-CN><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Enactive 控制台</title>
<script type=importmap>{"imports":{"three":"/dashboard-assets/three.module.min.js","three/addons/controls/OrbitControls.js":"/dashboard-assets/OrbitControls.js"}}</script>
<style>
 :root{--bg:#050505;--surface:#0b0c0e;--surface-2:#111315;--line:#292d31;--line-strong:#555b62;
  --text:#f5f7f8;--muted:#8d949c;--blue:#68b5f4;--green:#55d887;--amber:#f0b849;--red:#ff5d5d}
 *{box-sizing:border-box}
 html{background:var(--bg)}
 body{margin:0;min-width:320px;background:var(--bg);color:var(--text);
  font-family:Arial,"Noto Sans SC","Microsoft YaHei",sans-serif;font-size:15px}
 button,textarea,select,input{font:inherit}
 .appHeader{min-height:68px;padding:12px 16px;display:flex;align-items:center;justify-content:space-between;gap:24px;
  border-bottom:1px solid var(--line-strong);background:#030303}
 .brandBlock{display:flex;align-items:baseline;gap:13px;min-width:0}
 .brandWord{font-size:24px;font-weight:800;color:#fff}.brandSub{font:11px ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--muted)}
 .headerStatus{display:flex;align-items:stretch;justify-content:flex-end;gap:0;min-width:0}
 .statusBlock{min-width:126px;padding:0 15px;border-left:1px solid var(--line)}
 .serverBlock{max-width:330px}.statusLabel,.fieldLabel,.telemetryLabel,.contextLabel{
  display:block;margin-bottom:4px;color:var(--muted);font-size:11px;font-weight:700;text-transform:uppercase}
 .statusLine{display:flex;align-items:center;min-height:20px;font:12px ui-monospace,SFMono-Regular,Consolas,monospace}
 .serverAddress{display:block;max-width:290px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
  color:#c1c6cb;font:10px ui-monospace,SFMono-Regular,Consolas,monospace}
 .badge{display:inline-block;padding:2px 7px;border:1px solid var(--line-strong);border-radius:2px;color:#fff;
  font:700 11px ui-monospace,SFMono-Regular,Consolas,monospace;text-transform:uppercase}
 .dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:7px;background:#656b72;vertical-align:0}
 .dot.green{background:var(--green);box-shadow:0 0 8px rgba(85,216,135,.65)}
 .dot.yellow{background:var(--amber);box-shadow:0 0 8px rgba(240,184,73,.55)}
 .dot.red{background:var(--red);box-shadow:0 0 8px rgba(255,93,93,.6)}.dot.gray{background:#656b72}
 .wrap{--visual-pane-width:42%;display:grid;grid-template-columns:minmax(300px,var(--visual-pane-width)) 12px minmax(480px,1fr);
  gap:0;padding:10px;align-items:start}
 .visualPane{display:grid;grid-template-columns:minmax(0,1fr);gap:0;align-items:start;min-width:0}
 .cameraPane{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(250px,100%),1fr));gap:10px;align-items:start;
  min-width:0;overflow:hidden}
 .workspaceSplitter{position:relative;align-self:stretch;min-height:100%;cursor:col-resize;touch-action:none;outline:none}
 .workspaceSplitter::before{content:"";position:absolute;inset:0 auto 0 50%;width:2px;transform:translateX(-50%);background:#353a3f;
  transition:width .15s ease,background .15s ease,box-shadow .15s ease}
 .workspaceSplitter:hover::before,.workspaceSplitter:focus-visible::before,.workspaceSplitter[data-dragging=true]::before{
  width:4px;background:var(--blue);box-shadow:0 0 10px rgba(104,181,244,.55)}
body.resizingWorkspace{cursor:col-resize}
body.rltMode #highPolicyModule{display:none!important}
 #rlPanel [hidden]{display:none}
 .visualRowSplitter{position:relative;height:10px;cursor:row-resize;touch-action:none;outline:none}
 .visualRowSplitter::before{content:"";position:absolute;inset:50% 0 auto;width:100%;height:2px;transform:translateY(-50%);
  background:#353a3f;transition:height .15s ease,background .15s ease,box-shadow .15s ease}
 .visualRowSplitter:hover::before,.visualRowSplitter:focus-visible::before,.visualRowSplitter[data-dragging=true]::before{
  height:4px;background:var(--blue);box-shadow:0 0 10px rgba(104,181,244,.55)}
 body.resizingVisualRows{cursor:row-resize}
 .v{min-width:0;background:#000;border:1px solid var(--line);border-radius:2px;overflow:hidden}
 @keyframes collisionFlash{0%{border-color:var(--line);box-shadow:none}22%{border-color:var(--red);box-shadow:0 0 22px rgba(255,93,93,.72)}
  58%{border-color:#bd3f3f;box-shadow:0 0 11px rgba(255,93,93,.4)}100%{border-color:var(--line);box-shadow:none}}
 .v.collision-flash{animation:collisionFlash 1.3s ease-out 1}
 .vt{min-height:37px;padding:9px 11px;display:flex;align-items:center;gap:9px;background:var(--surface-2);
  border-bottom:1px solid var(--line);font-size:12px;font-weight:700;color:#e5e8eb;text-transform:uppercase}
 .moduleCode{color:var(--blue);font:10px ui-monospace,SFMono-Regular,Consolas,monospace}.view-count{margin-left:auto;color:var(--muted)}
 img{display:block;width:100%;height:auto}.raw-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;background:var(--line)}
 .raw-grid.single{grid-template-columns:1fr}.raw-view{position:relative;aspect-ratio:16/9;overflow:hidden;background:#020202}
 .raw-view[hidden]{display:none}.raw-view img{width:100%;height:100%;object-fit:contain}
 .view-label{position:absolute;left:7px;bottom:6px;padding:3px 6px;background:rgba(0,0,0,.78);border-left:2px solid #fff;
  color:#fff;font:10px ui-monospace,SFMono-Regular,Consolas,monospace;pointer-events:none}
 .p{min-width:0;padding:0 5px 0 10px;font-size:15px}
 .railSection{padding:15px 0;border-top:1px solid var(--line)}.railSection:first-child{padding-top:0;border-top:0}
 .sectionHead{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:12px}
 .sectionTitleWrap{display:flex;align-items:center;gap:8px;min-width:0}.sectionIndex{color:var(--blue);font:10px ui-monospace,SFMono-Regular,Consolas,monospace}
 h2{margin:0;color:#fff;font-size:14px;font-weight:800;text-transform:uppercase}.runState,.phaseValue{color:#fff;
  font:700 12px ui-monospace,SFMono-Regular,Consolas,monospace;text-align:right;overflow-wrap:anywhere}
 .k{color:var(--muted)}.val{color:#dce2e7;overflow-wrap:anywhere;font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
 .stop{color:var(--amber);font-weight:700}.fieldLabel{margin-bottom:7px}
 textarea{width:100%;min-height:74px;resize:vertical;padding:10px 11px;background:#08090a;color:#fff;border:1px solid var(--line-strong);
  border-radius:2px;line-height:1.45;outline:none}textarea:focus,select:focus{border-color:var(--blue);box-shadow:0 0 0 1px var(--blue)}
 .commandButtons{display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:6px;margin-top:7px}
 button{min-height:36px;margin:0;padding:8px 13px;border:1px solid var(--line-strong);border-radius:2px;background:#0c0e10;
  color:#fff;font-size:12px;font-weight:700;cursor:pointer;white-space:normal}button:hover{background:#1a1d20;border-color:#8a9198}
 button.primary{background:#f4f6f7;border-color:#f4f6f7;color:#050505}button.primary:hover{background:#cfd4d8;border-color:#cfd4d8}
 button:disabled{background:#151719;border-color:#272a2e;color:#62676d;cursor:not-allowed}
 select{min-width:0;height:36px;padding:6px 9px;background:#090a0b;color:#e8ebed;border:1px solid var(--line-strong);border-radius:2px;outline:none}
 .sceneRow{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:6px;margin-top:6px}.sceneRow select{width:100%}
 .resetButton{width:100%;margin-top:6px}.contextGrid{margin-top:14px;border-top:1px solid var(--line)}
 .contextRow{display:grid;grid-template-columns:118px minmax(0,1fr);gap:12px;padding:10px 0;border-bottom:1px solid #17191b;align-items:start}
 .contextLabel{margin:1px 0 0}.contextValue{min-width:0;color:#d8dde1;line-height:1.45;overflow-wrap:anywhere}
 .contextValue.statusGood{color:var(--green)}
 .contextValue,.telemetryValue,.serverAddress,.activityDetail,.policyTimeline,.agentLiveOutput{user-select:text}
 .budgetHead,.budgetMeta{display:flex;align-items:center;justify-content:space-between;gap:12px}.budgetValue{color:#fff;
  font:700 12px ui-monospace,SFMono-Regular,Consolas,monospace;font-variant-numeric:tabular-nums}
 .stepTrack{height:8px;margin:7px 0;background:#1d2023;border:1px solid #373b40;border-radius:0;overflow:hidden}
 .stepBar{width:0;height:100%;background:var(--green);transition:width .25s ease,background .25s ease}
 .stepBar.warn{background:var(--amber)}.stepBar.critical{background:var(--red)}
 .budgetMeta{color:var(--muted);font:11px ui-monospace,SFMono-Regular,Consolas,monospace}
 .highPolicyModule{position:relative;margin:12px 0;padding:14px;border:1px solid var(--line-strong);background:#08090a}
 .highPolicyModule::before{content:"";position:absolute;left:-1px;top:-1px;width:58px;height:2px;background:#7a8086}
 .highPolicyModule[data-state="active"]::before{background:var(--green)}.highPolicyModule[data-state="planning"]::before{background:var(--amber)}
 .highPolicyModule[data-state="off"]::before{background:#62676d}.highPolicyModule[data-state="error"]::before{background:var(--red)}
 .highPolicyStatus{min-width:0;display:inline-flex;align-items:center;justify-content:flex-end;gap:7px;color:#cbd1d6;
  font:700 12px ui-monospace,SFMono-Regular,Consolas,monospace;text-align:right;overflow-wrap:anywhere}
 .highPolicyEnabledDot{display:block;flex:0 0 auto;width:8px;height:8px;border-radius:50%;background:#62676d}
 .highPolicyStatus[data-active="on"] .highPolicyEnabledDot{background:var(--green);box-shadow:0 0 0 3px rgba(63,185,80,.14)}
 .highPolicyStatus[data-active="off"] .highPolicyEnabledDot,.highPolicyStatus[data-active="unknown"] .highPolicyEnabledDot{background:#62676d;box-shadow:none}
 @keyframes activityPulse{0%,100%{transform:scale(.86);opacity:.65;box-shadow:0 0 0 0 currentColor}50%{transform:scale(1);opacity:1;box-shadow:0 0 0 8px transparent}}
 .activityPanel{display:grid;grid-template-columns:28px minmax(0,1fr) auto;gap:12px;align-items:center;padding:13px 0;
  border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
 .activityLamp{display:block;width:16px;height:16px;margin-left:2px;border:2px solid currentColor;border-radius:50%;color:#687079;background:currentColor}
 .activityPanel[data-state="planning"] .activityLamp{color:var(--amber);animation:activityPulse 1.15s ease-in-out infinite}
 .activityPanel[data-state="tool"] .activityLamp{color:var(--blue);animation:activityPulse .8s ease-in-out infinite}
 .activityPanel[data-state="executing"] .activityLamp{color:var(--green);animation:activityPulse .9s ease-in-out infinite}
 .activityPanel[data-state="observing"] .activityLamp{color:#80c8ff;animation:activityPulse 1.2s ease-in-out infinite}
 .activityPanel[data-state="error"] .activityLamp{color:var(--red);animation:activityPulse .65s ease-in-out infinite}
 .activityPanel[data-state="done"] .activityLamp{color:var(--green)}
 .activityBody{min-width:0}.activityLabel{color:#fff;font-size:17px;font-weight:800;line-height:1.25}
 .activityDetail{margin-top:4px;color:#aeb5bc;font:12px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}
 .activityElapsed{align-self:start;color:#cbd1d6;font:700 12px ui-monospace,SFMono-Regular,Consolas,monospace;white-space:nowrap}
 .timelineHead{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 0 8px;
  border-top:1px solid var(--line);color:#fff;font-size:12px;font-weight:800}.timelineCount{color:var(--muted);font-weight:500}
 .policyTimeline{max-height:360px;margin:0;padding:0;overflow-y:auto;list-style:none;border-top:1px solid #1b1e21}
 .timelineEvent{display:grid;grid-template-columns:38px 72px minmax(0,1fr);gap:9px;align-items:start;padding:10px 0;
  border-bottom:1px solid #1b1e21}.timelineSeq{color:var(--blue);font:11px ui-monospace,SFMono-Regular,Consolas,monospace}
 .timelineKind{color:#b8bec4;font-size:11px;font-weight:700}.timelineMain{min-width:0}.timelineTitle{color:#f0f2f3;
  font:700 13px ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}.timelineMeta{margin-top:4px;color:var(--muted);font-size:12px;line-height:1.45;overflow-wrap:anywhere}
 .timelineEvent[data-status="running"] .timelineKind{color:var(--amber)}.timelineEvent[data-status="error"] .timelineKind{color:var(--red)}
 .timelineEvent[data-status="ok"] .timelineKind,.timelineEvent[data-status="selected"] .timelineKind{color:var(--green)}
 .timelineEmpty{padding:18px 0;color:var(--muted);font-size:12px}
 .agentLiveOutput{max-height:92px;margin-top:8px;padding:7px 9px;overflow:auto;border-left:2px solid var(--amber);background:#050607;
  color:#aeb5bc;font:10px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;letter-spacing:0;overflow-wrap:anywhere}
 .agentLiveOutput[hidden]{display:none}.agentLiveOutputLabel{display:block;margin-bottom:3px;color:var(--amber);font-size:10px;font-weight:700}
 .agentLiveOutputText{min-height:15px;white-space:pre-wrap}
 .telemetryGrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));border-top:1px solid var(--line);border-left:1px solid var(--line)}
 .telemetryItem{min-width:0;min-height:57px;padding:9px;border-right:1px solid var(--line);border-bottom:1px solid var(--line)}
 .telemetryItem.wide{grid-column:1/-1}.telemetryLabel{margin-bottom:5px}.telemetryValue{color:#dce1e5;line-height:1.45;
  font:12px ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}
 .inlineControl{display:flex;align-items:center;gap:7px}.inlineControl select{height:30px;padding:3px 7px}
 .sliderBlock{margin-top:12px}.sliderRow{display:grid;grid-template-columns:minmax(0,1fr) 72px;gap:9px;align-items:center;margin-top:6px}
 input[type=range]{width:100%;accent-color:#f4f6f7}.topdown{grid-column:1/-1;background:#070809;border:1px solid var(--line);border-radius:2px;overflow:hidden}
 .topdownHead{display:flex;justify-content:space-between;gap:18px;align-items:flex-start;padding:11px 13px;border-bottom:1px solid var(--line);background:var(--surface-2)}
 .topdownTitle{margin:0 0 5px;color:#fff;font-size:12px;text-transform:uppercase}.topdownInstruction{color:#d7dce0;overflow-wrap:anywhere}
 .topdownStats{display:flex;gap:18px;flex-wrap:wrap;justify-content:flex-end;color:var(--muted);font:10px ui-monospace,SFMono-Regular,Consolas,monospace}
 .topdownStats .val{margin-left:5px}.topdownCanvasWrap{position:relative;width:100%;height:clamp(300px,38vh,520px);background:#050607}
 #topdownCanvas{display:block;width:100%;height:100%}#topdownOverhead{display:block;width:100%;height:100%;object-fit:contain;background:#020202}
 #manipulationScene{position:absolute;inset:0;background:#090c0f;overflow:hidden;touch-action:none}
 #manipulationScene[hidden],#topdownOverhead[hidden],#topdownCanvas[hidden]{display:none}
 #manipulationCanvas{display:block;width:100%;height:100%}.topdownEmpty{position:absolute;inset:0;display:grid;place-items:center;color:#5e646a;pointer-events:none}
 .topdownEmpty[hidden]{display:none}
 .rtcAction{grid-column:1/-1;min-width:0;border:1px solid var(--line);background:#070809}
 .rtcAction[hidden]{display:none}.rtcActionHead{display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;
  padding:11px 13px;border-bottom:1px solid var(--line);background:var(--surface-2)}
 .rtcActionTitle{margin:0 0 6px;color:#fff;font-size:12px}.rtcActionStatus,.rtcActionNote{color:#aeb5bc;font-size:11px;line-height:1.6}
 .rtcActionLegend{display:flex;flex-wrap:wrap;gap:14px;color:var(--muted);font-size:11px}
 .rtcLegendItem{display:inline-flex;align-items:center;gap:6px}.rtcLegendLine{width:20px;height:2px;background:#68b5f4}
 .rtcLegendLine.current{background:#f0b849}.rtcLegendLine.prefix{background:#55d887}
 .rtcActionCanvasWrap{width:100%;max-height:620px;overflow:auto;background:#050607}
 #rtcActionCanvas{display:block;min-width:640px}
 @media(max-width:1240px) and (min-width:821px){.wrap{--visual-pane-width:36%;grid-template-columns:minmax(260px,var(--visual-pane-width)) 12px minmax(480px,1fr)}
  .cameraPane{grid-template-columns:1fr}.topdown{grid-column:1}}
 @media(max-width:820px){.appHeader{align-items:flex-start;flex-direction:column;gap:10px}.headerStatus{width:100%;justify-content:flex-start}
  .statusBlock:first-child{padding-left:0;border-left:0}.wrap{display:flex;flex-direction:column;gap:10px}.visualPane,.p{width:100%}.p{order:-1;padding:0}
  .workspaceSplitter,.visualRowSplitter{display:none}.visualPane{gap:10px}.cameraPane{height:auto!important}.topdownHead{flex-direction:column}
  .topdownStats{justify-content:flex-start}}
 @media(max-width:520px){.appHeader{padding:11px 10px}.brandBlock{align-items:flex-start;flex-direction:column;gap:2px}.brandWord{font-size:21px}
  .headerStatus{display:grid;grid-template-columns:minmax(0,1fr) 105px}.statusBlock{min-width:0;padding:0 9px}.serverAddress{max-width:210px}
  .wrap{padding:7px;gap:7px}.commandButtons{grid-template-columns:minmax(0,1fr) 58px 58px}.contextRow{grid-template-columns:1fr;gap:3px}
  .activityPanel{grid-template-columns:25px minmax(0,1fr) auto;gap:8px}.activityLabel{font-size:16px}.telemetryGrid{grid-template-columns:1fr 1fr}
  .timelineEvent{grid-template-columns:32px 62px minmax(0,1fr);gap:7px}
  .topdownCanvasWrap{height:320px}}
</style></head><body>
<header class=appHeader>
 <div class=brandBlock><span class=brandWord>ENACTIVE</span><span class=brandSub>控制 / 遥测</span></div>
 <div class=headerStatus>
  <div class="statusBlock serverBlock"><span class=statusLabel>服务器连接</span>
   <div class=statusLine><span id=serverDot class="dot gray"></span><span id=serverStatus>-</span></div>
   <span class=serverAddress id=serverUrl>-</span>
  </div>
  <div class=statusBlock><span class=statusLabel>运行后端</span><span class=badge id=backend>-</span></div>
 </div>
</header>
<div class=wrap>
 <div class=visualPane id=visualPane>
 <div class=cameraPane id=cameraPane>
 <div class=v id=rawVideoFrame>
  <div class=vt><span class=moduleCode>CAM-01</span><span>原始多视角</span><span class=view-count id=rawViewCount>前视</span></div>
  <div class="raw-grid single" id=rawGrid>
   <div class=raw-view data-raw-view=front><img alt="原始前视角"><span class=view-label>前视</span></div>
   <div class=raw-view data-raw-view=left hidden><img alt="原始左视角或左腕相机"><span class=view-label>左视 / 左腕</span></div>
   <div class=raw-view data-raw-view=right hidden><img alt="原始右视角或右腕相机"><span class=view-label>右视 / 右腕</span></div>
   <div class=raw-view data-raw-view=rear hidden><img alt="原始后视角"><span class=view-label>后视</span></div>
  </div>
 </div>
 <div class=v><div class=vt><span class=moduleCode>CAM-02</span><span>策略视角 / 轨迹</span></div><img id=overlayVideo alt="轨迹叠加第一视角"></div>
 </div>
 <div class=visualRowSplitter id=visualRowSplitter role=separator aria-label="按固定宽高比调整相机集合" aria-orientation=horizontal
  aria-valuemin=140 aria-valuemax=900 tabindex=0 title="拖动缩放相机集合，左右宽度会同步变化；双击恢复默认"></div>
 <section class=topdown aria-labelledby=topdownTitle>
  <div class=topdownHead>
   <div>
    <h3 class=topdownTitle id=topdownTitle><span class=moduleCode id=spatialModuleCode>NAV-01</span> <span id=spatialTitleText>地面轨迹 / 任务路径</span></h3>
    <div><span class=k>指令：</span> <span class=topdownInstruction id=topdownInstruction>等待指令</span></div>
   </div>
   <div class=topdownStats>
    <span><span id=spatialPointLabel>轨迹点</span> <span class=val id=topdownPointCount>0</span></span>
    <span><span id=spatialDistanceLabel>里程</span> <span class=val id=topdownDistance>0.00 m</span></span>
    <span><span id=spatialPoseLabel>相对位姿</span> <span class=val id=topdownPose>-</span></span>
   </div>
  </div>
  <div class=topdownCanvasWrap id=topdownCanvasWrap>
   <img id=topdownOverhead alt="UE 实时俯视场景与机器人轨迹" hidden>
   <canvas id=topdownCanvas aria-label="当前指令机器人移动轨迹俯视图"></canvas>
   <div id=manipulationScene aria-label="机械臂三维骨架和末端历史轨迹" hidden></div>
   <div class=topdownEmpty id=topdownEmpty>等待指令</div>
  </div>
 </section>
 </div>
 <div class=workspaceSplitter id=workspaceSplitter role=separator aria-label="按固定宽高比调整相机集合" aria-orientation=vertical
  aria-valuemin=0 aria-valuemax=100 aria-valuenow=42 tabindex=0 title="拖动缩放相机集合，上下高度会同步变化；双击恢复默认"></div>
 <aside class=p>
  <section class="railSection commandSection">
   <div class=sectionHead><div class=sectionTitleWrap><span class=sectionIndex>01</span><h2>任务指令</h2></div><span class=runState id=running>-</span></div>
   <label class=fieldLabel for=cmd>操作指令</label>
   <textarea id=cmd rows=3 placeholder="输入本轮任务指令"></textarea>
   <div id=robotEnablePanel hidden>
    <button class=resetButton id=robotEnableButton onclick="control('robot_enable')">机械臂使能</button>
    <div class=fieldLabel id=robotEnableStatus>先点击机械臂使能，再开始推理</div>
   </div>
   <div class=commandButtons>
    <button class=primary id=sendButton onclick="send()">发送并开始</button>
    <button id=pauseButton onclick="control('pause')">暂停</button>
    <button id=resumeButton onclick="control('resume')">继续</button>
   </div>
   <div id=rolloutControls hidden>
    <div class=fieldLabel>RECAP Rollout 采集</div>
    <div class=commandButtons>
     <button class=primary id=rolloutSuccessButton onclick="control('rollout_label:success')">成功</button>
     <button id=rolloutFailureButton onclick="control('rollout_label:failure')">失败</button>
    </div>
    <div class=contextRow><span class=contextLabel>采集状态</span><span class=contextValue id=rolloutCaptureStatus>-</span></div>
   </div>
   <div id=interventionControls hidden>
    <div class=fieldLabel>人工纠正（同一条采集）</div>
    <button id=interventionButton onclick="control(this.dataset.action)" disabled>人工接管</button>
    <div id=interventionStatus>等待开始</div>
   </div>
  <div class=sceneRow>
   <select id=sceneSelect aria-label="目标场景" onchange="sceneSelectionDirty=true" disabled>
    <option value="">暂无可选场景</option>
   </select>
   <button id=sceneSwitchBtn onclick="switchScene()" disabled>切换场景</button>
  </div>
   <div id=rlPanel style="display:none">
    <div class=commandButtons>
     <button class=primary id=rlStartButton onclick="rlControl('start')">开始 / 下一回合</button>
     <button id=rlActorButton onclick="rlControl('actor')" disabled>切入 Actor</button>
     <button id=rlHumanButton onclick="rlControl(this.dataset.action)" hidden disabled>接管并录制纠偏</button>
    </div>
    <div class=commandButtons id=rlInsertionControls style="display:none">
     <button id=rlInsertionStart onclick="rlControl('stage2_start')">进入 Stage 2</button>
     <button id=rlInsertionSuccess onclick="rlControl('stage2_success')">插入成功</button>
     <button id=rlInsertionFailure onclick="rlControl('stage2_failure')">插入失败</button>
     <button id=rlInsertionEnd onclick="rlControl('stage2_end')">结束插入并等待标注</button>
    </div>
    <div class=commandButtons>
     <button id=rlSuccessButton onclick="rlControl('success')">成功</button>
     <button id=rlFailureButton onclick="rlControl('failure')">失败</button>
     <button id=rlDiscardButton onclick="rlControl('discard')">丢弃回合</button>
     <button id=rlResetButton onclick="rlControl('episode_reset')">回到启动姿态</button>
     <button id=rlStopButton onclick="rlControl('stop')" style="color:var(--red)">停止</button>
    </div>
    <p id=rlResetHint>结束后判定成功或失败，可点击回到启动姿态，再开始下一回合。</p>
    <p id=rlControlError role=alert hidden></p>
    <div class=contextRow><span class=contextLabel>当前控制</span><span id=rlSource>VLA</span></div>
    <div class=contextRow><span class=contextLabel>回合状态</span><span id=rlPhase>等待开始</span></div>
    <div class=contextRow id=rlInsertionRow hidden><span class=contextLabel>插入区间</span><span id=rlInsertionStatus></span></div>
    <div class=contextRow id=rlWarmupRow hidden><span class=contextLabel>Actor 预热与同步</span><span id=rlWarmupStatus></span></div>
    <div class=contextRow id=rlRecordingRow hidden><span class=contextLabel>人工纠偏录制</span><span id=rlRecordingStatus></span></div>
    <div class=contextRow><span class=contextLabel>本回合步数</span><span id=rlSteps>0</span></div>
    <div class=contextRow><span class=contextLabel>训练进度</span><span id=rlUpdates>0</span></div>
    <div class=contextRow><span class=contextLabel id=rlLeftUnits>左臂 rad / 夹爪 mm</span><span id=rlLeftState>-</span></div>
    <div class=contextRow><span class=contextLabel id=rlRightUnits>右臂 rad / 夹爪 mm</span><span id=rlRightState>-</span></div>
    <p id=rlMessage></p>
   </div>
   <button class=resetButton id=episodeResetBtn onclick="control('episode_reset')" disabled>重置回合</button>
   <div class=contextGrid>
    <div class=contextRow><span class=contextLabel>用户指令</span><span class=contextValue id=curinstr>-</span></div>
    <div class=contextRow><span class=contextLabel>环境目标</span><span class=contextValue id=benchmarkInstruction>-</span></div>
    <div class=contextRow><span class=contextLabel>任务 / 轮次</span><span class=contextValue id=benchmarkTask>-</span></div>
    <div class=contextRow><span class=contextLabel>成功判定</span><span class=contextValue id=taskSuccess>-</span></div>
   </div>
  </section>

  <section class="railSection budgetSection">
   <div class=sectionHead><div class=sectionTitleWrap><span class=sectionIndex>02</span><h2>运行预算</h2></div></div>
   <div class=budgetHead><span class=telemetryLabel>环境步数</span><span class=budgetValue id=stepBudgetText>-</span></div>
   <div class=stepTrack id=stepProgress role=progressbar aria-label="环境步数进度" aria-valuemin=0 aria-valuenow=0><div class=stepBar id=stepProgressBar></div></div>
   <div class=budgetMeta><span id=stepRemaining>剩余预算 -</span><span id=callBudget>策略调用 -</span></div>
  </section>

  <section class="highPolicyModule" id=highPolicyModule data-state=unknown>
   <div class=sectionHead><div class=sectionTitleWrap><span class=sectionIndex>03</span><h2>高层策略 / 交接</h2></div>
    <div class=highPolicyStatus id=highPolicyStatus data-active=unknown>
     <span class=highPolicyEnabledDot id=highPolicyEnabledDot aria-hidden=true></span><span id=highPolicyStatusText>状态未知</span>
    </div>
   </div>
   <div class=activityPanel id=activityPanel data-state=idle>
    <span class=activityLamp id=activityLamp aria-hidden=true></span>
    <div class=activityBody>
     <div class=activityLabel id=executionPhase>等待指令</div>
     <div class=activityDetail id=executionDetail>-</div>
    </div>
    <span class=activityElapsed id=executionElapsed>-</span>
   </div>
   <div class=timelineHead><span>Agent 步骤记录</span><span class=timelineCount id=highPolicyEventCount>0 条</span></div>
   <ol class=policyTimeline id=highPolicyTimeline aria-live=polite>
    <li class=timelineEmpty>等待高层策略事件</li>
   </ol>
   <div class=agentLiveOutput id=agentLiveOutput hidden aria-live=polite>
    <span class=agentLiveOutputLabel id=agentLiveOutputLabel>LLM 临时输出</span>
    <div class=agentLiveOutputText id=agentLiveOutputText></div>
   </div>
  </section>

  <section class="railSection telemetrySection">
   <div class=sectionHead><div class=sectionTitleWrap><span class=sectionIndex>04</span><h2>系统遥测</h2></div></div>
   <div class=telemetryGrid>
    <div class=telemetryItem><span class=telemetryLabel>回合 / 调用</span><span class=telemetryValue><span id=ep>-</span> / <span id=call>-</span></span></div>
    <div class=telemetryItem><span class=telemetryLabel>服务端耗时</span><span class=telemetryValue id=latency>-</span></div>
    <div class="telemetryItem wide"><span class=telemetryLabel>回合 ID</span><span class=telemetryValue id=eid>-</span></div>
    <div class=telemetryItem><span class=telemetryLabel>场景</span><span class=telemetryValue id=scene>-</span></div>
    <div class=telemetryItem><span class=telemetryLabel>任务 / 槽位</span><span class=telemetryValue><span id=taskType>-</span> / <span id=slotIndex>-</span></span></div>
    <div class="telemetryItem wide"><span class=telemetryLabel>位姿 X / Y / 偏航角</span><span class=telemetryValue id=pose>-</span></div>
    <div class=telemetryItem><span class=telemetryLabel>相机俯仰角</span><span class="telemetryValue inlineControl"><select id=pitchSelect onchange="setCameraPitch()"><option value="0">0°</option><option value="15">15°</option><option value="30">30°</option></select></span></div>
    <div class=telemetryItem><span class=telemetryLabel>路点数</span><span class=telemetryValue id=nwp>-</span></div>
    <div class="telemetryItem wide"><span class=telemetryLabel>DAgger 执行</span><span class=telemetryValue id=daggerExecution>-</span></div>
    <div class="telemetryItem wide"><span class=telemetryLabel>状态</span><span class=telemetryValue id=message>-</span></div>
    <div class=telemetryItem><span class=telemetryLabel>停止状态</span><span class="telemetryValue stop" id=stop>-</span></div>
   </div>
   <div class=sliderBlock><span class=telemetryLabel>STOP 阈值</span><div class=sliderRow>
    <input id=stopThreshold type=range min="0.05" max="1.00" step="0.01" value="0.25" oninput="queueStopThreshold()"><span class=val id=stopThresholdVal>0.25 m</span>
   </div></div>
  </section>
 </aside>
 <section class=rtcAction id=rtcActionPanel aria-labelledby=rtcActionTitle hidden>
  <div class=rtcActionHead>
   <div><h3 class=rtcActionTitle id=rtcActionTitle><span class=moduleCode>RTC-01</span> 相邻完整 Chunk 预测</h3>
    <div class=rtcActionStatus id=rtcActionStatus></div>
    <div class=rtcActionNote>横轴：相对当前请求的模型步。预测与已提交安全前缀不代表实际发布命令或实测运动。</div></div>
   <div class=rtcActionLegend><span class=rtcLegendItem><span class=rtcLegendLine></span>上一轮完整预测</span>
    <span class=rtcLegendItem><span class="rtcLegendLine current"></span>当前完整预测</span>
    <span class=rtcLegendItem><span class="rtcLegendLine prefix"></span>已提交安全前缀</span></div>
  </div>
  <div class=rtcActionCanvasWrap id=rtcActionCanvasWrap>
   <canvas id=rtcActionCanvas aria-label="全部动作维度的相邻完整预测与已提交安全前缀，横轴为相对当前请求的模型步"></canvas>
  </div>
 </section>
</div>
<script>
const workspace=document.querySelector('.wrap');
const workspaceSplitter=document.getElementById('workspaceSplitter');
const cameraPane=document.getElementById('cameraPane');
const visualRowSplitter=document.getElementById('visualRowSplitter');
const cameraCollectionLayoutStorageKey='enactive.dashboard.cameraCollectionLayout';
let workspaceVisualShare=null;
let cameraPaneAspectRatio=null;
let cameraCollectionLayoutMode=null;
let workspaceDragging=false;
let cameraPaneDragging=false;
let cameraPaneDragStartY=0;
let cameraPaneDragStartHeight=0;
let latestTopdownState=null;
let latestRtcActionState=null;
function defaultWorkspaceVisualShare(){return matchMedia('(max-width:1240px)').matches ? .36 : .42;}
function currentCameraCollectionLayoutMode(){return matchMedia('(max-width:1240px)').matches?'stacked':'paired';}
function storedCameraCollectionLayout(){
 try{
  const value=JSON.parse(localStorage.getItem(cameraCollectionLayoutStorageKey)||'null');
  if(!value||value.mode!==currentCameraCollectionLayoutMode())return null;
  const visualShare=Number(value.visualShare);const aspectRatio=Number(value.aspectRatio);
  return Number.isFinite(visualShare)&&visualShare>0&&Number.isFinite(aspectRatio)&&aspectRatio>0
   ?{visualShare,aspectRatio,mode:value.mode}:null;
 }catch{return null;}
}
function workspaceDimensions(){
 const style=getComputedStyle(workspace);
 const horizontalPadding=(parseFloat(style.paddingLeft)||0)+(parseFloat(style.paddingRight)||0);
 const available=Math.max(1,workspace.clientWidth-horizontalPadding-workspaceSplitter.offsetWidth);
 return {available,minVisual:matchMedia('(max-width:1240px)').matches?260:300,minText:480};
}
function cameraPaneHeightBounds(){
 const minimum=140;
 const maximum=Math.max(minimum,Math.min(900,Math.round(innerHeight*.78)));
 return {minimum,maximum};
}
function ensureCameraPaneAspectRatio(){
 if(Number.isFinite(cameraPaneAspectRatio)&&cameraPaneAspectRatio>0)return cameraPaneAspectRatio;
 const rect=cameraPane.getBoundingClientRect();
 const fallback=currentCameraCollectionLayoutMode()==='paired'?1.9:.85;
 cameraPaneAspectRatio=rect.width>0&&rect.height>=100?rect.width/rect.height:fallback;
 cameraCollectionLayoutMode=currentCameraCollectionLayoutMode();
 return cameraPaneAspectRatio;
}
function persistCameraCollectionLayout(){
 if(!Number.isFinite(workspaceVisualShare)||!Number.isFinite(cameraPaneAspectRatio))return;
 try{localStorage.setItem(cameraCollectionLayoutStorageKey,JSON.stringify({
  visualShare:workspaceVisualShare,aspectRatio:cameraPaneAspectRatio,mode:cameraCollectionLayoutMode,
 }));}catch{}
}
function applyCameraCollectionShare(value,{persist=false,couple=true}={}){
 if(matchMedia('(max-width:820px)').matches)return;
 const dimensions=workspaceDimensions();
 let minShare=Math.min(.5,dimensions.minVisual/dimensions.available);
 let maxShare=Math.max(minShare,1-dimensions.minText/dimensions.available);
 if(couple){
  const ratio=ensureCameraPaneAspectRatio();
  const heightBounds=cameraPaneHeightBounds();
  const coupledMin=Math.max(minShare,heightBounds.minimum*ratio/dimensions.available);
  const coupledMax=Math.min(maxShare,heightBounds.maximum*ratio/dimensions.available);
  if(coupledMin<=coupledMax){minShare=coupledMin;maxShare=coupledMax;}
 }
 workspaceVisualShare=Math.min(maxShare,Math.max(minShare,Number(value)||defaultWorkspaceVisualShare()));
 const cameraWidth=workspaceVisualShare*dimensions.available;
 workspace.style.setProperty('--visual-pane-width',`${cameraWidth.toFixed(1)}px`);
 if(couple){
  const cameraHeight=cameraWidth/ensureCameraPaneAspectRatio();
  cameraPane.style.height=`${cameraHeight.toFixed(1)}px`;
  visualRowSplitter.setAttribute('aria-valuemin',String(Math.round(minShare*dimensions.available/cameraPaneAspectRatio)));
  visualRowSplitter.setAttribute('aria-valuemax',String(Math.round(maxShare*dimensions.available/cameraPaneAspectRatio)));
  visualRowSplitter.setAttribute('aria-valuenow',String(Math.round(cameraHeight)));
 }
 workspaceSplitter.setAttribute('aria-valuemin',String(Math.round(minShare*100)));
 workspaceSplitter.setAttribute('aria-valuemax',String(Math.round(maxShare*100)));
 workspaceSplitter.setAttribute('aria-valuenow',String(Math.round(workspaceVisualShare*100)));
 if(persist)persistCameraCollectionLayout();
 drawTopdown(latestTopdownState);
}
function applyCameraCollectionHeight(value,{persist=false}={}){
 const dimensions=workspaceDimensions();
 applyCameraCollectionShare(Number(value)*ensureCameraPaneAspectRatio()/dimensions.available,{persist});
}
function setCameraCollectionShareFromPointer(clientX){
 const rect=workspace.getBoundingClientRect();
 const style=getComputedStyle(workspace);
 const contentLeft=rect.left+(parseFloat(style.paddingLeft)||0);
 const dimensions=workspaceDimensions();
 applyCameraCollectionShare((clientX-contentLeft-workspaceSplitter.offsetWidth/2)/dimensions.available);
}
function resetCameraCollectionLayout(){
 try{
  localStorage.removeItem(cameraCollectionLayoutStorageKey);
 }catch{}
 cameraPaneAspectRatio=null;cameraCollectionLayoutMode=currentCameraCollectionLayoutMode();
 cameraPane.style.removeProperty('height');visualRowSplitter.removeAttribute('aria-valuenow');
 applyCameraCollectionShare(defaultWorkspaceVisualShare(),{couple:false});
}
workspaceSplitter.addEventListener('pointerdown',event=>{
 if(event.button!==0)return;
 ensureCameraPaneAspectRatio();
 workspaceDragging=true;workspaceSplitter.dataset.dragging='true';document.body.classList.add('resizingWorkspace');
 workspaceSplitter.setPointerCapture(event.pointerId);setCameraCollectionShareFromPointer(event.clientX);event.preventDefault();
});
workspaceSplitter.addEventListener('pointermove',event=>{if(workspaceDragging)setCameraCollectionShareFromPointer(event.clientX);});
function finishWorkspaceResize(event){
 if(!workspaceDragging)return;
 workspaceDragging=false;workspaceSplitter.dataset.dragging='false';document.body.classList.remove('resizingWorkspace');
 if(event?.pointerId!=null&&workspaceSplitter.hasPointerCapture(event.pointerId))workspaceSplitter.releasePointerCapture(event.pointerId);
 applyCameraCollectionShare(workspaceVisualShare,{persist:true});
}
workspaceSplitter.addEventListener('pointerup',finishWorkspaceResize);
workspaceSplitter.addEventListener('pointercancel',finishWorkspaceResize);
workspaceSplitter.addEventListener('lostpointercapture',finishWorkspaceResize);
workspaceSplitter.addEventListener('keydown',event=>{
 if(!['ArrowLeft','ArrowRight','Home'].includes(event.key))return;
 event.preventDefault();
 if(event.key==='Home'){resetCameraCollectionLayout();return;}
 ensureCameraPaneAspectRatio();
 applyCameraCollectionShare((workspaceVisualShare??defaultWorkspaceVisualShare())+(event.key==='ArrowRight'?.02:-.02),{persist:true});
});
workspaceSplitter.addEventListener('dblclick',resetCameraCollectionLayout);
const storedCameraCollection=storedCameraCollectionLayout();
if(storedCameraCollection){
 workspaceVisualShare=storedCameraCollection.visualShare;cameraPaneAspectRatio=storedCameraCollection.aspectRatio;
 cameraCollectionLayoutMode=storedCameraCollection.mode;applyCameraCollectionShare(workspaceVisualShare);
}else{
 cameraCollectionLayoutMode=currentCameraCollectionLayoutMode();
 applyCameraCollectionShare(defaultWorkspaceVisualShare(),{couple:false});
}
visualRowSplitter.addEventListener('pointerdown',event=>{
 if(event.button!==0)return;
 ensureCameraPaneAspectRatio();
 cameraPaneDragging=true;cameraPaneDragStartY=event.clientY;cameraPaneDragStartHeight=cameraPane.getBoundingClientRect().height;
 visualRowSplitter.dataset.dragging='true';document.body.classList.add('resizingVisualRows');
 visualRowSplitter.setPointerCapture(event.pointerId);event.preventDefault();
});
visualRowSplitter.addEventListener('pointermove',event=>{
 if(cameraPaneDragging)applyCameraCollectionHeight(cameraPaneDragStartHeight+event.clientY-cameraPaneDragStartY);
});
function finishVisualRowResize(event){
 if(!cameraPaneDragging)return;
 cameraPaneDragging=false;visualRowSplitter.dataset.dragging='false';document.body.classList.remove('resizingVisualRows');
 if(event?.pointerId!=null&&visualRowSplitter.hasPointerCapture(event.pointerId))visualRowSplitter.releasePointerCapture(event.pointerId);
 persistCameraCollectionLayout();
}
visualRowSplitter.addEventListener('pointerup',finishVisualRowResize);
visualRowSplitter.addEventListener('pointercancel',finishVisualRowResize);
visualRowSplitter.addEventListener('lostpointercapture',finishVisualRowResize);
visualRowSplitter.addEventListener('keydown',event=>{
 if(!['ArrowUp','ArrowDown','Home'].includes(event.key))return;
 event.preventDefault();
 if(event.key==='Home'){resetCameraCollectionLayout();return;}
 ensureCameraPaneAspectRatio();
 const current=cameraPane.getBoundingClientRect().height;
 applyCameraCollectionHeight(current+(event.key==='ArrowDown'?20:-20),{persist:true});
});
visualRowSplitter.addEventListener('dblclick',resetCameraCollectionLayout);
addEventListener('blur',()=>{finishWorkspaceResize();finishVisualRowResize();});
addEventListener('resize',()=>{
 const nextMode=currentCameraCollectionLayoutMode();
 if(nextMode!==cameraCollectionLayoutMode){
  cameraPane.style.removeProperty('height');visualRowSplitter.removeAttribute('aria-valuenow');
  const storedLayout=storedCameraCollectionLayout();
  if(storedLayout){
   workspaceVisualShare=storedLayout.visualShare;cameraPaneAspectRatio=storedLayout.aspectRatio;
   cameraCollectionLayoutMode=storedLayout.mode;applyCameraCollectionShare(workspaceVisualShare);
  }else{
   workspaceVisualShare=defaultWorkspaceVisualShare();cameraPaneAspectRatio=null;cameraCollectionLayoutMode=nextMode;
   applyCameraCollectionShare(workspaceVisualShare,{couple:false});
  }
  return;
 }
 applyCameraCollectionShare(workspaceVisualShare??defaultWorkspaceVisualShare(),{couple:cameraPaneAspectRatio!==null});
});
async function send(){
 const t=document.getElementById('cmd').value.trim(); if(!t)return;
 await fetch('/instruction',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({instruction:t})});
}
let commandInstructionRevision=null;
function syncCommandInput(s){
 const input=document.getElementById('cmd');
 const revision=Number.isFinite(Number(s.instruction_revision))?Number(s.instruction_revision):0;
 if(commandInstructionRevision===null){
  input.value=String(s.instruction||'');commandInstructionRevision=revision;return;
 }
 if(revision!==commandInstructionRevision&&document.activeElement!==input){
  input.value=String(s.instruction||'');commandInstructionRevision=revision;
 }
}
let sceneSelectionDirty=false;
let sceneCatalogSignature='';
async function control(action,extra={}){
 if(action==='robot_enable')document.getElementById('robotEnableButton').disabled=true;
 if(action==='scene_reset'||action==='switch_scene'||action==='episode_reset'){
  document.getElementById('cmd').value='';
  document.getElementById('sceneSwitchBtn').disabled=true;
  document.getElementById('episodeResetBtn').disabled=true;
 }
 const response=await fetch('/control',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({action,...extra})});
 if(!response.ok){
  const result=await response.json().catch(()=>({}));
  throw new Error(result.error||`control failed: ${response.status}`);
 }
}
async function switchScene(){
 const select=document.getElementById('sceneSelect');
 const targetTaskId=select.value;
 if(!targetTaskId)return;
 sceneSelectionDirty=false;
 await control('switch_scene',{target_task_id:targetTaskId});
}
async function setCameraPitch(){
 const pitch=Number(document.getElementById('pitchSelect').value);
 await fetch('/control',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({action:'camera_pitch',camera_pitch_deg:pitch})});
}
let stopThresholdTimer=null;
let lastCollisionEventToken='';
function updateSceneOptions(s){
 const scenes=Array.isArray(s.available_scenes)?s.available_scenes:[];
 const signature=JSON.stringify(scenes.map(scene=>[scene.task_id,scene.scene_id,scene.scene_ref]));
 const select=document.getElementById('sceneSelect');
 if(signature!==sceneCatalogSignature){
  const previous=select.value;
  select.replaceChildren();
  for(const scene of scenes){
   const option=document.createElement('option');
   option.value=scene.task_id||'';
   option.textContent=scene.scene_ref
    ?`任务 ${scene.task_id} · ${scene.scene_ref}`
    :(scene.scene_id||scene.task_id||'-');
   select.appendChild(option);
  }
  if(!scenes.length){
   const option=document.createElement('option');
   option.value='';option.textContent='暂无可选场景';select.appendChild(option);
  }
  if([...select.options].some(option=>option.value===previous))select.value=previous;
  sceneCatalogSignature=signature;
 }
 if(!sceneSelectionDirty){
  const benchmarkTaskId=s.benchmark_task_id==null?'':String(s.benchmark_task_id);
  const current=benchmarkTaskId
   ?scenes.find(scene=>scene.task_id===benchmarkTaskId)
   :scenes.find(scene=>scene.task_id===s.episode_id||scene.scene_id===s.scene_id||scene.scene_ref===s.scene_id);
  if(current)select.value=current.task_id;
 }
 const busy=!!s.control_pending;
 const supported=!s.observer_mode&&!!s.scene_controls_supported&&scenes.length>0;
 select.disabled=!supported||busy;
 document.getElementById('sceneSwitchBtn').disabled=!supported||busy||!select.value;
 document.getElementById('episodeResetBtn').disabled=!!s.observer_mode||!s.episode_reset_supported||busy;
}
function updateRolloutControls(s){
 const rollout=String(s.dashboard_mode||'standard')==='rollout';
 const box=document.getElementById('rolloutControls');
 if(!box)return;
 box.hidden=!rollout;
 const captureStatus=String(s.rollout_capture_status||'idle');
 const awaiting=String(s.run_status||'')==='awaiting_label'||String(s.execution_phase||'')==='awaiting_label';
 const canLabel=rollout&&!s.observer_mode&&(!s.control_pending||(s.intervention_enabled&&s.intervention_active&&!["ENDING","ENDED"].includes(s.intervention_phase)))&&(captureStatus.startsWith('recording:')||awaiting);
 document.getElementById('rolloutSuccessButton').disabled=!canLabel;
 document.getElementById('rolloutFailureButton').disabled=!canLabel;
 const status=document.getElementById('rolloutCaptureStatus');
 if(status)status.textContent=captureStatus;
}
function updateInterventionControls(s){
 const box=document.getElementById('interventionControls');
 if(!box)return;
 box.hidden=!s.intervention_enabled;
 const phase=s.intervention_phase||'IDLE';
 const human=phase==='HUMAN';
 const button=document.getElementById('interventionButton');
 button.textContent=human?'恢复模型控制':'人工接管';
 button.dataset.action=human?'intervention:policy':'intervention:human';
 button.disabled=!!s.observer_mode||!s.intervention_active||!!s.control_pending||
   ['TO_HUMAN','TO_POLICY','ENDING','ENDED'].includes(phase)||(human&&!!s.intervention_budget_exhausted);
 const labels={POLICY:'模型控制中',TO_HUMAN:'切换到人工控制中',HUMAN:'人工接管中',
   TO_POLICY:'恢复模型控制中',SAFE_HOLD:'控制已锁定',ENDING:'正在结束',ENDED:'已结束',IDLE:'等待开始'};
 document.getElementById('interventionStatus').textContent=(labels[phase]||phase)+' '+(s.intervention_reason||'');
}
function updateObserverMode(s){
 const observer=!!s.observer_mode;
 const enableSupported=!observer&&!!s.robot_enable_supported;
 const waitingForEnable=enableSupported&&!s.robot_enabled;
 const busy=!!s.control_pending;
 document.getElementById('robotEnablePanel').hidden=!enableSupported;
 document.getElementById('robotEnableButton').disabled=observer||busy;
 document.getElementById('robotEnableButton').textContent=s.robot_enabled?'重新进入使能位姿':'机械臂使能';
 document.getElementById('robotEnableStatus').textContent=s.robot_enabled?'使能位姿已发送，可以开始推理':'先点击机械臂使能，再开始推理';
 document.getElementById('cmd').disabled=observer;
 document.getElementById('sendButton').disabled=observer||waitingForEnable||(enableSupported&&busy);
 document.getElementById('pauseButton').disabled=observer;
 document.getElementById('resumeButton').disabled=observer||waitingForEnable||(enableSupported&&busy);
 document.getElementById('stopThreshold').disabled=observer;
}
function updateRawViews(s){
 const available=new Set(Array.isArray(s.raw_view_names)&&s.raw_view_names.length?s.raw_view_names:['front']);
 const tiles=[...document.querySelectorAll('[data-raw-view]')];
 let visible=0;
 for(const tile of tiles){
  const show=available.has(tile.dataset.rawView);
  tile.hidden=!show;
  if(show)visible++;
 }
 document.getElementById('rawGrid').classList.toggle('single',visible<=1);
 document.getElementById('rawViewCount').textContent=visible>1?`${visible} 视角`:'前视';
}
let lastFrameBundleSeq=0;
let frameStreamId='';
const frameObjectUrls=new Map();
const frameElement=name=>name==='overlay'
 ?document.getElementById('overlayVideo')
 :(name==='overhead'?document.getElementById('topdownOverhead')
 :document.querySelector(`[data-raw-view="${name}"] img`));
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function frameBundleLoop(){
 while(true){
  try{
   const response=await fetch(`/frame_bundle?after=${encodeURIComponent(lastFrameBundleSeq)}&stream_id=${encodeURIComponent(frameStreamId)}`,{
    cache:'no-store',headers:{Accept:'application/octet-stream'}});
   if(response.status===204){await wait(100);continue;}
   if(!response.ok)throw new Error(`frame bundle failed: ${response.status}`);
   const bytes=await response.arrayBuffer();
   if(bytes.byteLength<4)throw new Error('truncated frame bundle');
   const headerLength=new DataView(bytes,0,4).getUint32(0,true);
   if(headerLength<=0||4+headerLength>bytes.byteLength)throw new Error('invalid frame bundle header');
   const header=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,4,headerLength)));
   const dataOffset=4+headerLength;
   const prepared=[];
   for(const frame of (Array.isArray(header.frames)?header.frames:[])){
    const element=frameElement(frame.name);
    const start=dataOffset+Number(frame.offset||0);
    const end=start+Number(frame.length||0);
    if(!element||start<dataOffset||end>bytes.byteLength||end<=start)continue;
    const url=URL.createObjectURL(new Blob([bytes.slice(start,end)],{type:frame.mime||'image/jpeg'}));
    const image=new Image();image.src=url;
    try{await image.decode();prepared.push({element,name:frame.name,url});}
    catch(error){URL.revokeObjectURL(url);throw error;}
   }
   const streamId=String(header.stream_id||'');
   if(streamId&&streamId!==frameStreamId){frameStreamId=streamId;lastFrameBundleSeq=0;}
   const sequence=Number(header.sequence||0);
   if(sequence<=lastFrameBundleSeq){for(const item of prepared)URL.revokeObjectURL(item.url);continue;}
   await new Promise(resolve=>requestAnimationFrame(()=>{
    const stale=[];
    for(const item of prepared){
     const previous=frameObjectUrls.get(item.name);
     if(previous)stale.push(previous);
     item.element.src=item.url;
     item.element.dataset.frameSeq=String(sequence);
     item.element.dataset.frameStreamId=frameStreamId;
     frameObjectUrls.set(item.name,item.url);
    }
    lastFrameBundleSeq=sequence;
    resolve();
    setTimeout(()=>stale.forEach(url=>URL.revokeObjectURL(url)),0);
   }));
  }catch(error){await wait(250);}
 }
}
function updateCollisionFlash(s){
 const event=s.execution_event||null;
 const collided=event?.type==='collision_blocked'||s.termination_reason==='collision';
 if(!collided){
  if(s.running)lastCollisionEventToken='';
  return;
 }
 const token=JSON.stringify([
  s.episode_id||'',s.call??-1,event?.collision_count??null,
  event?.source??'',event?.safe_pos_xyz_cm??null]);
 if(token===lastCollisionEventToken)return;
 lastCollisionEventToken=token;
 const frame=document.getElementById('rawVideoFrame');
 frame.classList.remove('collision-flash');
 void frame.offsetWidth;
 frame.classList.add('collision-flash');
 setTimeout(()=>frame.classList.remove('collision-flash'),1400);
}
function updateStopThresholdLabel(){
 const v=Number(document.getElementById('stopThreshold').value);
 document.getElementById('stopThresholdVal').textContent=`${v.toFixed(2)} m`;
}
async function setStopThreshold(){
 updateStopThresholdLabel();
 const v=Number(document.getElementById('stopThreshold').value);
 await fetch('/settings',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({stop_endpoint_threshold_m:v})});
}
function queueStopThreshold(){
 updateStopThresholdLabel();
 if(stopThresholdTimer) clearTimeout(stopThresholdTimer);
 stopThresholdTimer=setTimeout(setStopThreshold,180);
}
function drawTopdown(s){
 const canvas=document.getElementById('topdownCanvas');
 const wrap=document.getElementById('topdownCanvasWrap');
	const overhead=document.getElementById('topdownOverhead');
	const manipulation=document.getElementById('manipulationScene');
	const isManipulation=s?.online_policy_contract==='manipulation'
	 || ['libero','libero_pro','manipulation'].includes(String(s?.task_type||'').toLowerCase());
	window.enactiveLatestDashboardState=s;
	manipulation.hidden=!isManipulation;
	if(isManipulation){
	 overhead.hidden=true;canvas.hidden=true;
	 setText('spatialModuleCode','MAN-01');setText('spatialTitleText','三维骨架 / 末端历史');
	 setText('spatialPointLabel','历史点');setText('spatialDistanceLabel','末端里程');setText('spatialPoseLabel','末端位置');
	 const scene=s?.manipulation_scene||{};
	 const tracks=Array.isArray(scene.end_effector_history)?scene.end_effector_history:[];
	 const historyCount=tracks.reduce((count,track)=>count+(Array.isArray(track?.positions)?track.positions.length:0),0);
	 const primary=tracks[0]?.positions?.[tracks[0].positions.length-1];
	 document.getElementById('topdownInstruction').textContent=String(s?.instruction||'').trim()||'等待指令';
	 document.getElementById('topdownPointCount').textContent=String(historyCount);
	 document.getElementById('topdownDistance').textContent=`${Number(scene.end_effector_distance_m||0).toFixed(3)} m`;
	 document.getElementById('topdownPose').textContent=Array.isArray(primary)
	  ?`(${primary.slice(0,3).map(value=>Number(value).toFixed(3)).join(', ')})`:'-';
	 document.getElementById('topdownEmpty').hidden=!!scene.schema_version;
	 window.enactiveManipulationScene?.update(s);window.enactiveManipulationScene?.resize();
	 return;
	}
	setText('spatialModuleCode','NAV-01');setText('spatialTitleText','地面轨迹 / 任务路径');
	setText('spatialPointLabel','轨迹点');setText('spatialDistanceLabel','里程');setText('spatialPoseLabel','相对位姿');
	const hasLiveOverhead=Array.isArray(s?.raw_view_names)&&s.raw_view_names.includes('overhead');
	overhead.hidden=!hasLiveOverhead;
	canvas.hidden=hasLiveOverhead;
 const rect=wrap.getBoundingClientRect();
 const width=Math.max(1,Math.round(rect.width));
 const height=Math.max(1,Math.round(rect.height));
 const dpr=Math.min(window.devicePixelRatio||1,2);
 if(canvas.width!==Math.round(width*dpr)||canvas.height!==Math.round(height*dpr)){
  canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
 }
 const ctx=canvas.getContext('2d');
 ctx.setTransform(dpr,0,0,dpr,0,0);
 ctx.clearRect(0,0,width,height);
 ctx.fillStyle='#090c0f';ctx.fillRect(0,0,width,height);

 const instruction=String(s?.instruction||'').trim();
 const rawPath=Array.isArray(s?.topdown_path)?s.topdown_path:[];
 const path=rawPath.filter(point=>Array.isArray(point)&&point.length>=2&&Number.isFinite(+point[0])&&Number.isFinite(+point[1]))
  .map(point=>[+point[0],+point[1],Number.isFinite(+point[2])?+point[2]:0]);
 document.getElementById('topdownInstruction').textContent=instruction||'等待指令';
 document.getElementById('topdownPointCount').textContent=String(path.length);
 document.getElementById('topdownDistance').textContent=`${Number(s?.trajectory_distance_m||0).toFixed(2)} m`;
 const pose=Array.isArray(s?.pose)&&s.pose.length>=3?s.pose:null;
 document.getElementById('topdownPose').textContent=pose
  ?`(${(+pose[0]).toFixed(2)}, ${(+pose[1]).toFixed(2)}, ${(+pose[2]).toFixed(1)} deg)`:'-';
 const empty=document.getElementById('topdownEmpty');
	empty.hidden=hasLiveOverhead||(!!instruction&&path.length>0);
	if(hasLiveOverhead)return;
 if(!path.length)return;

 const start=path[0];
 const local=path.map(point=>[point[0]-start[0],point[1]-start[1],point[2]]);
 const currentPose=pose&&Number.isFinite(+pose[0])&&Number.isFinite(+pose[1])
  ?[+pose[0]-start[0],+pose[1]-start[1],Number.isFinite(+pose[2])?+pose[2]:local[local.length-1][2]]
  :local[local.length-1];
 const all=[...local,currentPose];
 let minX=all[0][0],maxX=all[0][0],minY=all[0][1],maxY=all[0][1];
 for(const point of all){
  minX=Math.min(minX,point[0]);maxX=Math.max(maxX,point[0]);
  minY=Math.min(minY,point[1]);maxY=Math.max(maxY,point[1]);
 }
 const paddingPx=42;
 const availableWidth=Math.max(1,width-2*paddingPx);
 const availableHeight=Math.max(1,height-2*paddingPx);
 const spanX=Math.max(4,maxX-minX+1.4);
 const spanY=Math.max(4,maxY-minY+1.4);
 const scale=Math.min(availableWidth/spanX,availableHeight/spanY);
 const centerX=(minX+maxX)/2;
 const centerY=(minY+maxY)/2;
 const toCanvas=point=>[
  width/2+(point[0]-centerX)*scale,
  height/2-(point[1]-centerY)*scale,
 ];

 const visibleMinX=centerX-availableWidth/(2*scale);
 const visibleMaxX=centerX+availableWidth/(2*scale);
 const visibleMinY=centerY-availableHeight/(2*scale);
 const visibleMaxY=centerY+availableHeight/(2*scale);
 ctx.lineWidth=1;ctx.font='12px -apple-system, "Microsoft YaHei", sans-serif';
 for(let x=Math.ceil(visibleMinX);x<=Math.floor(visibleMaxX);x++){
  const [px]=toCanvas([x,0]);
  ctx.strokeStyle=x===0?'#3b4652':'#1c242c';
  ctx.beginPath();ctx.moveTo(px,paddingPx);ctx.lineTo(px,height-paddingPx);ctx.stroke();
 }
 for(let y=Math.ceil(visibleMinY);y<=Math.floor(visibleMaxY);y++){
  const [,py]=toCanvas([0,y]);
  ctx.strokeStyle=y===0?'#3b4652':'#1c242c';
  ctx.beginPath();ctx.moveTo(paddingPx,py);ctx.lineTo(width-paddingPx,py);ctx.stroke();
 }
 ctx.fillStyle='#66717d';
 ctx.fillText('+X',width-paddingPx+8,toCanvas([visibleMaxX,0])[1]+4);
 ctx.fillText('+Y',toCanvas([0,visibleMaxY])[0]+7,paddingPx-10);
 ctx.fillText('1 m',paddingPx+8,height-paddingPx-10);

 ctx.lineCap='round';ctx.lineJoin='round';
 if(local.length>1){
  ctx.beginPath();
  local.forEach((point,index)=>{
   const [px,py]=toCanvas(point);
   if(index===0)ctx.moveTo(px,py);else ctx.lineTo(px,py);
  });
  ctx.strokeStyle='rgba(63,185,80,.20)';ctx.lineWidth=8;ctx.stroke();
  ctx.strokeStyle='#3fb950';ctx.lineWidth=3;ctx.stroke();
 }
 const [startX,startY]=toCanvas([0,0]);
 ctx.fillStyle='#f0f6fc';ctx.beginPath();ctx.arc(startX,startY,5,0,Math.PI*2);ctx.fill();
 ctx.strokeStyle='#3fb950';ctx.lineWidth=2;ctx.beginPath();ctx.arc(startX,startY,9,0,Math.PI*2);ctx.stroke();

 const [robotX,robotY]=toCanvas(currentPose);
 ctx.save();ctx.translate(robotX,robotY);ctx.rotate(-currentPose[2]*Math.PI/180);
 ctx.beginPath();ctx.moveTo(13,0);ctx.lineTo(-8,-8);ctx.lineTo(-4,0);ctx.lineTo(-8,8);ctx.closePath();
 ctx.fillStyle='#58a6ff';ctx.fill();ctx.strokeStyle='#dbeafe';ctx.lineWidth=1.5;ctx.stroke();ctx.restore();
}
new ResizeObserver(()=>drawTopdown(latestTopdownState)).observe(document.getElementById('topdownCanvasWrap'));
function rtcChunkMatrix(value){
 if(!Array.isArray(value)||!value.length)return [];
 const width=Array.isArray(value[0])?value[0].length:0;
 if(!width||value.some(row=>!Array.isArray(row)||row.length!==width
  ||row.some(item=>typeof item!=='number'||!Number.isFinite(item))))return [];
 return value;
}
function rtcPlotData(payload){
 const record=payload?.current;
 if(record?.action_chunking!=='rtc')return null;
 const current=rtcChunkMatrix(record.continuous_action);
 if(!current.length)return null;
 const width=current[0].length;const horizon=current.length;
 const validHorizon=(value,length)=>Number.isInteger(value)&&value>0&&value<=length?value:null;
 const execute=validHorizon(record.chunk_execute_horizon,horizon);
 let previous=rtcChunkMatrix(payload.previous?.continuous_action);
 const shift=validHorizon(payload.previous?.chunk_execute_horizon,previous.length);
 if(!previous.length||previous[0].length!==width||shift===null)previous=[];
 let prefix=rtcChunkMatrix(record.rtc_action_prefix);
 if(!prefix.length||prefix[0].length!==width||prefix.length>horizon)prefix=[];
 const prefixLength=prefix.length||(Array.isArray(record.rtc_action_prefix)&&!record.rtc_action_prefix.length
  ||record.rtc_prefix_length===0?0:null);
 const dimensions=Array.isArray(payload.dimensions)?payload.dimensions:[];
 return {record,current,previous,prefix,prefixLength,execute,shift:previous.length?shift:0,
  minStep:previous.length?-shift:0,
  maxStep:Math.max(horizon-1,previous.length?previous.length-1-shift:0,execute??0,prefix.length,1),
  dimensions:Array.from({length:width},(_,index)=>{
   const dimension=dimensions.find(item=>item?.index===index);
   return {name:String(dimension?.name||`action_${index}`),unit:String(dimension?.unit||'action units')};
  })};
}
function drawRtcActionChunks(s){
 const panel=document.getElementById('rtcActionPanel');const canvas=document.getElementById('rtcActionCanvas');
 const status=document.getElementById('rtcActionStatus');const data=rtcPlotData(s?.rtc_action_chunks);
 latestRtcActionState=data?s:null;panel.hidden=!data;
 if(!data){canvas.width=0;canvas.height=0;status.textContent='';return;}
 const {record,current,previous,prefix,prefixLength,execute,shift,minStep,maxStep,dimensions}=data;
 const numberText=value=>typeof value==='number'&&Number.isFinite(value)?String(Math.round(value)):'未知';
 const executionStatus={not_started:'未开始',completed:'已返回',failed:'失败',not_requested:'未请求'};
 status.textContent=`请求 ${numberText(record.call)} · H ${current.length} · ${dimensions.length} 维`
  +` · 请求执行窗口 ${execute??'未知'} · 已提交前缀 ${prefixLength??'未知'}`
  +` · 推理 ${numberText(record.rtc_inference_ms)} ms`
  +` · 测得 / 调度延迟 ${numberText(record.rtc_measured_delay_steps)} / ${numberText(record.rtc_scheduled_delay_steps)} 步`
  +` · 执行调用 ${executionStatus[record.action_execution_status]||'未知'}`
  +(previous.length?'':' · 无可对齐的上一轮预测');
 const wrap=document.getElementById('rtcActionCanvasWrap');
 const cssWidth=Math.max(640,Math.round(wrap.clientWidth));const rowHeight=68;const top=66;const bottom=36;
 const cssHeight=top+dimensions.length*rowHeight+bottom;const dpr=Math.min(window.devicePixelRatio||1,2);
 canvas.style.width=`${cssWidth}px`;canvas.style.height=`${cssHeight}px`;
 canvas.width=Math.round(cssWidth*dpr);canvas.height=Math.round(cssHeight*dpr);
 const ctx=canvas.getContext('2d');if(!ctx)return;
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#050607';ctx.fillRect(0,0,cssWidth,cssHeight);
 const left=180;const right=22;const plotBottom=cssHeight-bottom;
 const xAt=step=>left+(step-minStep)/(maxStep-minStep)*(cssWidth-left-right);
 ctx.font='11px sans-serif';ctx.textBaseline='middle';
 const gridStep=Math.max(1,Math.ceil((maxStep-minStep)/10));
 for(let step=Math.ceil(minStep/gridStep)*gridStep;step<=maxStep;step+=gridStep){
  const x=xAt(step);ctx.strokeStyle='#1c242c';ctx.lineWidth=1;
  ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,plotBottom);ctx.stroke();
  ctx.fillStyle='#8c969f';ctx.fillText(String(step),x-4,plotBottom+12);
 }
 ctx.fillStyle='#aeb5bc';ctx.fillText('相对当前请求的模型步',left,cssHeight-8);
 const marker=(step,label,color,y)=>{
  const x=xAt(step);ctx.strokeStyle=color;ctx.lineWidth=1;ctx.setLineDash([3,3]);
  ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,plotBottom);ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle=color;ctx.textAlign=x>cssWidth-170?'right':'left';
  ctx.fillText(`${label} (${step})`,x,y);ctx.textAlign='left';
 };
 marker(0,'当前请求','#cbd1d6',12);
 if(execute!==null)marker(execute,'请求执行窗口边界','#f0b849',28);
 if(prefix.length)marker(prefix.length,'已提交前缀边界','#55d887',44);
 const drawSeries=(matrix,dim,offset,color,yAt)=>{
  if(!matrix.length)return;ctx.strokeStyle=color;ctx.lineWidth=1.8;ctx.beginPath();
  matrix.forEach((row,index)=>{
   const x=xAt(index+offset);const y=yAt(row[dim]);if(!index)ctx.moveTo(x,y);else ctx.lineTo(x,y);
  });ctx.stroke();
  if(matrix.length===1){ctx.fillStyle=color;ctx.beginPath();ctx.arc(xAt(offset),yAt(matrix[0][dim]),2.5,0,Math.PI*2);ctx.fill();}
 };
 dimensions.forEach((dimension,dim)=>{
  const y0=top+dim*rowHeight;let minimum=Infinity;let maximum=-Infinity;
  for(const matrix of [previous,current,prefix])for(const row of matrix){minimum=Math.min(minimum,row[dim]);maximum=Math.max(maximum,row[dim]);}
  const padding=Math.max((maximum-minimum)*.08,Math.abs(minimum)*.01,1e-5);
  const yAt=value=>y0+8+(maximum+padding-value)/(maximum-minimum+2*padding)*(rowHeight-16);
  ctx.fillStyle='#dce1e5';ctx.font='11px sans-serif';ctx.fillText(dimension.name,8,y0+16,left-18);
  ctx.fillStyle='#8c969f';ctx.font='10px sans-serif';ctx.fillText(dimension.unit,8,y0+32,left-18);
  ctx.fillText(`${minimum.toPrecision(4)} .. ${maximum.toPrecision(4)}`,8,y0+48,left-18);
  ctx.strokeStyle='#1c242c';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(left,y0+rowHeight);ctx.lineTo(cssWidth-right,y0+rowHeight);ctx.stroke();
  drawSeries(previous,dim,-shift,'#68b5f4',yAt);drawSeries(current,dim,0,'#f0b849',yAt);
  drawSeries(prefix,dim,0,'#55d887',yAt);
 });
}
new ResizeObserver(()=>drawRtcActionChunks(latestRtcActionState)).observe(document.getElementById('rtcActionCanvasWrap'));
	document.getElementById('cmd').addEventListener('keydown',e=>{
	 if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});
	function finiteNumber(value){
	 if(value===null||value===undefined||value==='')return null;
	 const number=Number(value);return Number.isFinite(number)?number:null;
	}
	function hasTextSelectionWithin(element){
	 const selection=getSelection();
	 if(!selection||selection.isCollapsed||!selection.rangeCount)return false;
	 try{return selection.getRangeAt(0).intersectsNode(element);}catch{return false;}
	}
	function setText(id,value){
	 const element=document.getElementById(id);const text=String(value);
	 if(element.textContent!==text&&!hasTextSelectionWithin(element))element.textContent=text;
	}
	function localizeMessage(value){
	 const text=String(value||'').trim();
	 const messages={
	  'send a new instruction to start the next run':'发送新指令以开始下一轮',
	  'send an instruction first':'请先发送任务指令',
	  'scene control already running':'场景控制正在执行',
	  'camera pitch already running':'相机俯仰角调整正在执行',
	  'episode reset requested':'已请求重置回合',
	  'Cobot returned to the client startup pose':'机械臂已回到本次客户端启动时的初始位置',
	  'scene switch requested':'已请求切换场景',
	  'scene reset requested':'已请求重置场景',
	  'camera pitch requested':'已请求调整相机俯仰角',
	  'camera pitch updated':'相机俯仰角已更新',
	  'Collision detected; current movement stopped, continuing instruction':'检测到碰撞；当前移动已停止，继续执行指令',
	  'Collision detected; blocked component removed, continuing tangential motion and instruction':'检测到碰撞；已移除受阻分量，继续沿切向移动并执行指令',
	  'Collision detected; current action stopped':'检测到碰撞；当前动作已停止'
	 };
	 return messages[text]||text||'-';
	}
	let highPolicyTimelineSignature='';
	function compactTimelineValue(value){
	 if(value===null||value===undefined||value==='')return '';
	 const text=typeof value==='string'?value:JSON.stringify(value);
	 return text.length>360?`${text.slice(0,357)}...`:text;
	}
	function highPolicyEventsForState(s){
	 const currentEpisode=String(s.episode_id||'');
	 const eventEpisode=String(s.high_policy_event_episode_id||'');
	 let events=Array.isArray(s.high_policy_events)?s.high_policy_events.slice(-80):[];
	 if(currentEpisode&&eventEpisode&&currentEpisode!==eventEpisode)events=[];
	 return events;
	}
	function completedTimelineEvents(events){
	 const semanticEvents=events.filter(event=>Number.isInteger(event.semantic_step)&&event.semantic_step>0&&event.kind!=='planner');
	 const groups=new Map();
	 for(const event of semanticEvents){
	  const step=event.semantic_step;
	  if(!groups.has(step))groups.set(step,[]);
	  groups.get(step).push(event);
	 }
	 const completed=[];
	 for(const [step,group] of groups){
	  const reversed=group.slice().reverse();
	  const decision=reversed.find(event=>event.kind==='decision');
	  const toolCall=group.find(event=>event.kind==='tool_call');
	  const error=reversed.find(event=>event.kind==='error');
	  const primary=decision||toolCall||error||group[0];
	  const macroResult=reversed.find(event=>event.kind==='macro_result');
	  const executionResult=reversed.find(event=>event.kind==='execution_result');
	  const toolResult=reversed.find(event=>event.kind==='tool_result');
	  const status=String(primary.status||error?.status||group[group.length-1].status||'');
	  if(status==='running')continue;
	  const result=primary.result??macroResult?.result??executionResult?.result??toolResult?.result;
	  const resultDetail=error?.detail||macroResult?.detail||executionResult?.detail||toolResult?.detail||'';
	  completed.push({
	   ...primary,
	   sequence:step,
	   semantic_step:step,
	   status,
	   result,
	   resultDetail,
	   progress:primary.progress??macroResult?.progress,
	  });
	 }
	 return completed.slice(-40);
	}
	function semanticActionName(event){
	 if(event.name==='vla_act'){
	  const skill=String(event.arguments?.skill||'').trim();
	  return skill==='pick'?'VLA 抓取':(skill==='doubled'?'VLA 接触':'VLA 动作');
	 }
	 const labels={
	  read_text_file:'读取文本',write_text_file:'写入文本',list_dir:'查看目录',view_driver_state:'查看运行状态',view_camera_meta:'查看相机标定',
	  back_project:'像素反投影',segment:'目标分割',move_to:'移动末端',move_pose:'移动并调整姿态',rotate_wrist:'旋转手腕',
	  rotate_pitch:'调整俯仰',set_gripper:'控制夹爪',release:'释放物体',finish:'结束任务'
	 };
	 return labels[event.name]||String(event.name||'-');
	}
	function semanticArgumentsText(event){
	 const argumentsValue=event.arguments;
	 if(!argumentsValue||typeof argumentsValue!=='object')return compactTimelineValue(argumentsValue);
	 if(event.name==='vla_act'&&argumentsValue.prompt)return String(argumentsValue.prompt);
	 if(Array.isArray(argumentsValue.xyz)){
	  const parts=[`目标 [${argumentsValue.xyz.map(value=>Number(value).toFixed(3)).join(', ')}]`];
	  if(argumentsValue.target_pitch!=null)parts.push(`俯仰 ${Number(argumentsValue.target_pitch).toFixed(2)} rad`);
	  if(argumentsValue.target_yaw!=null)parts.push(`偏航 ${Number(argumentsValue.target_yaw).toFixed(2)} rad`);
	  return parts.join(' · ');
	 }
	 if(event.name==='back_project'&&argumentsValue.row!=null&&argumentsValue.col!=null)return `像素 (${argumentsValue.row}, ${argumentsValue.col})`;
	 if(event.name==='segment'&&argumentsValue.prompt)return `文本：${argumentsValue.prompt}`;
	 if(event.name==='segment'&&Array.isArray(argumentsValue.point))return `像素 (${argumentsValue.point.join(', ')})`;
	 return compactTimelineValue(argumentsValue);
	}
	function semanticResultText(event){
	 const result=event.result;
	 if(!result||typeof result!=='object')return compactTimelineValue(result);
	 if(result.error)return `失败：${result.error}`;
	 if(Array.isArray(result.xyz))return `世界坐标 [${result.xyz.map(value=>Number(value).toFixed(3)).join(', ')}]`;
	 if(Array.isArray(result.world_xyz))return `世界坐标 [${result.world_xyz.map(value=>Number(value).toFixed(3)).join(', ')}]`;
	 if(Array.isArray(result.center_xyz))return `区域中心 [${result.center_xyz.map(value=>Number(value).toFixed(3)).join(', ')}]`;
	 if(result.reason){
	  const reasons={environment_success:'环境判定成功',pick_heuristic:'抓取判定成功',max_chunks:'达到 chunk 上限',missing_vla_chunk_result:'缺少 VLA 执行结果'};
	  return `${result.success?'成功':'失败'}：${reasons[result.reason]||result.reason}`;
	 }
	 if(result.final_dist_m!=null){
	  const parts=[`位置误差 ${Number(result.final_dist_m).toFixed(3)} m`];
	  if(result.final_pitch_error!=null)parts.push(`俯仰误差 ${Number(result.final_pitch_error).toFixed(3)} rad`);
	  if(result.final_yaw_error!=null)parts.push(`偏航误差 ${Number(result.final_yaw_error).toFixed(3)} rad`);
	  if(result.converged===false)parts.push('未完全收敛');
	  return parts.join(' · ');
	 }
	 if(result.final_error!=null){
	  const axis=event.name==='rotate_pitch'?'俯仰':'偏航';
	  return `${axis}误差 ${Number(result.final_error).toFixed(3)} rad${result.converged===false?' · 未完全收敛':''}`;
	 }
	 return compactTimelineValue(result);
	}
	function renderHighPolicyEvents(s,events){
	 const signature=JSON.stringify(events);
	 if(signature===highPolicyTimelineSignature)return;
	 const completedEvents=completedTimelineEvents(events);
	 const timeline=document.getElementById('highPolicyTimeline');
	 if(hasTextSelectionWithin(timeline))return;
	 highPolicyTimelineSignature=signature;
	 const count=document.getElementById('highPolicyEventCount');
	 timeline.replaceChildren();
	 count.textContent=`${completedEvents.length} 条`;
	 if(!completedEvents.length){
	  const empty=document.createElement('li');
	  empty.className='timelineEmpty';
	  empty.textContent=s.high_policy_active===false?'高层策略未启用':(events.length?'当前步骤执行中':'暂无已完成步骤');
	  timeline.appendChild(empty);
	  return;
	 }
	 const kindLabels={
	  planner:'规划',tool_call:'工具调用',tool_result:'工具结果',decision:'动作决策',
	  execution_result:'执行结果',macro_result:'宏结果',error:'异常'
	 };
	 const statusLabels={
	  running:'进行中',ok:'完成',error:'错误',selected:'已选择',continuing:'续执行'
	 };
	 for(const event of completedEvents){
	  const row=document.createElement('li');
	  row.className='timelineEvent';row.dataset.status=String(event.status||'');
	  const seq=document.createElement('span');seq.className='timelineSeq';seq.textContent=`#${event.sequence??'-'}`;
	  const kind=document.createElement('span');kind.className='timelineKind';kind.textContent=kindLabels[event.kind]||String(event.kind||'事件');
	  const main=document.createElement('div');main.className='timelineMain';
	  const title=document.createElement('div');title.className='timelineTitle';title.textContent=semanticActionName(event);
	  const details=[];
	  if(event.round!=null)details.push(`第 ${event.round} 轮`);
	  if(event.status)details.push(statusLabels[event.status]||String(event.status));
	  if(event.progress?.current!=null&&event.progress?.total!=null)details.push(`进度 ${event.progress.current} / ${event.progress.total} chunk`);
	  if(event.detail)details.push(String(event.detail));
	  if(event.resultDetail)details.push(String(event.resultDetail));
	  const argumentsText=semanticArgumentsText(event);
	  const resultText=semanticResultText(event);
	  if(argumentsText)details.push(argumentsText);
	  if(resultText)details.push(resultText);
	  main.appendChild(title);
	  if(details.length){
	   const meta=document.createElement('div');meta.className='timelineMeta';meta.textContent=details.join(' · ');main.appendChild(meta);
	  }
	  row.append(seq,kind,main);timeline.appendChild(row);
	 }
	 timeline.scrollTop=timeline.scrollHeight;
	 }
	let highPolicyLiveOutputSignature='';
	function renderHighPolicyLiveOutput(s,phase){
	 const panel=document.getElementById('agentLiveOutput');
	 const output=document.getElementById('agentLiveOutputText');
	 const label=document.getElementById('agentLiveOutputLabel');
	 const currentEpisode=String(s.episode_id||'');
	 const eventEpisode=String(s.high_policy_event_episode_id||'');
	 const sameEpisode=!currentEpisode||!eventEpisode||currentEpisode===eventEpisode;
	 const active=phase==='policy_request'&&sameEpisode&&s.high_policy_live_output_active===true;
	 const text=active?String(s.high_policy_live_output||''):'';
	 const round=active?finiteNumber(s.high_policy_live_output_round):null;
	 const signature=JSON.stringify([active,text,round]);
	 if(signature===highPolicyLiveOutputSignature)return;
	 if(hasTextSelectionWithin(panel))return;
	 highPolicyLiveOutputSignature=signature;
	 if(!active){
	  panel.hidden=true;
	  output.textContent='';
	  return;
	 }
	 label.textContent=round==null?'LLM 临时输出':`LLM 临时输出 · 第 ${Math.round(round)} 轮`;
	 output.textContent=text||'等待模型可见输出...';
	 panel.hidden=false;
	 panel.scrollTop=0;
	}
	function activityStateFor(s,phase,events){
	 const latest=events.length?events[events.length-1]:null;
	 const detail=localizeMessage(s.execution_phase_detail);
	 const hpAction=String(s.high_policy_action||'').trim();
	 const liveRound=finiteNumber(s.high_policy_live_output_round);
	 if(phase==='control')return {state:'tool',label:'场景控制中',detail};
	 if(phase==='error'||s.run_status==='server_error'){
	  const planningTimeout=String(s.message||'').includes('High Policy 规划超时');
	  return {state:'error',label:planningTimeout?'High Policy 规划超时':'执行异常',detail};
	 }
	 if(phase==='policy_request'){
	  if(latest?.kind==='planner_retry'){
	   const retryDetail=String(latest.detail||'Codex 响应流瞬时中断');
	   return latest.status==='running'
	    ?{state:'planning',label:'Codex 重试中',detail:retryDetail}
	    :{state:'planning',label:'Agent 继续规划',detail:retryDetail};
	  }
	  if(latest?.kind==='tool_call'&&latest?.status==='running'){
	   const argumentsText=compactTimelineValue(latest.arguments);
	   return {state:'tool',label:'工具执行中',detail:`${semanticActionName(latest)}${argumentsText?` · ${argumentsText}`:''}`};
	  }
	  if(latest?.kind==='tool_call'||latest?.kind==='tool_result'){
	   return {state:'planning',label:'Agent 继续规划',detail:`${semanticActionName(latest)} 已完成，等待下一次工具调用`};
	  }
	  const planningDetail=liveRound==null?'等待策略响应':`正在生成第 ${Math.round(liveRound)} 轮工具调用`;
	  return {state:'planning',label:s.high_policy_active===true?'Agent 规划中':'策略推理中',detail:planningDetail};
	 }
	 if(phase==='analytic_primitive'){
	  const argumentsText=compactTimelineValue(s.high_policy_arguments);
	  return {state:'tool',label:'工具执行中',detail:`${hpAction||detail}${argumentsText?` · ${argumentsText}`:''}`};
	 }
	 if(phase==='low_policy'){
	  const actionHorizon=finiteNumber(s.action_horizon);
	  const executeHorizon=finiteNumber(s.chunk_execute_horizon);
	  const parts=[s.low_policy_instruction||s.high_policy_instruction||hpAction||'VLA'];
	  const semanticStep=finiteNumber(s.high_policy_debug?.semantic_step);
	  const macroChunk=finiteNumber(s.high_policy_debug?.chunk_index);
	  const macroTotal=finiteNumber(s.high_policy_arguments?.max_chunks);
	  if(semanticStep!=null)parts.unshift(`步骤 #${Math.round(semanticStep)}`);
	  if(macroChunk!=null&&macroTotal!=null)parts.push(`宏进度 ${Math.round(macroChunk)} / ${Math.round(macroTotal)}`);
	  if(actionHorizon)parts.push(`执行 ${executeHorizon??actionHorizon} / 预测 ${actionHorizon} 关节步`);
	  return {state:'executing',label:'VLA 执行中',detail:parts.join(' · ')};
	 }
	 if(phase==='observing')return {state:'observing',label:'环境观测中',detail:detail==='-'?'刷新视觉与执行结果':detail};
	 if(phase==='queued'||phase==='ready')return {state:'planning',label:phase==='queued'?'指令已排队':'准备执行',detail};
	 if(phase==='finished')return {state:'done',label:'任务已结束',detail};
	 if(phase==='paused')return {state:'idle',label:'已暂停',detail};
	 return {state:'idle',label:s.high_policy_active===false?'高层策略未启用':'等待指令',detail:'-'};
	}
	function renderActivityState(s,phase,events){
	 const activity=activityStateFor(s,phase,events);
	 const panel=document.getElementById('activityPanel');
	 panel.dataset.state=activity.state;
	 setText('executionPhase',activity.label);
	 setText('executionDetail',activity.detail||'-');
	 const timedPhase=['policy_request','low_policy','analytic_primitive','observing','control','queued'].includes(phase);
	 const started=timedPhase?finiteNumber(s.execution_phase_started_at):null;
	 const elapsed=started==null?null:Math.max(0,Date.now()/1000-started);
	 setText('executionElapsed',elapsed==null?'-':`${elapsed.toFixed(1)} s`);
	 const hpModule=document.getElementById('highPolicyModule');
	 hpModule.dataset.state=s.high_policy_active===false?'off':(activity.state==='error'?'error':(['planning','tool'].includes(activity.state)?'planning':'active'));
	}
	function updatePolicyState(s){
	 const phase=s.execution_phase||(s.finished?'finished':(s.running?'ready':'paused'));
	 const events=highPolicyEventsForState(s);
	 renderActivityState(s,phase,events);

	 const step=Math.max(0,Math.round(finiteNumber(s.step_id)??0));
	 const maxSteps=finiteNumber(s.max_steps);
	 const progress=maxSteps&&maxSteps>0?Math.min(100,100*step/maxSteps):0;
	 const progressElement=document.getElementById('stepProgress');
	 const progressBar=document.getElementById('stepProgressBar');
	 setText('stepBudgetText',maxSteps?`${step} / ${Math.round(maxSteps)} (${progress.toFixed(0)}%)`:String(step));
	 setText('stepRemaining',maxSteps?`剩余 ${Math.max(0,Math.round(maxSteps)-step)} 步`:'剩余预算 -');
	 progressElement.setAttribute('aria-valuenow',String(step));
	 if(maxSteps)progressElement.setAttribute('aria-valuemax',String(Math.round(maxSteps)));else progressElement.removeAttribute('aria-valuemax');
	 progressBar.style.width=`${progress}%`;
	 progressBar.className='stepBar'+(progress>=90?' critical':(progress>=70?' warn':''));
	 const hpAction=String(s.high_policy_action||'').trim();
	 const maxCalls=finiteNumber(s.max_act_calls);
	 const call=finiteNumber(s.call);
	 const hasPolicyCall=step>0||!!hpAction||s.server_e2e_ms!=null||!['idle','ready','queued','paused'].includes(phase);
	 const callNumber=call==null?null:Math.round(call)+(hasPolicyCall?1:0);
	 setText('callBudget',callNumber==null?'策略调用 -':`策略调用 ${callNumber}${maxCalls?` / ${Math.round(maxCalls)}`:''}`);
	 setText('call',callNumber??'-');

	 renderHighPolicyEvents(s,events);
	 renderHighPolicyLiveOutput(s,phase);
	}
let rlEpisodeId=0,rlRunId;
async function rlControl(action){
 const episode=rlEpisodeId,run=rlRunId;
 const errorBox=document.getElementById('rlControlError');
 errorBox.hidden=true;
 try{
  const response=await fetch('/control',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({action,episode_id:episode,run_id:run,request_id:crypto.randomUUID()})});
  if(!response.ok){
   const result=await response.json();
   throw Error(result.error||`HTTP ${response.status}`);
  }
 }catch(error){
  if(episode!==rlEpisodeId||run!==rlRunId)return;
  errorBox.textContent=`操作未完成：${error.message}`;errorBox.hidden=false;
 }
}
function renderTrainingDetails(r){
 document.getElementById('rlInsertionRow').hidden=!r.phase_rtc_supported;
 if(r.phase_rtc_supported){
  const outcomes={success:'插入成功 · 已封存',failure:'插入失败 · 已封存'};
  let stage='尚未进入';
  if(r.stage2_outcome)stage=outcomes[r.stage2_outcome]||r.stage2_outcome;
  else if(r.phase_handoff_pending)stage='等待动作边界';
  else if(r.stage2_active)stage=r.running?'插入中':'插入已停止';
  else if(r.stage2_segment_id)stage='插入已结束';
  const rtc={off:'RTC 关闭',training_prefix:'Training RTC'};
  setText('rlInsertionStatus',[stage,rtc[r.effective_rtc_mode]||r.effective_rtc_mode].filter(Boolean).join(' · '));
 }
 const actor=r.actor_control;
 document.getElementById('rlWarmupRow').hidden=!actor;
 if(actor){
  const reasons={waiting_replay_seed:'等待回放预热',actor_not_eligible:'等待 Critic 更新',policy_unsynced:'等待策略同步',
   training_paused:'训练已暂停',episode_inactive:'回合未运行',ready:'学习与同步已就绪'};
  const reason=actor.gate?.reason,details=[reasons[reason]||reason];
  if(r.warmup_min_replay_records!=null)details.push(`回放 ${r.replay_size??'—'} / ${r.warmup_min_replay_records}`);
  if(actor.required_critic_updates!=null)details.push(`Critic ${actor.critic_updates??'—'} / ${actor.required_critic_updates}`);
  if(typeof actor.policy_synced==='boolean')details.push(actor.policy_synced?'策略已同步':'策略未同步');
  setText('rlWarmupStatus',details.filter(Boolean).join(' · '));
 }
 const recording=r.human_recording;
 document.getElementById('rlRecordingRow').hidden=!recording;
 if(recording){
  const states={ready:'就绪',recording:'录制中',saved_boundary:'已保存交接边界',failed:'录制失败',rejected:'片段未接纳'};
  setText('rlRecordingStatus',[states[recording.state]||recording.state,recording.error].filter(Boolean).join(' · '));
 }
}
function renderTraining(s){
 const r=s.rl_training;
 document.body.classList.toggle('rltMode',!!r);
 document.getElementById('rlPanel').style.display=r?'block':'none';
 if(!r) return;
 const episode=Number(r.episode_id||0);
 if(rlEpisodeId!==episode||rlRunId!==r.run_id)document.getElementById('rlControlError').hidden=true;
 rlEpisodeId=episode;rlRunId=r.run_id;
 for(const id of ['sendButton','pauseButton','resumeButton','episodeResetBtn','sceneSelect','sceneSwitchBtn']){
  document.getElementById(id).style.display='none';
 }
 document.getElementById('cmd').disabled=true;
 const phased=r.phase_rtc_supported===true;
 const pending=!!r.phase_handoff_pending;
 const insertion=!!r.stage2_active;
 const human=r.human_control===true;
 const handoff=!!r.control_pending;
 const supports=action=>!Array.isArray(r.control_actions)||r.control_actions.includes(action);
 const humanButton=document.getElementById('rlHumanButton');
 const canCorrect=Array.isArray(r.control_actions)&&r.control_actions.includes('takeover')&&r.control_actions.includes('resume');
 humanButton.hidden=!canCorrect;
 humanButton.dataset.action=human?'resume':'takeover';
 humanButton.textContent=human?(r.human_recording?.state==='failed'?'结束纠偏并接回策略':'保留纠偏并接回策略'):'接管并录制纠偏';
 humanButton.disabled=!canCorrect||!!s.observer_mode||!r.running||pending||handoff||(phased&&!insertion);
 const insertActions=document.getElementById('rlInsertionControls');
 insertActions.style.display=phased?'':'none';
 const phaseBlocked=!!s.observer_mode||!r.running||pending||human||handoff;
 document.getElementById('rlInsertionStart').disabled=phaseBlocked||!!r.stage2_segment_id;
 const canEnd=insertion&&!!r.insertion_can_end;
 for(const id of ['rlInsertionSuccess','rlInsertionFailure','rlInsertionEnd']){
  document.getElementById(id).disabled=phaseBlocked||!canEnd;
 }
 for(const [id,action] of [['rlSuccessButton','success'],['rlFailureButton','failure'],['rlDiscardButton','discard']]){
  document.getElementById(id).disabled=!supports(action)||!!s.observer_mode||!(r.running||r.awaiting_label)||pending||!!r.stage2_outcome
    ||(action!=='discard'&&(human||handoff));
 }
 const actorButton=document.getElementById('rlActorButton');
 actorButton.hidden=!supports('actor');
 actorButton.disabled=actorButton.hidden||!!s.observer_mode||!r.running||human||handoff||r.source==='actor'||!!r.actor_requested
    ||r.actor_control?.gate?.allowed===false||(phased&&(!insertion||pending));
 document.getElementById('rlStartButton').disabled=!supports('start')||!!s.observer_mode||r.phase!=='ready'||!!r.resetting;
 const reset=document.getElementById('rlResetButton');
 reset.hidden=!supports('episode_reset');
 reset.disabled=reset.hidden||!!s.observer_mode||r.phase!=='ready'||!!r.resetting;
 document.getElementById('rlResetHint').hidden=reset.hidden;
 document.getElementById('rlStopButton').disabled=!!s.observer_mode||!supports('stop');
 const actorSource=r.actor_control?.active===false?'Actor（已选择，未执行）':'Actor';
 setText('rlSource',human?'人工':r.source==='actor'?actorSource:r.effective_rtc_mode==='training_prefix'?'VLA · Training RTC':'VLA');
 const phases={initializing:'模型和连接准备中',ready:'等待开始',starting:'准备中',running:'执行中',human:'人工接管',awaiting_label:'等待人工判定',updating:'更新并保存',observe:'只观测',failed:'已停止：发生错误'};
 setText('rlPhase',handoff?'正在交接控制权':pending?'等待动作边界':r.resetting?'正在回到启动姿态':(phases[r.phase]||r.phase||'-'));
 renderTrainingDetails(r);
 setText('rlSteps',r.steps||0);
 setText('rlUpdates','Actor '+(r.actor_updates||0)+' / Critic '+(r.critic_updates||0)+' · Replay '+(r.replay_episodes||0)+' 回合 / '+(r.replay_size||0)+' 块 · 版本 '+(r.policy_version||0));
 const joints=r.proprio||[];
 if(joints.length===14){
  const radians=r.gripper_unit==='rad';
  setText('rlLeftUnits','左臂 rad / 夹爪 '+(radians?'rad':'mm'));
  setText('rlRightUnits','右臂 rad / 夹爪 '+(radians?'rad':'mm'));
  const describe=(offset)=>joints.slice(offset,offset+6).map(x=>Number(x).toFixed(2)).join(' · ')
    +' / '+(Number(joints[offset+6])*(radians?1:1000)).toFixed(radians?2:1);
  setText('rlLeftState',describe(0));setText('rlRightState',describe(7));
 }
 setText('rlMessage',(r.fixture?'离线模拟 · ':'')+(r.message||''));
}
	async function tick(){
	 try{const s=await (await fetch('/state')).json();
      renderTraining(s);
	  setText('backend',String(s.backend||'-').toUpperCase());setText('curinstr',s.instruction||'-');
  syncCommandInput(s);
  setText('serverUrl',s.server_url||'-');
  const dot=document.getElementById('serverDot');
  dot.className='dot '+(s.server_ok===true?'green':(s.server_ok===false?'red':'gray'));
	  const serverStatus=s.server_status||(s.server_ok===true?'connected':(s.server_ok===false?'disconnected':'unknown'));
	  setText('serverStatus',serverStatus==='connected'?'已连接':(serverStatus==='disconnected'?'已断开':(serverStatus==='unknown'?'状态未知':serverStatus)));
	  const hpActive=s.high_policy_active;
	  document.getElementById('highPolicyStatus').dataset.active=hpActive===true?'on':(hpActive===false?'off':'unknown');
	  setText('highPolicyStatusText',hpActive===true
	    ?`${s.high_policy_mode||'已启用'}`
	    :(hpActive===false?'未启用':'状态未知'));
	  setText('benchmarkInstruction',s.benchmark_instruction||'-');
  setText('benchmarkTask',s.benchmark_task_id==null?'-':`${s.benchmark_task_id} / ${s.benchmark_trial_index??'-'}`);
	  setText('taskSuccess',s.task_success===true?'成功':(s.task_success===false?'未成功':'-'));
	  document.getElementById('taskSuccess').className='contextValue'+(s.task_success===true?' statusGood':'');
  setText('ep',(s.episode??'-'));setText('call',(s.call??'-'));
  setText('eid',s.episode_id||'-');setText('scene',s.scene_id||'-');
  setText('taskType',s.task_type||'-');setText('slotIndex',s.slot_index??s.slot??'-');
  setText('daggerExecution',s.dagger_execution_kind||'-');
  const runStatus=s.run_status||'';
	  const planningTimeout=runStatus==='server_error'&&String(s.message||'').includes('High Policy 规划超时');
  setText('running',planningTimeout?'规划超时（已暂停）':(runStatus==='server_error'?'服务器异常（已暂停）'
	    :(runStatus==='model_stop'?'模型 STOP（指令已完成）'
	    :(s.finished?'已结束':(s.running?'运行中':'已暂停')))));
	  setText('message',localizeMessage(s.message));
  updateObserverMode(s);updateRolloutControls(s);updateInterventionControls(s);
  updateSceneOptions(s);
	  updateRawViews(s);
	  updateCollisionFlash(s);
	  updatePolicyState(s);
  setText('latency',(s.server_e2e_ms??s.act_latency_ms)!=null?`${(+(s.server_e2e_ms??s.act_latency_ms)).toFixed(0)} ms`:'-');
  setText('pose',s.pose?`(${s.pose.map(x=>(+x).toFixed(2)).join(', ')})`:'-');
  if(s.camera_pitch_deg!=null){
    const sel=document.getElementById('pitchSelect');
    const pitchText=String(Math.round(+s.camera_pitch_deg));
    if(sel.value!==pitchText) sel.value=pitchText;
  }
  document.getElementById('pitchSelect').disabled=!!s.observer_mode||!s.camera_pitch_control_supported;
  if(s.stop_endpoint_threshold_m!=null){
    const slider=document.getElementById('stopThreshold');
    if(document.activeElement!==slider) slider.value=Number(s.stop_endpoint_threshold_m).toFixed(2);
    updateStopThresholdLabel();
  }
  setText('nwp',s.n_waypoints??'-');
  const modelStopped=runStatus==='model_stop'||s.termination_kind==='model_stop'||s.stop===true;
	  setText('stop',modelStopped?'是（模型 STOP；指令已完成）':'否');
  latestTopdownState=s;drawTopdown(s);drawRtcActionChunks(s);
 }catch(e){}
 setTimeout(tick,400);
}frameBundleLoop();tick();
</script><script type=module src=/dashboard-trajectory.js></script></body></html>"""
