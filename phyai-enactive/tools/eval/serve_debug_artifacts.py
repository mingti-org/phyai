#!/usr/bin/env python3
"""Repair and serve completed Enactive episode artifacts in a read-only browser."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

from enactive.core.common.video_codec import probe_video, transcode_mp4_to_h264


PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Enactive Episode Browser</title>
  <style>
    :root { color-scheme: dark; font-family: Inter, system-ui, sans-serif; }
    * { box-sizing: border-box; }
    body { margin: 0; background: #0b0f17; color: #e8edf5; }
    header { position: sticky; top: 0; z-index: 2; padding: 18px 24px;
      background: rgba(11,15,23,.96); border-bottom: 1px solid #273142; }
    .top-row { display: flex; align-items: center; justify-content: space-between;
      gap: 16px; margin-bottom: 14px; }
    h1 { margin: 0; font-size: 20px; }
    .episode-nav { display: flex; align-items: center; gap: 9px; }
    .episode-nav button { padding: 8px 13px; border: 1px solid #475569;
      border-radius: 8px; background: #172033; color: #e2e8f0; cursor: pointer; }
    .episode-nav button:disabled { opacity: .35; cursor: default; }
    #episode-position { min-width: 105px; color: #94a3b8; font-size: 12px;
      text-align: center; }
    .filters { display: grid; grid-template-columns: 160px 160px 220px minmax(320px, 1fr); gap: 12px; }
    label { color: #94a3b8; font-size: 12px; }
    select { width: 100%; margin-top: 5px; padding: 9px 10px; color: #e8edf5;
      background: #131a26; border: 1px solid #334155; border-radius: 8px; }
    main { max-width: 1920px; margin: auto; padding: 24px; }
    .card { background: #111827; border: 1px solid #273142; border-radius: 12px;
      padding: 18px; margin-bottom: 18px; }
    .title { font-size: 18px; font-weight: 650; overflow-wrap: anywhere; }
    .section-label { margin-top: 14px; color: #64748b; font-size: 12px;
      text-transform: uppercase; letter-spacing: .08em; }
    .instruction { margin-top: 6px; color: #f1f5f9; font-size: 20px;
      font-weight: 600; line-height: 1.5; }
    .termination-reason { margin-top: 6px; padding: 14px 16px; border-radius: 8px;
      background: #172033; color: #e2e8f0; font-size: 22px; font-weight: 650; }
    .termination-reason.success { background: #064e3b; color: #a7f3d0; }
    .termination-reason.failure { background: #4c1d1d; color: #fecaca; }
    .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
    .badge { padding: 5px 9px; border-radius: 999px; background: #1e293b;
      color: #cbd5e1; font-size: 12px; }
    .success { background: #064e3b; color: #a7f3d0; }
    .failure { background: #4c1d1d; color: #fecaca; }
    .episode-overview { display: grid;
      grid-template-columns: minmax(0, 3fr) minmax(0, 5fr); gap: 18px; }
    .inference-grid { display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 2fr); gap: 18px; }
    .metrics { display: grid; grid-template-columns: repeat(6, minmax(120px, 1fr));
      gap: 10px; margin-top: 16px; }
    .metric { padding: 10px 12px; background: #0b1019; border-radius: 8px; }
    .metric-name { color: #64748b; font-size: 11px; }
    .metric-value { margin-top: 5px; color: #e2e8f0; font-size: 14px; }
    h2 { margin: 0 0 12px; font-size: 15px; color: #cbd5e1; }
    video, .trajectory { width: 100%; max-height: 760px; object-fit: contain;
      background: #05070b; border-radius: 8px; }
    .trajectory-grid { display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
    .trajectory-grid.single { grid-template-columns: minmax(0, 1fr); }
    .trajectory-box { display: grid; place-items: center; }
    .trajectory-box a { display: block; width: 100%; }
    .trajectory-box .trajectory { display: block; width: 100%; max-width: 100%;
      height: auto; max-height: 480px; margin: 0 auto; }
    .empty { min-height: 240px; display: grid; place-items: center; color: #64748b;
      background: #0b1019; border-radius: 8px; }
    .legend { display: flex; flex-wrap: wrap; gap: 9px 16px; margin: 0 0 12px;
      color: #cbd5e1; font-size: 13px; }
    .legend-item { display: inline-flex; align-items: center; gap: 7px; }
    .legend-line { width: 25px; height: 4px; border-radius: 2px; }
    .legend-dot { width: 12px; height: 12px; border-radius: 50%; }
    .legend-cross { font-size: 19px; font-weight: 800; line-height: 12px; }
    .attention-note { margin: 10px 0 14px; color: #94a3b8; font-size: 13px; }
    .attention-stat-summary { margin: 0 0 14px; padding: 10px 12px;
      border: 1px solid #273142; border-radius: 8px; background: #0b1019;
      color: #cbd5e1; font-size: 12px; line-height: 1.55; }
    .attention-stat-summary div + div { margin-top: 4px; }
    .attention-step-stats { margin-top: 10px; padding: 10px 12px;
      border-radius: 8px; background: #0b1019; color: #cbd5e1;
      font-size: 13px; line-height: 1.55; }
    .attention-step-stats div + div { margin-top: 3px; }
    .step-scrubber { position: sticky; z-index: 1; top: 136px;
      margin: 8px 0 22px; padding: 16px 18px; border: 1px solid #273142;
      border-radius: 10px; background: rgba(11,16,25,.97);
      box-shadow: 0 10px 24px rgba(0,0,0,.28); backdrop-filter: blur(8px); }
    .step-scrubber-status { display: grid; grid-template-columns: 1fr auto 1fr;
      align-items: center; gap: 12px 18px; margin-bottom: 12px;
      color: #e2e8f0; font-size: 14px; }
    .step-jump { display: inline-flex; align-items: center; gap: 8px; white-space: nowrap; }
    .step-jump input { width: 82px; padding: 7px 9px; border: 1px solid #475569;
      border-radius: 7px; background: #131a26; color: #f8fafc; font: inherit;
      text-align: center; }
    .step-jump input:focus { border-color: #38bdf8; outline: 2px solid rgba(56,189,248,.22); }
    .step-deviation { justify-self: end; color: #fbbf24; font-weight: 650; }
    .step-slider-controls { display: grid; grid-template-columns: auto minmax(0, 1fr) auto;
      align-items: center; gap: 12px; }
    .step-nav-button { width: 42px; height: 42px; padding: 0; border: 1px solid #475569;
      border-radius: 9px; background: #172033; color: #e2e8f0; font-size: 19px;
      cursor: pointer; }
    .step-nav-button:hover:not(:disabled) { border-color: #38bdf8; background: #1e293b; }
    .step-nav-button:disabled { opacity: .35; cursor: default; }
    .step-slider-shell { position: relative; height: 44px; }
    .step-slider-shell::before { content: ""; position: absolute; z-index: 1;
      left: 11px; right: 11px; top: 18px; height: 8px; border-radius: 999px;
      background: #263247; box-shadow: inset 0 0 0 1px #475569; }
    .step-slider { appearance: none; position: absolute; z-index: 4; inset: 0;
      width: 100%; height: 44px; margin: 0; background: transparent; cursor: ew-resize; }
    .step-slider::-webkit-slider-runnable-track { height: 8px; background: transparent; }
    .step-slider::-webkit-slider-thumb { appearance: none; width: 24px; height: 24px;
      margin-top: -8px; border: 3px solid #f8fafc; border-radius: 50%;
      background: #0891b2; box-shadow: 0 0 0 4px rgba(8,145,178,.28); }
    .step-slider::-moz-range-track { height: 8px; background: transparent; }
    .step-slider::-moz-range-thumb { width: 19px; height: 19px; border: 3px solid #f8fafc;
      border-radius: 50%; background: #0891b2; box-shadow: 0 0 0 4px rgba(8,145,178,.28); }
    .step-slider:focus-visible { outline: 2px solid #38bdf8; outline-offset: 2px;
      border-radius: 8px; }
    .step-markers { position: absolute; z-index: 2; inset: 22px 11px auto;
      height: 1px; pointer-events: none; }
    .step-marker { position: absolute; width: 6px; height: 6px; border-radius: 50%;
      transform: translate(-50%, -50%); pointer-events: none; }
    .step-marker.selected { width: 12px; height: 12px; border: 2px solid #fff;
      box-shadow: 0 0 0 2px #0e7490; }
    .step-scrubber-note { margin-top: 7px; color: #64748b; font-size: 12px; }
    .instruction-attention { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px;
      padding: 14px 16px; border-radius: 8px; background: #0b1019;
      color: #cbd5e1; font-size: 16px; line-height: 1.6; overflow-wrap: anywhere; }
    .instruction-attention-word { display: inline-block; max-width: 100%; padding: 3px 5px;
      border-radius: 5px; overflow-wrap: anywhere; transition: background-color .12s ease; }
    .attention-heatmap-box { display: grid; place-items: center; min-height: 150px; }
    .attention-heatmap-box a { display: block; width: min(100%, 1080px); }
    .attention-heatmap-box img { display: block; width: 100%; max-height: 240px;
      object-fit: contain; }
    .visual-inputs { margin-top: 16px; padding-top: 16px; border-top: 1px solid #273142; }
    .visual-input-group + .visual-input-group { margin-top: 16px; }
    .visual-input-label { margin-bottom: 8px; color: #94a3b8; font-size: 13px; }
    .history-input-grid, .current-input-grid { display: grid; gap: 8px; }
    .history-input-grid { grid-template-columns: repeat(9, minmax(0, 1fr)); }
    .current-input-grid { grid-template-columns: repeat(4, minmax(0, 240px));
      justify-content: center; }
    .visual-input-frame { position: relative; min-width: 0; margin: 0; }
    .visual-input-frame img { display: block; width: 100%; aspect-ratio: 16 / 9;
      object-fit: cover; border-radius: 6px; background: #05070b; }
    .visual-input-frame figcaption { position: absolute; left: 4px; bottom: 4px;
      padding: 2px 5px; border-radius: 4px; background: rgba(0,0,0,.72);
      color: #e2e8f0; font-size: 10px; }
    details { margin-top: 14px; }
    summary { cursor: pointer; color: #94a3b8; }
    pre { max-height: 600px; overflow: auto; padding: 14px; white-space: pre-wrap;
      background: #070b12; border-radius: 8px; color: #cbd5e1; }
    a { color: #7dd3fc; }
    @media (max-width: 850px) {
      .filters, .episode-overview, .inference-grid, .metrics, .trajectory-grid {
        grid-template-columns: 1fr; }
      .history-input-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .current-input-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .step-scrubber-status { grid-template-columns: 1fr; }
      .step-jump { justify-self: start; }
      .step-deviation { justify-self: start; }
      .step-scrubber { position: static; }
      header { position: static; }
    }
  </style>
</head>
<body>
  <header>
    <div class="top-row">
      <h1>Enactive Episode Browser</h1>
      <div class="episode-nav">
        <button id="previous-episode" type="button">← Previous</button>
        <span id="episode-position"></span>
        <button id="next-episode" type="button">Next →</button>
      </div>
    </div>
    <div class="filters">
      <label>Task<select id="task"></select></label>
      <label>Split<select id="split"></select></label>
      <label>Result<select id="result-type"></select></label>
      <label>Episode<select id="episode"></select></label>
    </div>
  </header>
  <main>
    <section class="card">
      <div class="title" id="episode-title"></div>
      <div class="badges" id="badges"></div>
      <div class="metrics" id="metrics"></div>
      <details><summary>Raw benchmark result</summary><pre id="result-json"></pre></details>
    </section>
    <section class="card">
      <div class="section-label">Task instruction</div>
      <div class="instruction" id="instruction"></div>
      <div class="section-label">Termination / error reason</div>
      <div class="termination-reason" id="termination-reason"></div>
    </section>
    <section class="episode-overview">
      <div class="card"><h2>Episode video</h2><div id="video-box"></div></div>
      <div class="card">
        <h2 id="trajectory-heading">Reference and executed trajectories</h2>
        <div class="legend">
            <span class="legend-item surface-legend" hidden><span class="legend-line" style="background:#e8ebee"></span>Support graph</span>
            <span class="legend-item surface-legend" hidden><span class="legend-line" style="background:#383c42"></span>Not traversable</span>
            <span class="legend-item"><span class="legend-line" style="background:#ee8f1c"></span>GT / reference path</span>
            <span class="legend-item"><span class="legend-line" style="background:#236fc4"></span>Executed path</span>
            <span class="legend-item surface-legend" hidden><span class="legend-line" style="background:#dc3545"></span>Outside support graph</span>
            <span class="legend-item"><span class="legend-dot" style="background:#2a9d4c"></span>Start</span>
            <span class="legend-item"><span class="legend-dot" style="background:#8544ab"></span>GT goal</span>
            <span class="legend-item"><span class="legend-cross" style="color:#d32f2f">×</span>Final position</span>
            <span class="legend-item"><span class="legend-cross" style="color:#181818">×</span>Collision</span>
        </div>
        <div class="trajectory-grid">
          <div id="reference-trajectory-panel">
            <h2>GT / reference</h2>
            <div class="trajectory-box" id="reference-trajectory-box"></div>
          </div>
          <div id="executed-trajectory-panel">
            <h2>Executed</h2>
            <div class="trajectory-box" id="executed-trajectory-box"></div>
          </div>
        </div>
      </div>
    </section>
    <section class="card">
      <h2>Inference snapshot</h2>
      <div class="step-scrubber">
        <div class="step-scrubber-status">
          <span id="selected-step-label">Step —</span>
          <label class="step-jump">Jump to step <input id="step-number" type="number" min="0" step="1" inputmode="numeric" aria-label="Jump to inference step"></label>
          <span class="step-deviation" id="step-deviation">GT path deviation —</span>
        </div>
        <div class="step-slider-controls">
          <button class="step-nav-button" id="previous-step" type="button" aria-label="Previous inference step">←</button>
          <div class="step-slider-shell">
            <input class="step-slider" id="snapshot-slider" type="range" min="0" max="0" step="1" value="0" aria-label="Inference step">
            <div class="step-markers" id="step-markers"></div>
          </div>
          <button class="step-nav-button" id="next-step" type="button" aria-label="Next inference step">→</button>
        </div>
        <div class="step-scrubber-note">Drag the large handle, use ←/→ for one step, or enter an exact step number. Dots continuously encode GT-path deviation within this episode; no failure threshold is applied.</div>
      </div>
      <div class="inference-grid">
        <div>
          <h2>Action-token attention over instruction words</h2>
          <div class="attention-note">Words stay in prompt order. Color intensity is normalized within the selected step; hover a word for its raw attention and share of instruction attention.</div>
          <div class="instruction-attention" id="instruction-attention"></div>
        </div>
        <div>
          <h2>Per-step generator attention</h2>
          <div class="attention-note">Attention shows routing/association for this replayed forward pass; it is not causal proof. All four current-view maps share one per-step pooled p5/p95 color scale. They cover current prompt-image tokens, not historical video_vit frames.</div>
          <div class="attention-stat-summary" id="left-right-global-summary">Left/right summary not available</div>
          <div class="attention-heatmap-box" id="attention-heatmap-box"></div>
          <div class="attention-step-stats">
            <div id="action-output-line">Model action · —</div>
            <div id="left-right-max-line">Left/right max · —</div>
            <div id="left-right-mean-line">Left/right mean · —</div>
          </div>
        </div>
      </div>
      <div class="visual-inputs">
        <h2>Visual inputs at this step · 9 history + 4 current views</h2>
        <div class="visual-input-group">
          <div class="visual-input-label">History understander slots (current-front duplicate omitted)</div>
          <div class="history-input-grid" id="history-input-grid"></div>
        </div>
        <div class="visual-input-group">
          <div class="visual-input-label">Current views</div>
          <div class="current-input-grid" id="current-input-grid"></div>
        </div>
      </div>
    </section>
  </main>
  <script>
    const taskEl = document.querySelector('#task');
    const splitEl = document.querySelector('#split');
    const resultTypeEl = document.querySelector('#result-type');
    const episodeEl = document.querySelector('#episode');
    const snapshotSliderEl = document.querySelector('#snapshot-slider');
    const stepNumberEl = document.querySelector('#step-number');
    const previousStepEl = document.querySelector('#previous-step');
    const nextStepEl = document.querySelector('#next-step');
    const previousEpisodeEl = document.querySelector('#previous-episode');
    const nextEpisodeEl = document.querySelector('#next-episode');
    const episodePositionEl = document.querySelector('#episode-position');
    let catalog = {};
    let current = null;
    let filteredEpisodes = [];

    function options(el, values, label) {
      el.replaceChildren(...values.map(value => {
        const option = document.createElement('option');
        option.value = value.id ?? value;
        option.textContent = label ? label(value) : value;
        return option;
      }));
    }

    function setSplits() {
      options(splitEl, Object.keys(catalog[taskEl.value] || {}));
      setResultTypes();
    }

    function setResultTypes() {
      const episodes = catalog[taskEl.value]?.[splitEl.value] || [];
      const counts = new Map();
      for (const episode of episodes) {
        counts.set(episode.result_type, (counts.get(episode.result_type) || 0) + 1);
      }
      const failureCount = episodes.filter(item => item.failed).length;
      const values = [
        {id: '__all__', label: `All results (${episodes.length})`},
        ...(counts.get('success') ? [{id: 'success', label: `Success (${counts.get('success')})`}] : []),
        ...(failureCount ? [{id: '__failures__', label: `All failures (${failureCount})`}] : []),
        ...[...counts.entries()]
          .filter(([kind]) => kind !== 'success')
          .sort(([left], [right]) => left.localeCompare(right))
          .map(([kind, count]) => ({id: kind, label: `${kind} (${count})`})),
      ];
      options(resultTypeEl, values, item => item.label);
      setEpisodes();
    }

    function setEpisodes() {
      const allEpisodes = catalog[taskEl.value]?.[splitEl.value] || [];
      const selected = resultTypeEl.value;
      filteredEpisodes = allEpisodes.filter(item =>
        selected === '__all__' ||
        (selected === '__failures__' ? item.failed : item.result_type === selected)
      );
      options(episodeEl, filteredEpisodes, item => item.label);
      updateEpisodeNavigation();
      loadEpisode();
    }

    function updateEpisodeNavigation() {
      const index = filteredEpisodes.findIndex(item => item.id === episodeEl.value);
      previousEpisodeEl.disabled = index <= 0;
      nextEpisodeEl.disabled = index < 0 || index >= filteredEpisodes.length - 1;
      episodePositionEl.textContent = index >= 0
        ? `${index + 1} / ${filteredEpisodes.length}`
        : `0 / ${filteredEpisodes.length}`;
    }

    function moveEpisode(offset) {
      const index = filteredEpisodes.findIndex(item => item.id === episodeEl.value);
      const target = index + offset;
      if (target < 0 || target >= filteredEpisodes.length) return;
      episodeEl.value = filteredEpisodes[target].id;
      updateEpisodeNavigation();
      loadEpisode();
    }

    function badge(text, kind = '') {
      const node = document.createElement('span');
      node.className = `badge ${kind}`;
      node.textContent = text;
      return node;
    }

    function mediaBox(container, url, kind) {
      container.replaceChildren();
      if (!url) {
        const empty = document.createElement('div');
        empty.className = 'empty';
        empty.textContent = 'Not available';
        container.append(empty);
        return;
      }
      const node = document.createElement(kind === 'video' ? 'video' : 'img');
      node.src = url;
      if (kind === 'video') { node.controls = true; node.preload = 'metadata'; }
      else {
        node.className = kind;
        node.loading = 'lazy';
        const link = document.createElement('a');
        link.href = url;
        link.target = '_blank';
        link.rel = 'noreferrer';
        link.append(node);
        container.append(link);
        return;
      }
      container.append(node);
    }

    function renderVisualInputs(container, frames) {
      container.replaceChildren(...(frames || []).map(frame => {
        const figure = document.createElement('figure');
        figure.className = 'visual-input-frame';
        const link = document.createElement('a');
        link.href = frame.image;
        link.target = '_blank';
        link.rel = 'noreferrer';
        const image = document.createElement('img');
        image.src = frame.image;
        image.loading = 'lazy';
        image.alt = frame.label;
        const caption = document.createElement('figcaption');
        caption.textContent = frame.label;
        link.append(image);
        figure.append(link, caption);
        return figure;
      }));
      if (!(frames || []).length) {
        const empty = document.createElement('div');
        empty.className = 'empty';
        empty.textContent = 'Visual inputs not available';
        container.append(empty);
      }
    }

    function showSnapshot() {
      const selectedIndex = Number(snapshotSliderEl.value);
      const item = current?.snapshots[selectedIndex];
      document.querySelector('#selected-step-label').textContent = item
        ? `Step ${item.step_id} · ${selectedIndex + 1} / ${current.snapshots.length}`
        : 'Step —';
      document.querySelector('#step-deviation').textContent = typeof item?.gt_path_deviation_m === 'number'
        ? `GT path deviation ${item.gt_path_deviation_m.toFixed(2)} m`
        : 'GT path deviation —';
      stepNumberEl.value = item ? String(item.step_id) : '';
      previousStepEl.disabled = !item || selectedIndex <= 0;
      nextStepEl.disabled = !item || current.snapshots.length <= 1;
      const nextStepLabel = selectedIndex >= current.snapshots.length - 1
        ? 'Return to first inference step'
        : 'Next inference step';
      nextStepEl.title = nextStepLabel;
      nextStepEl.setAttribute('aria-label', nextStepLabel);
      for (const [index, marker] of [...document.querySelectorAll('.step-marker')].entries()) {
        marker.classList.toggle('selected', index === selectedIndex);
      }
      const attention = item?.attention;
      mediaBox(
        document.querySelector('#attention-heatmap-box'),
        attention?.views_heatmap,
        'trajectory'
      );
      const actionOutput = attention?.action_output;
      const leftRight = attention?.left_right_attention;
      document.querySelector('#action-output-line').textContent = actionOutput
        ? `Model action · h16 endpoint x=${number(actionOutput.endpoint_x_m, ' m', 3)}, y=${number(actionOutput.endpoint_y_m, ' m', 3)} → ${directionLabel(actionOutput.lateral_direction)} · yaw=${number(actionOutput.endpoint_yaw_deg, '°', 1)}`
        : 'Model action · —';
      document.querySelector('#left-right-max-line').textContent = leftRight
        ? `Left/right max · L=${attentionNumber(leftRight.left_max)} · R=${attentionNumber(leftRight.right_max)} → ${winnerLabel(leftRight.max_winner)} · ${matchLabel(leftRight.max_matches_action)}`
        : 'Left/right max · —';
      document.querySelector('#left-right-mean-line').textContent = leftRight
        ? `Left/right mean · L=${attentionNumber(leftRight.left_mean)} · R=${attentionNumber(leftRight.right_mean)} → ${winnerLabel(leftRight.mean_winner)} · ${matchLabel(leftRight.mean_matches_action)}`
        : 'Left/right mean · —';
      const instructionAttention = document.querySelector('#instruction-attention');
      const words = attention?.instruction_attention || [];
      const sortedValues = words.map(item => Number(item.value) || 0).sort((a, b) => a - b);
      const percentile = p => {
        if (!sortedValues.length) return 0;
        return sortedValues[Math.min(sortedValues.length - 1, Math.floor(p * sortedValues.length))];
      };
      const low = percentile(0.2);
      const high = percentile(0.92);
      instructionAttention.replaceChildren(...words.map(item => {
        const node = document.createElement('span');
        node.className = 'instruction-attention-word';
        node.textContent = item.text;
        const value = Number(item.value) || 0;
        const strength = high > low ? Math.max(0, Math.min(1, (value - low) / (high - low))) : 0;
        node.style.backgroundColor = `rgba(220, 38, 38, ${0.08 + 0.82 * strength})`;
        node.style.color = strength > 0.58 ? '#fff7ed' : '#e2e8f0';
        node.style.fontWeight = strength > 0.72 ? '700' : '400';
        node.title = `attention=${value.toExponential(3)} · instruction share=${number(100 * Number(item.fraction || 0), '%', 2)}`;
        return node;
      }));
      if (!words.length) instructionAttention.textContent = 'Instruction attention not available';
      renderVisualInputs(document.querySelector('#history-input-grid'), item?.history_inputs);
      renderVisualInputs(document.querySelector('#current-input-grid'), item?.current_inputs);
    }

    function buildStepSlider() {
      snapshotSliderEl.min = '0';
      snapshotSliderEl.max = String(Math.max(0, current.snapshots.length - 1));
      snapshotSliderEl.value = '0';
      const markers = document.querySelector('#step-markers');
      const deviations = current.snapshots.map(item => Number(item.gt_path_deviation_m) || 0);
      const maxDeviation = Math.max(...deviations, 0);
      markers.replaceChildren(...current.snapshots.map((item, index) => {
        const marker = document.createElement('span');
        marker.className = 'step-marker';
        const position = current.snapshots.length <= 1
          ? 0
          : 100 * index / (current.snapshots.length - 1);
        marker.style.left = `${position}%`;
        const normalized = maxDeviation > 0
          ? Math.log1p(deviations[index]) / Math.log1p(maxDeviation)
          : 0;
        marker.style.backgroundColor = `hsl(${190 * (1 - normalized)}, 78%, 52%)`;
        return marker;
      }));
      const stepIds = current.snapshots.map(item => item.step_id);
      stepNumberEl.min = stepIds.length ? String(Math.min(...stepIds)) : '0';
      stepNumberEl.max = stepIds.length ? String(Math.max(...stepIds)) : '0';
      stepNumberEl.disabled = !stepIds.length;
    }

    function moveSnapshot(offset) {
      if (!current?.snapshots.length) return;
      const selectedIndex = Number(snapshotSliderEl.value);
      const target = offset > 0 && selectedIndex >= current.snapshots.length - 1
        ? 0
        : Math.max(0, Math.min(current.snapshots.length - 1, selectedIndex + offset));
      snapshotSliderEl.value = String(target);
      showSnapshot();
    }

    function jumpToStep() {
      const requested = Number(stepNumberEl.value);
      if (!Number.isFinite(requested) || !current?.snapshots.length) return;
      let closestIndex = 0;
      let closestDistance = Infinity;
      current.snapshots.forEach((item, index) => {
        const distance = Math.abs(item.step_id - requested);
        if (distance < closestDistance) {
          closestIndex = index;
          closestDistance = distance;
        }
      });
      snapshotSliderEl.value = String(closestIndex);
      showSnapshot();
    }

    function metric(name, value) {
      const node = document.createElement('div');
      node.className = 'metric';
      const title = document.createElement('div');
      title.className = 'metric-name';
      title.textContent = name;
      const content = document.createElement('div');
      content.className = 'metric-value';
      content.textContent = value ?? '—';
      node.append(title, content);
      return node;
    }

    function number(value, suffix = '', digits = 1) {
      return typeof value === 'number' ? `${value.toFixed(digits)}${suffix}` : '—';
    }

    function attentionNumber(value) {
      return typeof value === 'number' ? value.toExponential(4) : '—';
    }

    function directionLabel(direction) {
      return ({left: 'leftward (+y)', right: 'rightward (−y)', center: 'centered', unavailable: 'unavailable'})[direction] || 'unavailable';
    }

    function winnerLabel(direction) {
      return ({left: 'left stronger', right: 'right stronger', tie: 'tie', unavailable: 'unavailable'})[direction] || 'unavailable';
    }

    function matchLabel(value) {
      return value === true ? 'same direction as action' : value === false ? 'opposite to action' : 'not comparable';
    }

    function renderLeftRightGlobalSummary(summary) {
      const container = document.querySelector('#left-right-global-summary');
      if (!summary) {
        container.textContent = 'Left/right summary not available';
        return;
      }
      const line = text => {
        const node = document.createElement('div');
        node.textContent = text;
        return node;
      };
      const relationLine = (label, relation) => {
        const table = relation.crosstab;
        const comparable = relation.same_direction_steps + relation.opposite_direction_steps;
        return `${label} · L-hot→L-action ${table.left.left} · L-hot→R-action ${table.left.right} · R-hot→L-action ${table.right.left} · R-hot→R-action ${table.right.right} · same ${relation.same_direction_steps}/${comparable} (${number(relation.same_direction_percent, '%', 1)}) · opposite ${relation.opposite_direction_steps}/${comparable} (${number(relation.opposite_direction_percent, '%', 1)}) · non-comparable ${relation.other_steps}`;
      };
      container.replaceChildren(
        line(`All ${summary.total_episodes} episodes · ${summary.total_steps} action steps`),
        line(relationLine('Maximum', summary.max_relation)),
        line(relationLine('Mean', summary.mean_relation)),
      );
    }

    async function loadEpisode() {
      if (!episodeEl.value) return;
      const query = new URLSearchParams({
        task: taskEl.value, split: splitEl.value, episode: episodeEl.value
      });
      current = await fetch(`/api/episode?${query}`).then(response => response.json());
      document.querySelector('#episode-title').textContent = current.episode_id;
      document.querySelector('#instruction').textContent = current.instruction;
      const reason = document.querySelector('#termination-reason');
      reason.textContent = current.termination_reason || 'Termination reason unavailable';
      reason.className = `termination-reason ${current.runtime_success === true ? 'success' : current.runtime_success === false ? 'failure' : ''}`;
      const badges = document.querySelector('#badges');
      badges.replaceChildren(
        badge(current.runtime_success === true ? 'success' : current.runtime_success === false ? 'failure' : 'no result', current.runtime_success === true ? 'success' : current.runtime_success === false ? 'failure' : ''),
        badge(current.termination_kind || 'termination kind unknown'),
        badge(current.scene_ref || 'scene unknown'),
        badge(`${current.snapshots.length} snapshots`),
        badge(current.run),
        badge(current.replica),
        ...(current.trajectory_diagnostics?.surface_label
          ? [badge(current.trajectory_diagnostics.surface_label)]
          : [])
      );
      document.querySelector('#metrics').replaceChildren(
        ...current.metrics.map(item => metric(item.name, item.value))
      );
      document.querySelector('#result-json').textContent = JSON.stringify(current.result, null, 2);
      mediaBox(document.querySelector('#video-box'), current.video, 'video');
      document.querySelector('#trajectory-heading').textContent = current.trajectory_title;
      for (const item of document.querySelectorAll('.surface-legend')) {
        item.hidden = current.trajectory_diagnostics?.surface_status !== 'available';
      }
      mediaBox(document.querySelector('#reference-trajectory-box'), current.reference_trajectory_image, 'trajectory');
      mediaBox(document.querySelector('#executed-trajectory-box'), current.executed_trajectory_image, 'trajectory');
      const referencePanel = document.querySelector('#reference-trajectory-panel');
      const executedPanel = document.querySelector('#executed-trajectory-panel');
      referencePanel.hidden = !current.reference_trajectory_image;
      executedPanel.hidden = !current.executed_trajectory_image;
      document.querySelector('.trajectory-grid').classList.toggle(
        'single',
        !current.reference_trajectory_image || !current.executed_trajectory_image
      );
      buildStepSlider();
      showSnapshot();
    }

    taskEl.addEventListener('change', setSplits);
    splitEl.addEventListener('change', setResultTypes);
    resultTypeEl.addEventListener('change', setEpisodes);
    episodeEl.addEventListener('change', () => { updateEpisodeNavigation(); loadEpisode(); });
    snapshotSliderEl.addEventListener('input', showSnapshot);
    stepNumberEl.addEventListener('change', jumpToStep);
    stepNumberEl.addEventListener('keydown', event => {
      if (event.key === 'Enter') jumpToStep();
    });
    previousStepEl.addEventListener('click', () => moveSnapshot(-1));
    nextStepEl.addEventListener('click', () => moveSnapshot(1));
    previousEpisodeEl.addEventListener('click', () => moveEpisode(-1));
    nextEpisodeEl.addEventListener('click', () => moveEpisode(1));
    document.addEventListener('keydown', event => {
      if (event.target instanceof HTMLSelectElement || event.target instanceof HTMLInputElement) return;
      if (event.key === 'ArrowLeft') moveEpisode(-1);
      if (event.key === 'ArrowRight') moveEpisode(1);
    });

    fetch('/api/index').then(response => response.json()).then(data => {
      catalog = data.tasks;
      renderLeftRightGlobalSummary(data.left_right_action_summary);
      options(taskEl, Object.keys(catalog));
      setSplits();
    });
  </script>
</body>
</html>
"""


@dataclass(frozen=True)
class EpisodeArtifact:
    task: str
    split: str
    episode_id: str
    instruction_hint: str
    run: str
    group: str
    directory: Path
    result: dict
    reference_trajectory_image: Path | None
    executed_trajectory_image: Path | None
    trajectory_directory: Path | None
    trajectory_title: str


@dataclass(frozen=True)
class ResolvedSource:
    requested_root: Path
    scope_root: Path
    kind: str
    artifact_groups: tuple[Path, ...]
    result_paths: tuple[Path, ...]


def _contains_completed_episodes(path: Path) -> bool:
    return next(path.glob("*/episode_trajectory.json"), None) is not None


def resolve_source(source: Path) -> ResolvedSource:
    requested = source.expanduser().resolve(strict=True)
    if not requested.is_dir():
        raise ValueError(f"Artifact source must be a directory: {requested}")
    if requested.name == "dagger_samples":
        raise ValueError(
            "dagger_samples contains replay JSONL rather than episode browser artifacts; "
            "use `enactive dagger inspect` for that directory"
        )

    navbench_run_result = requested / "episode_results.jsonl"
    navbench_run_snapshots = requested / "snapshots"
    if navbench_run_result.is_file() and navbench_run_snapshots.is_dir():
        groups = tuple(
            sorted(
                path
                for path in navbench_run_snapshots.iterdir()
                if path.is_dir() and _contains_completed_episodes(path)
            )
        )
        if groups:
            return ResolvedSource(
                requested_root=requested,
                scope_root=requested,
                kind="navbench_run",
                artifact_groups=groups,
                result_paths=(navbench_run_result,),
            )

    navbench_results = tuple(sorted(requested.glob("*/*/episode_results.jsonl")))
    if navbench_results:
        groups = tuple(
            sorted(
                path
                for path in requested.glob("*/*/snapshots/*")
                if path.is_dir() and _contains_completed_episodes(path)
            )
        )
        if groups:
            return ResolvedSource(
                requested_root=requested,
                scope_root=requested,
                kind="navbench_task",
                artifact_groups=groups,
                result_paths=navbench_results,
            )

    group_filter: Path | None = None
    if requested.name == "enactive_server_snapshots":
        snapshot_root = requested
        run_root = requested.parent
    elif requested.parent.name == "enactive_server_snapshots":
        snapshot_root = requested.parent
        run_root = snapshot_root.parent
        group_filter = requested
    elif (requested / "enactive_server_snapshots").is_dir():
        run_root = requested
        snapshot_root = requested / "enactive_server_snapshots"
    elif _contains_completed_episodes(requested):
        run_root = requested
        snapshot_root = requested.parent
        group_filter = requested
    else:
        raise ValueError(
            "No supported completed episode artifacts found. Pass a NavBench task or run root, "
            "a Habitat/DAgger closed-loop run, enactive_server_snapshots, or one artifact group."
        )

    groups = (
        (group_filter,)
        if group_filter is not None
        else tuple(
            sorted(path for path in snapshot_root.iterdir() if path.is_dir() and _contains_completed_episodes(path))
        )
    )
    if not groups:
        raise ValueError(f"No completed episode artifacts found under {snapshot_root}")
    result_path = run_root / "result.json"
    scope_root = run_root if run_root != requested and run_root.is_dir() else requested
    return ResolvedSource(
        requested_root=requested,
        scope_root=scope_root.resolve(),
        kind="closed_loop",
        artifact_groups=groups,
        result_paths=(result_path,) if result_path.is_file() else (),
    )


def _read_results(path: Path) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        episode_id = str(record.get("episode_id", "")).strip()
        if not episode_id:
            raise ValueError(f"Missing episode_id in {path}:{line_number}")
        results[episode_id] = record
    return results


def _match_episode_id(name: str, results: dict[str, dict]) -> str:
    matches = [episode_id for episode_id in results if name == episode_id or name.startswith(f"{episode_id}_")]
    if matches:
        return max(matches, key=len)
    navbench = re.match(
        r"^((?:vln|pointnav|objectnav)_(?:val_seen|val_unseen|test|train)_[0-9a-f]+)",
        name,
    )
    return navbench.group(1) if navbench else name.partition("_")[0]


def _instruction_hint(name: str, episode_id: str) -> str:
    return name.removeprefix(episode_id).lstrip("_").replace("_", " ")


def _build_navbench_index(
    source: ResolvedSource,
) -> dict[tuple[str, str, str], EpisodeArtifact]:
    episodes: dict[tuple[str, str, str], EpisodeArtifact] = {}
    groups_by_run = {group.parent.parent: group for group in source.artifact_groups}
    for result_path in source.result_paths:
        run_root = result_path.parent
        group_root = groups_by_run.get(run_root)
        if group_root is None:
            continue
        results = _read_results(result_path)
        split = run_root.parent.name
        run = run_root.name
        for trajectory in sorted(group_root.glob("*/episode_trajectory.json")):
            directory = trajectory.parent
            episode_id = _match_episode_id(directory.name, results)
            result = results.get(episode_id, {})
            task = str(result.get("task_type") or group_root.name)
            record_split = str(result.get("split") or split)
            trajectory_directory = run_root / "episodes" / episode_id
            reference_trajectory_image = trajectory_directory / "trajectory_reference.webp"
            executed_trajectory_image = trajectory_directory / "trajectory_executed.webp"
            artifact = EpisodeArtifact(
                task=task,
                split=record_split,
                episode_id=episode_id,
                instruction_hint=_instruction_hint(directory.name, episode_id),
                run=run,
                group=group_root.name,
                directory=directory,
                result=result,
                reference_trajectory_image=(
                    reference_trajectory_image if reference_trajectory_image.is_file() else None
                ),
                executed_trajectory_image=(executed_trajectory_image if executed_trajectory_image.is_file() else None),
                trajectory_directory=trajectory_directory,
                trajectory_title="Reference and executed trajectories",
            )
            key = (task, record_split, episode_id)
            previous = episodes.get(key)
            if previous is None or artifact.run > previous.run:
                episodes[key] = artifact
    return episodes


def _build_closed_loop_index(
    source: ResolvedSource,
) -> dict[tuple[str, str, str], EpisodeArtifact]:
    results = _read_results(source.result_paths[0]) if source.result_paths else {}
    episodes: dict[tuple[str, str, str], EpisodeArtifact] = {}
    run_root = source.result_paths[0].parent if source.result_paths else source.scope_root
    for group_root in source.artifact_groups:
        for trajectory in sorted(group_root.glob("*/episode_trajectory.json")):
            directory = trajectory.parent
            episode_id = _match_episode_id(directory.name, results)
            result = results.get(episode_id, {})
            task = str(
                result.get("task_type") or (run_root.parent.name if run_root.name.startswith("val_") else "habitat")
            )
            split = str(result.get("split") or run_root.name)
            trajectory_images = sorted(directory.glob("episode_traj_*.png"))
            artifact = EpisodeArtifact(
                task=task,
                split=split,
                episode_id=episode_id,
                instruction_hint=_instruction_hint(directory.name, episode_id),
                run=run_root.name,
                group=group_root.name,
                directory=directory,
                result=result,
                reference_trajectory_image=None,
                executed_trajectory_image=(trajectory_images[-1] if trajectory_images else None),
                trajectory_directory=directory,
                trajectory_title="Episode trajectory",
            )
            episodes[(task, split, episode_id)] = artifact
    return episodes


def build_episode_index(
    source: ResolvedSource,
) -> dict[tuple[str, str, str], EpisodeArtifact]:
    if source.kind in {"navbench_task", "navbench_run"}:
        return _build_navbench_index(source)
    return _build_closed_loop_index(source)


def instruction_for(artifact: EpisodeArtifact) -> str:
    for field in ("episode_instruction", "dataset_episode_instruction", "instruction"):
        value = artifact.result.get(field)
        if value:
            return str(value).strip()
    first_snapshot = next(iter(sorted(artifact.directory.glob("infer_*.txt"))), None)
    if first_snapshot is None:
        return artifact.instruction_hint
    with first_snapshot.open(encoding="utf-8", errors="replace") as handle:
        line = handle.readline().strip()
    return line.removeprefix("instruction: ")


def file_url(root: Path, path: Path | None, *, scope: str = "eval") -> str | None:
    if path is None:
        return None
    relative = path.relative_to(root).as_posix()
    return f"/file?scope={scope}&path={quote(relative, safe='')}"


def _runtime_success(result: dict) -> bool | None:
    if isinstance(result.get("runtime_success"), bool):
        return result["runtime_success"]
    if isinstance(result.get("success"), (int, float, bool)):
        return bool(result["success"])
    return None


def _termination_reason(result: dict, success: bool | None) -> str:
    explicit = result.get("termination_reason")
    if explicit:
        return str(explicit)
    if success is True:
        return "success"
    if result.get("stopped") is True:
        return "stopped outside success radius"
    if success is False:
        return "episode ended without success"
    return "Termination reason unavailable"


METRIC_FIELDS = (
    ("success", "Success", ""),
    ("spl", "SPL", ""),
    ("os", "Oracle success", ""),
    ("ne", "Navigation error", " m"),
    ("final_distance_to_goal", "Final distance", " m"),
    ("path_length", "Path length", " m"),
    ("steps", "Steps", ""),
    ("runtime_final_distance_cm", "Final distance", " cm"),
    ("path_length_cm", "Path length", " cm"),
    ("collision_count", "Collisions", ""),
    ("support_patch_count", "Virtual support patches", ""),
    ("inference_call_count", "Inference calls", ""),
    ("executed_action_count", "Executed actions", ""),
    ("attempted_action_count", "Attempted actions", ""),
    ("elapsed_sec", "Elapsed", " s"),
    ("length_bin", "Length bin", ""),
    ("model_stop_called", "Model stop", ""),
    ("scene_category", "Scene category", ""),
)


def _metrics(result: dict) -> list[dict[str, str]]:
    metrics = []
    for field, label, suffix in METRIC_FIELDS:
        if field not in result:
            continue
        value = result[field]
        if isinstance(value, float):
            rendered = f"{value:.3f}".rstrip("0").rstrip(".")
        else:
            rendered = str(value)
        metrics.append({"name": label, "value": f"{rendered}{suffix}"})
    return metrics


def _trajectory_diagnostics(path: Path) -> dict | None:
    metadata_path = path / "trajectory_meta.json"
    if not metadata_path.is_file():
        return None
    value = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema") != "navbench_trajectory_visualization"
        or value.get("schema_version") != 3
    ):
        raise ValueError(f"Invalid trajectory metadata: {metadata_path}")
    surface = value.get("navigation_surface")
    if not isinstance(surface, dict):
        raise ValueError(f"Invalid navigation surface metadata: {metadata_path}")
    deviation = value.get("reference_deviation")
    if (
        not isinstance(deviation, dict)
        or deviation.get("metric") != "decision_pose_to_gt_polyline_xy"
        or deviation.get("unit") != "cm"
        or not isinstance(deviation.get("steps"), list)
    ):
        raise ValueError(f"Invalid reference deviation metadata: {metadata_path}")
    deviation_steps = []
    seen_steps = set()
    for row in deviation["steps"]:
        if not isinstance(row, dict):
            raise ValueError(f"Invalid reference deviation step: {metadata_path}")
        step_id = int(row["step_id"])
        distance_cm = float(row["distance_cm"])
        if step_id in seen_steps or not math.isfinite(distance_cm) or distance_cm < 0:
            raise ValueError(f"Invalid reference deviation value: {metadata_path}")
        seen_steps.add(step_id)
        deviation_steps.append({"step_id": step_id, "distance_m": distance_cm / 100.0})
    if [row["step_id"] for row in deviation_steps] != sorted(seen_steps):
        raise ValueError(f"Reference deviation steps are not ordered: {metadata_path}")
    status = str(surface.get("status", ""))
    capture_kind = str(surface.get("capture_kind", ""))
    labels = {
        "run_start_snapshot": "run-start support graph",
        "posthoc_backfill": "posthoc support graph",
    }
    return {
        "surface_status": status,
        "surface_label": (
            labels.get(capture_kind, "support graph") if status == "available" else "support graph unavailable"
        ),
        "capture_kind": capture_kind or None,
        "reason": surface.get("reason"),
        "recorded_pose_count": value.get("recorded_pose_count"),
        "outside_support_pose_count": value.get("outside_support_pose_count"),
        "first_outside_support_pose_index": value.get("first_outside_support_pose_index"),
        "first_outside_support_pose_xyz_cm": value.get("first_outside_support_pose_xyz_cm"),
        "reference_deviation_metric": deviation["metric"],
        "reference_deviation_steps": deviation_steps,
    }


def _snapshot_input_directory(text_path: Path) -> Path:
    if not text_path.is_file():
        raise ValueError(f"Snapshot metadata does not exist: {text_path}")
    content = text_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        r"^frame_dir:\s+(enactive_inputs/[^\r\n]+)\s*$",
        content,
        flags=re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"Snapshot metadata has no frame_dir: {text_path}")
    candidate = (text_path.parent / match.group(1)).resolve()
    try:
        candidate.relative_to(text_path.parent.resolve())
    except ValueError as exc:
        raise ValueError(f"Snapshot input directory escapes episode root: {candidate}") from exc
    if not candidate.is_dir():
        raise ValueError(f"Snapshot input directory does not exist: {candidate}")
    return candidate


def _visual_input_payload(scope_root: Path, directory: Path) -> tuple[list[dict], list[dict]]:
    def item(path: Path, label: str) -> dict:
        if not path.is_file():
            raise ValueError(f"Snapshot visual input does not exist: {path}")
        return {"label": label, "image": file_url(scope_root, path)}

    history = [item(directory / f"understander_{index}.png", f"history {index}") for index in range(9)]
    current = [item(directory / f"current_{name}.png", name) for name in ("front", "left", "right", "rear")]
    return history, current


def _snapshot_step_id(text_path: Path) -> int:
    content = text_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"^step_id:\s*(\d+)\s*$", content, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"Snapshot metadata has no step_id: {text_path}")
    return int(match.group(1))


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_left_right_summary(value: object, source: Path) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"Invalid left/right action summary in {source}")
    total_steps = value.get("total_steps")
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps < 0:
        raise ValueError(f"Invalid total_steps in {source}")
    attention_directions = ("left", "right", "tie", "unavailable")
    action_directions = ("left", "right", "center", "unavailable")
    for relation_name in ("max_relation", "mean_relation"):
        relation = value.get(relation_name)
        if not isinstance(relation, dict):
            raise ValueError(f"Invalid {relation_name} in {source}")
        crosstab = relation.get("crosstab")
        if not isinstance(crosstab, dict) or set(crosstab) != set(attention_directions):
            raise ValueError(f"Invalid {relation_name} crosstab in {source}")
        count = 0
        for attention_direction in attention_directions:
            row = crosstab[attention_direction]
            if not isinstance(row, dict) or set(row) != set(action_directions):
                raise ValueError(f"Invalid {relation_name} crosstab row in {source}")
            for action_direction in action_directions:
                cell = row[action_direction]
                if not isinstance(cell, int) or isinstance(cell, bool) or cell < 0:
                    raise ValueError(f"Invalid {relation_name} crosstab count in {source}")
                count += cell
        if count != total_steps:
            raise ValueError(f"{relation_name} crosstab count does not equal total_steps in {source}")
        same = crosstab["left"]["left"] + crosstab["right"]["right"]
        opposite = crosstab["left"]["right"] + crosstab["right"]["left"]
        expected_counts = {
            "same_direction_steps": same,
            "opposite_direction_steps": opposite,
            "other_steps": total_steps - same - opposite,
        }
        if any(relation.get(name) != expected for name, expected in expected_counts.items()):
            raise ValueError(f"Invalid {relation_name} derived counts in {source}")
        for name in ("same_direction_percent", "opposite_direction_percent"):
            if relation.get(name) is not None and not _finite_number(relation[name]):
                raise ValueError(f"Invalid {relation_name} {name} in {source}")
    return value


def load_attention_index(
    analysis_path: Path | None,
) -> tuple[Path | None, dict[str, dict[int, dict]], dict | None]:
    if analysis_path is None:
        return None, {}, None
    root = analysis_path.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Attention analysis root must be a directory: {root}")
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Attention analysis has no summary.json: {root}")
    summary_document = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        not isinstance(summary_document, dict)
        or summary_document.get("schema") != "enactive_attention_analysis"
        or summary_document.get("schema_version") != 1
        or not isinstance(summary_document.get("episodes"), list)
    ):
        raise ValueError(f"Invalid attention analysis summary: {summary_path}")
    analysis_summary = _validate_left_right_summary(
        summary_document.get("left_right_action_summary"),
        summary_path,
    )
    total_episodes = analysis_summary.get("total_episodes")
    if not isinstance(total_episodes, int) or isinstance(total_episodes, bool) or total_episodes < 0:
        raise ValueError(f"Invalid total_episodes in {summary_path}")
    episodes: dict[str, dict[int, dict]] = {}
    for manifest_path in sorted(root.rglob("attention_manifest.json")):
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(value, dict)
            or value.get("schema") != "enactive_episode_attention"
            or value.get("schema_version") != 4
        ):
            raise ValueError(f"Invalid attention manifest: {manifest_path}")
        episode_id = str(value.get("episode_id", "")).strip()
        if not episode_id:
            raise ValueError(f"Attention manifest has no episode_id: {manifest_path}")
        if episode_id in episodes:
            raise ValueError(f"Duplicate attention episode_id={episode_id}: {manifest_path}")
        step_index: dict[int, dict] = {}
        for step in value.get("steps") or []:
            if not isinstance(step, dict):
                raise ValueError(f"Invalid attention step in {manifest_path}")
            step_id = int(step["step_id"])
            if step_id in step_index:
                raise ValueError(f"Duplicate attention step_id={step_id} in {manifest_path}")
            instruction_attention = step.get("instruction_attention")
            if not isinstance(instruction_attention, list) or not instruction_attention:
                raise ValueError(f"Attention step_id={step_id} has no instruction_attention in {manifest_path}")
            indices = []
            for word in instruction_attention:
                if not isinstance(word, dict) or not str(word.get("text", "")).strip():
                    raise ValueError(f"Invalid instruction_attention word at step_id={step_id} in {manifest_path}")
                indices.append(int(word["index"]))
                float(word["value"])
                float(word["fraction"])
            if indices != sorted(indices) or len(indices) != len(set(indices)):
                raise ValueError(
                    f"instruction_attention must have unique prompt order at step_id={step_id} in {manifest_path}"
                )
            action_output = step.get("action_output")
            if not isinstance(action_output, dict):
                raise ValueError(f"Attention step_id={step_id} has no action_output in {manifest_path}")
            for name in ("endpoint_x_m", "endpoint_y_m", "endpoint_yaw_deg"):
                if not _finite_number(action_output.get(name)):
                    raise ValueError(f"Invalid action_output {name} at step_id={step_id} in {manifest_path}")
            if action_output.get("lateral_direction") not in {"left", "right", "center", "unavailable"}:
                raise ValueError(f"Invalid action lateral direction at step_id={step_id} in {manifest_path}")
            left_right_attention = step.get("left_right_attention")
            if not isinstance(left_right_attention, dict):
                raise ValueError(f"Attention step_id={step_id} has no left_right_attention in {manifest_path}")
            for name in ("left_max", "right_max", "left_mean", "right_mean"):
                if not _finite_number(left_right_attention.get(name)):
                    raise ValueError(f"Invalid left_right_attention {name} at step_id={step_id} in {manifest_path}")
            for name in ("max_winner", "mean_winner"):
                if left_right_attention.get(name) not in {"left", "right", "tie", "unavailable"}:
                    raise ValueError(f"Invalid left_right_attention {name} at step_id={step_id} in {manifest_path}")
            for name in ("max_matches_action", "mean_matches_action"):
                if left_right_attention.get(name) not in {True, False, None}:
                    raise ValueError(f"Invalid left_right_attention {name} at step_id={step_id} in {manifest_path}")
            image_records = step.get("images")
            if not isinstance(image_records, dict) or set(image_records) != {"views_heatmap"}:
                raise ValueError(
                    f"Attention step_id={step_id} must contain only the four-view heatmap in {manifest_path}"
                )
            images = {}
            for name, relative in image_records.items():
                candidate = (manifest_path.parent / str(relative)).resolve()
                try:
                    candidate.relative_to(root)
                except ValueError as exc:
                    raise ValueError(f"Attention image escapes analysis root: {candidate}") from exc
                if not candidate.is_file():
                    raise ValueError(f"Attention image does not exist: {candidate}")
                images[str(name)] = candidate
            step_index[step_id] = {**step, "images": images}
        episodes[episode_id] = step_index
    if total_episodes != len(episodes) or analysis_summary["total_steps"] != sum(
        len(steps) for steps in episodes.values()
    ):
        raise ValueError(f"Attention summary counts do not match manifests in {root}")
    return root, episodes, analysis_summary


def repair_videos(episodes: dict[tuple[str, str, str], EpisodeArtifact]) -> dict[str, int]:
    videos = sorted(
        {video.resolve() for artifact in episodes.values() for video in artifact.directory.glob("episode_video_*.mp4")}
    )
    converted = 0
    for index, path in enumerate(videos, start=1):
        info = probe_video(path)
        if not info.browser_compatible:
            transcode_mp4_to_h264(path)
            converted += 1
            print(f"[{index}/{len(videos)}] repaired {path}", flush=True)
    print(
        f"Video check complete: {len(videos)} checked, {converted} repaired.",
        flush=True,
    )
    return {"checked": len(videos), "repaired": converted}


def create_app(
    source_path: Path,
    *,
    analysis_path: Path | None = None,
    auto_repair: bool = True,
) -> FastAPI:
    source = resolve_source(source_path)
    episodes = build_episode_index(source)
    if not episodes:
        raise ValueError(f"No completed debug episodes found under: {source.requested_root}")
    video_health = repair_videos(episodes) if auto_repair else {"checked": 0, "repaired": 0}
    scope_root = source.scope_root
    analysis_root, attention_index, attention_summary = load_attention_index(analysis_path)
    catalog: dict[str, dict[str, list[dict[str, object]]]] = {}
    for artifact in sorted(episodes.values(), key=lambda item: (item.task, item.split, item.episode_id)):
        result = artifact.result
        runtime_success = _runtime_success(result)
        if runtime_success is True:
            result_type = "success"
        elif runtime_success is False:
            result_type = str(result.get("termination_reason") or "failure")
        else:
            result_type = "no_result"
        catalog.setdefault(artifact.task, {}).setdefault(artifact.split, []).append(
            {
                "id": artifact.episode_id,
                "label": f"{artifact.episode_id} · {artifact.instruction_hint}",
                "result_type": result_type,
                "failed": runtime_success is False,
            }
        )

    app = FastAPI(title="Enactive Episode Browser")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    @app.get("/api/index")
    def api_index() -> dict:
        return {"tasks": catalog, "left_right_action_summary": attention_summary}

    @app.get("/api/health")
    def api_health() -> dict:
        return {
            "status": "ok",
            "source": str(source.requested_root),
            "scope_root": str(source.scope_root),
            "source_kind": source.kind,
            "episodes": len(episodes),
            "videos": video_health,
            "attention_root": str(analysis_root) if analysis_root is not None else None,
            "attention_episodes": len(attention_index),
            "attention_steps": sum(len(steps) for steps in attention_index.values()),
        }

    @app.get("/api/episode")
    def api_episode(task: str, split: str, episode: str) -> dict:
        artifact = episodes.get((task, split, episode))
        if artifact is None:
            raise HTTPException(status_code=404, detail="episode not found")
        result = artifact.result
        public_result = dict(result)
        directory = artifact.directory
        videos = sorted(directory.glob("episode_video_*.mp4"))
        video_path = videos[-1] if videos else None
        video_url = file_url(scope_root, video_path)
        if video_url is not None:
            video_url = f"{video_url}&v={video_path.stat().st_mtime_ns}"
        trajectory_diagnostics = (
            _trajectory_diagnostics(artifact.trajectory_directory)
            if artifact.trajectory_directory is not None
            else None
        )
        deviation_by_step = {
            row["step_id"]: row["distance_m"]
            for row in (
                trajectory_diagnostics["reference_deviation_steps"] if trajectory_diagnostics is not None else []
            )
        }
        snapshots = []
        for text in sorted(directory.glob("infer_*.txt")):
            step_id = _snapshot_step_id(text)
            history_inputs, current_inputs = _visual_input_payload(scope_root, _snapshot_input_directory(text))
            attention = attention_index.get(episode, {}).get(step_id)
            attention_payload = None
            if attention is not None and analysis_root is not None:
                heatmap_path = attention["images"]["views_heatmap"]
                heatmap_url = file_url(
                    analysis_root,
                    heatmap_path,
                    scope="analysis",
                )
                attention_payload = {
                    "instruction_attention": attention["instruction_attention"],
                    "action_output": attention["action_output"],
                    "left_right_attention": attention["left_right_attention"],
                    "views_heatmap": f"{heatmap_url}&v={heatmap_path.stat().st_mtime_ns}",
                }
            snapshots.append(
                {
                    "name": f"step {step_id}",
                    "step_id": step_id,
                    "gt_path_deviation_m": deviation_by_step.get(step_id),
                    "history_inputs": history_inputs,
                    "current_inputs": current_inputs,
                    "attention": attention_payload,
                }
            )
        if trajectory_diagnostics is not None:
            snapshot_step_ids = [snapshot["step_id"] for snapshot in snapshots]
            if snapshot_step_ids != list(deviation_by_step):
                raise ValueError(
                    "Snapshot and GT-path deviation steps do not match for "
                    f"episode {episode}: snapshots={snapshot_step_ids}, "
                    f"deviations={list(deviation_by_step)}"
                )
        runtime_success = _runtime_success(result)

        def versioned_trajectory(path: Path | None) -> str | None:
            url = file_url(scope_root, path)
            return f"{url}&v={path.stat().st_mtime_ns}" if url and path else None

        reference_trajectory_url = versioned_trajectory(artifact.reference_trajectory_image)
        executed_trajectory_url = versioned_trajectory(artifact.executed_trajectory_image)
        metrics = _metrics(result)
        trajectory_title = artifact.trajectory_title
        if trajectory_diagnostics is not None:
            if trajectory_diagnostics["surface_status"] == "available":
                outside_count = trajectory_diagnostics["outside_support_pose_count"]
                pose_count = trajectory_diagnostics["recorded_pose_count"]
                metrics.extend(
                    [
                        {
                            "name": "Support graph",
                            "value": trajectory_diagnostics["surface_label"],
                        },
                        {
                            "name": "Outside support",
                            "value": f"{outside_count}/{pose_count} recorded poses",
                        },
                    ]
                )
                trajectory_title = "Reference and executed trajectories on one Go2 support graph"
            else:
                metrics.append(
                    {
                        "name": "Support graph",
                        "value": trajectory_diagnostics["surface_label"],
                    }
                )
        return {
            "task": task,
            "split": split,
            "episode_id": episode,
            "instruction": instruction_for(artifact),
            "run": artifact.run,
            "replica": artifact.group,
            "runtime_success": runtime_success,
            "termination_kind": result.get("termination_kind") or ("success" if runtime_success else "failure"),
            "termination_reason": _termination_reason(result, runtime_success),
            "scene_ref": result.get("scene_ref") or result.get("scene_id"),
            "result": public_result,
            "metrics": metrics,
            "video": video_url,
            "reference_trajectory_image": reference_trajectory_url,
            "executed_trajectory_image": executed_trajectory_url,
            "trajectory_title": trajectory_title,
            "trajectory_diagnostics": trajectory_diagnostics,
            "trajectory_json": file_url(scope_root, directory / "episode_trajectory.json"),
            "snapshots": snapshots,
        }

    @app.get("/file")
    def artifact_file(path: str = Query(...), scope: str = Query("eval")) -> FileResponse:
        roots = {"eval": scope_root}
        if analysis_root is not None:
            roots["analysis"] = analysis_root
        selected_root = roots.get(scope)
        if selected_root is None:
            raise HTTPException(status_code=404, detail="file not found")
        candidate = (selected_root / path).resolve()
        try:
            candidate.relative_to(selected_root)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="file not found") from exc
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        media_type = "image/webp" if candidate.suffix.lower() == ".webp" else None
        return FileResponse(candidate, media_type=media_type)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help=(
            "NavBench task or run root, Habitat/DAgger closed-loop run, "
            "enactive_server_snapshots, or one artifact group"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=None,
        help="Optional rendered per-episode attention analysis root.",
    )
    args = parser.parse_args()
    source = resolve_source(args.source)
    print(f"Artifact source: {source.requested_root}", flush=True)
    print(f"Resolved scope: {source.scope_root} ({source.kind})", flush=True)
    uvicorn.run(
        create_app(args.source, analysis_path=args.analysis_root),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
