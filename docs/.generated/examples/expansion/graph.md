```mermaid
---
title: Feature Graph
---
flowchart LR
    %% Snapshot version: none
    %%{init: {'flowchart': {'htmlLabels': true, 'curve': 'basis'}, 'themeVariables': {'fontSize': '14px'}}}%%
	video_raw["<div style="text-align:left"><b>video/raw</b><br/>d842b740<br/><font color="#999">---</font><br/>- audio (7132721c)<br/>- frames (3f6f401c)</div>"]
	video_chunk["<div style="text-align:left"><b>video/chunk</b><br/>7dc3712a<br/><font color="#999">---</font><br/>- audio (1549b1fa)<br/>- frames (df8943d3)</div>"]
	video_faces["<div style="text-align:left"><b>video/faces</b><br/>52f055e3<br/><font color="#999">---</font><br/>- faces (0561bd8c)</div>"]
	video_raw --> video_chunk
	video_chunk --> video_faces

```
