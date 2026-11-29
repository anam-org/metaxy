```mermaid
---
title: Feature Graph
---
flowchart LR
    %% Snapshot version: none
    %%{init: {'flowchart': {'htmlLabels': true, 'curve': 'basis'}, 'themeVariables': {'fontSize': '14px'}}}%%
	example_video["<div style="text-align:left"><b>example/video</b><br/>c2ac395f<br/><font color="#999">---</font><br/>- audio (22742381)<br/>- frames (794116a9)</div>"]
	example_crop["<div style="text-align:left"><b>example/crop</b><br/>34d75856<br/><font color="#999">---</font><br/>- audio (4c726c4b)<br/>- frames (2419e09d)</div>"]
	example_face_detection["<div style="text-align:left"><b>example/face_detection</b><br/>f1526ee0<br/><font color="#999">---</font><br/>- faces (006efeef)</div>"]
	example_stt["<div style="text-align:left"><b>example/stt</b><br/>d953dea4<br/><font color="#999">---</font><br/>- transcription (3ec3826d)</div>"]
	example_video --> example_crop
	example_crop --> example_face_detection
	example_video --> example_stt

```
