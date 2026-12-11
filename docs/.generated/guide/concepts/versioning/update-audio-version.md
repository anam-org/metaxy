```mermaid
---
title: Feature Graph Changes
---
flowchart LR
    %% Snapshot version: none
    %%{init: {'flowchart': {'htmlLabels': true, 'curve': 'basis'}, 'themeVariables': {'fontSize': '14px'}}}%%
	example_video["<div style="text-align:left"><b>example/video</b><br/><font color="#FF0000">c2ac395f</font> → <font color="#00FF00">2faffb98</font><br/><font color="#999">---</font><br/>- <font color="#FFAA00">audio</font> (<font color="#FF0000">22742381</font> → <font color="#00FF00">09c8398b</font>)<br/>- frames (794116a9)</div>"]
	example_crop["<div style="text-align:left"><b>example/crop</b><br/><font color="#FF0000">34d75856</font> → <font color="#00FF00">fe237dc9</font><br/><font color="#999">---</font><br/>- <font color="#FFAA00">audio</font> (<font color="#FF0000">4c726c4b</font> → <font color="#00FF00">e2b6ce39</font>)<br/>- frames (2419e09d)</div>"]
	example_face_detection["<div style="text-align:left"><b>example/face_detection</b><br/>f1526ee0<br/><font color="#999">---</font><br/>- faces (006efeef)</div>"]
	example_stt["<div style="text-align:left"><b>example/stt</b><br/><font color="#FF0000">d953dea4</font> → <font color="#00FF00">e57e7555</font><br/><font color="#999">---</font><br/>- <font color="#FFAA00">transcription</font> (<font color="#FF0000">3ec3826d</font> → <font color="#00FF00">9f7ea40c</font>)</div>"]
	example_video --> example_crop
	example_crop --> example_face_detection
	example_video --> example_stt


    style example_crop stroke:#FFAA00,stroke-width:2px
    style example_face_detection stroke:#808080
    style example_stt stroke:#FFAA00,stroke-width:2px
    style example_video stroke:#FFAA00,stroke-width:2px
```
