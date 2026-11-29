=== "Patch"

    ``` diff title="patches/01_update_video_code_version.patch" linenums="1"
    --8<-- ".generated/example-files/example-expansion/patches/01_update_video_code_version.patch"
    ```

=== "Feature Graph Changes"

    ```mermaid
    ---
    title: Feature Graph Changes
    ---
    flowchart TB
        %% Snapshot version: none
        %%{init: {'flowchart': {'htmlLabels': true, 'curve': 'basis'}, 'themeVariables': {'fontSize': '14px'}}}%%
    	video_raw["<div style="text-align:left"><b>video/raw</b><br/><font color="#FF0000">d842b740</font> → <font color="#00FF00">6e5a4ab8</font><br/><font color="#999">---</font><br/>- <font color="#FFAA00">audio</font> (<font color="#FF0000">7132721c</font> → <font color="#00FF00">f8e35296</font>)<br/>- frames (3f6f401c)</div>"]
    	video_chunk["<div style="text-align:left"><b>video/chunk</b><br/><font color="#FF0000">7dc3712a</font> → <font color="#00FF00">504507a9</font><br/><font color="#999">---</font><br/>- <font color="#FFAA00">audio</font> (<font color="#FF0000">1549b1fa</font> → <font color="#00FF00">7948d163</font>)<br/>- frames (df8943d3)</div>"]
    	video_faces["<div style="text-align:left"><b>video/faces</b><br/>52f055e3<br/><font color="#999">---</font><br/>- faces (0561bd8c)</div>"]
    	video_raw --> video_chunk
    	video_chunk --> video_faces


        style video_chunk stroke:#FFAA00,stroke-width:2px
        style video_faces stroke:#808080
        style video_raw stroke:#FFAA00,stroke-width:2px
    ```
