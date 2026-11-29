=== "Patch"

    ``` diff title="patches/01_update_parent_algorithm.patch" linenums="1"
    --8<-- ".generated/example-files/example-basic/patches/01_update_parent_algorithm.patch"
    ```

=== "Feature Graph Changes"

    ```mermaid
    ---
    title: Feature Graph Changes
    ---
    flowchart TB
        %% Snapshot version: none
        %%{init: {'flowchart': {'htmlLabels': true, 'curve': 'basis'}, 'themeVariables': {'fontSize': '14px'}}}%%
    	examples_parent["<div style="text-align:left"><b>examples/parent</b><br/><font color="#FF0000">7de0f5e8</font> → <font color="#00FF00">68827f3e</font><br/><font color="#999">---</font><br/>- <font color="#FFAA00">embeddings</font> (<font color="#FF0000">05e66510</font> → <font color="#00FF00">3c8d3e9b</font>)</div>"]
    	examples_child["<div style="text-align:left"><b>examples/child</b><br/><font color="#FF0000">b10ea448</font> → <font color="#00FF00">e5b92b18</font><br/><font color="#999">---</font><br/>- <font color="#FFAA00">predictions</font> (<font color="#FF0000">9cd1c608</font> → <font color="#00FF00">7cef6acb</font>)</div>"]
    	examples_parent --> examples_child


        style examples_child stroke:#FFAA00,stroke-width:2px
        style examples_parent stroke:#FFAA00,stroke-width:2px
    ```
