```mermaid
flowchart LR
    subgraph video_raw["video/raw"]
        video_raw_audio["audio"]
        video_raw_frames["frames"]
    end
    subgraph video_chunk["video/chunk"]
        video_chunk_audio["audio"]
        video_chunk_frames["frames"]
    end
    video_raw_audio --> video_chunk_audio
    video_raw_frames --> video_chunk_frames
    style video_raw stroke:#4C78A8,stroke-width:2px
    style video_chunk stroke:#4C78A8,stroke-width:2px
```
