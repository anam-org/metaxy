```mermaid
flowchart LR
    subgraph video_chunk["video/chunk"]
        video_chunk_audio["audio"]
        video_chunk_frames["frames"]
    end
    subgraph video_faces["video/faces"]
        video_faces_faces["faces"]
    end
    video_chunk_frames --> video_faces_faces
    style video_chunk stroke:#4C78A8,stroke-width:2px
    style video_faces stroke:#4C78A8,stroke-width:2px
```
