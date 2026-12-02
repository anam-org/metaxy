```shell
$ python src/example_basic/pipeline.py
```

```
Graph project_version: 65c50755
Metadata already exists for feature examples/parent (feature_version: 7de0f5e8...)
Skipping write to avoid duplicates
Pipeline
============================================================

[1/2] Computing parent feature...

[2/2] Computing child feature...
Graph project_version: 65c50755

📊 Computing examples/child...
  feature_version: b10ea448
Identified: 0 new samples, 0 samples with new provenance_by_field

📋 Child provenance_by_field:
  sample_uid=1: {'predictions': '24503967'}
  sample_uid=2: {'predictions': '24458329'}
  sample_uid=3: {'predictions': '26963083'}

No changes detected (idempotent)

✅ Pipeline complete!
```
