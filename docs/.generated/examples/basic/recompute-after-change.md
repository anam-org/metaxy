```shell
$ python src/example_basic/pipeline.py
```

```
Graph project_version: c423d51a
Written 3 rows for feature examples/parent
Pipeline
============================================================

[1/2] Computing parent feature...

[2/2] Computing child feature...
Graph project_version: c423d51a

📊 Computing examples/child...
  feature_version: e5b92b18
Identified: 3 new samples, 0 samples with new provenance_by_field
✓ Materialized 3 new samples

📋 Child provenance_by_field:
  sample_uid=3: {'predictions': '26963083'}
  sample_uid=1: {'predictions': '24503967'}
  sample_uid=2: {'predictions': '24458329'}


✅ Pipeline complete!
```
