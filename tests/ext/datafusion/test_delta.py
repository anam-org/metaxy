from pathlib import Path

import narwhals as nw
import polars as pl
import pytest
from datafusion import SessionContext
from deltalake import DeltaTable
from metaxy import FeatureDep, FeatureGraph, MetadataStore
from metaxy.ext.datafusion import DataFusionEngine
from metaxy.ext.polars.handlers.delta import DeltaStorageConfig
from metaxy.utils import collect_to_polars
from metaxy_testing.models import SampleFeature, SampleFeatureSpec


@pytest.mark.ibis
def test_datafusion_hard_delete_commits_to_delta(tmp_path: Path, graph: FeatureGraph) -> None:
    class Upstream(SampleFeature, spec=SampleFeatureSpec(key="upstream", fields=["value"])):
        pass

    class Downstream(
        SampleFeature,
        spec=SampleFeatureSpec(key="downstream", deps=[FeatureDep(feature=Upstream)], fields=["value"]),
    ):
        pass

    storage = DeltaStorageConfig(location=str(tmp_path))
    context = SessionContext()
    store = MetadataStore(engine=DataFusionEngine(context), storage=storage, versioning_engine="native")
    uri = str(storage.resolve(Upstream.spec().key).uri)
    with graph.use(), store.open("w"):
        store.write(
            Upstream,
            pl.DataFrame({"sample_uid": [1, 2], "metaxy_provenance_by_field": [{"value": "a"}, {"value": "b"}]}),
        )
        before = store.read(Upstream)
        assert before.implementation is nw.Implementation.IBIS
        assert len(store.resolve_update(Downstream).new) == 2
        delta_version = DeltaTable(uri).version()

        store.delete(Upstream, nw.col("sample_uid") == 1, soft=False)
        assert collect_to_polars(before)["sample_uid"].sort().to_list() == [1, 2]
        assert collect_to_polars(store.read(Upstream, include_soft_deleted=True))["sample_uid"].to_list() == [2]
        assert len(store.resolve_update(Downstream).new) == 1

    persisted = DeltaTable(uri)
    assert persisted.version() == delta_version + 1
    assert persisted.to_pyarrow_dataset().to_table(columns=["sample_uid"])["sample_uid"].to_pylist() == [2]
    with graph.use(), MetadataStore(engine=DataFusionEngine(), storage=storage).open("w") as reopened:
        assert collect_to_polars(reopened.read(Upstream))["sample_uid"].to_list() == [2]
        reopened.delete(Upstream, None, soft=False, with_feature_history=True)
    assert DeltaTable(uri).to_pyarrow_dataset().count_rows() == 0
    assert context.catalog().schema().table_names() == set()
