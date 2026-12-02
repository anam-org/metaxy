from __future__ import annotations

import narwhals as nw
import polars as pl
import pyarrow as pa
import pytest
from datafusion import SessionContext
from metaxy import FeatureDep, FeatureGraph, MetadataStore
from metaxy.ext.datafusion import DataFusionEngine, DataFusionStorageConfig
from metaxy.ext.datafusion.versioning import DataFusionVersioningEngine, _wrap_native
from metaxy.models.types import FeatureKey
from metaxy.utils import collect_to_arrow
from metaxy.versioning.types import HashAlgorithm
from metaxy_testing.models import SampleFeature, SampleFeatureSpec
from metaxy_testing.parametric import feature_metadata_strategy

pytestmark = pytest.mark.native


def test_native_engine_writes_to_destination_context() -> None:
    context = SessionContext()
    context.sql('CREATE SCHEMA "MixedCase"').collect()
    engine = DataFusionEngine(context)
    storage = DataFusionStorageConfig(database="MixedCase")
    key = FeatureKey(["records"])

    with engine.session("w"):
        assert engine.connection is context
        engine.write(
            key,
            nw.from_native(pa.table({"id": [1, 2], "Value.label": ["a", "b"], "optional": [10, 20]})),
            storage,
            auto_create_tables=True,
        )
        assert engine.has_feature(key, storage)

        result = engine.read(key, storage, filters=[nw.col("id") > 1], columns=["Value.label"])
        assert result is not None
        assert result.collect().to_dict(as_series=False) == {"Value.label": ["b"]}

        source = SessionContext()
        source.sql('CREATE SCHEMA "MixedCase"').collect()
        source_table = source.from_arrow(pa.table({"Value.label": ["c"], "id": [3]}), name='"MixedCase".records')
        engine.write(
            key,
            _wrap_native(source_table),
            storage,
            auto_create_tables=False,
        )
        appended = engine.read(key, storage)
        assert appended is not None
        assert appended.collect().sort("id").to_dict(as_series=False) == {
            "id": [1, 2, 3],
            "Value.label": ["a", "b", "c"],
            "optional": [10, 20, None],
        }
        assert source.table('"MixedCase".records').to_arrow_table().column("id").to_pylist() == [3]
        assert not context.catalog().schema().table_names()

        empty_key = FeatureKey(["empty"])
        engine.write(
            empty_key,
            _wrap_native(source_table.filter(source_table.column("id") < 0)),
            storage,
            auto_create_tables=True,
        )
        assert engine.has_feature(empty_key, storage)
        empty_result = engine.read(empty_key, storage)
        assert empty_result is not None
        assert empty_result.collect().shape[0] == 0


def test_native_versioning_expressions(graph: FeatureGraph) -> None:
    class Sample(SampleFeature, spec=SampleFeatureSpec(key="df_sample", fields=["value"])):
        pass

    versioning = DataFusionVersioningEngine(graph._get_feature_plan(Sample.spec().key))
    context = SessionContext()
    frame = _wrap_native(context.from_pydict({"id": [2, 1, 3], "Value.label": ["b", "a", "c"], "group": [0, 0, 0]}))
    hashed = versioning.hash_string_column(frame, "Value.label", "digest", HashAlgorithm.MD5)
    assert hashed.sort("id").collect().to_dict(as_series=False)["digest"] == [
        "0cc175b9c0f1b6a831c399e269772661",
        "92eb5ffee6ae2fec3ad71c777531578f",
        "4a8a08f09d37b73795649038408b5f33",
    ]
    xxhashed = versioning.hash_string_column(frame, "Value.label", "digest", HashAlgorithm.XXHASH64)
    assert xxhashed.sort("id").collect().to_dict(as_series=False)["digest"] == [
        "15154266338359012955",
        "8666379929374662555",
        "11806979466381907949",
    ]

    aggregated = versioning.concat_strings_over_groups(frame, "Value.label", "combined", ["group"], ["id"])
    assert aggregated.collect().to_dict(as_series=False)["combined"] == ["a|b|c"] * 3

    mapped = DataFusionVersioningEngine.build_map_column(frame, "mapped", {"field": "Value.label"})
    values = collect_to_arrow(mapped.sort("id")).column("mapped").to_pylist()
    assert values == [[("field", "a")], [("field", "b")], [("field", "c")]]

    extracted = versioning._extract_metadata_fields(mapped, "mapped", {"field": "extracted", "missing": "absent"})
    assert extracted.sort("id").select("extracted", "absent").collect().to_dict(as_series=False) == {
        "extracted": ["a", "b", "c"],
        "absent": [None, None, None],
    }
    assert not versioning._supports_frame(nw.from_native(pl.DataFrame({"value": ["a"]})))


def test_datafusion_store_resolves_reopens_and_soft_deletes(graph: FeatureGraph) -> None:
    class Upstream(SampleFeature, spec=SampleFeatureSpec(key="df_upstream", fields=["value"])):
        pass

    class Downstream(
        SampleFeature,
        spec=SampleFeatureSpec(
            key="df_downstream",
            deps=[FeatureDep(feature=Upstream)],
            fields=["value"],
        ),
    ):
        pass

    samples = feature_metadata_strategy(
        feature_spec=Upstream.spec(),
        feature_version=Upstream.feature_version(),
        project_version=graph.project_version,
        num_rows=3,
    ).example()
    store = MetadataStore(engine=DataFusionEngine())
    assert store.hash_algorithm is HashAlgorithm.XXHASH64

    with graph.use(), store.open("w"):
        root_increment = store.resolve_update(Upstream, samples=samples)
        store.write(Upstream, root_increment.new)
        child_increment = store.resolve_update(Downstream, lazy=True, versioning_engine="native")
        reference = store.resolve_update(Downstream, versioning_engine="polars")
        columns = ["sample_uid", "metaxy_provenance"]
        native_provenance = child_increment.new.select(columns).sort("sample_uid").collect().to_dict(as_series=False)
        assert native_provenance == reference.new.select(columns).sort("sample_uid").to_dict(as_series=False)
        assert all(native_provenance["metaxy_provenance"])
        store.write(Downstream, child_increment.new.to_native())

    with graph.use(), store.open("r"):
        assert store.read(Downstream).collect().to_polars().height == 3

    with graph.use(), store.open("w"):
        assert len(store.resolve_update(Downstream).new) == 0
        store.delete(Upstream, nw.col("sample_uid") == samples["sample_uid"][0])
        assert store.read(Upstream).collect().to_polars().height == 2
        assert store.read(Upstream, include_soft_deleted=True).collect().to_polars().height == 3
        with pytest.raises(NotImplementedError, match="does not support hard deletion"):
            store.delete(Upstream, nw.col("sample_uid") == samples["sample_uid"][1], soft=False)
