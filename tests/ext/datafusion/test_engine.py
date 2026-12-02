from __future__ import annotations

import ibis
import narwhals as nw
import pyarrow as pa
import pytest
from datafusion import SessionContext
from metaxy import FeatureDep, FeatureGraph, MetadataStore
from metaxy.ext.datafusion import DataFusionEngine
from metaxy.ext.datafusion.engine import DataFusionVersioningEngine
from metaxy.ext.ibis.engine import IbisStorageConfig
from metaxy.models.types import FeatureKey
from metaxy.utils import collect_to_arrow
from metaxy.versioning.types import HashAlgorithm
from metaxy_testing.models import SampleFeature, SampleFeatureSpec
from metaxy_testing.parametric import feature_metadata_strategy

pytestmark = pytest.mark.ibis


def test_datafusion_engine_uses_shared_context_and_executes_hashes() -> None:
    context = SessionContext()
    engine = DataFusionEngine(context)
    table_key = FeatureKey(["shared"])

    with engine.session("w"):
        assert engine.connection.con is context
        engine.connection.create_table("registered", {"value": ["a"]})
        assert "registered" in engine.connection.list_tables()

        ibis_table = engine.connection.table("registered")
        hash_functions = engine._create_hash_functions()
        hashes = ibis_table.select(
            md5=hash_functions[HashAlgorithm.MD5](ibis_table.value),
            xxhash64=hash_functions[HashAlgorithm.XXHASH64](ibis_table.value),
        )
        assert hashes.to_pyarrow().to_pylist() == [
            {"md5": "0cc175b9c0f1b6a831c399e269772661", "xxhash64": "15154266338359012955"}
        ]

        storage = IbisStorageConfig()
        engine.write(
            table_key,
            nw.from_native(ibis.memtable({"value": ["xyz"]})),
            storage,
            auto_create_tables=True,
        )
        result = engine.read(table_key, storage)
        assert result is not None
        assert result.collect().to_dict(as_series=False) == {"value": ["xyz"]}

        map_key = FeatureKey(["struct_input"])
        engine.write(
            map_key,
            nw.from_native(
                ibis.memtable(
                    {
                        "sample_uid": [1, 2],
                        "metaxy_provenance_by_field": [
                            {"frames": "h1", "audio": "h2"},
                            {"frames": "h3", "audio": "h4"},
                        ],
                    }
                )
            ),
            storage,
            auto_create_tables=True,
        )
        map_result = engine.read(map_key, storage)
        assert map_result is not None
        arrow_table = collect_to_arrow(map_result).sort_by("sample_uid")
        assert pa.types.is_map(arrow_table.schema.field("metaxy_provenance_by_field").type)
        values = arrow_table.column("metaxy_provenance_by_field")
        assert dict(values[0].as_py()) == {"frames": "h1", "audio": "h2"}
        assert dict(values[1].as_py()) == {"frames": "h3", "audio": "h4"}


def test_datafusion_engine_default_hash_algorithm_is_md5() -> None:
    assert DataFusionEngine().get_default_hash_algorithm() is HashAlgorithm.MD5


def test_datafusion_versioning_maps_multivalue_rows_with_nulls() -> None:
    with DataFusionEngine().session("w") as engine:
        frame = nw.from_native(
            engine.connection.create_table("map_input", {"source": ["x", None, "z"]}), eager_only=False
        )

        result = DataFusionVersioningEngine.build_map_column(frame, "mapped", {"field": "source"}).collect()

    assert result.to_dict(as_series=False)["mapped"] == [[("field", "x")], [("field", None)], [("field", "z")]]


def test_datafusion_hard_delete_is_explicitly_unsupported_and_preserves_rows() -> None:
    engine = DataFusionEngine()
    storage = IbisStorageConfig()
    key = FeatureKey(["delete_test"])

    with engine.session("w"):
        engine.write(
            key,
            nw.from_native(ibis.memtable({"value": [1, 2, None, 3]})),
            storage,
            auto_create_tables=True,
        )
        with pytest.raises(NotImplementedError, match="does not support hard deletion"):
            engine.delete(key, storage, [nw.col("value") > 1])
        remaining = engine.read(key, storage)
        assert remaining is not None
        assert remaining.collect().sort("value", nulls_last=True).to_dict(as_series=False) == {"value": [1, 2, 3, None]}


def test_datafusion_store_resolves_and_reopens_with_native_versioning(graph: FeatureGraph) -> None:
    class Upstream(SampleFeature, spec=SampleFeatureSpec(key="upstream", fields=["value"])):
        pass

    class Downstream(
        SampleFeature,
        spec=SampleFeatureSpec(
            key="downstream",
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
    store = MetadataStore(engine=DataFusionEngine(), hash_algorithm=HashAlgorithm.XXHASH64)

    with graph.use(), store.open("w"):
        root_increment = store.resolve_update(Upstream, samples=samples)
        store.write(Upstream, root_increment.new)
        child_increment = store.resolve_update(Downstream)
        assert len(child_increment.new) == 3
        store.write(Downstream, child_increment.new)

    with graph.use(), store.open("r"):
        child_rows = store.read(Downstream).collect().to_polars()
        assert child_rows.height == 3

    with graph.use(), store.open("w"):
        assert len(store.resolve_update(Downstream).new) == 0
        store.delete(Upstream, nw.col("sample_uid") == samples["sample_uid"][0])
        assert store.read(Upstream).collect().to_polars().height == 2
        assert store.read(Upstream, include_soft_deleted=True).collect().to_polars().height == 3
        with pytest.raises(NotImplementedError, match="does not support hard deletion"):
            store.delete(
                Upstream,
                nw.col("sample_uid") == samples["sample_uid"][1],
                soft=False,
                with_feature_history=True,
                with_sample_history=True,
            )
        assert store.read(Upstream, include_soft_deleted=True).collect().to_polars().height == 3

    with graph.use(), store.open("r"):
        assert store.read(Upstream).collect().to_polars().height == 2
