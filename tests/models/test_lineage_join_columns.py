from metaxy import LineageRelationship


def test_existing_lineage_relationships_use_plan_join_columns() -> None:
    relationships = (
        LineageRelationship.identity().relationship,
        LineageRelationship.aggregation(on=["doc_id"]).relationship,
        LineageRelationship.expansion(on=["doc_id"]).relationship,
    )

    assert all(relationship._get_join_columns() is None for relationship in relationships)
