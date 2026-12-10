"""Compatibility between Ibis and DataFusion."""

from inspect import getmembers, isfunction, signature
from typing import Any, cast, get_type_hints

from datafusion import ScalarUDF, SessionContext, udf
from ibis.backends import datafusion as ibis_datafusion  # noqa: TID253
from ibis.backends.datafusion import udfs  # noqa: TID253
from ibis.backends.sql.compilers.datafusion import DataFusionCompiler  # noqa: TID253
from ibis.expr import datatypes as dt  # noqa: TID253
from ibis.expr import operations as ops  # noqa: TID253
from ibis.formats.pyarrow import PyArrowType  # noqa: TID253
from sqlglot import exp


class _Compiler(DataFusionCompiler):
    def visit_IdenticalTo(self, op: ops.IdenticalTo, *, left: exp.Expression, right: exp.Expression) -> exp.Paren:
        # Parentheses keep a following AND or OR out of the comparison's right operand.
        # Remove when the supported floor, DataFusion 55, rises to DataFusion 56: it ships sqlparser 0.63.0,
        # the first release with apache/datafusion-sqlparser-rs#2436.
        return exp.Paren(this=super().visit_IdenticalTo(op, left=left, right=right))


class _Backend(ibis_datafusion.Backend):
    compiler = _Compiler()


class _CompatibleBackend(_Backend):
    # DataFusion 52 renamed the UDF type keywords that released Ibis versions pass.
    # Positional arguments avoid them. Ibis fixes this in ibis-project/ibis#12028.
    def _register_builtin_udfs(self) -> None:
        for name, function in getmembers(udfs, isfunction):
            if name.startswith("_") or function.__module__ != udfs.__name__:
                continue
            annotations = get_type_hints(function)
            input_types = [PyArrowType.from_ibis(dt.dtype(annotations[arg])) for arg in signature(function).parameters]
            return_type = PyArrowType.from_ibis(dt.dtype(annotations["return"]))
            self.con.register_udf(udf(function, input_types, return_type, "immutable", name))

    def _compile_pyarrow_udf(self, udf_node: Any) -> ScalarUDF:
        return udf(
            udf_node.__func__,
            [PyArrowType.from_ibis(arg.dtype) for arg in udf_node.args],
            PyArrowType.from_ibis(udf_node.dtype),
            getattr(udf_node, "__config__", {}).get("volatility", "volatile"),
            udf_node.__func_name__,
        )

    def _compile_elementwise_udf(self, udf_node: ops.ElementWiseVectorizedUDF) -> ScalarUDF:
        return udf(
            udf_node.func,
            [PyArrowType.from_ibis(dtype) for dtype in udf_node.input_type],
            PyArrowType.from_ibis(udf_node.return_type),
            "volatile",
            udf_node.func.__name__,
        )


def connect(context: SessionContext) -> ibis_datafusion.Backend:
    backend = _Backend if hasattr(ibis_datafusion, "_scalar_udf") else _CompatibleBackend
    return cast(ibis_datafusion.Backend, backend().connect(context))
