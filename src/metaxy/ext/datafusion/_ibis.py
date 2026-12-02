"""Compatibility for the scalar UDF API used by released Ibis versions."""

from inspect import getmembers, isfunction, signature
from typing import Any, cast, get_type_hints

from datafusion import ScalarUDF, SessionContext, __version__, udf
from ibis.backends import datafusion as ibis_datafusion  # noqa: TID253
from ibis.backends.datafusion import udfs  # noqa: TID253
from ibis.expr import datatypes as dt  # noqa: TID253
from ibis.expr import operations as ops  # noqa: TID253
from ibis.formats.pyarrow import PyArrowType  # noqa: TID253
from packaging.version import Version


class _CompatibleBackend(ibis_datafusion.Backend):
    # DataFusion 52 renamed the type keywords. Positional arguments work with
    # both APIs. Ibis implemented the same compatibility in ibis-project/ibis#12028.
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
    if Version(__version__) < Version("52") or hasattr(ibis_datafusion, "_scalar_udf"):
        backend = ibis_datafusion.Backend
    else:
        backend = _CompatibleBackend
    return cast(ibis_datafusion.Backend, backend().connect(context))
