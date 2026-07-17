ARG DUCKDB_VERSION=1.5.6

FROM duckdb/duckdb:${DUCKDB_VERSION} AS duckdb-extensions
COPY duckdb-extensions.sql /duckdb-extensions.sql
RUN ["/duckdb", "-init", "/duckdb-extensions.sql", "-c", "SELECT 1"]

FROM python:3.12-slim
ARG DUCKDB_VERSION
COPY --from=duckdb-extensions /root/.duckdb /root/.duckdb
# Ibis 12 generates invalid SQL when creating tables in this DuckLake example.
RUN pip install --no-cache-dir "duckdb==${DUCKDB_VERSION}" "ibis-framework<12" "metaxy[duckdb]"
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir --no-deps .
