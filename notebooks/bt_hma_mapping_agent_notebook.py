# Databricks notebook source
# MAGIC %md
# MAGIC # BT-HMA Mapping Agent (Unity Catalog + BusinessTermEnrichmentAgent)
# MAGIC
# MAGIC This notebook builds and maintains a central Delta table with:
# MAGIC - `bt_column`
# MAGIC - `hma_column`
# MAGIC - `definition`
# MAGIC - `bt_system`
# MAGIC - `hma_system`
# MAGIC - `bt_sample_value`
# MAGIC - `hma_sample_value`
# MAGIC
# MAGIC It discovers metadata from Unity Catalog, creates candidate matches, enriches definitions using
# MAGIC `BusinessTermEnrichmentAgent` from your `data_governance` package, and upserts results into a central mapping table.

# COMMAND ----------
# DBTITLE 1,Runtime Parameters
dbutils.widgets.text("bt_catalog_pattern", "%bt%")
dbutils.widgets.text("hma_catalog_pattern", "%hma%")
dbutils.widgets.text("target_catalog", "governance")
dbutils.widgets.text("target_schema", "mapping")
dbutils.widgets.text("target_table", "bt_hma_central_mapping")
dbutils.widgets.text("project_src_path", "/Workspace/Repos/your_user/New project/src")

# LLM / Business enrichment settings (same client used by BusinessTermEnrichmentAgent)
dbutils.widgets.text("llm_endpoint_url", "")
dbutils.widgets.text("llm_endpoint_mode", "databricks_chat")
dbutils.widgets.text("llm_model", "")
dbutils.widgets.text("llm_token_secret_scope", "")
dbutils.widgets.text("llm_token_secret_key", "")
dbutils.widgets.text("llm_timeout_seconds", "30")
dbutils.widgets.text("llm_temperature", "0.0")
dbutils.widgets.text("llm_max_tokens", "1200")
dbutils.widgets.dropdown("llm_enabled", "true", ["true", "false"])

# Mapping controls
dbutils.widgets.text("min_confidence", "0.75")
dbutils.widgets.text("max_candidates_per_bt", "1")
dbutils.widgets.dropdown("dry_run", "false", ["true", "false"])

# Optional default governance values used by the enrichment agent
dbutils.widgets.text("default_domain", "General")
dbutils.widgets.text("default_owner", "")
dbutils.widgets.text("default_steward", "")
dbutils.widgets.text("default_criticality", "NO-PII")

# COMMAND ----------
# DBTITLE 1,Load Parameters and Imports
from datetime import datetime
import sys

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, BooleanType

bt_catalog_pattern = dbutils.widgets.get("bt_catalog_pattern").strip()
hma_catalog_pattern = dbutils.widgets.get("hma_catalog_pattern").strip()
target_catalog = dbutils.widgets.get("target_catalog").strip()
target_schema = dbutils.widgets.get("target_schema").strip()
target_table = dbutils.widgets.get("target_table").strip()
project_src_path = dbutils.widgets.get("project_src_path").strip()

llm_endpoint_url = dbutils.widgets.get("llm_endpoint_url").strip()
llm_endpoint_mode = dbutils.widgets.get("llm_endpoint_mode").strip()
llm_model = dbutils.widgets.get("llm_model").strip() or None
llm_token_secret_scope = dbutils.widgets.get("llm_token_secret_scope").strip()
llm_token_secret_key = dbutils.widgets.get("llm_token_secret_key").strip()
llm_timeout_seconds = int(dbutils.widgets.get("llm_timeout_seconds").strip())
llm_temperature = float(dbutils.widgets.get("llm_temperature").strip())
llm_max_tokens = int(dbutils.widgets.get("llm_max_tokens").strip())
llm_enabled = dbutils.widgets.get("llm_enabled").strip().lower() == "true"

min_confidence = float(dbutils.widgets.get("min_confidence").strip())
max_candidates_per_bt = int(dbutils.widgets.get("max_candidates_per_bt").strip())
dry_run = dbutils.widgets.get("dry_run").strip().lower() == "true"

default_domain = dbutils.widgets.get("default_domain").strip() or None
default_owner = dbutils.widgets.get("default_owner").strip() or None
default_steward = dbutils.widgets.get("default_steward").strip() or None
default_criticality = dbutils.widgets.get("default_criticality").strip() or "NO-PII"

if max_candidates_per_bt < 1:
    raise ValueError("max_candidates_per_bt must be >= 1")

if not project_src_path:
    raise ValueError("project_src_path is required")

def quote_identifier(name: str) -> str:
    return f"`{name.replace('`', '``')}`"

def quote_fqn(catalog: str, schema: str, table: str) -> str:
    return f"{quote_identifier(catalog)}.{quote_identifier(schema)}.{quote_identifier(table)}"

target_fqn = quote_fqn(target_catalog, target_schema, target_table)
print(f"Target table: {target_catalog}.{target_schema}.{target_table}")
print(f"Dry run: {dry_run}")

# COMMAND ----------
# DBTITLE 1,Import BusinessTermEnrichmentAgent and LLMClient from your project
if project_src_path not in sys.path:
    sys.path.append(project_src_path)

try:
    from data_governance.agents.base import GovernanceRuntime
    from data_governance.agents.business_term_enrichment_agent import BusinessTermEnrichmentAgent
    from data_governance.services.llm_client import LLMClient
except Exception as e:
    raise RuntimeError(
        "Could not import data_governance package. "
        "Set project_src_path to the folder that contains 'data_governance'."
    ) from e

llm_token = None
if llm_token_secret_scope and llm_token_secret_key:
    try:
        llm_token = dbutils.secrets.get(scope=llm_token_secret_scope, key=llm_token_secret_key)
    except Exception as e:
        print(f"Could not read Databricks secret for LLM token, continuing without token: {e}")

llm_client = LLMClient(
    endpoint_url=llm_endpoint_url or None,
    token=llm_token,
    model=llm_model,
    timeout_seconds=llm_timeout_seconds,
    enabled=llm_enabled,
    endpoint_mode=llm_endpoint_mode,
    temperature=llm_temperature,
    max_tokens=llm_max_tokens,
)

runtime_config = {
    "catalog": {
        "default_domain": default_domain,
        "default_owner": default_owner,
        "default_steward": default_steward,
        "default_criticality": default_criticality,
    },
    "tables": {},
    "workspace": {},
}

runtime = GovernanceRuntime(
    spark=spark,
    config=runtime_config,
    run_id=datetime.utcnow().strftime("%Y%m%d%H%M%S"),
    llm_client=llm_client,
)
enrichment_agent = BusinessTermEnrichmentAgent()

print("BusinessTermEnrichmentAgent loaded successfully.")

# COMMAND ----------
# DBTITLE 1,Create Central Schema and Table
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {quote_identifier(target_catalog)}.{quote_identifier(target_schema)}")

spark.sql(
    f"""
    CREATE TABLE IF NOT EXISTS {target_fqn} (
      bt_catalog STRING,
      bt_schema STRING,
      bt_table STRING,
      bt_column STRING,
      bt_data_type STRING,
      hma_catalog STRING,
      hma_schema STRING,
      hma_table STRING,
      hma_column STRING,
      hma_data_type STRING,
      same_data_type BOOLEAN,
      bt_sample_value STRING,
      hma_sample_value STRING,
      definition STRING,
      bt_system STRING,
      hma_system STRING,
      field_example STRING,
      confidence DOUBLE,
      match_method STRING,
      definition_source STRING,
      status STRING,
      created_at TIMESTAMP,
      updated_at TIMESTAMP
    )
    USING DELTA
    TBLPROPERTIES (delta.enableChangeDataFeed = true)
    """
)

# Backward-compatible evolution for an already existing target table.
existing_columns = {
    row["col_name"].lower()
    for row in spark.sql(f"DESCRIBE TABLE {target_fqn}").select("col_name").collect()
    if row["col_name"] and not row["col_name"].startswith("#")
}
required_columns = [
    ("bt_data_type", "STRING"),
    ("hma_data_type", "STRING"),
    ("same_data_type", "BOOLEAN"),
    ("bt_sample_value", "STRING"),
    ("hma_sample_value", "STRING"),
]
for col_name, col_type in required_columns:
    if col_name not in existing_columns:
        spark.sql(f"ALTER TABLE {target_fqn} ADD COLUMNS ({col_name} {col_type})")

# COMMAND ----------
# DBTITLE 1,Read Unity Catalog Metadata

def esc_like(value: str) -> str:
    return value.replace("'", "''")

bt_sql = f"""
SELECT
  table_catalog,
  table_schema,
  table_name,
  column_name,
  data_type,
  comment
FROM system.information_schema.columns
WHERE lower(table_catalog) LIKE lower('{esc_like(bt_catalog_pattern)}')
  AND lower(table_schema) <> 'information_schema'
"""

hma_sql = f"""
SELECT
  table_catalog,
  table_schema,
  table_name,
  column_name,
  data_type,
  comment
FROM system.information_schema.columns
WHERE lower(table_catalog) LIKE lower('{esc_like(hma_catalog_pattern)}')
  AND lower(table_schema) <> 'information_schema'
"""

bt_raw = spark.sql(bt_sql)
hma_raw = spark.sql(hma_sql)

bt_count = bt_raw.count()
hma_count = hma_raw.count()
print(f"BT columns found: {bt_count}")
print(f"HMA columns found: {hma_count}")

if bt_count == 0 or hma_count == 0:
    raise RuntimeError("No BT or HMA columns found. Verify catalog patterns and permissions.")

# COMMAND ----------
# DBTITLE 1,Normalize Metadata

def type_family_expr(type_col: str) -> F.Column:
    lc = F.lower(F.col(type_col))
    return (
        F.when(lc.rlike("tinyint|smallint|int|bigint|float|double|decimal"), F.lit("numeric"))
         .when(lc.rlike("string|varchar|char"), F.lit("string"))
         .when(lc.rlike("date|timestamp"), F.lit("datetime"))
         .when(lc.rlike("boolean"), F.lit("boolean"))
         .when(lc.rlike("binary"), F.lit("binary"))
         .when(lc.rlike("array|map|struct"), F.lit("complex"))
         .otherwise(F.lit("other"))
    )

def prepare_side(df, prefix: str):
    return (
        df
        .withColumnRenamed("table_catalog", f"{prefix}_catalog")
        .withColumnRenamed("table_schema", f"{prefix}_schema")
        .withColumnRenamed("table_name", f"{prefix}_table")
        .withColumnRenamed("column_name", f"{prefix}_column")
        .withColumnRenamed("data_type", f"{prefix}_data_type")
        .withColumnRenamed("comment", f"{prefix}_comment")
        .withColumn(
            f"{prefix}_normalized",
            F.regexp_replace(F.lower(F.col(f"{prefix}_column")), r"[^a-z0-9]", "")
        )
        .withColumn(
            f"{prefix}_tokens",
            F.expr(
                f"filter(split(regexp_replace(lower({prefix}_column), '[^a-z0-9]+', ' '), ' '), x -> x <> '')"
            )
        )
        .withColumn(f"{prefix}_type_family", type_family_expr(f"{prefix}_data_type"))
    )

bt_df = prepare_side(bt_raw, "bt")
hma_df = prepare_side(hma_raw, "hma")

# COMMAND ----------
# DBTITLE 1,Generate Candidate Matches and Score Confidence
# Candidate blocking to avoid a pure cartesian product:
# - token overlap OR first 4 chars of normalized name are equal
candidates = (
    bt_df.alias("b")
    .join(
        hma_df.alias("h"),
        (
            (F.size(F.array_intersect(F.col("b.bt_tokens"), F.col("h.hma_tokens"))) > 0)
            | (F.substring(F.col("b.bt_normalized"), 1, 4) == F.substring(F.col("h.hma_normalized"), 1, 4))
        ),
        "inner",
    )
)

candidates = (
    candidates
    .withColumn(
        "name_similarity",
        F.when(
            F.greatest(F.length("b.bt_normalized"), F.length("h.hma_normalized")) == 0,
            F.lit(0.0),
        ).otherwise(
            1.0
            - (
                F.levenshtein(F.col("b.bt_normalized"), F.col("h.hma_normalized"))
                / F.greatest(F.length("b.bt_normalized"), F.length("h.hma_normalized"))
            )
        ),
    )
    .withColumn("token_intersection", F.size(F.array_intersect(F.col("b.bt_tokens"), F.col("h.hma_tokens"))))
    .withColumn(
        "token_similarity",
        F.when(
            F.greatest(F.size("b.bt_tokens"), F.size("h.hma_tokens")) == 0,
            F.lit(0.0),
        ).otherwise(
            F.col("token_intersection") / F.greatest(F.size("b.bt_tokens"), F.size("h.hma_tokens"))
        ),
    )
    .withColumn(
        "type_score",
        F.when(F.col("b.bt_type_family") == F.col("h.hma_type_family"), F.lit(1.0)).otherwise(F.lit(0.0)),
    )
    .withColumn(
        "confidence",
        F.round(
            0.65 * F.col("name_similarity")
            + 0.25 * F.col("token_similarity")
            + 0.10 * F.col("type_score"),
            4,
        ),
    )
    .where(F.col("confidence") >= F.lit(min_confidence))
)

if candidates.rdd.isEmpty():
    raise RuntimeError(
        f"No matches above min_confidence={min_confidence}. Lower threshold or adjust catalog patterns."
    )

ranking_window = Window.partitionBy(
    "b.bt_catalog", "b.bt_schema", "b.bt_table", "b.bt_column"
).orderBy(F.desc("confidence"), F.desc("token_intersection"), F.desc("name_similarity"))

best_matches = (
    candidates
    .withColumn("rank_in_bt", F.row_number().over(ranking_window))
    .where(F.col("rank_in_bt") <= F.lit(max_candidates_per_bt))
    .select(
        F.col("b.bt_catalog").alias("bt_catalog"),
        F.col("b.bt_schema").alias("bt_schema"),
        F.col("b.bt_table").alias("bt_table"),
        F.col("b.bt_column").alias("bt_column"),
        F.col("b.bt_data_type").alias("bt_data_type"),
        F.col("b.bt_comment").alias("bt_comment"),
        F.col("h.hma_catalog").alias("hma_catalog"),
        F.col("h.hma_schema").alias("hma_schema"),
        F.col("h.hma_table").alias("hma_table"),
        F.col("h.hma_column").alias("hma_column"),
        F.col("h.hma_data_type").alias("hma_data_type"),
        F.col("h.hma_comment").alias("hma_comment"),
        F.col("confidence"),
        F.lit("name+token+type").alias("match_method"),
    )
)

print(f"Candidate matches selected: {best_matches.count()}")
display(best_matches.limit(50))

# COMMAND ----------
# DBTITLE 1,Extract Sample Value for Each BT-HMA Match

def fetch_non_null_sample(catalog: str, schema: str, table: str, column: str):
    query = (
        f"SELECT {quote_identifier(column)} AS v "
        f"FROM {quote_identifier(catalog)}.{quote_identifier(schema)}.{quote_identifier(table)} "
        f"WHERE {quote_identifier(column)} IS NOT NULL LIMIT 1"
    )
    try:
        rows = spark.sql(query).collect()
        if not rows:
            return None
        value = rows[0]["v"]
        return None if value is None else str(value)
    except Exception:
        return None

sample_rows = []
for row in best_matches.select(
    "bt_catalog", "bt_schema", "bt_table", "bt_column",
    "hma_catalog", "hma_schema", "hma_table", "hma_column"
).toLocalIterator():
    bt_sample_value = fetch_non_null_sample(row.bt_catalog, row.bt_schema, row.bt_table, row.bt_column)
    hma_sample_value = fetch_non_null_sample(row.hma_catalog, row.hma_schema, row.hma_table, row.hma_column)

    sample_rows.append((
        row.bt_catalog, row.bt_schema, row.bt_table, row.bt_column,
        row.hma_catalog, row.hma_schema, row.hma_table, row.hma_column,
        bt_sample_value[:2000] if bt_sample_value else None,
        hma_sample_value[:2000] if hma_sample_value else None,
    ))

sample_schema = StructType([
    StructField("bt_catalog", StringType(), False),
    StructField("bt_schema", StringType(), False),
    StructField("bt_table", StringType(), False),
    StructField("bt_column", StringType(), False),
    StructField("hma_catalog", StringType(), False),
    StructField("hma_schema", StringType(), False),
    StructField("hma_table", StringType(), False),
    StructField("hma_column", StringType(), False),
    StructField("bt_sample_value", StringType(), True),
    StructField("hma_sample_value", StringType(), True),
])

sample_df = spark.createDataFrame(sample_rows, schema=sample_schema)

matches_with_sample = (
    best_matches.alias("m")
    .join(
        sample_df.alias("s"),
        on=[
            F.col("m.bt_catalog") == F.col("s.bt_catalog"),
            F.col("m.bt_schema") == F.col("s.bt_schema"),
            F.col("m.bt_table") == F.col("s.bt_table"),
            F.col("m.bt_column") == F.col("s.bt_column"),
            F.col("m.hma_catalog") == F.col("s.hma_catalog"),
            F.col("m.hma_schema") == F.col("s.hma_schema"),
            F.col("m.hma_table") == F.col("s.hma_table"),
            F.col("m.hma_column") == F.col("s.hma_column"),
        ],
        how="left",
    )
    .select(
        "m.*",
        F.col("s.bt_sample_value"),
        F.col("s.hma_sample_value"),
    )
)

# COMMAND ----------
# DBTITLE 1,Create Definition with BusinessTermEnrichmentAgent

enriched_rows = []

for row in matches_with_sample.toLocalIterator():
    source_row = {
        "dataset": f"{row.bt_catalog}.{row.bt_schema}",
        "table_name": row.bt_table,
        "column_name": row.bt_column,
        "data_type": row.bt_data_type,
        "business_term": None,
        "business_definition": row.bt_comment or row.hma_comment,
        "expected_semantic_type": None,
        "category": None,
        "domain": default_domain,
        "content_language": "en",
    }

    try:
        normalized, generated_fields, gen_confidence = enrichment_agent._enrich_row(runtime, source_row)
        definition = normalized.get("business_definition") or row.bt_comment or row.hma_comment or "Definition not available"
        definition_source = "business_term_enrichment_agent" if generated_fields else "metadata_fallback"
        final_conf = float(gen_confidence) if gen_confidence is not None else float(row.confidence)
    except Exception as e:
        definition = row.bt_comment or row.hma_comment or "Definition not available"
        definition_source = f"metadata_fallback_error: {str(e)[:120]}"
        final_conf = float(row.confidence)

    same_data_type = None
    if row.bt_data_type and row.hma_data_type:
        same_data_type = row.bt_data_type.strip().lower() == row.hma_data_type.strip().lower()

    field_example = row.bt_sample_value or row.hma_sample_value

    enriched_rows.append((
        row.bt_catalog,
        row.bt_schema,
        row.bt_table,
        row.bt_column,
        row.bt_data_type,
        row.hma_catalog,
        row.hma_schema,
        row.hma_table,
        row.hma_column,
        row.hma_data_type,
        same_data_type,
        row.bt_sample_value,
        row.hma_sample_value,
        definition,
        row.bt_catalog,
        row.hma_catalog,
        field_example,
        final_conf,
        row.match_method,
        definition_source,
        "pending_review",
    ))

enriched_schema = StructType([
    StructField("bt_catalog", StringType(), False),
    StructField("bt_schema", StringType(), False),
    StructField("bt_table", StringType(), False),
    StructField("bt_column", StringType(), False),
    StructField("bt_data_type", StringType(), True),
    StructField("hma_catalog", StringType(), False),
    StructField("hma_schema", StringType(), False),
    StructField("hma_table", StringType(), False),
    StructField("hma_column", StringType(), False),
    StructField("hma_data_type", StringType(), True),
    StructField("same_data_type", BooleanType(), True),
    StructField("bt_sample_value", StringType(), True),
    StructField("hma_sample_value", StringType(), True),
    StructField("definition", StringType(), True),
    StructField("bt_system", StringType(), True),
    StructField("hma_system", StringType(), True),
    StructField("field_example", StringType(), True),
    StructField("confidence", DoubleType(), True),
    StructField("match_method", StringType(), True),
    StructField("definition_source", StringType(), True),
    StructField("status", StringType(), True),
])

final_df = (
    spark.createDataFrame(enriched_rows, schema=enriched_schema)
    .withColumn("created_at", F.current_timestamp())
    .withColumn("updated_at", F.current_timestamp())
)

display(final_df.limit(100))

# COMMAND ----------
# DBTITLE 1,Upsert into Central Delta Table
if dry_run:
    print("Dry run enabled. No MERGE executed.")
else:
    final_df.createOrReplaceTempView("stg_bt_hma_mapping")
    spark.sql(
        f"""
        MERGE INTO {target_fqn} AS t
        USING stg_bt_hma_mapping AS s
        ON  t.bt_catalog = s.bt_catalog
        AND t.bt_schema  = s.bt_schema
        AND t.bt_table   = s.bt_table
        AND t.bt_column  = s.bt_column
        AND t.hma_catalog = s.hma_catalog
        AND t.hma_schema  = s.hma_schema
        AND t.hma_table   = s.hma_table
        AND t.hma_column  = s.hma_column
        WHEN MATCHED THEN UPDATE SET
          t.bt_data_type = s.bt_data_type,
          t.hma_data_type = s.hma_data_type,
          t.same_data_type = s.same_data_type,
          t.bt_sample_value = s.bt_sample_value,
          t.hma_sample_value = s.hma_sample_value,
          t.definition = s.definition,
          t.bt_system = s.bt_system,
          t.hma_system = s.hma_system,
          t.field_example = s.field_example,
          t.confidence = s.confidence,
          t.match_method = s.match_method,
          t.definition_source = s.definition_source,
          t.status = s.status,
          t.updated_at = current_timestamp()
        WHEN NOT MATCHED THEN INSERT (
          bt_catalog,
          bt_schema,
          bt_table,
          bt_column,
          bt_data_type,
          hma_catalog,
          hma_schema,
          hma_table,
          hma_column,
          hma_data_type,
          same_data_type,
          bt_sample_value,
          hma_sample_value,
          definition,
          bt_system,
          hma_system,
          field_example,
          confidence,
          match_method,
          definition_source,
          status,
          created_at,
          updated_at
        ) VALUES (
          s.bt_catalog,
          s.bt_schema,
          s.bt_table,
          s.bt_column,
          s.bt_data_type,
          s.hma_catalog,
          s.hma_schema,
          s.hma_table,
          s.hma_column,
          s.hma_data_type,
          s.same_data_type,
          s.bt_sample_value,
          s.hma_sample_value,
          s.definition,
          s.bt_system,
          s.hma_system,
          s.field_example,
          s.confidence,
          s.match_method,
          s.definition_source,
          s.status,
          current_timestamp(),
          current_timestamp()
        )
        """
    )
    print("MERGE completed.")

# COMMAND ----------
# DBTITLE 1,Validation Query
spark.sql(
    f"""
    SELECT
      bt_column,
      hma_column,
      bt_data_type,
      hma_data_type,
      same_data_type,
      bt_sample_value,
      hma_sample_value,
      definition,
      bt_system,
      hma_system,
      field_example,
      confidence,
      status,
      updated_at
    FROM {target_fqn}
    ORDER BY updated_at DESC, confidence DESC
    LIMIT 200
    """
)
