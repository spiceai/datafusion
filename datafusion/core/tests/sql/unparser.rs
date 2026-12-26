// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! SQL Unparser Roundtrip Integration Tests
//!
//! This module tests the [`Unparser`] by running queries through a complete roundtrip:
//! the original SQL is parsed into a logical plan, unparsed back to SQL, then that
//! generated SQL is parsed and executed. The results are compared to verify semantic
//! equivalence.
//!
//! ## Test Strategy
//!
//! Uses real-world benchmark queries (TPC-H and Clickbench) to validate that:
//! 1. The unparser produces syntactically valid SQL
//! 2. The unparsed SQL is semantically equivalent (produces identical results)
//!
//! ## Query Suites
//!
//! - **TPC-H**: Standard decision-support benchmark with 22 complex analytical queries
//! - **Clickbench**: Web analytics benchmark with 43 queries against a denormalized schema
//!
//! [`Unparser`]: datafusion_sql::unparser::Unparser

use std::fs::ReadDir;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::RecordBatch;
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{DataFusionError, Result};
use datafusion::datasource::empty::EmptyTable;
use datafusion::optimizer::{
    OptimizerRule, single_distinct_to_groupby::SingleDistinctToGroupBy,
};
use datafusion::prelude::{ParquetReadOptions, SessionContext, cast, col, make_array};
use datafusion_catalog::memory::MemorySchemaProvider;
use datafusion_catalog::{CatalogProvider, MemoryCatalogProvider, SchemaProvider};
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{Column, DFSchemaRef};
use datafusion_expr::{Expr, Extension, LogicalPlan, UserDefinedLogicalNodeCore};
use datafusion_sql::sqlparser::ast;
use datafusion_sql::unparser::dialect::{
    BigQueryDialect, CustomDialectBuilder, DefaultDialect, Dialect, DuckDBDialect,
    MySqlDialect, PostgreSqlDialect, SnowflakeDialect, SqliteDialect,
};
use datafusion_sql::unparser::{Unparser, plan_to_sql};
use itertools::Itertools;
use recursive::{set_minimum_stack_size, set_stack_allocation_size};

/// Optimized recursive join inputs must keep their definition at the statement
/// root, including when a projection or repeated reference creates a subquery.
#[tokio::test]
async fn bigquery_optimized_recursive_cte_roundtrip() -> Result<()> {
    use datafusion_sql::unparser::dialect::BigQueryDialect;

    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t AS SELECT * FROM (VALUES (1), (2), (3)) AS rows(id)")
        .await?
        .collect()
        .await?;
    for query in [
        "WITH RECURSIVE g AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM g WHERE n < 3) \
         SELECT t.id FROM t JOIN (SELECT n FROM g) gg ON t.id = gg.n ORDER BY t.id",
        "WITH RECURSIVE g AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM g WHERE n < 3) \
         SELECT a.n, b.n FROM (SELECT n FROM g WHERE n > 1) a \
         JOIN (SELECT n FROM g WHERE n < 3) b ON a.n = b.n",
        "WITH RECURSIVE g(n) AS (SELECT CAST(0 AS BIGINT) AS n UNION ALL \
         SELECT n + 24 FROM g WHERE n < 72) \
         SELECT grid.n FROM g grid JOIN t ON grid.n = t.id * 24 ORDER BY grid.n",
    ] {
        let expected = ctx.sql(query).await?.collect().await?;
        let plan = ctx.sql(query).await?.into_optimized_plan()?;
        let sql = Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string();
        assert!(sql.starts_with("WITH RECURSIVE"), "{sql}");
        assert_eq!(sql.matches("WITH RECURSIVE").count(), 1, "{sql}");
        assert_eq!(sql.matches("`g` AS (").count(), 1, "{sql}");
        let actual = ctx.sql(&sql).await?.collect().await?;
        assert_eq!(actual, expected, "{sql}");
    }
    Ok(())
}

/// Paths to benchmark query files (supports running from repo root or different working directories).
const BENCHMARK_PATHS: &[&str] = &["../../benchmarks/", "./benchmarks/"];

/// Reads all `.sql` files from a directory and converts them to test queries.
///
/// Skips files that:
/// - Are not regular files
/// - Don't have a `.sql` extension
/// - Contain multiple SQL statements (indicated by `;\n`)
///
/// Multi-statement files are skipped because the unparser doesn't support
/// DML statements like `CREATE VIEW` that appear in multi-statement Clickbench queries.
fn iterate_queries(dir: ReadDir) -> Vec<TestQuery> {
    let mut queries = vec![];
    for entry in dir.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        let path = entry.path();
        let Some(ext) = path.extension() else {
            continue;
        };
        if ext != "sql" {
            continue;
        }
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        if let Ok(mut contents) = std::fs::read_to_string(entry.path()) {
            // If the query contains ;\n it has DML statements like CREATE VIEW which the unparser doesn't support; skip it
            contents = contents.trim().to_string();
            if contents.contains(";\n") {
                println!("Skipping query with multiple statements: {name}");
                continue;
            }
            queries.push(TestQuery {
                sql: contents,
                name,
            });
        }
    }
    queries
}

/// A SQL query loaded from a benchmark file for roundtrip testing.
///
/// Each query is identified by its filename (without extension) and contains
/// the full SQL text to be tested.
struct TestQuery {
    /// The SQL query text to test.
    sql: String,
    /// The query identifier (typically the filename without .sql extension).
    name: String,
}

/// Collect SQL for Clickbench queries.
fn clickbench_queries() -> Vec<TestQuery> {
    let mut queries = vec![];
    for path in BENCHMARK_PATHS {
        let dir = format!("{path}queries/clickbench/queries/");
        println!("Reading Clickbench queries from {dir}");
        if let Ok(dir) = std::fs::read_dir(dir) {
            let read = iterate_queries(dir);
            println!("Found {} Clickbench queries", read.len());
            queries.extend(read);
        }
    }
    queries.sort_unstable_by_key(|q| {
        q.name
            .split('q')
            .next_back()
            .and_then(|num| num.parse::<u32>().ok())
    });
    queries
}

/// Collect SQL for TPC-H queries.
fn tpch_queries() -> Vec<TestQuery> {
    let mut queries = vec![];
    for path in BENCHMARK_PATHS {
        let dir = format!("{path}queries/");
        println!("Reading TPC-H queries from {dir}");
        if let Ok(dir) = std::fs::read_dir(dir) {
            let read = iterate_queries(dir);
            queries.extend(read);
        }
    }
    println!("Total TPC-H queries found: {}", queries.len());
    queries.sort_unstable_by_key(|q| q.name.clone());
    queries
}

/// Create a new SessionContext for testing that has all Clickbench tables registered.
///
/// Registers the raw Parquet as `hits_raw`, then creates a `hits` view that
/// casts `EventDate` from UInt16 (day-offset) to DATE. This mirrors the
/// approach used by the benchmark runner in `benchmarks/src/clickbench.rs`.
async fn clickbench_test_context() -> Result<SessionContext> {
    let ctx = SessionContext::new();
    ctx.register_parquet(
        "hits_raw",
        "tests/data/clickbench_hits_10.parquet",
        ParquetReadOptions::default(),
    )
    .await?;
    ctx.sql(
        r#"CREATE VIEW hits AS
           SELECT * EXCEPT ("EventDate"),
                  CAST(CAST("EventDate" AS INTEGER) AS DATE) AS "EventDate"
           FROM hits_raw"#,
    )
    .await?;
    // Sanity check we found the table by querying its schema
    let df = ctx.sql("SELECT * FROM hits LIMIT 1").await?;
    assert!(
        !df.schema().fields().is_empty(),
        "Clickbench 'hits' table not registered correctly"
    );
    Ok(ctx)
}

/// Create a new SessionContext for testing that has all TPC-H tables registered.
async fn tpch_test_context() -> Result<SessionContext> {
    let ctx = SessionContext::new();
    let data_dir = "tests/data/";
    // All tables have the pattern "tpch_<table_name>_small.parquet"
    for table in [
        "customer", "lineitem", "nation", "orders", "part", "partsupp", "region",
        "supplier",
    ] {
        let path = format!("{data_dir}tpch_{table}_small.parquet");
        ctx.register_parquet(table, &path, ParquetReadOptions::default())
            .await?;
        // Sanity check we found the table by querying it's schema, it should not be empty
        // Otherwise if the path is wrong the tests will all fail in confusing ways
        let df = ctx.sql(&format!("SELECT * FROM {table} LIMIT 1")).await?;
        assert!(
            !df.schema().fields().is_empty(),
            "TPC-H '{table}' table not registered correctly"
        );
    }
    Ok(ctx)
}

/// Sorts record batches by all columns for deterministic comparison.
///
/// When comparing query results, we need a canonical ordering so that
/// semantically equivalent results compare as equal. This function sorts
/// by all columns in the schema to achieve that.
async fn sort_batches(
    ctx: &SessionContext,
    batches: Vec<RecordBatch>,
) -> Result<Vec<RecordBatch>> {
    let mut df = ctx.read_batches(batches)?;
    let schema = df.schema().as_arrow().clone();
    let sort_exprs = schema
        .fields()
        .iter()
        // Use Column directly, col() causes the column names to be normalized to lowercase
        .map(|f| {
            Expr::Column(Column::new_unqualified(f.name().to_string())).sort(true, false)
        })
        .collect_vec();
    if !sort_exprs.is_empty() {
        df = df.sort(sort_exprs)?;
    }
    df.collect().await
}

const ISSUE_22961_QUERY: &str = r#"
SELECT * FROM
(
SELECT
        item_id,
        order_id,
        product_id,
        quantity,
        unit_price,
        quantity * unit_price AS line_total
    FROM
        "warehouse"."main"."order_items"
) oi
JOIN (
    SELECT
        order_id,
        customer_id,
        order_date,
        lower(STATUS) AS STATUS,
        lower(channel) AS channel,
        coalesce(discount_pct, 0) AS discount_pct,
        coalesce(shipping_cost, 0) AS shipping_cost,
        STATUS IN ('completed', 'shipped') AS is_fulfilled
    FROM
        "warehouse"."main"."orders"
) o USING (order_id)
JOIN (
    SELECT
        p.product_id,
        p.category_id,
        p.sku,
        p.name AS product_name,
        p.price,
        p.cost,
        p.weight_kg,
        p.is_active,
        p.stock_qty,
        round(p.price - p.cost, 2) AS gross_margin,
        round((p.price - p.cost) / nullif(p.price, 0), 4) AS margin_pct,
        c.name AS category_name
    FROM
        "warehouse"."main"."products" p
        LEFT JOIN "warehouse"."main"."categories" c USING (category_id)
) p USING (product_id)
"#;

fn issue_22961_context() -> Result<SessionContext> {
    let ctx = SessionContext::new();

    let schema_provider = Arc::new(MemorySchemaProvider::new());
    schema_provider.register_table(
        "order_items".to_string(),
        Arc::new(EmptyTable::new(Arc::new(Schema::new(vec![
            Field::new("item_id", DataType::Int32, false),
            Field::new("order_id", DataType::Int32, true),
            Field::new("product_id", DataType::Int32, true),
            Field::new("quantity", DataType::Int32, true),
            Field::new("unit_price", DataType::Decimal128(10, 2), true),
        ])))),
    )?;
    schema_provider.register_table(
        "orders".to_string(),
        Arc::new(EmptyTable::new(Arc::new(Schema::new(vec![
            Field::new("order_id", DataType::Int32, false),
            Field::new("customer_id", DataType::Int32, true),
            Field::new("order_date", DataType::Date32, true),
            Field::new("status", DataType::Utf8, true),
            Field::new("channel", DataType::Utf8, true),
            Field::new("discount_pct", DataType::Decimal128(5, 2), true),
            Field::new("shipping_cost", DataType::Decimal128(8, 2), true),
        ])))),
    )?;
    schema_provider.register_table(
        "products".to_string(),
        Arc::new(EmptyTable::new(Arc::new(Schema::new(vec![
            Field::new("product_id", DataType::Int32, false),
            Field::new("category_id", DataType::Int32, true),
            Field::new("sku", DataType::Utf8, true),
            Field::new("name", DataType::Utf8, true),
            Field::new("price", DataType::Decimal128(10, 2), true),
            Field::new("cost", DataType::Decimal128(10, 2), true),
            Field::new("weight_kg", DataType::Decimal128(6, 3), true),
            Field::new("is_active", DataType::Boolean, true),
            Field::new("stock_qty", DataType::Int32, true),
        ])))),
    )?;
    schema_provider.register_table(
        "categories".to_string(),
        Arc::new(EmptyTable::new(Arc::new(Schema::new(vec![
            Field::new("category_id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("parent_id", DataType::Int32, true),
            Field::new("display_rank", DataType::Int32, true),
        ])))),
    )?;

    let catalog = Arc::new(MemoryCatalogProvider::new());
    catalog.register_schema("main", schema_provider)?;
    ctx.register_catalog("warehouse", catalog);

    Ok(ctx)
}

#[tokio::test]
async fn optimized_duckdb_unparse_preserves_derived_table_scope() -> Result<()> {
    let ctx = issue_22961_context()?;
    let plan = ctx.sql(ISSUE_22961_QUERY).await?.into_optimized_plan()?;
    let dialect = DuckDBDialect::new();
    let unparser = Unparser::new(&dialect);
    let sql = unparser.plan_to_sql(&plan)?.to_string();

    assert!(!sql.contains(r#""o"."__common_expr_1""#));
    assert!(!sql.contains(r#""o"."__common_expr_2""#));
    assert!(sql.contains(
        r#"ON "oi"."order_id" = "o"."order_id" INNER JOIN (SELECT "p"."product_id""#
    ));

    Ok(())
}

// https://github.com/apache/datafusion/issues/23138
//
// CSE on `coalesce(discount_pct, 0)` factors a shared CAST into an extra inner
// projection, so `SubqueryAlias: o` ends up over two stacked projections. When
// the unparser renders that as nested derived tables it must qualify the
// pass-through `order_id` with a name in scope at each level -- it must not
// rebase it to the outer subquery alias `o`, which is not visible inside the
// inner derived table.
const ISSUE_23138_QUERY: &str = r#"
SELECT * FROM
(
    SELECT order_id FROM "warehouse"."main"."order_items"
) oi
JOIN (
    SELECT order_id, coalesce(discount_pct, 0) AS discount_pct_2
    FROM "warehouse"."main"."orders"
) o USING (order_id)
"#;

#[tokio::test]
async fn optimized_duckdb_unparse_qualifies_nested_passthrough_column() -> Result<()> {
    let ctx = issue_22961_context()?;
    let plan = ctx.sql(ISSUE_23138_QUERY).await?.into_optimized_plan()?;
    let dialect = DuckDBDialect::new();
    let unparser = Unparser::new(&dialect);
    let sql = unparser.plan_to_sql(&plan)?.to_string();

    // The pass-through `order_id` of the intermediate derived table is a bare
    // column read from the derived table below it, not rebased to the base-table
    // alias `o` one level deeper. The bug emitted `"o"."order_id"` there; the
    // fix emits a bare column. The derived table below is itself named `o`,
    // after the one relation its outputs come from.
    let expected = concat!(
        r#"SELECT "o"."order_id", "o"."discount_pct_2" "#,
        r#"FROM "warehouse"."main"."order_items" AS "oi" "#,
        r#"INNER JOIN (SELECT "order_id", "#,
        r#"CASE WHEN "__common_expr_1" IS NOT NULL "#,
        r#"THEN "__common_expr_1" ELSE 0.00 END AS "discount_pct_2" "#,
        r#"FROM (SELECT CAST("o"."discount_pct" AS DECIMAL(22,2)) "#,
        r#"AS "__common_expr_1", "o"."order_id" "#,
        r#"FROM "warehouse"."main"."orders" AS "o") AS "o") AS "o" "#,
        r#"ON "oi"."order_id" = "o"."order_id""#,
    );
    assert_eq!(sql, expected);

    assert!(
        sql.contains(r#"(SELECT "order_id", CASE WHEN"#),
        "pass-through order_id should be unqualified in derived table: {sql}"
    );
    assert!(
        !sql.contains(r#"(SELECT "o"."order_id", CASE WHEN"#),
        "derived table must not reference out-of-scope alias o: {sql}"
    );

    Ok(())
}

// https://github.com/apache/datafusion/issues/23317
//
// `SingleDistinctToGroupBy` rewrites single DISTINCT aggregates into a
// two-phase aggregate plan. The inner Aggregate defines intermediate fields
// such as `group_alias_0`, `alias1`, and `alias2`. The unparser must preserve
// that inner Aggregate as a derived table before the outer Aggregate
// references those fields.
//
// Without `SingleDistinctToGroupBy`, the Aggregate still sits over an unnamed
// derived Projection. In that SQL scope, base table aliases `cs` and `c` are no
// longer visible, so aggregate expressions must refer to the derived table's
// output columns unqualified.
const ISSUE_23317_QUERY: &str = r#"
WITH cohort AS (
    SELECT
        signup_year,
        sum(customers) AS customers,
        sum(revenue) AS revenue
    FROM
        (
            SELECT
                date_part('year', c.signup_date) AS signup_year,
                count(DISTINCT cs.customer_id) AS customers,
                round(sum(cs.total_revenue), 2) AS revenue
            FROM
                "warehouse"."main"."sales" cs
                JOIN "warehouse"."main"."customers" c USING (customer_id)
            GROUP BY
                1
        )
    GROUP BY
        signup_year
)
SELECT
    *
FROM
    cohort
"#;

const ISSUE_23317_HAVING_QUERY: &str = r#"
SELECT
    date_part('year', c.signup_date) AS signup_year,
    count(DISTINCT cs.customer_id) AS customers
FROM
    "warehouse"."main"."sales" cs
    JOIN "warehouse"."main"."customers" c USING (customer_id)
GROUP BY
    1
HAVING
    count(DISTINCT cs.customer_id) > 0
"#;

const ISSUE_23317_QUALIFY_QUERY: &str = r#"
SELECT
    date_part('year', c.signup_date) AS signup_year,
    count(DISTINCT cs.customer_id) AS customers,
    row_number() OVER (ORDER BY date_part('year', c.signup_date)) AS rn
FROM
    "warehouse"."main"."sales" cs
    JOIN "warehouse"."main"."customers" c USING (customer_id)
GROUP BY
    1
QUALIFY
    rn = 1 AND count(DISTINCT cs.customer_id) > 0
"#;

// https://github.com/apache/datafusion/issues/23668
//
// Extends the #23317 aggregate-scope fix to the window and ORDER BY clauses.
// Reuses issue_23317_context() (same derived-projection shape).

// Window sorting by an aggregate, over a derived-projection input. Already
// correct today; this locks the OVER clause against keeping the out-of-scope
// `cs` qualifier across the refactor.
const ISSUE_23668_WINDOW_QUERY: &str = r#"
SELECT
    date_part('year', c.signup_date) AS signup_year,
    count(DISTINCT cs.customer_id) AS customers,
    row_number() OVER (ORDER BY count(DISTINCT cs.customer_id) DESC) AS rn
FROM
    "warehouse"."main"."sales" cs
    JOIN "warehouse"."main"."customers" c USING (customer_id)
GROUP BY
    1
"#;

// ORDER BY an aggregate that is NOT selected, so it can't use a select alias
// and is unprojected through the Aggregate. It must be normalized like the
// SELECT list, not keep the out-of-scope `cs` qualifier.
const ISSUE_23668_ORDER_BY_QUERY: &str = r#"
SELECT
    date_part('year', c.signup_date) AS signup_year,
    count(DISTINCT cs.customer_id) AS customers
FROM
    "warehouse"."main"."sales" cs
    JOIN "warehouse"."main"."customers" c USING (customer_id)
GROUP BY
    1
ORDER BY
    round(sum(cs.total_revenue), 2) DESC
"#;

// ORDER BY a selected aggregate keeps a top-level Sort (the direct `Sort` arm,
// vs the projection-absorbed one above). It resolves to the select alias, so
// this covers routing only -- the normalization in that arm isn't reachable
// from SQL (an unselected aggregate takes the absorbed path above instead).
const ISSUE_23668_TOP_LEVEL_SORT_QUERY: &str = r#"
SELECT
    date_part('year', c.signup_date) AS signup_year,
    count(DISTINCT cs.customer_id) AS customers
FROM
    "warehouse"."main"."sales" cs
    JOIN "warehouse"."main"."customers" c USING (customer_id)
GROUP BY
    1
ORDER BY
    customers DESC
"#;

fn issue_23317_context() -> Result<SessionContext> {
    let ctx = SessionContext::new();

    let schema_provider = Arc::new(MemorySchemaProvider::new());
    schema_provider.register_table(
        "customers".to_string(),
        Arc::new(EmptyTable::new(Arc::new(Schema::new(vec![
            Field::new("customer_id", DataType::Int32, false),
            Field::new("signup_date", DataType::Date32, true),
        ])))),
    )?;
    schema_provider.register_table(
        "sales".to_string(),
        Arc::new(EmptyTable::new(Arc::new(Schema::new(vec![
            Field::new("customer_id", DataType::Int32, false),
            Field::new("total_revenue", DataType::Decimal128(12, 2), true),
        ])))),
    )?;

    let catalog = Arc::new(MemoryCatalogProvider::new());
    catalog.register_schema("main", schema_provider)?;
    ctx.register_catalog("warehouse", catalog);

    Ok(ctx)
}

async fn assert_issue_23317_unparsed_sql_plans(
    ctx: &SessionContext,
    sql: &str,
) -> Result<()> {
    ctx.sql(sql).await?.into_optimized_plan()?;
    Ok(())
}

#[tokio::test]
async fn optimized_duckdb_unparse_preserves_nested_aggregate_scope() -> Result<()> {
    let ctx = issue_23317_context()?;
    let plan = ctx.sql(ISSUE_23317_QUERY).await?.into_optimized_plan()?;
    let dialect = DuckDBDialect::new();
    let unparser = Unparser::new(&dialect);
    let sql = unparser.plan_to_sql(&plan)?.to_string();

    assert_issue_23317_unparsed_sql_plans(&ctx, &sql).await?;

    assert!(
        sql.contains(concat!(
            r#"FROM (SELECT sum("total_revenue") AS "alias2", "#,
            r#"date_part('year', "signup_date") AS "group_alias_0", "#,
            r#""customer_id" AS "alias1" "#
        )),
        "inner aggregate should define the aliases before the outer aggregate uses them: {sql}",
    );
    assert!(
        !sql.contains(r#"date_part('year', "c"."signup_date") AS "group_alias_0""#),
        "inner aggregate must not reference out-of-scope alias c: {sql}",
    );

    Ok(())
}

#[tokio::test]
async fn optimized_duckdb_unparse_unqualifies_aggregate_input_projection() -> Result<()> {
    let ctx = issue_23317_context()?;
    assert!(ctx.remove_optimizer_rule(SingleDistinctToGroupBy::new().name()));

    let plan = ctx.sql(ISSUE_23317_QUERY).await?.into_optimized_plan()?;
    let dialect = DuckDBDialect::new();
    let unparser = Unparser::new(&dialect);
    let sql = unparser.plan_to_sql(&plan)?.to_string();

    assert_issue_23317_unparsed_sql_plans(&ctx, &sql).await?;

    assert!(
        sql.contains(
            r#"SELECT date_part('year', "signup_date") AS "signup_year", count(DISTINCT "customer_id") AS "customers", round(sum("total_revenue"), 2) AS "revenue" FROM ("#
        ),
        "aggregate expressions should resolve against the derived projection output: {sql}",
    );
    assert!(
        !sql.contains(r#"date_part('year', "c"."signup_date") AS "signup_year""#),
        "derived aggregate must not reference out-of-scope alias c: {sql}",
    );

    Ok(())
}

#[tokio::test]
async fn optimized_duckdb_unparse_having_unqualifies_agg_input() -> Result<()> {
    let ctx = issue_23317_context()?;
    assert!(ctx.remove_optimizer_rule(SingleDistinctToGroupBy::new().name()));

    let plan = ctx
        .sql(ISSUE_23317_HAVING_QUERY)
        .await?
        .into_optimized_plan()?;
    let dialect = DuckDBDialect::new();
    let unparser = Unparser::new(&dialect);
    let sql = unparser.plan_to_sql(&plan)?.to_string();

    assert_issue_23317_unparsed_sql_plans(&ctx, &sql).await?;

    assert!(
        sql.contains(r#"HAVING (count(DISTINCT "customer_id") > 0)"#),
        "HAVING aggregate should resolve against the derived projection output: {sql}",
    );
    assert!(
        !sql.contains(r#"count(DISTINCT "cs"."customer_id")"#),
        "HAVING must not reference out-of-scope alias cs: {sql}",
    );

    Ok(())
}

#[tokio::test]
async fn optimized_duckdb_unparse_qualify_unqualifies_agg_input() -> Result<()> {
    let ctx = issue_23317_context()?;
    assert!(ctx.remove_optimizer_rule(SingleDistinctToGroupBy::new().name()));

    let plan = ctx
        .sql(ISSUE_23317_QUALIFY_QUERY)
        .await?
        .into_optimized_plan()?;
    let dialect = DuckDBDialect::new();
    let unparser = Unparser::new(&dialect);
    let sql = unparser.plan_to_sql(&plan)?.to_string();

    assert_issue_23317_unparsed_sql_plans(&ctx, &sql).await?;

    assert!(
        sql.contains("QUALIFY"),
        "expected QUALIFY clause in unparsed SQL: {sql}",
    );
    assert!(
        sql.contains(r#"count(DISTINCT "customer_id") > 0"#),
        "QUALIFY aggregate should resolve against the derived projection output: {sql}",
    );
    assert!(
        !sql.contains(r#"count(DISTINCT "cs"."customer_id")"#),
        "QUALIFY must not reference out-of-scope alias cs: {sql}",
    );

    Ok(())
}

#[tokio::test]
async fn optimized_duckdb_unparse_window_over_agg_unqualifies_input() -> Result<()> {
    let ctx = issue_23317_context()?;
    assert!(ctx.remove_optimizer_rule(SingleDistinctToGroupBy::new().name()));

    let plan = ctx
        .sql(ISSUE_23668_WINDOW_QUERY)
        .await?
        .into_optimized_plan()?;
    let dialect = DuckDBDialect::new();
    let unparser = Unparser::new(&dialect);
    let sql = unparser.plan_to_sql(&plan)?.to_string();

    assert_issue_23317_unparsed_sql_plans(&ctx, &sql).await?;

    assert!(
        sql.contains(r#"OVER (ORDER BY count(DISTINCT "customer_id")"#),
        "window ORDER BY aggregate should resolve against the derived projection output: {sql}",
    );
    assert!(
        !sql.contains(r#"count(DISTINCT "cs"."customer_id")"#),
        "window OVER clause must not reference out-of-scope alias cs: {sql}",
    );

    Ok(())
}

#[tokio::test]
async fn optimized_duckdb_unparse_order_by_unqualifies_agg_input() -> Result<()> {
    let ctx = issue_23317_context()?;
    assert!(ctx.remove_optimizer_rule(SingleDistinctToGroupBy::new().name()));

    let plan = ctx
        .sql(ISSUE_23668_ORDER_BY_QUERY)
        .await?
        .into_optimized_plan()?;
    let dialect = DuckDBDialect::new();
    let unparser = Unparser::new(&dialect);
    let sql = unparser.plan_to_sql(&plan)?.to_string();

    assert_issue_23317_unparsed_sql_plans(&ctx, &sql).await?;

    assert!(
        sql.contains(r#"ORDER BY round(sum("total_revenue"), 2)"#),
        "ORDER BY aggregate should resolve against the derived projection output: {sql}",
    );
    assert!(
        !sql.contains(r#"sum("cs"."total_revenue")"#),
        "ORDER BY must not reference out-of-scope alias cs: {sql}",
    );

    Ok(())
}

#[tokio::test]
async fn optimized_duckdb_unparse_top_level_sort_over_agg_uses_select_alias() -> Result<()>
{
    let ctx = issue_23317_context()?;
    assert!(ctx.remove_optimizer_rule(SingleDistinctToGroupBy::new().name()));

    let plan = ctx
        .sql(ISSUE_23668_TOP_LEVEL_SORT_QUERY)
        .await?
        .into_optimized_plan()?;
    let dialect = DuckDBDialect::new();
    let unparser = Unparser::new(&dialect);
    let sql = unparser.plan_to_sql(&plan)?.to_string();

    assert_issue_23317_unparsed_sql_plans(&ctx, &sql).await?;

    assert!(
        sql.contains(r#"ORDER BY "customers""#),
        "top-level ORDER BY should resolve to the select alias: {sql}",
    );
    assert!(
        !sql.contains(r#""cs"."customer_id") AS "customers""#),
        "aggregate output must not reference out-of-scope alias cs: {sql}",
    );

    Ok(())
}

#[tokio::test]
async fn optimized_filter_with_subquery_alias() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("create table t (a int)").await?.collect().await?;
    let df = ctx
        .sql(
            "
            select *
            from (
                select a
                from t
            ) t2
            where a = 1
        ",
        )
        .await?;
    let plan = df.into_optimized_plan()?;
    let sql = plan_to_sql(&plan)?.to_string();
    assert_eq!(sql, "SELECT t2.a FROM t AS t2 WHERE (t2.a = 1)");
    Ok(())
}

#[tokio::test]
async fn optimized_filter_after_projection() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("create table t (a bigint)")
        .await?
        .collect()
        .await?;

    // x=1 cannot be pushed to the inner subquery since it depends on the projection
    let df = ctx
        .sql(
            "
            select *
            from (
                select random() as x
                from t
            )
            where x = 1
        ",
        )
        .await?;
    let plan = df.into_optimized_plan()?;
    let sql = plan_to_sql(&plan)?.to_string();
    assert_eq!(
        sql,
        "SELECT x FROM (SELECT random() AS x FROM t) WHERE (x = 1.0)"
    );

    // a=1 can be pushed since it does not depend on the projection
    let df = ctx
        .sql(
            "
            select *
            from (
                select a
                from t
            )
            where a = 1
        ",
        )
        .await?;
    let plan = df.into_optimized_plan()?;
    let sql = plan_to_sql(&plan)?.to_string();
    assert_eq!(sql, "SELECT t.a FROM t WHERE (t.a = 1)");

    // a=1 is pushed but x=1 is not
    let df = ctx
        .sql(
            "
            select *
            from (
                select a, random() as x
                from t
            )
            where a = 1 and x = 1
        ",
        )
        .await?;
    let plan = df.into_optimized_plan()?;
    let sql = plan_to_sql(&plan)?.to_string();
    assert_eq!(
        sql,
        "SELECT a, x FROM (SELECT t.a, random() AS x FROM t WHERE (t.a = 1)) AS t WHERE (x = 1.0)"
    );

    // b=1 is optimized into a+1=1 and pushed down
    let df = ctx
        .sql(
            "
            select *
            from (
                select a + 1 as b
                from t
            )
            where b = 1
        ",
        )
        .await?;
    let plan = df.into_optimized_plan()?;
    let sql = plan_to_sql(&plan)?.to_string();
    assert_eq!(sql, "SELECT (t.a + 1) AS b FROM t WHERE ((t.a + 1) = 1)");

    // a+1=1 is also optimized and pushed down
    let df = ctx
        .sql(
            "
            select *
            from (
                select a + 1 as a
                from t
            )
            where a + 1 = 1
        ",
        )
        .await?;
    let plan = df.into_optimized_plan()?;
    let sql = plan_to_sql(&plan)?.to_string();
    assert_eq!(
        sql,
        "SELECT (t.a + 1) AS a FROM t WHERE (((t.a + 1) + 1) = 1)"
    );

    // x>a adds a subquery but converts "t.a" to "a"
    let df = ctx
        .sql("SELECT * FROM (SELECT a, random() AS x FROM t) WHERE x > a")
        .await?;
    let plan = df.into_optimized_plan()?;
    let sql = plan_to_sql(&plan)?.to_string();
    assert_eq!(
        sql,
        "SELECT a, x FROM (SELECT t.a, random() AS x FROM t) AS t WHERE (x > CAST(a AS DOUBLE))"
    );
    // MySQL can merge the derived table and evaluate rand() again in the predicate
    let unparser = Unparser::new(&MySqlDialect {});
    let error = unparser.plan_to_sql(&plan).unwrap_err().to_string();
    assert!(
        error.contains("Unparsing a filter on a projection output that cannot be repeated is not supported for this dialect"),
        "{error}"
    );

    Ok(())
}

/// The outcome of running a single roundtrip test.
///
/// A successful test produces [`TestCaseResult::Success`].
/// All other variants capture different failure modes with enough context to diagnose the issue.
enum TestCaseResult {
    /// The unparsed SQL produced identical results to the original.
    Success,

    /// Both queries executed but produced different results.
    ///
    /// This indicates a semantic bug in the unparser where the generated SQL
    /// has different meaning than the original.
    ResultsMismatch { original: String, unparsed: String },

    /// The unparser failed to convert the logical plan to SQL.
    ///
    /// This may indicate an unsupported SQL feature or a bug in the unparser.
    UnparseError { original: String, error: String },

    /// The original SQL failed to execute.
    ///
    /// This indicates a problem with the test setup (missing tables,
    /// invalid test data) rather than an unparser issue.
    ExecutionError { original: String, error: String },

    /// The unparsed SQL failed to execute, even though the original succeeded.
    ///
    /// This indicates the unparser generated syntactically invalid SQL or SQL
    /// that references non-existent columns/tables.
    UnparsedExecutionError {
        original: String,
        unparsed: String,
        error: String,
    },
}

impl TestCaseResult {
    /// Returns true if the test case represents a failure
    /// (anything other than [`TestCaseResult::Success`]).
    fn is_failure(&self) -> bool {
        !matches!(self, TestCaseResult::Success)
    }

    /// Formats a detailed error message for the test case into a string.
    fn format_error(&self, name: &str) -> String {
        match self {
            TestCaseResult::Success => String::new(),
            TestCaseResult::ResultsMismatch { original, unparsed } => {
                format!(
                    "Results mismatch for {name}.\nOriginal SQL:\n{original}\n\nUnparsed SQL:\n{unparsed}"
                )
            }
            TestCaseResult::UnparseError { original, error } => {
                format!("Unparse error for {name}: {error}\nOriginal SQL:\n{original}")
            }
            TestCaseResult::ExecutionError { original, error } => {
                format!("Execution error for {name}: {error}\nOriginal SQL:\n{original}")
            }
            TestCaseResult::UnparsedExecutionError {
                original,
                unparsed,
                error,
            } => {
                format!(
                    "Unparsed execution error for {name}: {error}\nOriginal SQL:\n{original}\n\nUnparsed SQL:\n{unparsed}"
                )
            }
        }
    }
}

/// Executes a roundtrip test for a single SQL query.
///
/// This is the core test logic that:
/// 1. Parses the original SQL and creates a logical plan
/// 2. Unparses the logical plan back to SQL
/// 3. Executes both the original and unparsed queries
/// 4. Compares the results (sorting if the query has no ORDER BY)
///
/// This always uses [`DefaultDialect`] for unparsing.
///
/// # Arguments
///
/// * `ctx` - Session context with tables registered
/// * `original` - The original SQL query to test
///
/// # Returns
///
/// A [`TestCaseResult`] indicating success or the specific failure mode.
async fn collect_results(ctx: &SessionContext, original: &str) -> TestCaseResult {
    let unparser = Unparser::new(&DefaultDialect {});

    // Parse and create logical plan from original SQL
    let df = match ctx.sql(original).await {
        Ok(df) => df,
        Err(e) => {
            return TestCaseResult::ExecutionError {
                original: original.to_string(),
                error: e.to_string(),
            };
        }
    };

    // Unparse the logical plan back to SQL
    let unparsed = match unparser.plan_to_sql(df.logical_plan()) {
        Ok(sql) => format!("{sql:#}"),
        Err(e) => {
            return TestCaseResult::UnparseError {
                original: original.to_string(),
                error: e.to_string(),
            };
        }
    };

    // Collect results from original query
    let mut expected = match df.collect().await {
        Ok(batches) => batches,
        Err(e) => {
            return TestCaseResult::ExecutionError {
                original: original.to_string(),
                error: e.to_string(),
            };
        }
    };

    // Parse and execute the unparsed SQL
    let actual_df = match ctx.sql(&unparsed).await {
        Ok(df) => df,
        Err(e) => {
            return TestCaseResult::UnparsedExecutionError {
                original: original.to_string(),
                unparsed,
                error: e.to_string(),
            };
        }
    };

    // Collect results from unparsed query
    let mut actual = match actual_df.collect().await {
        Ok(batches) => batches,
        Err(e) => {
            return TestCaseResult::UnparsedExecutionError {
                original: original.to_string(),
                unparsed,
                error: e.to_string(),
            };
        }
    };

    // Always sort for deterministic comparison — even "sorted" results can have
    // tied rows in different order between original and unparsed SQL.
    {
        expected = match sort_batches(ctx, expected).await {
            Ok(batches) => batches,
            Err(e) => {
                return TestCaseResult::ExecutionError {
                    original: original.to_string(),
                    error: format!("Failed to sort expected results: {e}"),
                };
            }
        };
        actual = match sort_batches(ctx, actual).await {
            Ok(batches) => batches,
            Err(e) => {
                return TestCaseResult::UnparsedExecutionError {
                    original: original.to_string(),
                    unparsed,
                    error: format!("Failed to sort actual results: {e}"),
                };
            }
        };
    }

    if expected != actual {
        TestCaseResult::ResultsMismatch {
            original: original.to_string(),
            unparsed,
        }
    } else {
        TestCaseResult::Success
    }
}

/// Runs roundtrip tests for a collection of queries and reports results.
///
/// Iterates through all queries, running each through [`collect_results`].
/// Prints colored status (green checkmark for success, red X for failure)
/// and panics at the end if any tests failed, with detailed error messages.
///
/// # Type Parameters
///
/// * `F` - Factory function that creates fresh session contexts
/// * `Fut` - Future type returned by the context factory
///
/// # Panics
///
/// Panics if any query fails the roundtrip test, displaying all failures.
async fn run_roundtrip_tests<F, Fut>(
    suite_name: &str,
    queries: Vec<TestQuery>,
    create_context: F,
) where
    F: Fn() -> Fut,
    Fut: Future<Output = Result<SessionContext>>,
{
    let mut errors: Vec<String> = vec![];
    for sql in queries {
        let ctx = match create_context().await {
            Ok(ctx) => ctx,
            Err(e) => {
                println!("\x1b[31m✗\x1b[0m {} query: {}", suite_name, sql.name);
                errors.push(format!("Failed to create context for {}: {}", sql.name, e));
                continue;
            }
        };
        let result = collect_results(&ctx, &sql.sql).await;
        if result.is_failure() {
            println!("\x1b[31m✗\x1b[0m {} query: {}", suite_name, sql.name);
            errors.push(result.format_error(&sql.name));
        } else {
            println!("\x1b[32m✓\x1b[0m {} query: {}", suite_name, sql.name);
        }
    }
    assert!(
        errors.is_empty(),
        "{} {} test(s) failed:\n\n{}",
        errors.len(),
        suite_name,
        errors.join("\n\n---\n\n")
    )
}

#[tokio::test]
async fn test_clickbench_unparser_roundtrip() {
    run_roundtrip_tests("Clickbench", clickbench_queries(), clickbench_test_context)
        .await;
}

#[tokio::test]
async fn test_tpch_unparser_roundtrip() {
    // Grow stacker segments earlier to avoid deep unparser recursion overflow in q20.
    set_minimum_stack_size(512 * 1024);
    set_stack_allocation_size(8 * 1024 * 1024);
    run_roundtrip_tests("TPC-H", tpch_queries(), tpch_test_context).await;
}

/// The suites above unparse the plan as it comes out of the SQL planner. A consumer that
/// pushes a query down to a remote engine unparses the *optimized* plan, where
/// `single_distinct_to_groupby` has rewritten `count(DISTINCT c)` into an outer
/// `count(alias1)` over an inner `GROUP BY c AS alias1`. Both aggregates have to reach the
/// emitted SQL: with the inner one dropped, `count(alias1)` is left referencing the base
/// table, which fails to bind — and where a column of that name does exist, counts every
/// row instead of the distinct values.
#[tokio::test]
async fn test_optimized_plan_roundtrip_count_distinct() -> Result<()> {
    let ctx = clickbench_test_context().await?;
    let unparser = Unparser::new(&DefaultDialect {});

    for sql in [
        r#"SELECT COUNT(DISTINCT "UserID") AS c FROM hits"#,
        r#"SELECT "RegionID", COUNT(DISTINCT "UserID") AS c FROM hits GROUP BY "RegionID""#,
    ] {
        let optimized = ctx.sql(sql).await?.into_optimized_plan()?;
        let unparsed = format!("{:#}", unparser.plan_to_sql(&optimized)?);

        let expected = sort_batches(&ctx, ctx.sql(sql).await?.collect().await?).await?;
        let actual_df = ctx.sql(&unparsed).await.map_err(|e| {
            DataFusionError::Context(
                format!("unparsed SQL failed to plan: {unparsed}"),
                Box::new(e),
            )
        })?;
        let actual = sort_batches(&ctx, actual_df.collect().await?).await?;

        assert_eq!(
            expected, actual,
            "unparsed optimized plan returned different rows.\nOriginal SQL:\n{sql}\n\nUnparsed SQL:\n{unparsed}"
        );
    }

    Ok(())
}

/// Rows a statement returns, each rendered as one line, sorted, so two
/// answers compare as multisets.
async fn sorted_lines(ctx: &SessionContext, sql: &str) -> Result<Vec<String>> {
    let batches = ctx.sql(sql).await?.collect().await?;
    let mut lines: Vec<String> = arrow::util::pretty::pretty_format_batches(&batches)?
        .to_string()
        .lines()
        .filter(|line| line.starts_with("| "))
        .skip(1) // the header row
        .map(str::to_string)
        .collect();
    lines.sort_unstable();
    Ok(lines)
}

/// `INTERSECT` and `EXCEPT` treat two NULLs as the same value, and DataFusion
/// plans them as semi and anti joins that match NULL keys. Unparsing such a
/// join must keep that: an `EXISTS` correlated with `=` never matches a NULL,
/// so the unparsed SQL drops every row with a NULL in a compared column from
/// an `INTERSECT` and keeps it in an `EXCEPT`. Executing the unparsed SQL in
/// the same context must return the rows the plan itself returns.
#[tokio::test]
async fn unparsed_intersect_and_except_match_nulls() -> Result<()> {
    let ctx = SessionContext::new();
    for (table, values) in [
        (
            "a",
            "(NULL, 1), (NULL, 1), ('x', 2), ('y', NULL), ('z', 3), (NULL, NULL)",
        ),
        ("b", "(NULL, 1), ('x', 2), ('y', NULL), ('w', 4)"),
        ("c", "(NULL, 1), ('y', NULL), ('x', 5)"),
    ] {
        ctx.sql(&format!(
            "CREATE TABLE {table} (name VARCHAR, day BIGINT) AS VALUES {values}"
        ))
        .await?
        .collect()
        .await?;
    }

    let queries = [
        "SELECT name, day FROM a INTERSECT SELECT name, day FROM b",
        "SELECT name, day FROM a EXCEPT SELECT name, day FROM b",
        "SELECT name, day FROM a INTERSECT SELECT name, day FROM b INTERSECT SELECT name, day FROM c",
        "SELECT name, day FROM a EXCEPT SELECT name, day FROM b EXCEPT SELECT name, day FROM c",
    ];
    let mut failures = Vec::new();
    for query in queries {
        let expected = sorted_lines(&ctx, query).await?;
        let df = ctx.sql(query).await?;
        for (label, plan) in [
            ("unoptimized", df.clone().into_unoptimized_plan()),
            ("optimized", df.into_optimized_plan()?),
        ] {
            let unparsed = plan_to_sql(&plan)?.to_string();
            let actual = match sorted_lines(&ctx, &unparsed).await {
                Ok(actual) => actual,
                Err(e) => {
                    failures.push(format!(
                        "{query}\n  {label} plan unparsed to SQL that fails: {unparsed}\n  error: {e}"
                    ));
                    continue;
                }
            };
            if actual != expected {
                failures.push(format!(
                    "{query}\n  {label} plan unparsed to: {unparsed}\n  expected: {expected:?}\n  actual:   {actual:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    Ok(())
}

/// A join written with `IS NOT DISTINCT FROM` is optimized into an equi-join
/// that matches NULL keys; unparsing it must keep matching them.
#[tokio::test]
async fn unparsed_is_not_distinct_from_join_matches_nulls() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE l (k VARCHAR) AS VALUES (NULL), ('x')")
        .await?
        .collect()
        .await?;
    ctx.sql("CREATE TABLE r (k VARCHAR) AS VALUES (NULL), ('x')")
        .await?
        .collect()
        .await?;
    let query = "SELECT count(*) FROM l JOIN r ON l.k IS NOT DISTINCT FROM r.k";
    let expected = sorted_lines(&ctx, query).await?;
    let plan = ctx.sql(query).await?.into_optimized_plan()?;
    let unparsed = plan_to_sql(&plan)?.to_string();
    let actual = sorted_lines(&ctx, &unparsed).await?;
    assert_eq!(actual, expected, "unparsed to: {unparsed}");
    Ok(())
}

/// `IN` and `= ANY` bind tighter than `OR`, `NOT` and `IS NULL` on their left.
#[tokio::test]
async fn unparsed_in_and_any_keep_the_parentheses_of_the_left_side() -> Result<()> {
    let ctx = SessionContext::new();
    for (table, values) in [
        ("o", "(1, 10), (2, 20), (3, NULL)"),
        ("i", "(1, 11), (2, 5)"),
    ] {
        ctx.sql(&format!(
            "CREATE TABLE {table} (k INT, v INT) AS VALUES {values}"
        ))
        .await?
        .collect()
        .await?;
    }
    let mut failures = vec![];
    for (query, expected) in [
        (
            "SELECT o.k FROM o WHERE (o.k = 1 OR o.v = 20) NOT IN (SELECT i.v > 10 FROM i WHERE i.k = 1)",
            &["2"][..0],
        ),
        (
            "SELECT o.k FROM o WHERE (o.k = 1 OR o.k = 2) NOT IN (SELECT i.v > 10 FROM i WHERE i.k = 1)",
            &["3"],
        ),
        (
            "SELECT o.k FROM o WHERE (NOT (o.k = 1)) IN (SELECT i.v > 10 FROM i)",
            &["1", "2", "3"],
        ),
        (
            "SELECT o.k FROM o WHERE (o.v IS NULL) IN (SELECT i.v > 10 FROM i WHERE i.k = 2)",
            &["1", "2"],
        ),
        (
            "SELECT o.k FROM o WHERE (NOT (o.k = 1)) = ANY (SELECT i.v > 10 FROM i)",
            &["1", "2", "3"],
        ),
        (
            "SELECT o.k FROM o WHERE (NOT (o.k = 1)) IN (o.k = 7, o.k < 8)",
            &["1", "2", "3"],
        ),
        (
            "SELECT o.k FROM o WHERE (o.v IS NULL) NOT IN (o.k = 7, o.k = 8)",
            &["3"],
        ),
        ("SELECT o.k FROM o WHERE (NOT (o.k = 1)) < (o.v = 20)", &[]),
        (
            "SELECT o.k FROM o WHERE (NOT (o.k = 1)) IS DISTINCT FROM (o.v = 20)",
            &["3"],
        ),
        (
            "SELECT o.k FROM o WHERE (o.k = 7) = (o.v IS NULL)",
            &["1", "2"],
        ),
        (
            "SELECT o.k FROM o WHERE (o.k = 7) = (o.k IN (1, 2))",
            &["3"],
        ),
        (
            "SELECT o.k FROM o WHERE (o.k = 7) = (o.k BETWEEN 1 AND 2)",
            &["3"],
        ),
        (
            "SELECT o.k FROM o WHERE (o.k = 7) = (CAST(o.k AS VARCHAR) LIKE '1%')",
            &["2", "3"],
        ),
        (
            "SELECT o.k FROM o WHERE (o.k = 7) = (o.k IN (SELECT i.k FROM i))",
            &["3"],
        ),
    ] {
        assert_eq!(csv_rows(&ctx, query).await?, expected, "{query}");
        for pretty in [false, true] {
            let plan = ctx.sql(query).await?.into_unoptimized_plan();
            let unparsed = Unparser::default()
                .with_pretty(pretty)
                .plan_to_sql(&plan)?
                .to_string();
            match csv_rows(&ctx, &unparsed).await {
                Ok(actual) if actual == expected => {}
                actual => failures.push(format!("{unparsed}: {actual:?}")),
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// Every operator in `operators` with each operand in turn replaced by every
/// expression in `operands`. Each operand of the result is in parentheses.
fn nest_each_operand(operators: &[&str], operands: &[String]) -> Vec<String> {
    let columns = ["a", "b", "c"];
    let mut nested = vec![];
    for operator in operators {
        for replaced in 0..operator.matches('?').count() {
            for operand in operands {
                let mut sql = (*operator).to_string();
                for (index, column) in columns.iter().enumerate() {
                    let text = if index == replaced {
                        format!("({operand})")
                    } else {
                        (*column).to_string()
                    };
                    sql = sql.replacen('?', &text, 1);
                }
                nested.push(sql);
            }
        }
    }
    nested
}

/// `= ANY` over an array that can hold a NULL.
const EQ_ANY_QUERIES: [&str; 28] = [
    "SELECT x = ANY(ARRAY[x, NULL]) AS r FROM t",
    "SELECT y = ANY(ARRAY[x, NULL]) AS r FROM t",
    "SELECT id AS r FROM t WHERE NOT (y = ANY(ARRAY[x, 2]))",
    "SELECT id AS r FROM t WHERE NOT (3 = ANY(array_append(ARRAY[id], x)))",
    "SELECT 3 = ANY(array_append(ARRAY[id], 2)) AS r FROM t",
    "SELECT 3 = ANY(coalesce(ARRAY[id, x], ARRAY[1])) AS r FROM t",
    "SELECT 3 = ANY(ARRAY[1, NULL]) AS r FROM t",
    "SELECT y = ANY(ARRAY[x, NULL]) AS r, count(*) AS c FROM t GROUP BY y = ANY(ARRAY[x, NULL])",
    "SELECT ARRAY[id] = ANY(ARRAY[ARRAY[x], CASE WHEN id < 3 THEN ARRAY[y] END]) AS r FROM t",
    "SELECT ARRAY[id] = ANY(ARRAY[ARRAY[3], NULL]) AS r FROM t",
    // The array is a column.
    "SELECT id, x = ANY(a) AS r, y + 1 = ANY(a) AS s FROM t",
    "SELECT id AS r FROM t WHERE NOT (3 = ANY(a))",
    "SELECT id, (3 = ANY(a)) IS NULL AS r FROM t",
    "SELECT id, NOT (3 = ANY(a)) AS r FROM t",
    "SELECT id, (3 = ANY(a)) = (x = 1) AS r, (y = 1) = ANY(ARRAY[4 = ANY(a), NULL]) AS s FROM t",
    "SELECT id, CASE WHEN x = ANY(a) THEN 1 ELSE 2 END AS r, x > 1 OR 3 = ANY(a) AND id = 2 AS s FROM t",
    "SELECT count(*) FILTER (WHERE NOT (3 = ANY(a))) AS r, max(1 = ANY(a)) AS s FROM t",
    "SELECT id, (NULL::BIGINT = ANY(a)) AS r FROM t",
    "SELECT -0.0 = ANY(ARRAY[x * 0.0, NULL]) AS r FROM t",
    "SELECT id, 3 <> ALL(a) AS r, x <> ALL(ARRAY[y, 2]) AS s FROM t",
    "SELECT id AS r FROM t WHERE x <> ALL(a)",
    "SELECT ARRAY[id] <> ALL(ARRAY[ARRAY[x], CASE WHEN id < 3 THEN ARRAY[y] END]) AS r FROM t",
    "SELECT id, 3 = ANY(array_append(a, x)) AS r, 3 <> ALL(array_prepend(y, a)) AS s FROM t",
    // DuckDB has no subquery in the condition of these joins, and plans `= ANY` as one.
    "SELECT l.id AS l, r.id AS r FROM t l LEFT JOIN t r ON l.x = ANY(r.a)",
    "SELECT l.id AS l, r.id AS r FROM t l FULL JOIN t r ON l.id = r.id AND l.x = ANY(r.a)",
    "SELECT l.id AS l, r.id AS r FROM t l RIGHT JOIN t r ON NOT (l.x = ANY(ARRAY[r.x, 3]))",
    "SELECT l.id AS l FROM t l LEFT SEMI JOIN t r ON l.x = ANY(r.a)",
    "SELECT l.id AS l FROM t l LEFT ANTI JOIN t r ON l.x = ANY(r.a)",
];

/// The SQL of each query in [`EQ_ANY_QUERIES`], from its plan before and after the
/// optimizer, and the rows here.
async fn unparse_eq_any(
    ctx: &SessionContext,
    dialect: &dyn Dialect,
) -> Result<Vec<(&'static str, Vec<String>, Vec<String>)>> {
    ctx.sql("CREATE TABLE t (id BIGINT, x BIGINT, y BIGINT, a BIGINT[]) AS VALUES (1, 1, 1, [1, NULL]), (2, NULL, 5, [3, NULL]), (3, 2, NULL, []), (4, 7, 2, NULL)")
        .await?
        .collect()
        .await?;
    let unparser = Unparser::new(dialect);
    let mut queries = vec![];
    for query in EQ_ANY_QUERIES {
        if query.contains("ARRAY[ARRAY") && !dialect.supports_any_over_nested_arrays() {
            continue;
        }
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        let optimized = ctx.state().optimize(&plan)?;
        let mut sql = vec![unparser.plan_to_sql(&plan)?.to_string()];
        // The optimizer gives an expression that is read twice a name that is reserved in
        // DataFusion.
        if dialect.is_datafusion() && format!("{optimized}").contains("__common_expr") {
            let error = unparser.plan_to_sql(&optimized).expect_err(query);
            let error = error.strip_backtrace();
            assert!(error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON), "{error}");
        } else {
            sql.push(unparser.plan_to_sql(&optimized)?.to_string());
        }
        queries.push((query, sql, csv_rows(ctx, query).await?));
    }
    Ok(queries)
}

#[tokio::test]
async fn eq_any_with_a_null_round_trips() -> Result<()> {
    let ctx = SessionContext::new();
    for (query, unparsed, rows) in unparse_eq_any(&ctx, &DefaultDialect {}).await? {
        for sql in unparsed {
            let actual = csv_rows(&ctx, &sql).await;
            assert!(
                actual.as_ref().is_ok_and(|r| *r == rows),
                "{query}\n{sql}\n{actual:?}"
            );
        }
    }
    Ok(())
}

/// `array_has` alone is false beside a NULL. DuckDB plans `= ANY` as a subquery, which it
/// does not have in every place of an expression, so it gets functions.
#[tokio::test]
async fn eq_any_is_the_operator_except_in_duckdb() -> Result<()> {
    let dialects: [(Box<dyn Dialect>, &str); 3] = [
        (Box::new(DefaultDialect {}), "array_has"),
        (Box::new(DuckDBDialect::new()), "ANY("),
        (Box::new(PostgreSqlDialect {}), "array_has"),
    ];
    for (dialect, other_form) in dialects {
        let ctx = SessionContext::new();
        for (query, unparsed, _) in unparse_eq_any(&ctx, dialect.as_ref()).await? {
            for sql in unparsed {
                assert!(
                    !sql.contains("array_eq_any") && !sql.contains(other_form),
                    "{query}\n{sql}"
                );
            }
        }
    }
    Ok(())
}

/// `UNNEST` does not accept a NULL without a type, and a NULL array has no rows.
#[tokio::test]
async fn unnest_of_a_null_array_round_trips() -> Result<()> {
    let ctx = SessionContext::new();
    let dialects: [Box<dyn Dialect>; 2] =
        [Box::new(DefaultDialect {}), Box::new(DuckDBDialect::new())];
    for query in [
        "SELECT count(*) AS n FROM (SELECT unnest(NULL::bigint[]) AS u) s",
        "SELECT count(u) AS n FROM (SELECT unnest(NULL::bigint[]) AS u) s",
        "SELECT count(*) AS n FROM unnest(NULL::bigint[]) AS s(u)",
    ] {
        assert_eq!(csv_rows(&ctx, query).await?, ["0"], "{query}");
        let plan = ctx.sql(query).await?.into_optimized_plan()?;
        for dialect in &dialects {
            let sql = Unparser::new(dialect.as_ref())
                .plan_to_sql(&plan)?
                .to_string();
            assert_eq!(csv_rows(&ctx, &sql).await?, ["0"], "{query}\n{sql}");
        }
        // PostgreSQL cannot determine the type of `ARRAY[]`.
        let sql = Unparser::new(&PostgreSqlDialect {}).plan_to_sql(&plan);
        sql.expect_err(query);
    }
    Ok(())
}

#[tokio::test]
#[ignore = "needs the duckdb command"]
async fn eq_any_with_a_null_runs_in_duckdb() -> Result<()> {
    let duckdb = |query: &str| -> Vec<String> {
        let output = std::process::Command::new("duckdb")
            .args(["-csv", "-noheader", "-nullvalue", "", "-c"])
            .arg("CREATE TABLE t (id BIGINT, x BIGINT, y BIGINT, a BIGINT[]); INSERT INTO t VALUES (1, 1, 1, [1, NULL]), (2, NULL, 5, [3, NULL]), (3, 2, NULL, []), (4, 7, 2, NULL)")
            .args(["-c", query])
            .output()
            .expect("run duckdb");
        assert!(
            output.status.success() && output.stderr.is_empty(),
            "{query}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).expect("UTF-8");
        let mut rows: Vec<_> = text.lines().map(|row| row.replace('"', "")).collect();
        rows.sort_unstable();
        rows
    };
    let ctx = SessionContext::new();
    let dialect = DuckDBDialect::new();
    for (query, unparsed, rows) in unparse_eq_any(&ctx, &dialect).await? {
        let rows: Vec<_> = rows.iter().map(|row| row.replace('"', "")).collect();
        // DuckDB has false for `= ANY` over the NULL array in `a`, and PostgreSQL has NULL. It refuses
        // `= ANY` in the joins.
        if !["ANY(a)", "ALL(a)", " JOIN "]
            .iter()
            .any(|text| query.contains(text))
        {
            assert_eq!(rows, duckdb(query), "{query}");
        }
        for sql in unparsed {
            assert_eq!(rows, duckdb(&sql), "{query}\n{sql}");
        }
    }
    Ok(())
}

/// A function can return an array with other NULLs, or in another order, in DuckDB. `= ANY`
/// and `<> ALL` over it are refused, wherever the plan makes the array, also when the
/// optimizer moves the function to another node or simplifies the comparison.
#[tokio::test]
async fn any_over_an_array_that_duckdb_makes_differently_is_refused() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (id BIGINT, x BIGINT, a BIGINT[], w VARCHAR) AS VALUES (1, 1, [1, NULL], 'ab')")
        .await?
        .collect()
        .await?;
    let refused = [
        "SELECT id FROM t WHERE NOT (3 = ANY(array_intersect(a, [2, NULL])))",
        "SELECT id FROM t WHERE NOT (3 = ANY(array_append(array_distinct(a), 4)))",
        "SELECT 3 = ANY(array_distinct(a)) AS r, 4 = ANY(array_distinct(a)) AS s FROM t",
        "SELECT 3 = ANY(a || a) AS r FROM t",
        "SELECT 3 = ANY(array_resize(a, x)) AS r FROM t",
        "SELECT 3 <> ALL(array_distinct(a)) AS r FROM t",
        "SELECT 1 = ANY(array_pop_back(array_sort(a))) AS r FROM t",
        "SELECT 2 = ANY(array_slice(a, 1, 0, -1)) AS r FROM t",
        "SELECT '' = ANY(string_to_array(w, ',')) AS r FROM t",
        "SELECT 'ab' = ANY(string_to_array(w, NULL)) AS r FROM t",
        "SELECT 1 = ANY(flatten([a])) AS r FROM t",
        "SELECT 1 = ANY(greatest(a, [x])) AS r FROM t",
        "SELECT 1 = ANY(array_concat([a], a)[1]) AS r FROM t",
        "SELECT true <> ALL([array_has(a, x), NULL]) AS r FROM t",
        "SELECT true <> ALL([array_has_any(a, a), NULL]) AS r FROM t",
        "SELECT true <> ALL([array_position(a, x) = 1, NULL]) AS r FROM t",
        "SELECT 1 <> ALL([array_length(a, 2)::BIGINT, NULL]) AS r FROM t",
        "SELECT 1 <> ALL(CASE WHEN a < [x] THEN a END) AS r FROM t",
        "SELECT 1 = ANY(coalesce(nullif(a, [x]), [1])) AS r FROM t",
        // Another node of the plan makes the array.
        "SELECT 3 = ANY(d) AS r FROM (SELECT array_distinct(a) AS d FROM t LIMIT 1) s",
        "SELECT 3 = ANY(d) AS r FROM (SELECT a AS d FROM t UNION ALL SELECT array_distinct(a) FROM t) s",
        "SELECT 3 = ANY(d) AS r FROM (SELECT x, min(array_distinct(a)) AS d FROM t GROUP BY x) s",
        "SELECT 3 = ANY(d) AS r FROM (SELECT lag(array_distinct(a)) OVER (ORDER BY id) AS d FROM t) s",
        "SELECT t.x = ANY(d) AS r FROM t LEFT JOIN (SELECT id, array_distinct(a) AS d FROM t) s ON s.id = t.id",
        "SELECT 3 = ANY(d) AS r FROM (SELECT unnest([array_distinct(a)]) AS d FROM t) s",
        "SELECT 3 = ANY(d) AS r FROM (SELECT DISTINCT ON (id) array_distinct(a) AS d FROM t) s",
        "SELECT 3 = ANY(coalesce((SELECT array_distinct(a) FROM t), [1])) AS r",
        "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM t s WHERE t.id = ANY(array_distinct(s.a)))",
        "SELECT d FROM (SELECT id, array_distinct(a) AS d FROM t) s WHERE EXISTS (SELECT 1 FROM t WHERE t.x = ANY(s.d))",
        // A function decides which rows the array comes from. A filter counts also when each
        // row has its own array.
        "SELECT 3 = ANY(a) AS r FROM (SELECT a, array_distinct(a) AS d FROM t) s WHERE array_length(d) > 1",
        "SELECT 1 <> ALL(coalesce((SELECT [1] FROM t WHERE array_length(array_distinct(a)) = 2), [2])) AS r",
        "SELECT 1 = ANY(coalesce((SELECT a FROM t ORDER BY array_length(array_distinct(a)), id LIMIT 1), [2])) AS r",
        "SELECT 1 = ANY(coalesce((SELECT a FROM t ORDER BY a, id LIMIT 1), [2])) AS r",
        "SELECT 1 <> ALL(array_agg(id)) AS r FROM t WHERE array_length(array_distinct(a)) = 2",
        "SELECT 1 <> ALL(array_agg(id)) AS r FROM t GROUP BY array_length(array_distinct(a))",
        "SELECT 1 <> ALL(array_agg(id) FILTER (WHERE array_length(array_distinct(a)) = 2)) AS r FROM t",
        "SELECT 1 <> ALL(array_agg(id ORDER BY a)) AS r FROM t",
        // `-0.0` and `0.0`, and texts of a collation, have another order in some engines.
        "SELECT 1 = ANY(array_slice(array_agg(id ORDER BY x::DOUBLE), 1, 1)) AS r FROM t",
        "SELECT 1 = ANY(array_slice(array_agg(id ORDER BY w), 1, 1)) AS r FROM t",
        "SELECT 1 = ANY(d) AS r FROM (SELECT array_agg(id) OVER (ORDER BY x::DOUBLE) AS d FROM t) s",
        "SELECT 2 <> ALL(r.a) AS v FROM t l LEFT JOIN t r ON l.id = r.id AND array_length(array_distinct(l.a)) = 2",
        "SELECT 1 = ANY(d) AS r FROM (SELECT array_agg(id) OVER (ORDER BY id) AS d FROM t WHERE array_length(array_distinct(a)) = 2) s",
        "SELECT 1 = ANY(d) AS r FROM (SELECT array_agg(u) AS d FROM (SELECT unnest(array_distinct(a)) AS u FROM t) s) s",
        "SELECT 1 = ANY(d) AS r FROM (SELECT array_agg(id) AS d FROM (SELECT DISTINCT id, array_distinct(a) FROM t) s) s",
        "SELECT 1 = ANY(d) AS r FROM (SELECT array_agg(id) AS d FROM t WHERE x IN (SELECT x FROM t WHERE array_length(array_distinct(a)) = 2)) s",
    ];
    // The optimizer makes these a comparison without an array, and it is written as if the
    // query had that one. Whoever pushes the query down has to know `array_distinct`.
    let simplified = [
        "SELECT 2 = ANY([coalesce(array_length(array_distinct(a))::BIGINT, 1)]) AS r FROM t",
        "SELECT 2 <> ALL([coalesce(array_length(array_distinct(a))::BIGINT, 1)]) AS r FROM t",
        "SELECT [1] = ANY([coalesce(array_distinct(a), [1])]) AS r FROM t",
        "SELECT 2 = ANY([coalesce((SELECT max(array_length(array_distinct(a)))::BIGINT FROM t), 1)]) AS r FROM t",
    ];
    let written = [
        "SELECT array_distinct(a) AS r FROM t",
        // The comparison does not read the other array.
        "SELECT array_position(a, NULL) AS p, array_length(array_distinct([id])) AS d FROM t",
        "SELECT 3 = ANY(a) AS r, array_distinct(a) AS d FROM t",
        "SELECT 3 = ANY(a) AS r FROM (SELECT a, array_distinct(a) AS d FROM t) s",
        "SELECT array_length(array_distinct(a))::BIGINT = ANY(a) AS r FROM t",
        "SELECT 3 = ANY(array_append(a, 4)) AS r FROM t",
        "SELECT 3 = ANY(array_resize(a, 3)) AS r FROM t",
        "SELECT 3 = ANY(array_pop_back(array_slice(a, 1, 2))) AS r FROM t",
        "SELECT 3 = ANY(a[1:2]) AS r FROM t",
        "SELECT 3 = ANY(d) AS r FROM (SELECT array_agg(x) AS d FROM t) s",
        "SELECT 3 = ANY([abs(x), id, NULL]) AS r FROM t",
        "SELECT 3 = ANY(a[1:2]) AND 'AB' = ANY([upper(w), NULL]) AS r FROM t",
        "SELECT 3 = ANY(d) AS r FROM (SELECT array_agg(x ORDER BY id) AS d FROM t WHERE array_length(a) = 2 AND a = [1, NULL]) s",
        "SELECT 3 = ANY(array_append(range(1, x), 5)) AS r FROM t",
    ];
    let duckdb = DuckDBDialect::new();
    let unparser = Unparser::new(&duckdb);
    for query in simplified {
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        unparser.plan_to_sql(&plan).expect_err(query);
        let sql = unparser.plan_to_sql(&ctx.state().optimize(&plan)?)?;
        assert!(!sql.to_string().contains("array_has"), "{query}\n{sql}");
    }
    for (query, is_refused) in refused
        .map(|q| (q, true))
        .into_iter()
        .chain(written.map(|q| (q, false)))
    {
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        for plan in [ctx.state().optimize(&plan)?, plan] {
            let error = unparser
                .plan_to_sql(&plan)
                .err()
                .map(|e| e.strip_backtrace());
            assert_eq!(
                error.as_ref().is_some_and(
                    |e| e.contains("= ANY or <> ALL over an array that is made with")
                ),
                is_refused,
                "{query}\n{plan}\n{error:?}"
            );
            assert!(is_refused || error.is_none(), "{query}\n{error:?}");
        }
        // An expression on its own finds the functions below it, also in a subquery.
        if query.contains("(SELECT array_distinct") && query.contains("coalesce(") {
            let plan = ctx.sql(query).await?.into_unoptimized_plan();
            for expr in plan.expressions() {
                unparser.expr_to_sql(&expr).expect_err(query);
            }
        }
    }
    Ok(())
}

/// `array_has` is false beside a NULL, and not NULL as `= ANY`.
#[tokio::test]
async fn array_has_in_postgres_is_not_any() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (id BIGINT, x BIGINT, a BIGINT[]) AS VALUES (1, 1, [1, NULL]), (2, 9, [3, NULL]), (3, NULL, [2]), (4, 2, []), (5, 2, NULL), (6, NULL, [NULL])")
        .await?
        .collect()
        .await?;
    let unparser = Unparser::new(&PostgreSqlDialect {});
    for query in [
        "SELECT id FROM t WHERE NOT array_has(a, 3)",
        "SELECT id, array_has(a, 3) AS r, array_has(a, x) AS s FROM t",
        "SELECT id FROM t WHERE NOT array_has(a, x + 1) AND NOT (4 = ANY(a))",
    ] {
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        let rows = csv_rows(&ctx, query).await?;
        for plan in [ctx.state().optimize(&plan)?, plan] {
            let sql = unparser.plan_to_sql(&plan)?.to_string();
            assert_eq!(csv_rows(&ctx, &sql).await?, rows, "{query}\n{sql}");
        }
    }
    Ok(())
}

/// PostgreSQL has no array of arrays, and `ARRAY[]` has no type.
#[tokio::test]
async fn arrays_that_postgres_does_not_have_are_refused() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (x BIGINT, a BIGINT[]) AS VALUES (1, [1, NULL])")
        .await?
        .collect()
        .await?;
    let dialect = PostgreSqlDialect {};
    for (query, expected) in [
        ("SELECT [1] <> ALL([a]) AS r FROM t", Err("array of arrays")),
        (
            "SELECT a <> ALL([[]::BIGINT[]]) AS r FROM t",
            Err("array of arrays"),
        ),
        (
            "SELECT a = ANY([[x], a]) AS r FROM t",
            Err("array of arrays"),
        ),
        (
            "SELECT x = ANY(coalesce(a, [])) AS r FROM t",
            Err("make_array"),
        ),
        ("SELECT a <> [] AS r FROM t", Err("needs a type")),
        (
            "SELECT x <> ALL(a) AS r FROM t",
            Ok(
                r#"SELECT CASE WHEN "t"."a" IS NULL THEN NULL WHEN (coalesce(array_length("t"."a", 1), cardinality("t"."a")) = 0) THEN true ELSE NOT ("t"."x" = ANY("t"."a")) END AS "r" FROM "t""#,
            ),
        ),
    ] {
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        let sql = Unparser::new(&dialect).plan_to_sql(&plan);
        match expected {
            Ok(expected) => assert_eq!(sql?.to_string(), expected),
            Err(expected) => {
                let error = sql.expect_err(query).strip_backtrace();
                assert!(error.contains(expected), "{query}\n{error}");
            }
        }
    }
    Ok(())
}

/// `datafusion-table-providers` looks for this text in an error, and evaluates the plan in
/// DataFusion then. With another text the query fails there, so do not change it.
const REFUSAL_OF_AN_ARRAY_COMPARISON: &str = "= ANY or <> ALL over an array";

/// A dialect that says nothing about arrays, like those in other crates.
struct OtherDialect {}

impl Dialect for OtherDialect {
    fn identifier_quote_style(&self, _: &str) -> Option<char> {
        Some('"')
    }
}

/// Only DataFusion, DuckDB and PostgreSQL are known to have `= ANY` over an array. SQLite,
/// MySQL and ClickHouse reject it.
#[tokio::test]
async fn any_over_an_array_is_refused_unless_the_engine_is_known_to_have_it() -> Result<()>
{
    let ctx = SessionContext::new();
    ctx.sql(
        "CREATE TABLE t (id BIGINT, x BIGINT, a BIGINT[]) AS VALUES (1, 1, [1, NULL])",
    )
    .await?
    .collect()
    .await?;
    let custom = CustomDialectBuilder::new().build();
    let dialects: [(&str, &dyn Dialect, bool); 9] = [
        ("default", &DefaultDialect {}, true),
        ("PostgreSQL", &PostgreSqlDialect {}, true),
        ("DuckDB", &DuckDBDialect::new(), true),
        ("MySQL", &MySqlDialect {}, false),
        ("SQLite", &SqliteDialect {}, false),
        ("BigQuery", &BigQueryDialect {}, false),
        ("Snowflake", &SnowflakeDialect::new(), false),
        ("custom", &custom, false),
        ("other", &OtherDialect {}, false),
    ];
    for query in [
        "SELECT id FROM t WHERE x = ANY(a)",
        "SELECT x <> ALL(a) AS r FROM t",
        "SELECT x = ANY([1, id, x]) AS r FROM t",
        "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM t s WHERE t.x = ANY(s.a))",
    ] {
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        for plan in [ctx.state().optimize(&plan)?, plan] {
            for (name, dialect, is_known) in dialects {
                // The optimizer makes this a comparison without an array.
                if !format!("{plan}").contains("array_eq_any") {
                    continue;
                }
                let sql = Unparser::new(dialect).plan_to_sql(&plan);
                match sql {
                    Ok(sql) => assert!(is_known, "{name}: {sql}"),
                    Err(e) => {
                        let error = e.strip_backtrace();
                        assert!(!is_known, "{name}: {error}");
                        assert!(
                            error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON),
                            "{error}"
                        );
                    }
                }
            }
        }
    }
    // Queries without the comparison are written as before.
    for query in [
        "SELECT array_has(a, x) AS r FROM t",
        "SELECT id FROM t WHERE x IN (1, 2)",
    ] {
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        for (name, dialect, _) in dialects {
            assert!(
                Unparser::new(dialect).plan_to_sql(&plan).is_ok(),
                "{name}: {query}"
            );
        }
    }
    Ok(())
}

/// Every refusal of the guard has the text. An error of something beside the comparison does
/// not: see `a_node_without_sql_beside_an_array_comparison_is_not_a_refusal`.
#[tokio::test]
async fn refusals_of_array_comparisons_have_the_text_that_callers_look_for() -> Result<()>
{
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (id BIGINT, x BIGINT, f DOUBLE, a BIGINT[]) AS VALUES (1, 1, 1.0, [1, NULL])")
        .await?
        .collect()
        .await?;
    let (duckdb, postgres) = (DuckDBDialect::new(), PostgreSqlDialect {});
    let both: &[&dyn Dialect] = &[&duckdb, &postgres];
    for (query, dialects) in [
        ("SELECT 3 = ANY(array_distinct(a)) AS r FROM t", both),
        ("SELECT f = ANY(a) AS r FROM t", both),
        ("SELECT [f] = ANY([a]) AS r FROM t", both),
        (
            "SELECT array_eq_any(CASE WHEN random() < 0.5 THEN a END, 1) AS r FROM t",
            &both[..1],
        ),
        ("SELECT a = ANY([a, [x]]) AS r FROM t", &both[1..]),
        (
            "SELECT array_eq_any((SELECT a FROM t LIMIT 1), x) AS r FROM t",
            &both[1..],
        ),
        ("SELECT x = ANY(coalesce(a, [])) AS r FROM t", &both[1..]),
        (
            "SELECT x = ANY(CASE WHEN id = 1 THEN [] ELSE a END) AS r FROM t",
            &both[1..],
        ),
        ("SELECT x = ANY(a) AS r FROM t WHERE a <> []", &both[1..]),
        ("SELECT x = ANY(a) AS r, [a, []] AS s FROM t", &both[1..]),
        (
            "SELECT x = ANY(a) AS r, generate_series(1, x) AS s FROM t",
            &both[1..],
        ),
        (
            "SELECT 1 = ANY(array_agg(id)) AS r, count(u) AS n FROM (SELECT id, generate_series(1, x) AS u FROM t) z",
            &both[1..],
        ),
        (
            "SELECT unnest(NULL::BIGINT[]) AS u FROM t WHERE x = ANY(a)",
            &both[1..],
        ),
        (
            "SELECT array_eq_any([CAST(array_length(CASE WHEN random() < 0.5 THEN a END) AS BIGINT)], x) AS r FROM t",
            &both[1..],
        ),
        (
            "SELECT array_eq_any([true, false], array_has(a, CAST(random() AS BIGINT))) AS r FROM t",
            &both[1..],
        ),
        ("SELECT x = ANY(a::INT[]) AS r FROM t", both),
        // Also without a comparison, for what this dialect alone refuses.
        ("SELECT [] AS s", &both[1..]),
        ("SELECT generate_series(1, x) AS s FROM t", &both[1..]),
        (
            "SELECT array_length(CASE WHEN random() < 0.5 THEN a END) AS s FROM t",
            &both[1..],
        ),
        (
            "SELECT array_has(a, CAST(random() AS BIGINT)) AS s FROM t",
            &both[1..],
        ),
    ] {
        let plan = ctx.sql(query).await?.into_optimized_plan()?;
        for dialect in dialects {
            let error = Unparser::new(*dialect).plan_to_sql(&plan).expect_err(query);
            let error = error.strip_backtrace();
            assert!(
                error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON),
                "{query}\n{error}"
            );
        }
    }
    Ok(())
}

/// An expression without SQL in 30 nested functions, which a dialect writes through the public
/// API, takes about as many renders as it has pairs of functions, and not a power of them.
#[tokio::test]
async fn the_search_for_a_refusal_does_not_grow_with_a_power_of_the_depth() -> Result<()>
{
    #[derive(Default)]
    struct Counting(AtomicUsize);

    impl Dialect for Counting {
        fn identifier_quote_style(&self, _identifier: &str) -> Option<char> {
            Some('"')
        }

        fn scalar_function_to_sql_overrides(
            &self,
            unparser: &Unparser,
            func_name: &str,
            args: &[Expr],
        ) -> Result<Option<ast::Expr>> {
            if func_name != "array_has" {
                return Ok(None);
            }
            self.0.fetch_add(1, Ordering::Relaxed);
            let args = args.iter().map(|arg| unparser.expr_to_sql(arg));
            Ok(Some(ast::Expr::Tuple(args.collect::<Result<_>>()?)))
        }
    }

    const DEPTH: usize = 30;
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (flags BOOLEAN[], s VARCHAR) AS VALUES ([true], 'a')")
        .await?
        .collect()
        .await?;
    let binary = "CAST(s AS BYTEA) = CAST('a' AS BYTEA)";
    // The first has no refusal, and the second one is found at the lowest level.
    let refused = format!("({binary}) AND [] IS NULL");
    let duckdb = DuckDBDialect::new();
    let postgres = PostgreSqlDialect {};
    for (leaf, is_refused) in [(binary, false), (refused.as_str(), true)] {
        let nest = |start: &str, end: &str| {
            format!("{}{leaf}{}", start.repeat(DEPTH), end.repeat(DEPTH))
        };
        let array_has = nest("array_has(flags, ", ")");
        let counting = Counting::default();
        for (dialect, nested, is_refused) in [
            (&counting as &dyn Dialect, &array_has, false),
            (&duckdb, &nest("(", ") = ANY(flags)"), false),
            (&postgres, &array_has, is_refused),
        ] {
            let query = format!("SELECT {nested} AS r FROM t");
            let plan = ctx.sql(&query).await?.into_unoptimized_plan();
            let unparser = Unparser::new(dialect);
            let errors = [
                unparser.plan_to_sql(&plan).err(),
                unparser.expr_to_sql(&plan.expressions()[0]).err(),
            ];
            for error in errors {
                let error = error.expect(leaf).strip_backtrace();
                let is_refusal = error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON);
                assert_eq!(is_refusal, is_refused, "{error}");
            }
        }
        // One render for the error and one for each function, in a plan and in an expression.
        let renders = counting.0.load(Ordering::Relaxed);
        assert!(
            renders <= 2 * (DEPTH + DEPTH * (DEPTH + 1) / 2),
            "{renders}"
        );
    }
    Ok(())
}

/// Federation asks whether each node of a plan has SQL, and stops at a refusal. A node that has
/// no SQL on its own is not one: the plan above it can have SQL, and is pushed down whole.
#[tokio::test]
async fn a_node_without_sql_beside_an_array_comparison_is_not_a_refusal() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (id BIGINT, x BIGINT, a BIGINT[]) AS VALUES (1, 1, [1, NULL]), (2, 3, [2]), (3, 3, [3, 4])")
        .await?
        .collect()
        .await?;
    let duckdb = DuckDBDialect::new();
    let dialects: [&dyn Dialect; 3] =
        [&DefaultDialect {}, &duckdb, &PostgreSqlDialect {}];
    for (query, node_without_sql) in [
        ("SELECT unnest(a) AS u FROM t WHERE x = ANY(a)", "Unnest: "),
        (
            "SELECT id, unnest(a) AS u FROM t WHERE x <> ALL(a)",
            "Unnest: ",
        ),
        (
            "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM t s WHERE t.x = ANY(s.a))",
            "Subquery:",
        ),
        (
            "SELECT id, (SELECT max(s.id) FROM t s WHERE s.x = t.x AND s.x = ANY(s.a)) AS m FROM t",
            "Subquery:",
        ),
    ] {
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        for dialect in dialects {
            let unparser = Unparser::new(dialect);
            let sql = unparser.plan_to_sql(&plan)?.to_string();
            if dialect.is_datafusion() {
                assert_eq!(
                    sorted_lines(&ctx, &sql).await?,
                    sorted_lines(&ctx, query).await?,
                    "{sql}"
                );
            }
            let mut without_sql = vec![];
            plan.apply_with_subqueries(|node| {
                if let Err(error) = unparser.plan_to_sql(node) {
                    let error = error.strip_backtrace();
                    assert!(
                        !error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON),
                        "{query}\n{}\n{error}",
                        node.display()
                    );
                    without_sql.push(node.display().to_string());
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            assert_eq!(without_sql.len(), 1, "{query}\n{without_sql:?}");
            assert!(
                without_sql[0].starts_with(node_without_sql),
                "{without_sql:?}"
            );
        }
    }
    // A cast to an array has no SQL. It is a refusal where it makes the array.
    for (query, is_refusal) in [
        ("SELECT x = ANY(a) AS r, a::VARCHAR[] AS s FROM t", false),
        ("SELECT x = ANY(a::INT[]) AS r FROM t", true),
    ] {
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        for dialect in &dialects[1..] {
            let error = Unparser::new(*dialect).plan_to_sql(&plan).expect_err(query);
            let error = error.strip_backtrace();
            assert_eq!(
                error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON),
                is_refusal,
                "{query}\n{error}"
            );
        }
    }
    Ok(())
}

/// A node that has no SQL. The error that says so prints only its name, since printing a deep
/// plan needs a deep stack too.
#[derive(PartialEq, Eq, Hash)]
struct NoSql(LogicalPlan);

impl std::fmt::Debug for NoSql {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NoSql")
    }
}

impl PartialOrd for NoSql {
    fn partial_cmp(&self, _: &Self) -> Option<std::cmp::Ordering> {
        None
    }
}

impl UserDefinedLogicalNodeCore for NoSql {
    fn name(&self) -> &str {
        "NoSql"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.0]
    }

    fn schema(&self) -> &DFSchemaRef {
        self.0.schema()
    }

    fn expressions(&self) -> Vec<Expr> {
        vec![]
    }

    fn fmt_for_explain(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }

    fn with_exprs_and_inputs(
        &self,
        _: Vec<Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        Ok(Self(inputs.remove(0)))
    }
}

/// The search for a refused part adds a level to the stack for each node above it.
#[tokio::test]
async fn a_refusal_is_found_below_many_parts_without_sql() -> Result<()> {
    let query = "SELECT [] AS e";
    let mut plan = SessionContext::new()
        .sql(query)
        .await?
        .into_unoptimized_plan();
    for _ in 0..500 {
        plan = LogicalPlan::Extension(Extension {
            node: Arc::new(NoSql(plan)),
        });
    }
    let error = std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(move || {
            Unparser::new(&PostgreSqlDialect {})
                .plan_to_sql(&plan)
                .expect_err(query)
                .strip_backtrace()
        })?
        .join()
        .expect("the search");
    assert!(error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON), "{error}");
    Ok(())
}

/// A plan with a refused part has the refusal as its error, also when another part, which has
/// no SQL at all, is written first. Without the refusal the error stays that of the other part.
#[tokio::test]
async fn a_refusal_is_found_beside_a_part_without_sql() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (id BIGINT, x BIGINT, w VARCHAR, a BIGINT[]) AS VALUES (1, 1, 'b', [1, NULL])")
        .await?
        .collect()
        .await?;
    let (duckdb, postgres) = (DuckDBDialect::new(), PostgreSqlDialect {});
    let volatile = "CASE WHEN random() < 0.5 THEN a END";
    // For PostgreSQL, and for DuckDB.
    let in_postgres = [
        "[]".to_string(),
        "[a, []]".to_string(),
        "[[1], []]".to_string(),
        "x = ANY(coalesce(a, []))".to_string(),
        "generate_series(1, x)".to_string(),
        format!("array_length({volatile})"),
        "array_has(a, CAST(random() AS BIGINT))".to_string(),
        "array_eq_any((SELECT a FROM t LIMIT 1), x)".to_string(),
        "unnest(NULL::BIGINT[])".to_string(),
        "(SELECT max(cardinality([a, []])) FROM t)".to_string(),
    ];
    let refused = in_postgres
        .into_iter()
        .map(|item| (item, true))
        .chain([(format!("array_eq_any({volatile}, 1)"), false)]);
    let binary = "CAST(w AS BINARY)";
    for (item, is_postgres) in refused {
        let queries = [
            format!("SELECT id, x = ANY(a) AS hit, {binary} AS b, {item} AS e FROM t"),
            format!("SELECT id, x = ANY(a) AS hit, {item} AS e, {binary} AS b FROM t"),
            format!("SELECT {binary} AS b, e FROM (SELECT w, {item} AS e FROM t) s"),
            format!(
                "SELECT w, e FROM (SELECT w, {item} AS e FROM t WHERE {binary} IS NULL) s"
            ),
            format!(
                "SELECT {binary} AS b FROM t WHERE EXISTS (SELECT {item} AS e FROM t s LIMIT 1)"
            ),
            format!(
                "SELECT w FROM (SELECT {binary} AS w, 1 AS e FROM t UNION ALL SELECT NULL, 1 FROM (SELECT {item} AS e FROM t) s WHERE e IS NOT NULL) s"
            ),
        ];
        for (i, query) in queries.iter().enumerate() {
            let plan = ctx.sql(query).await?.into_unoptimized_plan();
            // The optimizer makes the cast of a NULL a literal, and removes what is not read.
            let is_null = item.starts_with("unnest");
            let mut plans = if i < 3 {
                vec![ctx.state().optimize(&plan)?]
            } else if is_null {
                continue;
            } else {
                vec![]
            };
            if !is_null {
                plans.push(plan);
            }
            let dialects = [&duckdb as &dyn Dialect, &postgres];
            for (dialect, plan) in dialects.into_iter().cartesian_product(&plans) {
                if is_postgres != dialect.use_array_keyword_for_array_literals() {
                    continue;
                }
                let error = Unparser::new(dialect).plan_to_sql(plan).expect_err(query);
                let error = error.strip_backtrace();
                assert!(
                    error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON),
                    "{query}\n{error}"
                );
            }
        }
    }
    // The element is written before the array of the same call.
    let query =
        format!("SELECT array_has([{binary}], CAST(random() AS BINARY)) AS h FROM t");
    let query = query.replace("random()", "CAST(random() AS VARCHAR)");
    let plan = ctx.sql(&query).await?.into_unoptimized_plan();
    let error = Unparser::new(&postgres)
        .plan_to_sql(&plan)
        .expect_err(&query);
    assert!(
        error
            .strip_backtrace()
            .contains(REFUSAL_OF_AN_ARRAY_COMPARISON)
    );

    for item in ["x = ANY(a)", "[1, 2]", "array_length(a)", "array_has(a, x)"] {
        let query = format!("SELECT {binary} AS b, {item} AS e FROM t");
        let plan = ctx.sql(&query).await?.into_unoptimized_plan();
        for dialect in [&duckdb as &dyn Dialect, &postgres, &DefaultDialect {}] {
            let error = Unparser::new(dialect).plan_to_sql(&plan).expect_err(&query);
            let error = error.strip_backtrace();
            assert!(!error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON), "{error}");
            assert!(error.contains("conversion: Binary"), "{error}");
        }
    }

    // An expression without a plan.
    let binary = cast(col("w"), DataType::Binary);
    let empty = make_array(vec![]);
    for items in [
        vec![binary.clone(), empty.clone()],
        vec![empty, binary.clone()],
    ] {
        let error = Unparser::new(&postgres)
            .expr_to_sql(&make_array(items))
            .expect_err("no SQL");
        assert!(
            error
                .strip_backtrace()
                .contains(REFUSAL_OF_AN_ARRAY_COMPARISON)
        );
    }
    let error = Unparser::new(&postgres)
        .expr_to_sql(&make_array(vec![binary]))
        .expect_err("no SQL");
    assert!(
        !error
            .strip_backtrace()
            .contains(REFUSAL_OF_AN_ARRAY_COMPARISON)
    );
    Ok(())
}

/// `generate_series` makes rows in the `SELECT` list of PostgreSQL, so `array_agg` of the
/// column beside it has other elements.
#[tokio::test]
async fn generate_series_as_an_array_is_refused_in_postgres() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (id BIGINT, x BIGINT) AS VALUES (1, 0), (2, 2)")
        .await?
        .collect()
        .await?;
    let dialect = PostgreSqlDialect {};
    let unparser = Unparser::new(&dialect);
    for query in [
        "SELECT 2 = ANY(array_agg(id)) AS v, count(u) AS n FROM (SELECT id, generate_series(x, 1, 1) AS u FROM t) z",
        "SELECT id, generate_series(x, 1) AS u FROM t",
        "SELECT id FROM t WHERE array_length(generate_series(x, 1)) = 1",
    ] {
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        for plan in [ctx.state().optimize(&plan)?, plan] {
            let error = unparser.plan_to_sql(&plan).expect_err(query);
            let error = error.strip_backtrace();
            assert!(error.contains("generate_series as an array"), "{error}");
        }
    }
    // The optimizer removes a column that is not read.
    let query = "SELECT id, 2 = ANY([id, x]) AS v FROM (SELECT id, x, generate_series(x, 1) AS u FROM t) z";
    let plan = ctx.sql(query).await?.into_unoptimized_plan();
    unparser.plan_to_sql(&plan).expect_err(query);
    let sql = unparser.plan_to_sql(&ctx.state().optimize(&plan)?)?;
    assert!(!sql.to_string().contains("generate_series"), "{sql}");
    Ok(())
}

/// The array of a `LATERAL` subquery depends on the relations beside it.
#[tokio::test]
async fn any_over_an_array_of_a_lateral_subquery_ends() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql(
        "CREATE TABLE t (id BIGINT, a BIGINT[]) AS VALUES (1, [1, NULL]), (2, [2, 2])",
    )
    .await?
    .collect()
    .await?;
    let from = "(SELECT id, a, array_distinct(a) AS d FROM t) l CROSS JOIN LATERAL";
    let unsupported = "Unsupported operator: Subquery";
    let refused = "made with array_distinct";
    for (query, expected) in [
        (
            "SELECT 1 = ANY(q.b) AS r FROM t l CROSS JOIN LATERAL (SELECT r.a AS b FROM t r WHERE r.id = l.id) q".to_string(),
            unsupported,
        ),
        (
            format!("SELECT 1 = ANY(q.b) AS r FROM {from} (SELECT r.a AS b FROM t r WHERE r.id = l.id) q"),
            unsupported,
        ),
        (
            format!("SELECT 1 = ANY(q.b) AS r FROM {from} (SELECT r.a AS b FROM t r WHERE r.id = l.id) AS q(b)"),
            unsupported,
        ),
        (
            format!("SELECT 1 = ANY(q.b) AS r FROM {from} (SELECT r.a AS b FROM t r WHERE r.id = array_length(l.d)) q"),
            refused,
        ),
        (
            format!("SELECT 1 = ANY(q.b) AS r FROM {from} (SELECT l.d AS b) AS q(b)"),
            refused,
        ),
        (
            format!("SELECT 1 = ANY(q.b) AS r FROM {from} (SELECT p.b FROM t r CROSS JOIN LATERAL (SELECT l.d AS b WHERE r.id = l.id) p) q"),
            refused,
        ),
        (
            format!("SELECT 1 = ANY(q.b) AS r FROM {from} (SELECT (SELECT s.a FROM t s WHERE s.id = l.id AND s.a = l.d LIMIT 1) AS b FROM t r) q"),
            refused,
        ),
    ] {
        let plan = ctx.sql(&query).await?.into_unoptimized_plan();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let duckdb = DuckDBDialect::new();
            let sql = Unparser::new(&duckdb).plan_to_sql(&plan);
            let _ = sender.send(sql.map(|s| s.to_string()).map_err(|e| e.to_string()));
        });
        let error = receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap_or_else(|_| panic!("no SQL and no error for {query}"))
            .expect_err(&query);
        assert!(error.contains(expected), "{query}\n{error}");
    }
    Ok(())
}

/// The default dialect writes SQL for DataFusion, which evaluates it as the plan.
#[tokio::test]
async fn any_over_every_array_is_written_for_datafusion() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (i BIGINT, f DOUBLE, w VARCHAR, a BIGINT[], b BIGINT[]) AS VALUES (1, 2.0, 'b', [1], [2]), (2, 1.0, 'a', [2, NULL], [3])")
        .await?
        .collect()
        .await?;
    let unparser = Unparser::default();
    for query in [
        "SELECT 2 = ANY(a) AS r FROM (SELECT a, row_number() OVER (ORDER BY f) AS rn FROM t) w WHERE rn = 1",
        "SELECT 2 = ANY(array_agg(i ORDER BY f)) AS r, 2 = ANY(array_slice(array_agg(i ORDER BY w), 1, 1)) AS s FROM t",
        "SELECT 2 = ANY(a) AS r FROM t WHERE a < b",
        "SELECT 2 = ANY(a) AS r FROM (SELECT a FROM t ORDER BY a LIMIT 1) s",
        "SELECT 3 = ANY(array_distinct(a)) AS r, [2] = ANY([a, b]) AS s FROM t",
        "SELECT 1 = ANY(coalesce(a, [])) AS r, 2 <> ALL(generate_series(i, 2)) AS s FROM t",
    ] {
        let rows = csv_rows(&ctx, query).await?;
        let plan = ctx.sql(query).await?.into_unoptimized_plan();
        for plan in [ctx.state().optimize(&plan)?, plan] {
            // The planner reserves the names that the optimizer gives.
            if format!("{plan}").contains("__common_expr") {
                let error = unparser.plan_to_sql(&plan).expect_err(query);
                let error = error.strip_backtrace();
                assert!(error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON), "{error}");
                assert!(error.contains("reserved DataFusion column name"), "{error}");
                continue;
            }
            let sql = unparser.plan_to_sql(&plan)?.to_string();
            assert_eq!(csv_rows(&ctx, &sql).await?, rows, "{query}\n{sql}");
        }
    }
    Ok(())
}

/// SQL for DataFusion that it would plan as another query, or not at all, is refused. The
/// caller then evaluates the plan.
#[tokio::test]
async fn any_over_an_array_that_would_not_replan_is_refused_for_datafusion() -> Result<()>
{
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (id BIGINT, x BIGINT, a BIGINT[], b BIGINT[]) AS VALUES (1, 1, [1, NULL], [2]), (2, 3, [2, NULL], [4]), (5, 2, [1, 3], [2])")
        .await?
        .collect()
        .await?;
    let unparser = Unparser::default();
    let flags = "(SELECT true AS flag, [false] AS flags) u";
    let key = "which its SQL computes in the SELECT list";
    for (query, raw, optimized) in [
        (
            format!("SELECT x = ANY(a) AS r FROM t INTERSECT SELECT flag = ANY(flags) AS flag FROM {flags}"),
            Some(key),
            Some(key),
        ),
        (
            format!("SELECT x = ANY(a) AS r FROM t INTERSECT SELECT flag <> ALL(flags) AS flag FROM {flags}"),
            Some(key),
            Some(key),
        ),
        (
            format!("SELECT x = ANY(a) AS r FROM t EXCEPT SELECT flag = ANY(flags) AS flag FROM {flags}"),
            Some(key),
            Some(key),
        ),
        // The comparison is kept, and the key beside it is lost.
        (
            "SELECT x = 1 AS r FROM t WHERE x = ANY(a) INTERSECT SELECT NOT flag AS flag FROM (SELECT true AS flag) u".to_string(),
            Some(key),
            Some(key),
        ),
        // The key of the left side is a column of `t` too.
        (
            "SELECT id = ANY(a) AS x FROM t INTERSECT SELECT flag FROM (SELECT true AS flag) u".to_string(),
            Some(key),
            None,
        ),
        // `s.x` below the inner derived table is the one of the outer query.
        (
            "SELECT id, x = ANY(a) AS r FROM t s WHERE x IN (SELECT id AS id FROM t s WHERE x = ANY(b))".to_string(),
            None,
            Some("take a column from another subquery"),
        ),
        (
            "SELECT id, x = ANY(a) AS r FROM (SELECT DISTINCT ON (x) * FROM t ORDER BY x, a, id) s".to_string(),
            None,
            Some("cannot plan again: Schema error"),
        ),
        // An `EXISTS` has no place for the `DISTINCT ON` of its body.
        (
            "SELECT id FROM t WHERE x = ANY(a) INTERSECT SELECT DISTINCT ON (x > 0) id FROM t u".to_string(),
            Some("lose a DISTINCT ON"),
            Some(key),
        ),
        (
            "SELECT id FROM t WHERE x = ANY(a) IS NOT TRUE AND struct(x, id) IS NOT NULL EXCEPT SELECT DISTINCT ON (x > 0) id FROM t u".to_string(),
            Some("lose a DISTINCT ON"),
            Some(key),
        ),
        // Each output is a key, so the body has the same rows without its `DISTINCT ON`. A second
        // one that matters is not told apart from it.
        (
            "SELECT id FROM t WHERE x = ANY(a) INTERSECT SELECT DISTINCT ON (id) id FROM t u".to_string(),
            None,
            Some(key),
        ),
        (
            "SELECT id FROM t WHERE x = ANY(a) EXCEPT SELECT DISTINCT ON (x, id) id FROM t u".to_string(),
            None,
            Some(key),
        ),
        // The key that is not an output can fail, and the SQL would not have it.
        (
            "SELECT id FROM t WHERE x = ANY(a) INTERSECT SELECT DISTINCT ON (id, 1 / x) id FROM t u".to_string(),
            Some("lose a DISTINCT ON"),
            Some(key),
        ),
        (
            "SELECT id FROM t WHERE x = ANY(a) EXCEPT SELECT DISTINCT ON (id) id FROM t u EXCEPT SELECT DISTINCT ON (x > 0) id FROM t v".to_string(),
            Some("lose a DISTINCT ON"),
            Some(key),
        ),
        // Its SQL has the join in a `WHERE`, so before the window, or the limit in another query.
        (
            "SELECT id FROM t WHERE x = ANY(a) OR id > 1 QUALIFY row_number() OVER (ORDER BY id DESC) = 1 INTERSECT SELECT DISTINCT ON (id) id FROM t u WHERE id < 5".to_string(),
            Some("lose a DISTINCT ON"),
            Some(key),
        ),
        (
            "SELECT id FROM t WHERE x = ANY(a) INTERSECT SELECT DISTINCT ON (id) id FROM t u QUALIFY row_number() OVER (ORDER BY id) = 2".to_string(),
            Some("lose a DISTINCT ON"),
            Some(key),
        ),
        (
            "SELECT id FROM t WHERE x = ANY(a) INTERSECT ALL SELECT DISTINCT ON (x, id) id FROM t u ORDER BY x, id LIMIT 1".to_string(),
            Some("lose a DISTINCT ON"),
            Some(key),
        ),
        (
            "SELECT id FROM t WHERE x = ANY(a) INTERSECT ALL SELECT DISTINCT ON (id) id FROM t u LIMIT 1".to_string(),
            Some("lose a DISTINCT ON"),
            Some(key),
        ),
        // The name of the computed output is the one of a column too.
        (
            "SELECT 1 FROM (SELECT id AS \"Int64(1)\", x, a FROM t) s WHERE x = ANY(a) INTERSECT SELECT DISTINCT ON (id) id FROM t u".to_string(),
            Some("lose a DISTINCT ON"),
            Some(key),
        ),
        // The same names on both sides, a mark that is not read, and a correlated subquery.
        (
            "SELECT x FROM t WHERE x = ANY(a) INTERSECT SELECT x FROM t WHERE id > 1 OR x <> ALL(b)".to_string(),
            None,
            None,
        ),
        (
            "SELECT x = ANY(a) AS r FROM (SELECT * FROM t WHERE x < ANY (SELECT id FROM t)) s".to_string(),
            None,
            None,
        ),
        (
            "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM t s WHERE t.x = ANY(s.b))".to_string(),
            None,
            None,
        ),
        (
            "SELECT x = ANY(a) AS r, {'k': x} AS s, sum(x) OVER (PARTITION BY id) AS w FROM t".to_string(),
            None,
            None,
        ),
        // Functions that SQL has a syntax of its own for.
        (
            "SELECT id, x = ANY(a) AS r, substring('abc' FROM 2 FOR 1) AS s, substr(CAST(id AS VARCHAR), 1) AS u FROM t".to_string(),
            None,
            None,
        ),
        (
            "SELECT CAST(x = ANY(a) AS VARCHAR) AS r FROM t UNION ALL SELECT substr('abc', id) FROM t".to_string(),
            None,
            None,
        ),
        (
            "SELECT x = ANY(a) AS r, struct(x, id) AS s FROM t".to_string(),
            None,
            None,
        ),
    ] {
        let rows = sorted_lines(&ctx, &query).await?;
        let plan = ctx.sql(&query).await?.into_unoptimized_plan();
        for (plan, refused) in
            [(ctx.state().optimize(&plan)?, optimized), (plan, raw)]
        {
            match (unparser.plan_to_sql(&plan), refused) {
                (Ok(sql), None) => {
                    let sql = sql.to_string();
                    assert_eq!(sorted_lines(&ctx, &sql).await?, rows, "{query}\n{sql}");
                }
                (Err(error), Some(refused)) => {
                    let error = error.strip_backtrace();
                    assert!(error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON), "{error}");
                    assert!(error.contains(refused), "{query}\n{error}");
                }
                (sql, _) => panic!("{query}\n{plan}\n{sql:?}"),
            }
        }
    }
    Ok(())
}

/// Queries without a comparison over an array are written as before there was a guard: only
/// PostgreSQL cannot have `ARRAY[]`.
#[tokio::test]
async fn arrays_without_a_comparison_are_written() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (x BIGINT, a BIGINT[]) AS VALUES (1, [1, NULL])")
        .await?
        .collect()
        .await?;
    let custom = CustomDialectBuilder::new().build();
    for dialect in [
        &DefaultDialect {} as &dyn Dialect,
        &DuckDBDialect::new(),
        &MySqlDialect {},
        &SqliteDialect {},
        &BigQueryDialect {},
        &SnowflakeDialect::new(),
        &custom,
        &OtherDialect {},
        &PostgreSqlDialect {},
    ] {
        let is_postgres = dialect.use_array_keyword_for_array_literals();
        for (query, expected, is_empty) in [
            ("SELECT [] AS v", "[]", true),
            ("SELECT coalesce(a, []) AS v FROM t", "[]", true),
            ("SELECT [1, 2]::BIGINT[2] AS v", "[1, 2]", false),
            ("SELECT [[1, 2]]::BIGINT[2][] AS v", "[1, 2]", false),
        ] {
            let plan = ctx.sql(query).await?.into_optimized_plan()?;
            let sql = Unparser::new(dialect).plan_to_sql(&plan);
            if is_postgres && is_empty {
                let error = sql.expect_err(query).strip_backtrace();
                assert!(error.contains(REFUSAL_OF_AN_ARRAY_COMPARISON), "{error}");
            } else {
                let sql = sql?.to_string();
                assert!(sql.contains(expected), "{query}\n{sql}");
            }
        }
    }
    // A comparison beside the array of a fixed size is written too.
    let query = "SELECT x = ANY(a) AS r, [1, 2]::BIGINT[2] AS v FROM t";
    let plan = ctx.sql(query).await?.into_optimized_plan()?;
    let postgres = Unparser::new(&PostgreSqlDialect {}).plan_to_sql(&plan)?;
    assert_eq!(
        postgres.to_string(),
        r#"SELECT "t"."x" = ANY("t"."a") AS "r", ARRAY[1, 2] AS "v" FROM "t""#
    );
    Ok(())
}

/// `= ANY((SELECT ..))` compares with the rows of the subquery.
#[tokio::test]
async fn eq_any_over_the_array_of_a_subquery_is_refused_in_postgres() -> Result<()> {
    let ctx = SessionContext::new();
    let query = "SELECT 2 = ANY(coalesce((SELECT [1, NULL]), [2])) AS r";
    let plan = ctx.sql(query).await?.into_optimized_plan()?;
    let sql = Unparser::new(&PostgreSqlDialect {}).plan_to_sql(&plan);
    let error = sql.expect_err("a subquery").strip_backtrace();
    assert!(error.contains("array that is a scalar subquery"), "{error}");
    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    assert_eq!(
        csv_rows(&ctx, &sql).await?,
        csv_rows(&ctx, query).await?,
        "{sql}"
    );
    Ok(())
}

/// The SQL for DuckDB reads the array more than once, so a volatile one could be searched
/// for the element in one value and for a NULL in another.
#[tokio::test]
async fn eq_any_over_a_volatile_array_is_refused_for_duckdb() -> Result<()> {
    let ctx = SessionContext::new();
    let query = "SELECT array_eq_any(CASE WHEN random() < 0.5 THEN ARRAY[1] END, 1) AS r";
    let plan = ctx.sql(query).await?.into_unoptimized_plan();
    let sql = Unparser::new(&DuckDBDialect::new()).plan_to_sql(&plan);
    let error = sql.expect_err("a volatile array").strip_backtrace();
    assert!(error.contains("array that is volatile"), "{error}");
    Ok(())
}

/// Compares each query with its unparsed form. The queries that fail must be the
/// ones in `refused`, each with an error that has the text beside it.
async fn assert_unparsed_queries_agree(
    ctx: &SessionContext,
    queries: &[String],
    refused: &[(&str, &str)],
) -> Result<()> {
    let mut failures = vec![];
    let mut failed = vec![];
    for query in queries {
        let expected = match csv_rows(ctx, query).await {
            Ok(rows) => rows,
            Err(error) => {
                failed.push((query.as_str(), error.to_string()));
                continue;
            }
        };
        for pretty in [false, true] {
            let plan = ctx.sql(query).await?.into_unoptimized_plan();
            let unparsed = Unparser::default()
                .with_pretty(pretty)
                .plan_to_sql(&plan)?
                .to_string();
            match csv_rows(ctx, &unparsed).await {
                Ok(actual) if actual == expected => {}
                actual => failures.push(format!("{query}\n  {unparsed}\n  {actual:?}")),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} differ:\n{}",
        failures.len(),
        queries.len(),
        failures[..failures.len().min(20)].join("\n")
    );
    let as_listed = failed.len() == refused.len()
        && failed
            .iter()
            .zip(refused)
            .all(|((query, error), (listed, reason))| {
                query == listed && error.contains(reason)
            });
    assert!(as_listed, "refused: {failed:#?}");
    Ok(())
}

/// Each boolean operator as each operand of each other one, over all
/// combinations of true, false and NULL.
#[tokio::test]
async fn unparsed_boolean_operators_keep_their_grouping() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql(
        "CREATE TABLE t AS
         SELECT row_number() OVER (ORDER BY x.v, y.v, z.v) AS id, x.v AS a, y.v AS b, z.v AS c
         FROM (VALUES (true), (false), (NULL)) x(v)
         CROSS JOIN (VALUES (true), (false), (NULL)) y(v)
         CROSS JOIN (VALUES (true), (false), (NULL)) z(v)",
    )
    .await?
    .collect()
    .await?;
    let operators = [
        "NOT ?",
        "? AND ?",
        "? OR ?",
        "? = ?",
        "? <> ?",
        "? < ?",
        "? >= ?",
        "? IS NULL",
        "? IS NOT NULL",
        "? IS TRUE",
        "? IS NOT FALSE",
        "? IS UNKNOWN",
        "? IS DISTINCT FROM ?",
        "? IS NOT DISTINCT FROM ?",
        "? BETWEEN ? AND ?",
        "? NOT BETWEEN ? AND ?",
        "? IN (?, ?)",
        "? NOT IN (?, ?)",
        "? IN (SELECT true)",
        "? NOT IN (SELECT true)",
        "? = ANY (SELECT true)",
        "? < ALL (SELECT true)",
        "CASE ? WHEN ? THEN true ELSE ? END",
        "CAST(? AS VARCHAR) LIKE 't%'",
        "EXISTS (SELECT 1 WHERE false)",
        "NOT EXISTS (SELECT 1)",
        "NOT EXISTS (SELECT 1 WHERE false)",
    ];
    let columns = ["a", "b", "c"];
    let single: Vec<_> = operators
        .iter()
        .map(|operator| {
            columns
                .iter()
                .fold((*operator).to_string(), |sql, c| sql.replacen('?', c, 1))
        })
        .collect();
    let pairs = nest_each_operand(&operators, &single);
    assert_eq!(pairs.len(), 1134);
    let queries: Vec<_> = pairs
        .iter()
        .map(|expression| format!("SELECT id FROM t WHERE {expression}"))
        .collect();
    // One comparison with a subquery inside another. These fail in the
    // unmodified 56.0.0 too. DataFusion 55 runs the four with `exists`.
    let in_subquery = "Physical plan does not support logical expression InSubquery";
    let exists = "Physical plan does not support logical expression Exists";
    let no_column = "No field named t.a";
    assert_unparsed_queries_agree(
        &ctx,
        &queries,
        &[
            (
                "SELECT id FROM t WHERE (a IN (SELECT true)) IN (SELECT true)",
                in_subquery,
            ),
            (
                "SELECT id FROM t WHERE (a NOT IN (SELECT true)) IN (SELECT true)",
                in_subquery,
            ),
            (
                "SELECT id FROM t WHERE (a = ANY (SELECT true)) IN (SELECT true)",
                no_column,
            ),
            (
                "SELECT id FROM t WHERE (a < ALL (SELECT true)) IN (SELECT true)",
                no_column,
            ),
            (
                "SELECT id FROM t WHERE (a IN (SELECT true)) NOT IN (SELECT true)",
                in_subquery,
            ),
            (
                "SELECT id FROM t WHERE (a NOT IN (SELECT true)) NOT IN (SELECT true)",
                in_subquery,
            ),
            (
                "SELECT id FROM t WHERE (a IN (SELECT true)) = ANY (SELECT true)",
                exists,
            ),
            (
                "SELECT id FROM t WHERE (a NOT IN (SELECT true)) = ANY (SELECT true)",
                exists,
            ),
            (
                "SELECT id FROM t WHERE (a = ANY (SELECT true)) = ANY (SELECT true)",
                no_column,
            ),
            (
                "SELECT id FROM t WHERE (a < ALL (SELECT true)) = ANY (SELECT true)",
                no_column,
            ),
            (
                "SELECT id FROM t WHERE (a IN (SELECT true)) < ALL (SELECT true)",
                exists,
            ),
            (
                "SELECT id FROM t WHERE (a NOT IN (SELECT true)) < ALL (SELECT true)",
                exists,
            ),
            (
                "SELECT id FROM t WHERE (a = ANY (SELECT true)) < ALL (SELECT true)",
                no_column,
            ),
            (
                "SELECT id FROM t WHERE (a < ALL (SELECT true)) < ALL (SELECT true)",
                no_column,
            ),
        ],
    )
    .await?;

    let duckdb = DuckDBDialect::new();
    for (expression, plain, pretty) in [
        (
            "(NOT a) = (b < c)",
            r#"((NOT ("t"."a")) = ("t"."b" < "t"."c"))"#,
            r#"(NOT ("t"."a")) = ("t"."b" < "t"."c")"#,
        ),
        // DuckDB reads `NOT EXISTS (..) < a` as `NOT (EXISTS (..) < a)`.
        (
            "(NOT EXISTS (SELECT 1)) < a",
            r#"((NOT EXISTS (SELECT 1)) < "t"."a")"#,
            r#"(NOT EXISTS (SELECT 1)) < "t"."a""#,
        ),
        (
            "((NOT a) BETWEEN b AND c) IN (b)",
            r#"((NOT ("t"."a")) BETWEEN "t"."b" AND "t"."c") IN ("t"."b")"#,
            r#"((NOT ("t"."a")) BETWEEN "t"."b" AND "t"."c") IN ("t"."b")"#,
        ),
    ] {
        for (is_pretty, expected) in [(false, plain), (true, pretty)] {
            let query = format!("SELECT id FROM t WHERE {expression}");
            let plan = ctx.sql(&query).await?.into_unoptimized_plan();
            let unparsed = Unparser::new(&duckdb)
                .with_pretty(is_pretty)
                .plan_to_sql(&plan)?;
            assert_eq!(
                unparsed.to_string(),
                format!(r#"SELECT "t"."id" FROM "t" WHERE {expected}"#)
            );
        }
    }
    Ok(())
}

/// A join key can be a predicate, which becomes an operand of the join's `=`.
#[tokio::test]
async fn unparsed_join_keys_keep_their_grouping() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql("CREATE TABLE t (id INT, a BOOLEAN, b BOOLEAN) AS VALUES (1, true, false), (2, false, false), (3, NULL, true)")
        .await?
        .collect()
        .await?;
    for (condition, expected) in [
        ("(NOT l.a) = r.b", vec!["1,1", "1,2", "2,3"]),
        ("l.b = (r.a = r.b)", vec!["1,1", "2,1", "3,2"]),
        (
            "(l.a IS NULL) = (r.a IS NULL)",
            vec!["1,1", "1,2", "2,1", "2,2", "3,3"],
        ),
    ] {
        let query = format!(
            "SELECT l.id, r.id AS rid FROM t l JOIN t r ON {condition} ORDER BY 1, 2"
        );
        let join = format!("SELECT l.id, r.id AS rid FROM t l JOIN t r ON {condition}");
        assert_eq!(csv_rows(&ctx, &query).await?, expected, "{condition}");
        for pretty in [false, true] {
            let plan = ctx.sql(&join).await?.into_optimized_plan()?;
            let unparsed = Unparser::default().with_pretty(pretty).plan_to_sql(&plan)?;
            let rows =
                csv_rows(&ctx, &format!("SELECT * FROM ({unparsed}) j ORDER BY 1, 2"))
                    .await?;
            assert_eq!(rows, expected, "{unparsed}");
        }
    }
    Ok(())
}

/// Each arithmetic and bitwise operator as each operand of each other one. The
/// floating-point rows cancel or overflow in one grouping and not in the other.
#[tokio::test]
async fn unparsed_arithmetic_operators_keep_their_grouping() -> Result<()> {
    let integer = [
        "? + ?", "? - ?", "? * ?", "? / ?", "? % ?", "? & ?", "? | ?", "-?",
    ];
    let float = ["? + ?", "? - ?", "? * ?", "? / ?", "-?"];
    for (data_type, values, operators, pairs, refused) in [
        // `b / c` is 0 here.
        (
            "BIGINT",
            "(7, 2, 3)",
            &integer[..],
            120,
            &[
                ("SELECT a / (b / c) AS r FROM t", "Divide by zero"),
                ("SELECT a % (b / c) AS r FROM t", "Divide by zero"),
            ][..],
        ),
        ("BIGINT", "(-9, 5, 4)", &integer[..], 120, &[]),
        ("DOUBLE", "(1e16, -1e16, 1e0)", &float[..], 45, &[]),
        ("DOUBLE", "(1e200, 1e200, 1e-200)", &float[..], 45, &[]),
    ] {
        let ctx = SessionContext::new();
        ctx.sql(&format!(
            "CREATE TABLE t (a {data_type}, b {data_type}, c {data_type}) AS VALUES {values}"
        ))
        .await?
        .collect()
        .await?;
        let single: Vec<_> = operators
            .iter()
            .map(|operator| operator.replacen('?', "b", 1).replacen('?', "c", 1))
            .collect();
        let operands = nest_each_operand(operators, &single);
        assert_eq!(operands.len(), pairs);
        let queries: Vec<_> = operands
            .iter()
            .map(|operand| format!("SELECT {operand} AS r FROM t"))
            .collect();
        assert_unparsed_queries_agree(&ctx, &queries, refused).await?;
    }
    Ok(())
}

/// Regrouped floating-point arithmetic selects other rows. The expected rows
/// come from DuckDB.
#[tokio::test]
async fn unparsed_filters_do_not_regroup_floating_point_arithmetic() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.sql(
        "CREATE TABLE t (id INT, a DOUBLE, b DOUBLE, c DOUBLE) AS
         VALUES (1, 1e16, -1e16, 1e0), (2, 1e200, 1e200, 1e-200)",
    )
    .await?
    .collect()
    .await?;
    for (filter, expected) in [("a + (b + c) = 0", "1"), ("a * (b * c) = a", "2")] {
        let query = format!("SELECT id FROM t WHERE {filter}");
        assert_eq!(csv_rows(&ctx, &query).await?, [expected]);
        assert_unparsed_queries_agree(&ctx, &[query], &[]).await?;
    }
    Ok(())
}

/// The optimizer plans a `NOT IN` over nullable values as a null-aware join.
/// Its unparsed SQL must keep the NULL rules or be refused. The expected rows
/// come from SQLite.
#[tokio::test]
async fn unparsed_null_aware_joins_keep_the_null_rules() -> Result<()> {
    let ctx = SessionContext::new();
    for (table, values) in [
        ("o", "(1, 10), (2, 20), (3, 40), (4, NULL), (NULL, 20)"),
        ("i", "(1, NULL), (1, 11), (2, 30), (3, 40), (NULL, 20)"),
        ("n", "(1, 10), (2, 30)"),
    ] {
        ctx.sql(&format!(
            "CREATE TABLE {table} (k INT, v INT) AS VALUES {values}"
        ))
        .await?
        .collect()
        .await?;
    }

    let cases: &[(&str, &[&str])] = &[
        (
            "SELECT o.k, o.v FROM o WHERE o.v NOT IN (SELECT i.v FROM i)",
            &[],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE o.v NOT IN (SELECT n.v FROM n)",
            &["2,20", "3,40", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE o.v NOT IN (SELECT i.v FROM i WHERE i.k = o.k)",
            &["2,20", "4,", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE o.v NOT IN (SELECT i.v FROM i WHERE i.k < o.k)",
            &["1,10", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE o.v + 1 NOT IN (SELECT i.v FROM i WHERE i.k = o.k AND i.v > 10)",
            &["2,20", "3,40", "4,", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE (o.k = 1 OR o.v = 20) NOT IN (SELECT i.v > 10 FROM i WHERE i.k = o.k)",
            &["3,40", "4,", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE 30 NOT IN (SELECT i.v FROM i WHERE i.k = o.k)",
            &["3,40", "4,", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE o.v NOT IN (SELECT i.v FROM i ORDER BY i.k DESC NULLS LAST, i.v LIMIT 2)",
            &["1,10", "2,20", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE (o.k, o.v) NOT IN (SELECT i.k, i.v FROM i)",
            &[],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE (o.k, o.v) NOT IN (SELECT n.k, n.v FROM n)",
            &["2,20", "3,40", "4,", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE (o.k, o.v) NOT IN (SELECT i.k, i.v FROM i WHERE i.v > o.v)",
            &["1,10", "2,20", "3,40", "4,", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE o.k = 1 OR o.v NOT IN (SELECT i.v FROM i WHERE i.k = o.k)",
            &["1,10", "2,20", "4,", ",20"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE (o.v IN (SELECT i.v FROM i WHERE i.k = o.k)) IS NULL",
            &["1,10"],
        ),
        (
            "SELECT o.k, o.v FROM o WHERE (o.v IN (SELECT i.v FROM i)) IS NOT TRUE",
            &["1,10", "4,"],
        ),
    ];
    let mut failures = Vec::new();
    let mut null_aware_plans = 0;
    for (query, expected) in cases {
        let mut expected = expected.to_vec();
        expected.sort_unstable();
        let plan = ctx.sql(query).await?.into_optimized_plan()?;
        null_aware_plans += usize::from(plan.to_string().contains("null_aware"));
        let native = csv_rows(&ctx, query).await?;
        assert_eq!(native, expected, "{query}");
        for pretty in [false, true] {
            let unparser = Unparser::default().with_pretty(pretty);
            let unparsed = match unparser.plan_to_sql(&plan) {
                Ok(sql) => sql.to_string(),
                Err(e) => {
                    failures.push(format!("{query}\n  refused: {e}"));
                    continue;
                }
            };
            match csv_rows(&ctx, &unparsed).await {
                Ok(actual) if actual == expected => {}
                actual => failures.push(format!(
                    "{query}\n  unparsed to: {unparsed}\n  expected: {expected:?}\n  actual:   {actual:?}"
                )),
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    assert_eq!(null_aware_plans, cases.len());

    // `EXISTS` cannot return the NULL that this filter can read.
    let query =
        "SELECT o.k FROM o WHERE o.k = 1 OR (o.k, o.v) NOT IN (SELECT i.k, i.v FROM i)";
    let plan = ctx.sql(query).await?.into_optimized_plan()?;
    let error = plan_to_sql(&plan).unwrap_err();
    assert!(
        matches!(error.find_root(), DataFusionError::NotImplemented(_)),
        "{error}"
    );
    Ok(())
}

async fn csv_rows(ctx: &SessionContext, sql: &str) -> Result<Vec<String>> {
    let batches = ctx.sql(sql).await?.collect().await?;
    let mut writer = arrow::csv::WriterBuilder::new()
        .with_header(false)
        .build(Vec::new());
    for batch in &batches {
        writer.write(batch)?;
    }
    let text = String::from_utf8(writer.into_inner()).unwrap();
    let mut rows: Vec<String> = text.lines().map(str::to_string).collect();
    rows.sort_unstable();
    Ok(rows)
}
