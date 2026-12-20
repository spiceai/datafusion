// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Unparses consumed plans whose subqueries Substrait carries without a name.
//!
//! Substrait has no subquery alias, so a consumed plan reaches the unparser with
//! derived tables it must name itself while the columns above them still carry
//! the qualifier of the relation inside. Each case round-trips a query through
//! Substrait, unparses the consumed plan, before and after optimization, for
//! PostgreSQL, and checks the SQL returns the rows of the query it came from.
//! The SQL snapshots were run against PostgreSQL 16 over the same rows, which
//! names an unaliased aggregate output itself (`count`, `sum`) and rejects a
//! qualifier that names a relation hidden inside a derived table.

use std::sync::Arc;

use datafusion::arrow::array::{Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::common::Result;
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use datafusion::sql::unparser::Unparser;
use datafusion::sql::unparser::dialect::{
    BigQueryDialect, CustomDialectBuilder, DefaultDialect, Dialect, DuckDBDialect,
    PostgreSqlDialect, SqliteDialect,
};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use insta::assert_snapshot;

/// `t(id, g, v)` and `u(id, g)`: `t` has groups `a`, `b`, `c` with two rows in
/// `a` and `b`, and `u` shares `a` and `c` with it and adds `d`, so a join that
/// lost its grouping returns duplicate rows.
fn context() -> Result<SessionContext> {
    let ctx = SessionContext::new();
    let t = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("g", DataType::Utf8, true),
        Field::new("v", DataType::Int32, true),
    ]));
    let t_rows = RecordBatch::try_new(
        Arc::clone(&t),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec!["a", "b", "a", "c", "b"])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50])),
        ],
    )?;
    ctx.register_table("t", Arc::new(MemTable::try_new(t, vec![vec![t_rows]])?))?;
    let u = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("g", DataType::Utf8, true),
    ]));
    let u_rows = RecordBatch::try_new(
        Arc::clone(&u),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "c", "d"])),
        ],
    )?;
    ctx.register_table("u", Arc::new(MemTable::try_new(u, vec![vec![u_rows]])?))?;
    Ok(ctx)
}

/// The sorted rows `sql` returns, as text.
async fn sorted_rows(ctx: &SessionContext, sql: &str) -> Result<Vec<String>> {
    let batches = ctx.sql(sql).await?.collect().await?;
    let table = pretty_format_batches(&batches)?.to_string();
    // Skip the header and border lines; the cells name no column.
    let mut rows = table
        .lines()
        .skip(3)
        .filter(|line| !line.starts_with('+'))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    rows.sort();
    Ok(rows)
}

/// The PostgreSQL SQL for `sql` consumed from Substrait, as consumed and as
/// optimized, after checking each returns the rows `sql` returns.
async fn consumed_sql(sql: &str) -> Result<String> {
    consumed_sql_for(&PostgreSqlDialect {}, sql).await
}

/// [`consumed_sql`] for `dialect`.
async fn consumed_sql_for(dialect: &dyn Dialect, sql: &str) -> Result<String> {
    let ctx = context()?;
    let state = ctx.state();
    let expected = sorted_rows(&ctx, sql).await?;
    assert!(!expected.is_empty(), "the query returns rows: {sql}");

    let plan = ctx.sql(sql).await?.into_unoptimized_plan();
    let consumed =
        from_substrait_plan(&state, &*to_substrait_plan(&plan, &state)?).await?;
    let consumed = state.analyzer().execute_and_check(
        consumed,
        state.config_options(),
        |_, _| {},
    )?;
    let optimized = state.optimize(&consumed)?;

    let unparser = Unparser::new(dialect);
    let mut out = Vec::new();
    for (label, plan) in [("consumed", consumed), ("optimized", optimized)] {
        let unparsed = unparser.plan_to_sql(&plan)?.to_string();
        assert_eq!(
            sorted_rows(&ctx, &unparsed).await?,
            expected,
            "{label} SQL `{unparsed}` returns the rows of `{sql}`"
        );
        out.push(format!("{label}: {unparsed}"));
    }
    Ok(out.join("\n"))
}

/// Regression test for spiceai/spiceai#17555: a sort over an aggregate becomes a derived table
/// whose aggregate output the select list above reads by its name.
#[tokio::test]
async fn sort_over_aggregate() -> Result<()> {
    assert_snapshot!(
        consumed_sql("SELECT g, count(*) AS n FROM t GROUP BY g ORDER BY g").await?,
        @r#"
    consumed: SELECT "derived_sort"."g", "derived_sort"."count(Int64(1))" AS "n" FROM (SELECT "t"."g", count(1) AS "count(Int64(1))" FROM "t" GROUP BY "t"."g") AS "derived_sort" ORDER BY "derived_sort"."g" ASC NULLS LAST
    optimized: SELECT "t"."g", count(1) AS "n" FROM "t" GROUP BY "t"."g" ORDER BY "t"."g" ASC NULLS LAST
    "#
    );
    assert_snapshot!(
        consumed_sql("SELECT g, sum(v) AS s FROM t GROUP BY g ORDER BY s DESC").await?,
        @r#"
    consumed: SELECT "derived_sort"."g", "derived_sort"."sum(t.v)" AS "s" FROM (SELECT "t"."g", sum(CAST("t"."v" AS BIGINT)) AS "sum(t.v)" FROM "t" GROUP BY "t"."g") AS "derived_sort" ORDER BY "derived_sort"."sum(t.v)" DESC NULLS FIRST
    optimized: SELECT "t"."g", sum(CAST("t"."v" AS BIGINT)) AS "s" FROM "t" GROUP BY "t"."g" ORDER BY sum(CAST("t"."v" AS BIGINT)) DESC NULLS FIRST
    "#
    );
    Ok(())
}

/// Regression test for spiceai/spiceai#17555: an aggregate as a join input keeps its grouping,
/// and the join reads its key through the derived table.
#[tokio::test]
async fn aggregate_join_input() -> Result<()> {
    assert_snapshot!(
        consumed_sql(
            "SELECT u.id, s.total FROM (SELECT g, sum(v) AS total FROM t GROUP BY g) s JOIN u ON u.g = s.g"
        )
        .await?,
        @r#"
    consumed: SELECT "u"."id", "sum(t.v)" AS "total" FROM (SELECT "t"."g", sum(CAST("t"."v" AS BIGINT)) AS "sum(t.v)" FROM "t" GROUP BY "t"."g") AS "t" INNER JOIN "u" ON "t"."g" = "u"."g"
    optimized: SELECT "u"."id", "sum(t.v)" AS "total" FROM (SELECT "t"."g", sum(CAST("t"."v" AS BIGINT)) AS "sum(t.v)" FROM "t" GROUP BY "t"."g") AS "t" INNER JOIN "u" ON "t"."g" = "u"."g"
    "#
    );
    assert_snapshot!(
        consumed_sql("SELECT u.id FROM (SELECT DISTINCT g FROM t) s JOIN u ON u.g = s.g").await?,
        @r#"
    consumed: SELECT "u"."id" FROM (SELECT "g" FROM (SELECT "t"."g" FROM "t") AS "t" GROUP BY "g") AS "t" INNER JOIN "u" ON "t"."g" = "u"."g"
    optimized: SELECT "u"."id" FROM "u" WHERE EXISTS (SELECT 1 FROM "t" WHERE ("t"."g" = "u"."g") GROUP BY "t"."g")
    "#
    );
    Ok(())
}

/// Regression test for spiceai/spiceai#17556: `INTERSECT` and `EXCEPT` become semi and anti
/// joins whose `EXISTS` correlates on the derived table's columns.
#[tokio::test]
async fn set_operations() -> Result<()> {
    assert_snapshot!(
        consumed_sql("SELECT g FROM t INTERSECT SELECT g FROM u").await?,
        @r#"
    consumed: SELECT "g" FROM (SELECT "t"."g" FROM "t") AS "t" WHERE EXISTS (SELECT 1 FROM "u" WHERE ("t"."g" IS NOT DISTINCT FROM "u"."g")) GROUP BY "g"
    optimized: SELECT "t"."g" FROM "t" WHERE EXISTS (SELECT 1 FROM "u" WHERE ("t"."g" IS NOT DISTINCT FROM "u"."g")) GROUP BY "t"."g"
    "#
    );
    assert_snapshot!(
        consumed_sql("SELECT g FROM t WHERE v > 15 INTERSECT SELECT g FROM u").await?,
        @r#"
    consumed: SELECT "g" FROM (SELECT "t"."g" FROM "t" WHERE (CAST("t"."v" AS BIGINT) > 15)) AS "t" WHERE EXISTS (SELECT 1 FROM "u" WHERE ("t"."g" IS NOT DISTINCT FROM "u"."g")) GROUP BY "g"
    optimized: SELECT "g" FROM (SELECT "t"."g" FROM "t" WHERE ("t"."v" > 15)) AS "t" WHERE EXISTS (SELECT 1 FROM "u" WHERE ("t"."g" IS NOT DISTINCT FROM "u"."g")) GROUP BY "g"
    "#
    );
    assert_snapshot!(
        consumed_sql("SELECT g FROM t EXCEPT SELECT g FROM u").await?,
        @r#"
    consumed: SELECT "g" FROM (SELECT "t"."g" FROM "t") AS "t" WHERE NOT EXISTS (SELECT 1 FROM "u" WHERE ("t"."g" IS NOT DISTINCT FROM "u"."g")) GROUP BY "g"
    optimized: SELECT "t"."g" FROM "t" WHERE NOT EXISTS (SELECT 1 FROM "u" WHERE ("t"."g" IS NOT DISTINCT FROM "u"."g")) GROUP BY "t"."g"
    "#
    );
    assert_snapshot!(
        consumed_sql("SELECT g FROM u EXCEPT SELECT g FROM t WHERE v > 15").await?,
        @r#"
    consumed: SELECT "g" FROM (SELECT "u"."g" FROM "u") AS "u" WHERE NOT EXISTS (SELECT 1 FROM "t" WHERE (CAST("t"."v" AS BIGINT) > 15) AND ("u"."g" IS NOT DISTINCT FROM "t"."g")) GROUP BY "g"
    optimized: SELECT "u"."g" FROM "u" WHERE NOT EXISTS (SELECT 1 FROM "t" WHERE ("t"."v" > 15) AND ("u"."g" IS NOT DISTINCT FROM "t"."g")) GROUP BY "u"."g"
    "#
    );
    Ok(())
}

/// Regression test for spiceai/spiceai#17557: a row limit on a join input over one relation's
/// columns takes a derived table named after that relation.
#[tokio::test]
async fn limited_join_input() -> Result<()> {
    assert_snapshot!(
        consumed_sql(
            "SELECT o.id, u.g FROM (SELECT id, g FROM t ORDER BY id LIMIT 2) o JOIN u ON o.g = u.g"
        )
        .await?,
        @r#"
    consumed: SELECT "t"."id", "u"."g" FROM (SELECT "t"."id", "t"."g" FROM "t" ORDER BY "t"."id" ASC NULLS LAST LIMIT 2) AS "t" INNER JOIN "u" ON "t"."g" = "u"."g"
    optimized: SELECT "t"."id", "u"."g" FROM (SELECT "t"."id", "t"."g" FROM "t" ORDER BY "t"."id" ASC NULLS LAST LIMIT 2) AS "t" INNER JOIN "u" ON "t"."g" = "u"."g"
    "#
    );
    assert_snapshot!(
        consumed_sql(
            "SELECT s.g, s.n FROM (SELECT g, count(*) AS n FROM t GROUP BY g ORDER BY g LIMIT 2) s JOIN u ON u.g = s.g"
        )
        .await?,
        @r#"
    consumed: SELECT "t"."g", "count(Int64(1))" AS "n" FROM (SELECT "t"."g", count(1) AS "count(Int64(1))" FROM "t" GROUP BY "t"."g" ORDER BY "t"."g" ASC NULLS LAST LIMIT 2) AS "t" INNER JOIN "u" ON "t"."g" = "u"."g"
    optimized: SELECT "t"."g", "count(Int64(1))" AS "n" FROM (SELECT "t"."g", count(1) AS "count(Int64(1))" FROM "t" GROUP BY "t"."g" ORDER BY "t"."g" ASC NULLS LAST LIMIT 2) AS "t" INNER JOIN "u" ON "t"."g" = "u"."g"
    "#
    );
    Ok(())
}

/// A derived table over `t` joined with `t` itself cannot take the name `t`,
/// which the other join input already holds in the same `FROM`.
#[tokio::test]
async fn self_join() -> Result<()> {
    assert_snapshot!(
        consumed_sql("SELECT t.id FROM (SELECT DISTINCT g FROM t) s JOIN t ON t.g = s.g").await?,
        @r#"
    consumed: SELECT "right"."id" FROM (SELECT "g" FROM (SELECT "t"."g" FROM "t") AS "derived_projection" GROUP BY "g") AS "left" INNER JOIN "t" AS "right" ON "left"."g" = "right"."g"
    optimized: SELECT "right"."id" FROM "t" AS "right" WHERE EXISTS (SELECT 1 FROM (SELECT "t"."g" FROM "t" GROUP BY "t"."g") AS "left" WHERE ("left"."g" = "right"."g"))
    "#
    );
    assert_snapshot!(
        consumed_sql(
            "SELECT t.id, s.n FROM (SELECT g, count(*) AS n FROM t GROUP BY g ORDER BY g LIMIT 2) s JOIN t ON t.g = s.g"
        )
        .await?,
        @r#"
    consumed: SELECT "right"."id", "left"."count(Int64(1))" AS "n" FROM (SELECT "t"."g", count(1) AS "count(Int64(1))" FROM "t" GROUP BY "t"."g" ORDER BY "t"."g" ASC NULLS LAST LIMIT 2) AS "left" INNER JOIN "t" AS "right" ON "left"."g" = "right"."g"
    optimized: SELECT "right"."id", "left"."count(Int64(1))" AS "n" FROM (SELECT "t"."g", count(1) AS "count(Int64(1))" FROM "t" GROUP BY "t"."g" ORDER BY "t"."g" ASC NULLS LAST LIMIT 2) AS "left" INNER JOIN "t" AS "right" ON "left"."g" = "right"."g"
    "#
    );
    assert_snapshot!(
        consumed_sql(
            "SELECT t.id FROM t WHERE t.g IN (SELECT g FROM t GROUP BY g ORDER BY g LIMIT 1)"
        )
        .await?,
        @r#"
    consumed: SELECT "t"."id" FROM "t" WHERE "t"."g" IN (SELECT "t_1"."g" FROM "t" AS "t_1" GROUP BY "t_1"."g" ORDER BY "t_1"."g" ASC NULLS LAST LIMIT 1)
    optimized: SELECT "t"."id" FROM "t" WHERE EXISTS (SELECT 1 FROM (SELECT "t_1"."g" FROM "t" AS "t_1" GROUP BY "t_1"."g" ORDER BY "t_1"."g" ASC NULLS LAST LIMIT 1) AS "__correlated_sq_1" WHERE ("t"."g" = "__correlated_sq_1"."g"))
    "#
    );
    Ok(())
}

/// Every query above, through Substrait, on dialects whose engines accept a
/// derived table without a name. The unparser names the derived tables it
/// invents on these too: the references above them still name the relation
/// inside, in the `SELECT` list, a join's `ON` and the `EXISTS` a semi join
/// becomes, and an unnamed derived table leaves them naming a relation it hides.
#[tokio::test]
async fn every_dialect_names_its_derived_tables() -> Result<()> {
    let queries = [
        "SELECT g, count(*) AS n FROM t GROUP BY g ORDER BY g",
        "SELECT g, sum(v) AS s FROM t GROUP BY g ORDER BY s DESC",
        "SELECT u.id, s.total FROM (SELECT g, sum(v) AS total FROM t GROUP BY g) s JOIN u ON u.g = s.g",
        "SELECT u.id FROM (SELECT DISTINCT g FROM t) s JOIN u ON u.g = s.g",
        "SELECT g FROM t INTERSECT SELECT g FROM u",
        "SELECT g FROM t WHERE v > 15 INTERSECT SELECT g FROM u",
        "SELECT g FROM t EXCEPT SELECT g FROM u",
        "SELECT g FROM u EXCEPT SELECT g FROM t WHERE v > 15",
        "SELECT o.id, u.g FROM (SELECT id, g FROM t ORDER BY id LIMIT 2) o JOIN u ON o.g = u.g",
        "SELECT s.g, s.n FROM (SELECT g, count(*) AS n FROM t GROUP BY g ORDER BY g LIMIT 2) s JOIN u ON u.g = s.g",
        "SELECT t.id FROM (SELECT DISTINCT g FROM t) s JOIN t ON t.g = s.g",
        "SELECT t.id, s.n FROM (SELECT g, count(*) AS n FROM t GROUP BY g ORDER BY g LIMIT 2) s JOIN t ON t.g = s.g",
        "SELECT t.id FROM t WHERE t.g IN (SELECT g FROM t GROUP BY g ORDER BY g LIMIT 1)",
    ];
    let dialects: [(&str, Box<dyn Dialect>); 5] = [
        ("default", Box::new(DefaultDialect {})),
        ("sqlite", Box::new(SqliteDialect {})),
        ("duckdb", Box::new(DuckDBDialect::new())),
        ("bigquery", Box::new(BigQueryDialect {})),
        (
            "custom",
            Box::new(
                CustomDialectBuilder::new()
                    .with_identifier_quote_style('"')
                    .build(),
            ),
        ),
    ];
    for (name, dialect) in &dialects {
        assert!(
            !dialect.requires_derived_table_alias(),
            "{name}: the dialects here are the ones that do not require a name"
        );
        for sql in queries {
            if let Err(error) = consumed_sql_for(dialect.as_ref(), sql).await {
                panic!("{name}: {sql}: {error}");
            }
        }
    }
    Ok(())
}

/// The DuckDB SQL for the shapes a sidecar sent over a federated DuckDB
/// upstream failed on (`Referenced table "t" not found`). Each snapshot was run
/// in DuckDB over the rows of [`context`].
#[tokio::test]
async fn duckdb_names_its_derived_tables() -> Result<()> {
    let duckdb = DuckDBDialect::new();
    assert_snapshot!(
        consumed_sql_for(
            &duckdb,
            "SELECT u.id, s.total FROM (SELECT g, sum(v) AS total FROM t GROUP BY g) s JOIN u ON u.g = s.g"
        )
        .await?,
        @r#"
    consumed: SELECT "u"."id", "sum(t.v)" AS "total" FROM (SELECT "t"."g", sum(CAST("t"."v" AS BIGINT)) AS "sum(t.v)" FROM "t" GROUP BY "t"."g") AS "t" INNER JOIN "u" ON "t"."g" = "u"."g"
    optimized: SELECT "u"."id", "sum(t.v)" AS "total" FROM (SELECT "t"."g", sum(CAST("t"."v" AS BIGINT)) AS "sum(t.v)" FROM "t" GROUP BY "t"."g") AS "t" INNER JOIN "u" ON "t"."g" = "u"."g"
    "#
    );
    assert_snapshot!(
        consumed_sql_for(&duckdb, "SELECT g FROM t INTERSECT SELECT g FROM u").await?,
        @r#"
    consumed: SELECT "g" FROM (SELECT "t"."g" FROM "t") AS "t" WHERE EXISTS (SELECT 1 FROM "u" WHERE ("t"."g" IS NOT DISTINCT FROM "u"."g")) GROUP BY "g"
    optimized: SELECT "t"."g" FROM "t" WHERE EXISTS (SELECT 1 FROM "u" WHERE ("t"."g" IS NOT DISTINCT FROM "u"."g")) GROUP BY "t"."g"
    "#
    );
    assert_snapshot!(
        consumed_sql_for(&duckdb, "SELECT g FROM u EXCEPT SELECT g FROM t WHERE v > 15")
            .await?,
        @r#"
    consumed: SELECT "g" FROM (SELECT "u"."g" FROM "u") AS "u" WHERE NOT EXISTS (SELECT 1 FROM "t" WHERE (CAST("t"."v" AS BIGINT) > 15) AND ("u"."g" IS NOT DISTINCT FROM "t"."g")) GROUP BY "g"
    optimized: SELECT "u"."g" FROM "u" WHERE NOT EXISTS (SELECT 1 FROM "t" WHERE ("t"."v" > 15) AND ("u"."g" IS NOT DISTINCT FROM "t"."g")) GROUP BY "u"."g"
    "#
    );
    Ok(())
}
