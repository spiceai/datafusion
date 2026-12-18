// Throwaway probe (not for commit): prints the plan the upstream unparses for
// each sidecar repro query, and the PostgreSQL SQL it writes.
use std::sync::Arc;

use datafusion::arrow::array::{Int32Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::datasource::MemTable;
use datafusion::error::Result;
use datafusion::prelude::*;
use datafusion::sql::unparser::Unparser;
use datafusion::sql::unparser::dialect::PostgreSqlDialect;
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;

const QUERIES: &[&str] = &[
    "SELECT g, count(*) AS n FROM t GROUP BY g ORDER BY g",
    "SELECT g, sum(v) AS s FROM t GROUP BY g ORDER BY s DESC",
    "SELECT u.id, s.total FROM (SELECT g, sum(v) AS total FROM t GROUP BY g) s JOIN u ON u.g = s.g",
    "SELECT g FROM t WHERE v > 15 INTERSECT SELECT g FROM u",
    "SELECT g, count(*) AS n FROM t GROUP BY g",
    "SELECT g FROM t INTERSECT SELECT g FROM u",
    "SELECT g FROM t EXCEPT SELECT g FROM u",
    "SELECT g FROM u EXCEPT SELECT g FROM t WHERE v > 15",
    "SELECT o.id, u.g FROM (SELECT id, g FROM t ORDER BY id LIMIT 2) o JOIN u ON o.g = u.g",
    "SELECT o.id, u.g FROM (SELECT * FROM t ORDER BY id LIMIT 2) o JOIN u ON o.g = u.g",
    "SELECT u.id FROM (SELECT g, sum(v) AS total FROM t GROUP BY g) s JOIN u ON u.g = s.g",
    "SELECT u.id FROM (SELECT DISTINCT g FROM t) s JOIN u ON u.g = s.g",
    "SELECT s.g, s.n FROM (SELECT g, count(*) AS n FROM t GROUP BY g ORDER BY g LIMIT 2) s JOIN u ON u.g = s.g",
];

fn ctx() -> Result<SessionContext> {
    let ctx = SessionContext::new();
    let t = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("g", DataType::Utf8, true),
        Field::new("v", DataType::Int32, true),
    ]));
    let tb = RecordBatch::try_new(
        Arc::clone(&t),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec!["a", "b", "a", "c", "b"])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50])),
        ],
    )?;
    ctx.register_table("t", Arc::new(MemTable::try_new(t, vec![vec![tb]])?))?;
    let u = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("g", DataType::Utf8, true),
    ]));
    let ub = RecordBatch::try_new(
        Arc::clone(&u),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "c", "d"])),
        ],
    )?;
    ctx.register_table("u", Arc::new(MemTable::try_new(u, vec![vec![ub]])?))?;
    Ok(ctx)
}

#[tokio::test]
async fn probe_sidecar_shapes() -> Result<()> {
    let ctx = ctx()?;
    let state = ctx.state();
    let unparser = Unparser::new(&PostgreSqlDialect {});
    let out = std::path::PathBuf::from(std::env::var("PROBE_OUT").expect("PROBE_OUT"));
    std::fs::create_dir_all(&out)?;
    for (i, sql) in QUERIES.iter().enumerate() {
        std::fs::write(out.join(format!("{i:02}-original.sql")), sql)?;
        eprintln!("\n==== {sql}");
        let direct = state.create_logical_plan(sql).await?;
        let direct = state.analyzer().execute_and_check(direct, state.config_options(), |_, _| {})?;
        eprintln!("-- direct SQL: {}", unparser.plan_to_sql(&direct).map(|s| s.to_string()).unwrap_or_else(|e| format!("ERR {e}")));
        let proto = to_substrait_plan(&direct, &state)?;
        let decoded = from_substrait_plan(&state, &proto).await?;
        let decoded = state.analyzer().execute_and_check(decoded, state.config_options(), |_, _| {})?;
        for (label, plan) in [("decoded", decoded.clone()), ("optimized", state.optimize(&decoded)?)] {
        eprintln!("-- {label} plan:\n{}", plan.display_indent());
        match unparser.plan_to_sql(&plan) {
            Ok(s) => {
                eprintln!("-- {label} SQL: {s}");
                std::fs::write(out.join(format!("{i:02}-{label}.sql")), s.to_string())?;
                let rows = ctx.sql(&s.to_string()).await;
                match rows {
                    Ok(df) => match df.collect().await {
                        Ok(b) => eprintln!("-- DF executes it: {} rows", b.iter().map(|b| b.num_rows()).sum::<usize>()),
                        Err(e) => eprintln!("-- DF exec ERR {e}"),
                    },
                    Err(e) => eprintln!("-- DF plan ERR {e}"),
                }
            }
            Err(e) => {
                eprintln!("-- {label} SQL ERR {e}");
                std::fs::write(out.join(format!("{i:02}-{label}.err")), e.to_string())?;
            }
        }
        }
    }
    Ok(())
}
