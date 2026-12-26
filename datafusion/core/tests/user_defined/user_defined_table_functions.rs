// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::HashSet;
use std::fs::File;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Seek;
use std::path::Path;
use std::sync::Arc;

use arrow::array::Int64Array;
use arrow::csv::ReaderBuilder;
use arrow::csv::reader::Format;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::test_util::batches_to_string;
use datafusion::datasource::TableProvider;
use datafusion::datasource::empty::EmptyTable;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::error::Result;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{ExecutionPlan, collect};
use datafusion::prelude::SessionContext;
use datafusion_catalog::TableFunctionImpl;
use datafusion_catalog::{Session, TableFunctionArgs};
use datafusion_common::{DFSchema, ScalarValue};
use datafusion_expr::{
    EmptyRelation, Expr, LogicalPlan, Projection, TableType, Volatility,
};

use async_trait::async_trait;

/// test simple udtf with define read_csv with parameters
#[tokio::test]
async fn test_simple_read_csv_udtf() -> Result<()> {
    let ctx = SessionContext::new();

    ctx.register_udtf("read_csv", Arc::new(SimpleCsvTableFunc {}));

    let csv_file = "tests/tpch-csv/nation.csv";
    // read csv with at most 5 rows
    let rbs = ctx
        .sql(format!("SELECT * FROM read_csv('{csv_file}', 5);").as_str())
        .await?
        .collect()
        .await?;

    insta::assert_snapshot!(batches_to_string(&rbs), @r"
    +-------------+-----------+-------------+-------------------------------------------------------------------------------------------------------------+
    | n_nationkey | n_name    | n_regionkey | n_comment                                                                                                   |
    +-------------+-----------+-------------+-------------------------------------------------------------------------------------------------------------+
    | 1           | ARGENTINA | 1           | al foxes promise slyly according to the regular accounts. bold requests alon                                |
    | 2           | BRAZIL    | 1           | y alongside of the pending deposits. carefully special packages are about the ironic forges. slyly special  |
    | 3           | CANADA    | 1           | eas hang ironic, silent packages. slyly regular packages are furiously over the tithes. fluffily bold       |
    | 4           | EGYPT     | 4           | y above the carefully unusual theodolites. final dugouts are quickly across the furiously regular d         |
    | 5           | ETHIOPIA  | 0           | ven packages wake quickly. regu                                                                             |
    +-------------+-----------+-------------+-------------------------------------------------------------------------------------------------------------+
    ");

    // just run, return all rows
    let rbs = ctx
        .sql(format!("SELECT * FROM read_csv('{csv_file}');").as_str())
        .await?
        .collect()
        .await?;

    insta::assert_snapshot!(batches_to_string(&rbs), @r"
    +-------------+-----------+-------------+--------------------------------------------------------------------------------------------------------------------+
    | n_nationkey | n_name    | n_regionkey | n_comment                                                                                                          |
    +-------------+-----------+-------------+--------------------------------------------------------------------------------------------------------------------+
    | 1           | ARGENTINA | 1           | al foxes promise slyly according to the regular accounts. bold requests alon                                       |
    | 2           | BRAZIL    | 1           | y alongside of the pending deposits. carefully special packages are about the ironic forges. slyly special         |
    | 3           | CANADA    | 1           | eas hang ironic, silent packages. slyly regular packages are furiously over the tithes. fluffily bold              |
    | 4           | EGYPT     | 4           | y above the carefully unusual theodolites. final dugouts are quickly across the furiously regular d                |
    | 5           | ETHIOPIA  | 0           | ven packages wake quickly. regu                                                                                    |
    | 6           | FRANCE    | 3           | refully final requests. regular, ironi                                                                             |
    | 7           | GERMANY   | 3           | l platelets. regular accounts x-ray: unusual, regular acco                                                         |
    | 8           | INDIA     | 2           | ss excuses cajole slyly across the packages. deposits print aroun                                                  |
    | 9           | INDONESIA | 2           |  slyly express asymptotes. regular deposits haggle slyly. carefully ironic hockey players sleep blithely. carefull |
    | 10          | IRAN      | 4           | efully alongside of the slyly final dependencies.                                                                  |
    +-------------+-----------+-------------+--------------------------------------------------------------------------------------------------------------------+
    ");

    Ok(())
}

#[tokio::test]
async fn test_deregister_udtf() -> Result<()> {
    let ctx = SessionContext::new();

    ctx.register_udtf("read_csv", Arc::new(SimpleCsvTableFunc {}));

    assert!(ctx.state().table_functions().contains_key("read_csv"));

    ctx.deregister_udtf("read_csv");

    assert!(!ctx.state().table_functions().contains_key("read_csv"));

    Ok(())
}

#[derive(Debug)]
struct SimpleCsvTable {
    schema: SchemaRef,
    exprs: Vec<Expr>,
    batches: Vec<RecordBatch>,
}

#[async_trait]
impl TableProvider for SimpleCsvTable {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let batches = if !self.exprs.is_empty() {
            let max_return_lines = self.interpreter_expr(state).await?;
            // get max return rows from self.batches
            let mut batches = vec![];
            let mut lines = 0;
            for batch in &self.batches {
                let batch_lines = batch.num_rows();
                if lines + batch_lines > max_return_lines as usize {
                    let batch_lines = max_return_lines as usize - lines;
                    batches.push(batch.slice(0, batch_lines));
                    break;
                } else {
                    batches.push(batch.clone());
                    lines += batch_lines;
                }
            }
            batches
        } else {
            self.batches.clone()
        };
        Ok(MemorySourceConfig::try_new_exec(
            &[batches],
            TableProvider::schema(self),
            projection.map(|p| p.to_vec()),
        )?)
    }
}

impl SimpleCsvTable {
    async fn interpreter_expr(&self, state: &dyn Session) -> Result<i64> {
        use datafusion::logical_expr::expr_rewriter::normalize_col;
        use datafusion::logical_expr::utils::columnize_expr;
        let plan = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: true,
            schema: Arc::new(DFSchema::empty()),
        });
        let logical_plan = Projection::try_new(
            vec![columnize_expr(
                normalize_col(self.exprs[0].clone(), &plan)?,
                &plan,
            )?],
            Arc::new(plan),
        )
        .map(LogicalPlan::Projection)?;
        let rbs = collect(
            state.create_physical_plan(&logical_plan).await?,
            Arc::new(TaskContext::from(state)),
        )
        .await?;
        let limit = rbs[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        Ok(limit)
    }
}

#[derive(Debug)]
struct SimpleCsvTableFunc {}

impl TableFunctionImpl for SimpleCsvTableFunc {
    fn volatility(&self) -> Volatility {
        Volatility::Stable
    }

    fn call_with_args(&self, args: TableFunctionArgs) -> Result<Arc<dyn TableProvider>> {
        let exprs = args.exprs();
        let mut new_exprs = vec![];
        let mut filepath = String::new();
        for expr in exprs {
            match expr {
                Expr::Literal(ScalarValue::Utf8(Some(path)), _) => {
                    filepath.clone_from(path);
                }
                expr => new_exprs.push(expr.clone()),
            }
        }
        let (schema, batches) = read_csv_batches(filepath)?;
        let table = SimpleCsvTable {
            schema,
            exprs: new_exprs.clone(),
            batches,
        };
        Ok(Arc::new(table))
    }
}

/// A function that only reads a file can be compared with `IN`.
#[tokio::test]
async fn test_udtf_in_a_comparison() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.register_udtf("read_csv", Arc::new(SimpleCsvTableFunc {}));
    let rbs = ctx
        .sql("SELECT 'BRAZIL' IN (SELECT n_name FROM read_csv('tests/tpch-csv/nation.csv')) AS hit")
        .await?
        .collect()
        .await?;
    insta::assert_snapshot!(batches_to_string(&rbs), @r"
    +------+
    | hit  |
    +------+
    | true |
    +------+
    ");
    Ok(())
}

/// Test that expressions passed to UDTFs are properly type-coerced
/// This is a regression test for https://github.com/apache/datafusion/issues/19914
#[tokio::test]
async fn test_udtf_type_coercion() -> Result<()> {
    use datafusion::datasource::MemTable;

    #[derive(Debug)]
    struct NoOpTableFunc;

    impl TableFunctionImpl for NoOpTableFunc {
        fn volatility(&self) -> Volatility {
            Volatility::Immutable
        }

        fn call_with_args(&self, _: TableFunctionArgs) -> Result<Arc<dyn TableProvider>> {
            let schema = Arc::new(arrow::datatypes::Schema::empty());
            Ok(Arc::new(MemTable::try_new(schema, vec![vec![]])?))
        }
    }

    let ctx = SessionContext::new();
    ctx.register_udtf("f", Arc::new(NoOpTableFunc));

    // This should not panic - the array elements should be coerced to Float64
    let _ = ctx.sql("SELECT * FROM f(ARRAY[0.1, 1, 2])").await?;

    Ok(())
}

/// Two calls of a table function have equal plans only if their arguments are equal
#[tokio::test]
async fn table_function_calls_with_different_arguments_have_different_plans() -> Result<()>
{
    use arrow::datatypes::{DataType, Field, Schema};

    #[derive(Debug)]
    struct AnyArguments;
    impl TableFunctionImpl for AnyArguments {
        fn call_with_args(&self, _: TableFunctionArgs) -> Result<Arc<dyn TableProvider>> {
            let schema = Schema::new(vec![Field::new("v", DataType::Int64, true)]);
            Ok(Arc::new(EmptyTable::new(Arc::new(schema))))
        }

        fn bind_with_input(
            &self,
            args: TableFunctionArgs,
            input: &DFSchema,
        ) -> Result<Option<datafusion_physical_plan::table_function::TableFunctionBinding>>
        {
            let is_correlated =
                |arg: &&Expr| arg.column_refs().iter().any(|c| input.has_column(c));
            let arguments: Vec<_> =
                args.exprs().iter().filter(is_correlated).cloned().collect();
            Ok((!arguments.is_empty()).then(|| {
                datafusion_physical_plan::table_function::TableFunctionBinding {
                    arguments,
                    evaluator: Arc::new(Lookup),
                }
            }))
        }
    }
    let ctx = SessionContext::new();
    ctx.register_udtf("f", Arc::new(AnyArguments));
    let state = ctx.state();

    let arguments = [
        "",
        "1",
        "2",
        "1, 2",
        "'1'",
        "NULL",
        "'NULL'",
        "'a', 'b'",
        "'2024-01-01'",
        "DATE '2024-01-01'",
        "TIMESTAMP '2024-01-01'",
        r#"'a"), Utf8("b'"#,
        r#"'["a", "b"]'"#,
        r#"'["a, b"]'"#,
        "a.b",
        r#""a.b""#,
        "5 - 2 - 1",
        "5 - (2 - 1)",
        "NOT (true AND false)",
        "(NOT true) AND false",
        "(SELECT 1)",
        "(SELECT 2)",
        "x => 1",
        "y => 1",
        r#"x => 'a"'"#,
        r#"y => 'a"'"#,
        "x => 1 + 0, y => 3 + 0",
        r#""x, Int64(3) + Int64(0) AS y" => 1 + 0"#,
    ];
    let mut plans: Vec<(String, LogicalPlan)> = vec![];
    for lateral in ["", "LATERAL "] {
        for arguments in arguments {
            // Only LATERAL calls take named arguments
            if lateral.is_empty() && arguments.contains("=>") {
                continue;
            }
            let sql = format!("SELECT g.v FROM {lateral}f({arguments}) AS g");
            let plan = state.create_logical_plan(&sql).await?;
            assert_eq!(plan, state.create_logical_plan(&sql).await?, "{sql}");
            for (other_arguments, other) in &plans {
                assert_eq!(
                    plan == *other,
                    arguments == other_arguments,
                    "f({arguments}) and f({other_arguments}):\n{plan}\n{other}"
                );
            }
            plans.push((arguments.to_string(), plan));
        }
    }

    // The static arguments of a correlated call are not in the bound arguments
    let mut hashes = HashSet::new();
    for arguments in [
        "q.k",
        "q.k, 0",
        "q.k, 0.0",
        "q.k, 1",
        "q.k, x => 1",
        "q.k, y => 1",
    ] {
        let sql = format!(
            "SELECT g.hit FROM (VALUES (1)) AS q(k) CROSS JOIN LATERAL f({arguments}) AS g"
        );
        let hash = async || -> Result<u64> {
            let mut hasher = DefaultHasher::new();
            state.create_logical_plan(&sql).await?.hash(&mut hasher);
            Ok(hasher.finish())
        };
        let first = hash().await?;
        assert_eq!(first, hash().await?, "{sql}");
        assert!(hashes.insert(first), "another call has the hash of {sql}");
    }

    // The names of result columns have the text of the call
    let sql = "SELECT v + 1 FROM f(5 - (2 - 1))";
    let plan = state.create_logical_plan(sql).await?;
    assert_eq!(
        plan.schema().field(0).name(),
        "f(Int64(5) - Int64(2) - Int64(1)).v + Int64(1)"
    );
    Ok(())
}

fn read_csv_batches(csv_path: impl AsRef<Path>) -> Result<(SchemaRef, Vec<RecordBatch>)> {
    let mut file = File::open(csv_path)?;
    let (schema, _) = Format::default()
        .with_header(true)
        .infer_schema(&mut file, None)?;
    file.rewind()?;

    let reader = ReaderBuilder::new(Arc::new(schema.clone()))
        .with_header(true)
        .build(file)?;
    let mut batches = vec![];
    for batch in reader {
        batches.push(batch?);
    }
    let schema = Arc::new(schema);
    Ok((schema, batches))
}

/// A two-column table function with a static source argument and one dynamic
/// argument. The evaluator intentionally emits each batch in reverse order.
#[derive(Debug)]
struct Lookup;

impl TableFunctionImpl for Lookup {
    fn volatility(&self) -> Volatility {
        Volatility::Immutable
    }

    fn bind_with_input(
        &self,
        args: TableFunctionArgs,
        _: &DFSchema,
    ) -> Result<Option<datafusion_physical_plan::table_function::TableFunctionBinding>>
    {
        let [
            Expr::Column(source),
            key,
            Expr::Literal(ScalarValue::Int64(Some(1)), Some(metadata)),
        ] = args.exprs()
        else {
            return datafusion_common::plan_err!(
                "lookup expects source, key, and named limit"
            );
        };
        assert_eq!(source.name, "corpus");
        assert_eq!(
            metadata
                .inner()
                .get("spice.parameter_name")
                .map(String::as_str),
            Some("limit")
        );
        Ok(Some(
            datafusion_physical_plan::table_function::TableFunctionBinding {
                arguments: vec![key.clone()],
                evaluator: Arc::new(Lookup),
            },
        ))
    }
}

impl datafusion_physical_plan::table_function::TableFunctionEvaluator for Lookup {
    fn schema(&self) -> SchemaRef {
        use arrow::datatypes::{DataType, Field, Schema};
        Arc::new(Schema::new(vec![
            Field::new("body", DataType::Utf8, false),
            Field::new("hit", DataType::Int64, false),
        ]))
    }
    fn evaluate(
        &self,
        arguments: Vec<arrow::array::ArrayRef>,
        num_rows: usize,
        projection: &[usize],
        _: Arc<TaskContext>,
    ) -> Result<
        futures::stream::BoxStream<
            'static,
            Result<datafusion_physical_plan::table_function::TableFunctionRows>,
        >,
    > {
        use arrow::array::UInt32Array;
        use datafusion_physical_plan::table_function::TableFunctionRows;
        assert_eq!(
            projection,
            &[1],
            "the unused payload must never be requested"
        );
        let input_rows = UInt32Array::from_iter_values((0..num_rows as u32).rev());
        let batch = RecordBatch::try_new(
            Arc::new(self.schema().project(projection)?),
            vec![arrow::compute::take(
                arguments[0].as_ref(),
                &input_rows,
                None,
            )?],
        )?;
        Ok(Box::pin(futures::stream::iter([Ok(TableFunctionRows {
            batch,
            input_rows,
        })])))
    }
}

#[tokio::test]
async fn input_table_function_resolves_static_arguments_and_projects_output() -> Result<()>
{
    let ctx = SessionContext::new();
    ctx.register_udtf("lookup", Arc::new(Lookup));
    let rows = ctx
        .sql(
            "SELECT q.id, r.hit FROM (VALUES (1, 7), (2, 8), (3, 7)) q(id, key)
        CROSS JOIN LATERAL lookup(corpus, q.key + 1, limit => 1) r ORDER BY q.id",
        )
        .await?
        .collect()
        .await?;
    datafusion_common::assert_batches_eq!(
        [
            "+----+-----+",
            "| id | hit |",
            "+----+-----+",
            "| 1  | 8   |",
            "| 2  | 9   |",
            "| 3  | 8   |",
            "+----+-----+"
        ],
        &rows
    );
    Ok(())
}
