// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::datatypes::{DataType, Field, Schema};

use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{
    Column, DFSchema, DFSchemaRef, DataFusionError, NullEquality, Result, TableReference,
    assert_contains, internal_err,
};
use datafusion_expr::expr::{WindowFunction, WindowFunctionParams};
use datafusion_expr::test::function_stub::{
    count, count_udaf, max, max_udaf, min_udaf, sum, sum_udaf,
};
use datafusion_expr::{
    ColumnarValue, EmptyRelation, Expr, ExprFunctionExt, Extension, LogicalPlan,
    LogicalPlanBuilder, Projection, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, TableScanBuilder, Union, UserDefinedLogicalNode,
    UserDefinedLogicalNodeCore, Volatility, WindowFrame, WindowFunctionDefinition, cast,
    col, exists, in_subquery, lit, out_ref_col, scalar_subquery, table_scan, wildcard,
};
use datafusion_functions::unicode;
use datafusion_functions_aggregate::grouping::grouping_udaf;
use datafusion_functions_nested::make_array::make_array_udf;
use datafusion_functions_nested::map::map_udf;
use datafusion_functions_window::rank::rank_udwf;
use datafusion_functions_window::row_number::row_number_udwf;
use datafusion_sql::planner::{ContextProvider, PlannerContext, SqlToRel};
use datafusion_sql::unparser::dialect::{
    BigQueryDialect, CustomDialectBuilder, DefaultDialect as UnparserDefaultDialect,
    DefaultDialect, Dialect as UnparserDialect, MySqlDialect as UnparserMySqlDialect,
    PostgreSqlDialect as UnparserPostgreSqlDialect, SnowflakeDialect, SqliteDialect,
};
use datafusion_sql::unparser::{Unparser, expr_to_sql, plan_to_sql};
use insta::assert_snapshot;
use sqlparser::ast::{Ident, ObjectName, Statement};
use std::hash::Hash;
use std::ops::Add;
use std::sync::Arc;
use std::{fmt, vec};

use crate::common::{MockContextProvider, MockSessionState};
use datafusion_expr::builder::{
    project, subquery_alias, table_scan_with_filter_and_fetch, table_scan_with_filters,
    table_source,
};
use datafusion_functions::core::planner::CoreFunctionPlanner;
use datafusion_functions::unicode::planner::UnicodeFunctionPlanner;
use datafusion_functions_nested::expr_fn::array_element;
use datafusion_functions_nested::extract::array_element_udf;
use datafusion_functions_nested::planner::{FieldAccessPlanner, NestedFunctionPlanner};
use datafusion_sql::unparser::ast::{
    DerivedRelationBuilder, QueryBuilder, RelationBuilder, SelectBuilder,
    TableRelationBuilder,
};
use datafusion_sql::unparser::extension_unparser::{
    UnparseToStatementResult, UnparseWithinStatementResult,
    UserDefinedLogicalNodeUnparser,
};
use sqlparser::dialect::{Dialect, GenericDialect, MySqlDialect};
use sqlparser::parser::Parser;

#[test]
fn test_roundtrip_expr_1() {
    let expr = roundtrip_expr(TableReference::bare("person"), "age > 35").unwrap();
    assert_snapshot!(expr, @"(age > 35)");
}

#[test]
fn test_roundtrip_expr_2() {
    let expr = roundtrip_expr(TableReference::bare("person"), "id = '10'").unwrap();
    assert_snapshot!(expr, @"(id = '10')");
}

#[test]
fn test_roundtrip_expr_3() {
    let expr =
        roundtrip_expr(TableReference::bare("person"), "CAST(id AS VARCHAR)").unwrap();
    assert_snapshot!(expr, @"CAST(id AS VARCHAR)");
}

#[test]
fn test_roundtrip_expr_4() {
    let expr = roundtrip_expr(TableReference::bare("person"), "sum((age * 2))").unwrap();
    assert_snapshot!(expr, @"sum((age * 2))");
}

fn roundtrip_expr(table: TableReference, sql: &str) -> Result<String> {
    let dialect = GenericDialect {};
    let sql_expr = Parser::new(&dialect).try_with_sql(sql)?.parse_expr()?;
    let state = MockSessionState::default().with_aggregate_function(sum_udaf());
    let context = MockContextProvider { state };
    let schema = context.get_table_source(table)?.schema();
    let df_schema = DFSchema::try_from(schema)?;
    let sql_to_rel = SqlToRel::new(&context);
    let expr =
        sql_to_rel.sql_to_expr(sql_expr, &df_schema, &mut PlannerContext::new())?;

    let ast = expr_to_sql(&expr)?;

    Ok(ast.to_string())
}

#[test]
fn roundtrip_statement() -> Result<()> {
    let tests: Vec<&str> = vec![
            "select 1;",
            "select 1 limit 0;",
            "select ta.j1_id from j1 ta join (select 1 as j1_id) tb on ta.j1_id = tb.j1_id;",
            "select ta.j1_id from j1 ta join (select 1 as j1_id) tb using (j1_id);",
            "select ta.j1_id from j1 ta join (select 1 as j1_id) tb on ta.j1_id = tb.j1_id where ta.j1_id > 1;",
            "select ta.j1_id from (select 1 as j1_id) ta;",
            "select ta.j1_id from j1 ta;",
            "select ta.j1_id from j1 ta order by ta.j1_id;",
            "select * from j1 ta order by ta.j1_id, ta.j1_string desc;",
            "select * from j1 limit 10;",
            "select ta.j1_id from j1 ta where ta.j1_id > 1;",
            "select ta.j1_id, tb.j2_string from j1 ta join j2 tb on (ta.j1_id = tb.j2_id);",
            "select ta.j1_id, tb.j2_string, tc.j3_string from j1 ta join j2 tb on (ta.j1_id = tb.j2_id) join j3 tc on (ta.j1_id = tc.j3_id);",
            "select * from (select id, first_name from person)",
            "select * from (select id, first_name from (select * from person))",
            "select id, count(*) as cnt from (select id from person) group by id",
            "select (id-1)/2, count(*) / (sum(id/10)-1) as agg_expr from (select (id-1) as id from person) group by id",
            "select CAST(id/2 as VARCHAR) NOT LIKE 'foo*' from person where NOT EXISTS (select ta.j1_id, tb.j2_string from j1 ta join j2 tb on (ta.j1_id = tb.j2_id))",
            r#"select "First Name" from person_quoted_cols"#,
            "select DISTINCT id FROM person",
            "select DISTINCT on (id) id, first_name from person",
            "select DISTINCT on (id) id, first_name from person order by id",
            r#"select id, count("First Name") as cnt from (select id, "First Name" from person_quoted_cols) group by id"#,
            "select id, count(*) as cnt from (select p1.id as id from person p1 inner join person p2 on p1.id=p2.id) group by id",
            "select id, count(*), first_name from person group by first_name, id",
            "select id, sum(age), first_name from person group by first_name, id",
            "select id, count(*), first_name
            from person
            where id!=3 and first_name=='test'
            group by first_name, id
            having count(*)>5 and count(*)<10
            order by count(*)",
            r#"select id, count("First Name") as count_first_name, "Last Name"
            from person_quoted_cols
            where id!=3 and "First Name"=='test'
            group by "Last Name", id
            having count_first_name>5 and count_first_name<10
            order by count_first_name, "Last Name""#,
            r#"select p.id, count("First Name") as count_first_name,
            "Last Name", sum(qp.id/p.id - (select sum(id) from person_quoted_cols) ) / (select count(*) from person)
            from (select id, "First Name", "Last Name" from person_quoted_cols) qp
            inner join (select * from person) p
            on p.id = qp.id
            where p.id!=3 and "First Name"=='test' and qp.id in
            (select id from (select id, count(*) from person group by id having count(*) > 0))
            group by "Last Name", p.id
            having count_first_name>5 and count_first_name<10
            order by count_first_name, "Last Name""#,
            r#"SELECT j1_string as string FROM j1
            UNION ALL
            SELECT j2_string as string FROM j2"#,
            r#"SELECT j1_string as string FROM j1
            UNION ALL
            SELECT j2_string as string FROM j2
            ORDER BY string DESC
            LIMIT 10"#,
            r#"SELECT col1, id FROM (
                SELECT j1_string AS col1, j1_id AS id FROM j1
                UNION ALL
                SELECT j2_string AS col1, j2_id AS id FROM j2
                UNION ALL
                SELECT j3_string AS col1, j3_id AS id FROM j3
            ) AS subquery GROUP BY col1, id ORDER BY col1 ASC, id ASC"#,
            r#"SELECT col1, id FROM (
                SELECT j1_string AS col1, j1_id AS id FROM j1
                UNION
                SELECT j2_string AS col1, j2_id AS id FROM j2
                UNION
                SELECT j3_string AS col1, j3_id AS id FROM j3
            ) AS subquery ORDER BY col1 ASC, id ASC"#,
            "SELECT id, count(*) over (PARTITION BY first_name ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
            last_name, sum(id) over (PARTITION BY first_name ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
            first_name from person",
            r#"SELECT id, count(distinct id) over (ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
            sum(id) OVER (PARTITION BY first_name ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) from person"#,
            "SELECT id, sum(id) OVER (PARTITION BY first_name ROWS BETWEEN 5 PRECEDING AND 2 FOLLOWING) from person",
            "WITH t1 AS (SELECT j1_id AS id, j1_string name FROM j1), t2 AS (SELECT j2_id AS id, j2_string name FROM j2) SELECT * FROM t1 JOIN t2 USING (id, name)",
            "WITH w1 AS (SELECT 'a' as col), w2 AS (SELECT 'b' as col), w3 as (SELECT 'c' as col) SELECT * FROM w1 UNION ALL SELECT * FROM w2 UNION ALL SELECT * FROM w3",
            "WITH w1 AS (SELECT 'a' as col), w2 AS (SELECT 'b' as col), w3 as (SELECT 'c' as col), w4 as (SELECT 'd' as col) SELECT * FROM w1 UNION ALL SELECT * FROM w2 UNION ALL SELECT * FROM w3 UNION ALL SELECT * FROM w4",
            "WITH w1 AS (SELECT 'a' as col), w2 AS (SELECT 'b' as col) SELECT * FROM w1 JOIN w2 ON w1.col = w2.col UNION ALL SELECT * FROM w1 JOIN w2 ON w1.col = w2.col UNION ALL SELECT * FROM w1 JOIN w2 ON w1.col = w2.col",
            r#"SELECT id, first_name,
            SUM(id) AS total_sum,
            SUM(id) OVER (PARTITION BY first_name ROWS BETWEEN 5 PRECEDING AND 2 FOLLOWING) AS moving_sum,
            MAX(SUM(id)) OVER (PARTITION BY first_name ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS max_total
            FROM person JOIN orders ON person.id = orders.customer_id GROUP BY id, first_name"#,
            r#"SELECT id, first_name,
            SUM(id) AS total_sum,
            SUM(id) OVER (PARTITION BY first_name ROWS BETWEEN 5 PRECEDING AND 2 FOLLOWING) AS moving_sum,
            MAX(SUM(id)) OVER (PARTITION BY first_name ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS max_total
            FROM (SELECT id, first_name from person) person JOIN (SELECT customer_id FROM orders) orders ON person.id = orders.customer_id GROUP BY id, first_name"#,
            r#"SELECT id, first_name, last_name, customer_id, SUM(id) AS total_sum
            FROM person
            JOIN orders ON person.id = orders.customer_id
            GROUP BY ROLLUP(id, first_name, last_name, customer_id)"#,
            r#"SELECT id, first_name, last_name,
            SUM(id) AS total_sum,
            COUNT(*) AS total_count,
            SUM(id) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total
            FROM person
            GROUP BY GROUPING SETS ((id, first_name, last_name), (first_name, last_name), (last_name))"#,
            "SELECT ARRAY[1, 2, 3]",
            "SELECT ARRAY[1, 2, 3][1]",
            "SELECT [1, 2, 3]",
            "SELECT [1, 2, 3][1]",
            "SELECT left[1] FROM array",
            "SELECT {a:1, b:2}",
            "SELECT s.a FROM (SELECT {a:1, b:2} AS s)",
            // A qualified struct field path, fed back to the planner as the AST it
            // was emitted as, not as re-parsed text.
            "SELECT u.struct_col.field1 FROM unnest_table u",
            "SELECT MAP {'a': 1, 'b': 2}",
            // Ordered aggregates, both spellings of the ordering.
            "SELECT first_name, last_value(age ORDER BY salary) FROM person GROUP BY first_name",
            "SELECT first_name, first_value(age ORDER BY salary DESC) FROM person GROUP BY first_name",
            "SELECT first_name, array_agg(age ORDER BY salary) FROM person GROUP BY first_name",
            "SELECT first_name, array_agg(DISTINCT age ORDER BY salary, id) FROM person GROUP BY first_name",
            "SELECT first_name, string_agg(CAST(age AS VARCHAR), ',' ORDER BY salary) FROM person GROUP BY first_name",
            "SELECT first_name, percentile_cont(0.5) WITHIN GROUP (ORDER BY age) FROM person GROUP BY first_name",
    ];

    // For each test sql string, we transform as follows:
    // sql -> ast::Statement (s1) -> LogicalPlan (p1) -> ast::Statement (s2) -> LogicalPlan (p2)
    // We test not that s1==s2, but rather p1==p2. This ensures that unparser preserves the logical
    // query information of the original sql string and disreguards other differences in syntax or
    // quoting.
    for query in tests {
        let dialect = GenericDialect {};
        let statement = Parser::new(&dialect)
            .try_with_sql(query)?
            .parse_statement()?;
        let state = MockSessionState::default()
            .with_scalar_function(make_array_udf())
            .with_scalar_function(array_element_udf())
            .with_scalar_function(map_udf())
            .with_aggregate_function(sum_udaf())
            .with_aggregate_function(count_udaf())
            .with_aggregate_function(max_udaf())
            .with_aggregate_function(
                datafusion_functions_aggregate::array_agg::array_agg_udaf(),
            )
            .with_aggregate_function(
                datafusion_functions_aggregate::first_last::first_value_udaf(),
            )
            .with_aggregate_function(
                datafusion_functions_aggregate::first_last::last_value_udaf(),
            )
            .with_aggregate_function(
                datafusion_functions_aggregate::string_agg::string_agg_udaf(),
            )
            .with_aggregate_function(
                datafusion_functions_aggregate::percentile_cont::percentile_cont_udaf(),
            )
            .with_expr_planner(Arc::new(CoreFunctionPlanner::default()))
            .with_expr_planner(Arc::new(NestedFunctionPlanner))
            .with_expr_planner(Arc::new(FieldAccessPlanner));
        let context = MockContextProvider { state };
        let sql_to_rel = SqlToRel::new(&context);
        let plan = sql_to_rel.sql_statement_to_plan(statement).unwrap();

        let roundtrip_statement = plan_to_sql(&plan)?;
        let plan_roundtrip = sql_to_rel
            .sql_statement_to_plan(roundtrip_statement.clone())
            .unwrap();

        let original_names = relation_names(&plan)?;
        assert_eq!(
            without_identity_aliases(plan, &original_names)?,
            without_identity_aliases(plan_roundtrip, &original_names)?
        );
    }

    Ok(())
}

/// The names of the relations `plan` introduces: scans and subquery aliases,
/// through every subquery.
fn relation_names(
    plan: &LogicalPlan,
) -> Result<std::collections::HashSet<TableReference>> {
    use datafusion_common::tree_node::TreeNodeRecursion;
    let mut names = std::collections::HashSet::new();
    plan.apply_with_subqueries(|node| {
        match node {
            LogicalPlan::TableScan(scan) => {
                names.insert(scan.table_name.clone());
            }
            LogicalPlan::SubqueryAlias(alias) => {
                names.insert(alias.alias.clone());
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(names)
}

/// `plan` with each alias that repeats the name of the column it wraps removed.
///
/// The unparser names a derived table's output that reads an aggregate (`COUNT(*)
/// AS "COUNT(*)"`), since engines other than DataFusion name it otherwise
/// (PostgreSQL: `count`). Planned again, the name becomes an alias that renames
/// nothing, so it is dropped before the plans are compared.
///
/// A derived table the unparser named only so its SQL parses (`derived_*`) is
/// dropped too, and the columns read through its name are given back the
/// qualifier each has inside it. Only a name `original_names` lacks, that one
/// subquery alias in `plan` carries, over an input with no column name twice,
/// is mapped: every reference spelled with it then binds to that alias, in
/// whatever scope it sits. Any other keeps its alias, which the comparison sees.
fn without_identity_aliases(
    plan: LogicalPlan,
    original_names: &std::collections::HashSet<TableReference>,
) -> Result<LogicalPlan> {
    use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
    use std::collections::HashMap;
    // Columns the unparser's invented derived-table names qualify, mapped back
    // to the qualifier each column has inside that derived table; `None` for a
    // name that cannot be mapped.
    let mut invented: HashMap<
        TableReference,
        Option<HashMap<String, Option<TableReference>>>,
    > = HashMap::new();
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::SubqueryAlias(subquery_alias) = node
            && subquery_alias.alias.table().starts_with("derived_")
            && !original_names.contains(&subquery_alias.alias)
        {
            let mut by_name = HashMap::new();
            let mut unique = true;
            for (qualifier, field) in subquery_alias.input.schema().iter() {
                unique &= by_name
                    .insert(field.name().clone(), qualifier.cloned())
                    .is_none();
            }
            invented
                .entry(subquery_alias.alias.clone())
                .and_modify(|mapping| *mapping = None)
                .or_insert_with(|| unique.then_some(by_name));
        }
        // A scan of the name makes a reference spelled with it ambiguous.
        if let LogicalPlan::TableScan(scan) = node {
            invented.insert(scan.table_name.clone(), None);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let invented: HashMap<_, _> = invented
        .into_iter()
        .filter_map(|(alias, mapping)| Some((alias, mapping?)))
        .collect();
    plan.transform_up_with_subqueries(|node| {
        // A derived table named after the one relation its outputs come from,
        // which the unparser writes where the plan has no subquery alias:
        // every column keeps the qualifier it had.
        if let LogicalPlan::SubqueryAlias(subquery_alias) = &node
            && subquery_alias
                .input
                .schema()
                .iter()
                .all(|(qualifier, _)| qualifier == Some(&subquery_alias.alias))
        {
            return Ok(Transformed::yes(subquery_alias.input.as_ref().clone()));
        }
        if let LogicalPlan::SubqueryAlias(subquery_alias) = &node
            && invented.contains_key(&subquery_alias.alias)
        {
            return Ok(Transformed::yes(subquery_alias.input.as_ref().clone()));
        }
        let rewritten = node.map_expressions(|expr| {
            expr.transform_up(|expr| match expr {
                Expr::Column(column)
                    if let Some(qualifier) = column
                        .relation
                        .as_ref()
                        .and_then(|relation| invented.get(relation))
                        .and_then(|names| names.get(&column.name)) =>
                {
                    Ok(Transformed::yes(Expr::Column(Column::new(
                        qualifier.clone(),
                        column.name,
                    ))))
                }
                Expr::Alias(alias)
                    if alias.relation.is_none()
                        && matches!(
                            alias.expr.as_ref(),
                            Expr::Column(column)
                                if column.relation.is_none() && column.name == alias.name
                        ) =>
                {
                    Ok(Transformed::yes(*alias.expr))
                }
                expr => Ok(Transformed::no(expr)),
            })
        })?;
        if rewritten.transformed {
            rewritten.map_data(|node| node.recompute_schema())
        } else {
            Ok(rewritten)
        }
    })
    .map(|transformed| transformed.data)
}

#[test]
fn roundtrip_crossjoin() -> Result<()> {
    let query = "select j1.j1_id, j2.j2_string from j1, j2";

    let dialect = GenericDialect {};
    let statement = Parser::new(&dialect)
        .try_with_sql(query)?
        .parse_statement()?;

    let state = MockSessionState::default()
        .with_expr_planner(Arc::new(CoreFunctionPlanner::default()));

    let context = MockContextProvider { state };
    let sql_to_rel = SqlToRel::new(&context);
    let plan = sql_to_rel.sql_statement_to_plan(statement).unwrap();

    let roundtrip_statement = plan_to_sql(&plan)?;

    let actual = &roundtrip_statement.to_string();
    println!("roundtrip sql: {actual}");
    println!("plan {}", plan.display_indent());

    let plan_roundtrip = sql_to_rel
        .sql_statement_to_plan(roundtrip_statement)
        .unwrap();
    assert_snapshot!(
        plan_roundtrip,
        @r"
    Projection: j1.j1_id, j2.j2_string
      Cross Join:
        TableScan: j1
        TableScan: j2
    "
    );

    Ok(())
}

#[macro_export]
macro_rules! roundtrip_statement_with_dialect_helper {
    (
        sql: $sql:expr,
        parser_dialect: $parser_dialect:expr,
        unparser_dialect: $unparser_dialect:expr,
        expected: @ $expected:literal $(,)?
    ) => {{
        let statement = Parser::new(&$parser_dialect)
            .try_with_sql($sql)?
            .parse_statement()?;

        let state = MockSessionState::default()
            .with_aggregate_function(max_udaf())
            .with_aggregate_function(min_udaf())
            .with_aggregate_function(
                datafusion_functions_aggregate::approx_percentile_cont::approx_percentile_cont_udaf(),
            )
            .with_aggregate_function(
                datafusion_functions_aggregate::percentile_cont::percentile_cont_udaf(),
            )
            .with_aggregate_function(
                datafusion_functions_aggregate::array_agg::array_agg_udaf(),
            )
            .with_aggregate_function(
                datafusion_functions_aggregate::first_last::first_value_udaf(),
            )
            .with_aggregate_function(
                datafusion_functions_aggregate::first_last::last_value_udaf(),
            )
            .with_aggregate_function(
                datafusion_functions_aggregate::string_agg::string_agg_udaf(),
            )
            .with_expr_planner(Arc::new(CoreFunctionPlanner::default()))
            .with_expr_planner(Arc::new(NestedFunctionPlanner))
            .with_expr_planner(Arc::new(FieldAccessPlanner));

        let context = MockContextProvider { state };
        let sql_to_rel = SqlToRel::new(&context);
        let plan = sql_to_rel
            .sql_statement_to_plan(statement)
            .unwrap_or_else(|e| panic!("Failed to parse sql: {}\n{e}", $sql));

        let unparser = Unparser::new(&$unparser_dialect);
        let roundtrip_statement = unparser.plan_to_sql(&plan)?;

        let actual = &roundtrip_statement.to_string();
        insta::assert_snapshot!(actual, @ $expected);
    }};
}

#[test]
fn roundtrip_statement_with_dialect_1() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select min(ta.j1_id) as j1_min from j1 ta order by min(ta.j1_id) limit 10;",
        parser_dialect: MySqlDialect {},
        unparser_dialect: UnparserMySqlDialect {},
        expected: @"SELECT min(`ta`.`j1_id`) AS `j1_min` FROM `j1` AS `ta` ORDER BY `j1_min` ASC LIMIT 10",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_2() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select min(ta.j1_id) as j1_min from j1 ta order by min(ta.j1_id) limit 10;",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT min(ta.j1_id) AS j1_min FROM j1 AS ta ORDER BY j1_min ASC NULLS LAST LIMIT 10",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_3() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select min(ta.j1_id) as j1_min, max(tb.j1_max) from j1 ta, (select distinct max(ta.j1_id) as j1_max from j1 ta order by max(ta.j1_id)) tb order by min(ta.j1_id) limit 10;",
        parser_dialect: MySqlDialect {},
        unparser_dialect: UnparserMySqlDialect {},
        expected: @"SELECT min(`ta`.`j1_id`) AS `j1_min`, max(`tb`.`j1_max`) FROM `j1` AS `ta` CROSS JOIN (SELECT DISTINCT max(`ta`.`j1_id`) AS `j1_max` FROM `j1` AS `ta`) AS `tb` ORDER BY `j1_min` ASC LIMIT 10",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_postgres_any_array_expr() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select left from array where 1 = any(left);",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserPostgreSqlDialect {},
        expected: @r#"SELECT "array"."left" FROM "array" WHERE 1 = ANY("array"."left")"#,
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_4() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select 1 as j1_id);",
        parser_dialect: MySqlDialect {},
        unparser_dialect: UnparserMySqlDialect {},
        expected: @"SELECT `j1_id` FROM (SELECT 1 AS `j1_id`) AS `derived_projection`",
    );
    Ok(())
}

#[test]
fn unparse_preserves_derived_aggregate_output_name() -> Result<()> {
    let schema = Schema::new(vec![Field::new("j1_id", DataType::Int32, false)]);
    let aggregate = sum(col("j1.j1_id"));
    let output = Expr::Column(Column::from_name(aggregate.schema_name().to_string()));
    let plan = table_scan(Some("j1"), &schema, None)?
        .aggregate(Vec::<Expr>::new(), vec![aggregate])?
        .project(vec![output.clone().alias("visible"), output.clone()])?
        .project(vec![output])?
        .build()?;

    let sql = Unparser::new(&UnparserPostgreSqlDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    println!("UNPARSED_SQL={sql}");
    assert_snapshot!(
        sql,
        @r#"SELECT "sum(j1.j1_id)" FROM (SELECT sum("j1"."j1_id") AS "visible", sum("j1"."j1_id") AS "sum(j1.j1_id)" FROM "j1") AS "derived_projection""#
    );

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    println!("BIGQUERY_SQL={sql}");
    assert_snapshot!(
        sql,
        @r#"SELECT `sum_40j1_46j1_id_41` FROM (SELECT sum(`j1`.`j1_id`) AS `visible`, sum(`j1`.`j1_id`) AS `sum_40j1_46j1_id_41` FROM `j1`)"#
    );
    Ok(())
}

#[test]
fn roundtrip_rebases_derived_projection_references() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select ta.j1_id as j1_id from j1 ta);",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT j1_id FROM (SELECT ta.j1_id FROM j1 AS ta) AS ta",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select ta.j1_id as j1_id from j1 ta);",
        parser_dialect: MySqlDialect {},
        unparser_dialect: UnparserMySqlDialect {},
        expected: @"SELECT `j1_id` FROM (SELECT `ta`.`j1_id` FROM `j1` AS `ta`) AS `ta`",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select ta.j1_id as j1_id from j1 ta) order by j1_id;",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT j1_id FROM (SELECT ta.j1_id FROM j1 AS ta) AS ta ORDER BY ta.j1_id ASC NULLS LAST",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select ta.j1_id as j1_id from j1 ta) order by j1_id;",
        parser_dialect: MySqlDialect {},
        unparser_dialect: UnparserMySqlDialect {},
        expected: @"SELECT `j1_id` FROM (SELECT `ta`.`j1_id` FROM `j1` AS `ta`) AS `ta` ORDER BY `ta`.`j1_id` ASC",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select ta.j1_id as j1_id from j1 ta) where j1_id > 1;",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT ta.j1_id FROM (SELECT ta.j1_id FROM j1 AS ta) AS ta WHERE (ta.j1_id > 1)",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select ta.j1_id as j1_id from j1 ta) where j1_id > 1;",
        parser_dialect: MySqlDialect {},
        unparser_dialect: UnparserMySqlDialect {},
        expected: @"SELECT `ta`.`j1_id` FROM (SELECT `ta`.`j1_id` FROM `j1` AS `ta`) AS `ta` WHERE (`ta`.`j1_id` > 1)",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select distinct ta.j1_id as j1_id from j1 ta);",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT ta.j1_id FROM (SELECT DISTINCT ta.j1_id FROM j1 AS ta) AS ta",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select distinct ta.j1_id as j1_id from j1 ta);",
        parser_dialect: MySqlDialect {},
        unparser_dialect: UnparserMySqlDialect {},
        expected: @"SELECT `ta`.`j1_id` FROM (SELECT DISTINCT `ta`.`j1_id` FROM `j1` AS `ta`) AS `ta`",
    );

    let statement = Parser::new(&GenericDialect {})
        .try_with_sql("select j1_id from (select ta.j1_id as j1_id from j1 ta)")?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;
    let plan = LogicalPlanBuilder::from(plan)
        .filter(col("ta.j1_id").gt(lit(1)))?
        .build()?;
    let unparser = Unparser::new(&UnparserMySqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @"SELECT `j1_id` FROM (SELECT `ta`.`j1_id` FROM `j1` AS `ta`) AS `ta` WHERE (`ta`.`j1_id` > 1)"
    );

    let schema = Schema::new(vec![Field::new("j1_id", DataType::Int32, false)]);
    let plan = table_scan(Some("j1"), &schema, None)?
        .alias("ta")?
        .project(vec![col("ta.j1_id")])?
        .filter(col("ta.j1_id").gt(lit(0)))?
        .project(vec![lit(1)])?
        .build()?;
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @"SELECT 1 FROM (SELECT `ta`.`j1_id` FROM `j1` AS `ta`) AS `ta` WHERE (`ta`.`j1_id` > 0)"
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_5() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select j1_id from (select j1_id from j1 limit 10);",
        parser_dialect: MySqlDialect {},
        unparser_dialect: UnparserMySqlDialect {},
        // `j1` is enclosed by `derived_limit`, so the outer reference is left unqualified.
        expected: @"SELECT `derived_limit`.`j1_id` FROM (SELECT `j1`.`j1_id` FROM `j1`) AS `derived_limit` LIMIT 10",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_6() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select ta.j1_id from j1 ta order by j1_id limit 10;",
        parser_dialect: MySqlDialect {},
        unparser_dialect: UnparserMySqlDialect {},
        expected: @"SELECT `ta`.`j1_id` FROM `j1` AS `ta` ORDER BY `ta`.`j1_id` ASC LIMIT 10",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_7() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select ta.j1_id from j1 ta order by j1_id limit 10;",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT ta.j1_id FROM j1 AS ta ORDER BY ta.j1_id ASC NULLS LAST LIMIT 10",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_8() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT j1_id FROM j1
                  UNION ALL
                  SELECT tb.j2_id as j1_id FROM j2 tb
                  ORDER BY j1_id
                  LIMIT 10;",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT j1.j1_id FROM j1 UNION ALL SELECT tb.j2_id AS j1_id FROM j2 AS tb ORDER BY j1_id ASC NULLS LAST LIMIT 10",
    );
    Ok(())
}

// Test query with derived tables that put distinct,sort,limit on the wrong level
#[test]
fn roundtrip_statement_with_dialect_9() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT j1_string from j1 order by j1_id",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT j1.j1_string FROM j1 ORDER BY j1.j1_id ASC NULLS LAST",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_10() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT j1_string AS a from j1 order by j1_id",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT j1.j1_string AS a FROM j1 ORDER BY j1.j1_id ASC NULLS LAST",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_11() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT j1_string from j1 join j2 on j1.j1_id = j2.j2_id order by j1_id",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT j1.j1_string FROM j1 INNER JOIN j2 ON (j1.j1_id = j2.j2_id) ORDER BY j1.j1_id ASC NULLS LAST",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_12() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "
                SELECT
                  j1_string,
                  j2_string
                FROM
                  (
                    SELECT
                      distinct j1_id,
                      j1_string,
                      j2_string
                    from
                      j1
                      INNER join j2 ON j1.j1_id = j2.j2_id
                    order by
                      j1.j1_id desc
                    limit
                      10
                  ) abc
                ORDER BY
                  abc.j2_string",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT abc.j1_string, abc.j2_string FROM (SELECT DISTINCT j1.j1_id, j1.j1_string, j2.j2_string FROM j1 INNER JOIN j2 ON (j1.j1_id = j2.j2_id) ORDER BY j1.j1_id DESC NULLS FIRST LIMIT 10) AS abc ORDER BY abc.j2_string ASC NULLS LAST",
    );
    Ok(())
}

// more tests around subquery/derived table roundtrip
#[test]
fn roundtrip_statement_with_dialect_13() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT string_count FROM (
                    SELECT
                        j1_id,
                        min(j2_string)
                    FROM
                        j1 LEFT OUTER JOIN j2 ON
                                    j1_id = j2_id
                    GROUP BY
                        j1_id
                ) AS agg (id, string_count)
            ",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT agg.string_count FROM (SELECT j1.j1_id, min(j2.j2_string) FROM j1 LEFT OUTER JOIN j2 ON (j1.j1_id = j2.j2_id) GROUP BY j1.j1_id) AS agg (id, string_count)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_14() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "
                SELECT
                  j1_string,
                  j2_string
                FROM
                  (
                    SELECT
                      j1_id,
                      j1_string,
                      j2_string
                    from
                      j1
                      INNER join j2 ON j1.j1_id = j2.j2_id
                    group by
                      j1_id,
                      j1_string,
                      j2_string
                    order by
                      j1.j1_id desc
                    limit
                      10
                  ) abc
                ORDER BY
                  abc.j2_string",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT abc.j1_string, abc.j2_string FROM (SELECT j1.j1_id, j1.j1_string, j2.j2_string FROM j1 INNER JOIN j2 ON (j1.j1_id = j2.j2_id) GROUP BY j1.j1_id, j1.j1_string, j2.j2_string ORDER BY j1.j1_id DESC NULLS FIRST LIMIT 10) AS abc ORDER BY abc.j2_string ASC NULLS LAST",
    );
    Ok(())
}

// Test query that order by columns are not in select columns
#[test]
fn roundtrip_statement_with_dialect_15() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "
                SELECT
                  j1_string
                FROM
                  (
                    SELECT
                      j1_string,
                      j2_string
                    from
                      j1
                      INNER join j2 ON j1.j1_id = j2.j2_id
                    order by
                      j1.j1_id desc,
                      j2.j2_id desc
                    limit
                      10
                  ) abc
                ORDER BY
                  j2_string",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT abc.j1_string FROM (SELECT j1.j1_string, j2.j2_string FROM j1 INNER JOIN j2 ON (j1.j1_id = j2.j2_id) ORDER BY j1.j1_id DESC NULLS FIRST, j2.j2_id DESC NULLS FIRST LIMIT 10) AS abc ORDER BY abc.j2_string ASC NULLS LAST",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_16() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM (SELECT j1_id from j1) AS c (id)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT c.id FROM (SELECT j1.j1_id FROM j1) AS c (id)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_17() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM (SELECT j1_id as id from j1) AS c",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT c.id FROM (SELECT j1.j1_id AS id FROM j1) AS c",
    );
    Ok(())
}

// Test query that has calculation in derived table with columns
#[test]
fn roundtrip_statement_with_dialect_18() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM (SELECT j1_id + 1 * 3 from j1) AS c (id)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT c.id FROM (SELECT (j1.j1_id + (1 * 3)) FROM j1) AS c (id)",
    );
    Ok(())
}

// Test query that has limit/distinct/order in derived table with columns
#[test]
fn roundtrip_statement_with_dialect_19() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM (SELECT distinct (j1_id + 1 * 3) FROM j1 LIMIT 1) AS c (id)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT c.id FROM (SELECT DISTINCT (j1.j1_id + (1 * 3)) FROM j1 LIMIT 1) AS c (id)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_20() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM (SELECT j1_id + 1 FROM j1 ORDER BY j1_id DESC LIMIT 1) AS c (id)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT c.id FROM (SELECT (j1.j1_id + 1) FROM j1 ORDER BY j1.j1_id DESC NULLS FIRST LIMIT 1) AS c (id)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_21() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM (SELECT CAST((CAST(j1_id as BIGINT) + 1) as int) * 10 FROM j1 LIMIT 1) AS c (id)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT c.id FROM (SELECT (CAST((CAST(j1.j1_id AS BIGINT) + 1) AS INTEGER) * 10) FROM j1 LIMIT 1) AS c (id)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_22() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM (SELECT CAST(j1_id as BIGINT) + 1 FROM j1 ORDER BY j1_id LIMIT 1) AS c (id)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT c.id FROM (SELECT (CAST(j1.j1_id AS BIGINT) + 1) FROM j1 ORDER BY j1.j1_id ASC NULLS LAST LIMIT 1) AS c (id)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_23() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT temp_j.id2 FROM (SELECT j1_id, j1_string FROM j1) AS temp_j(id2, string2)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT temp_j.id2 FROM (SELECT j1.j1_id, j1.j1_string FROM j1) AS temp_j (id2, string2)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_24() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT temp_j.id2 FROM (SELECT j1_id, j1_string FROM j1) AS temp_j(id2, string2)",
        parser_dialect: GenericDialect {},
        unparser_dialect: SqliteDialect {},
        expected: @"SELECT `temp_j`.`id2` FROM (SELECT `j1`.`j1_id` AS `id2`, `j1`.`j1_string` AS `string2` FROM `j1`) AS `temp_j`",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_25() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM (SELECT j1_id + 1 FROM j1) AS temp_j(id2)",
        parser_dialect: GenericDialect {},
        unparser_dialect: SqliteDialect {},
        expected: @"SELECT `temp_j`.`id2` FROM (SELECT (`j1`.`j1_id` + 1) AS `id2` FROM `j1`) AS `temp_j`",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_26() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM (SELECT j1_id FROM j1 LIMIT 1) AS temp_j(id2)",
        parser_dialect: GenericDialect {},
        unparser_dialect: SqliteDialect {},
        expected: @"SELECT `temp_j`.`id2` FROM (SELECT `j1`.`j1_id` AS `id2` FROM `j1` LIMIT 1) AS `temp_j`",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_27() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3])",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @r#"SELECT "UNNEST(make_array(Int64(1),Int64(2),Int64(3)))" FROM (SELECT UNNEST([1, 2, 3]) AS "UNNEST(make_array(Int64(1),Int64(2),Int64(3)))") AS derived_projection ("UNNEST(make_array(Int64(1),Int64(2),Int64(3)))")"#,
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_28() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]) AS t1 (c1)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @r#"SELECT t1.c1 FROM (SELECT UNNEST([1, 2, 3]) AS "UNNEST(make_array(Int64(1),Int64(2),Int64(3)))") AS t1 (c1)"#,
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_29() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]), j1",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @r#"SELECT "UNNEST(make_array(Int64(1),Int64(2),Int64(3)))", j1.j1_id, j1.j1_string FROM (SELECT UNNEST([1, 2, 3]) AS "UNNEST(make_array(Int64(1),Int64(2),Int64(3)))") AS derived_projection ("UNNEST(make_array(Int64(1),Int64(2),Int64(3)))") CROSS JOIN j1"#,
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_30() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]) u(c1) JOIN j1 ON u.c1 = j1.j1_id",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @r#"SELECT u.c1, j1.j1_id, j1.j1_string FROM (SELECT UNNEST([1, 2, 3]) AS "UNNEST(make_array(Int64(1),Int64(2),Int64(3)))") AS u (c1) INNER JOIN j1 ON (u.c1 = j1.j1_id)"#,
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_31() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]) u(c1) UNION ALL SELECT * FROM UNNEST([4,5,6]) u(c1)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @r#"SELECT u.c1 FROM (SELECT UNNEST([1, 2, 3]) AS "UNNEST(make_array(Int64(1),Int64(2),Int64(3)))") AS u (c1) UNION ALL SELECT u.c1 FROM (SELECT UNNEST([4, 5, 6]) AS "UNNEST(make_array(Int64(4),Int64(5),Int64(6)))") AS u (c1)"#,
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_32() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3])",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT UNNEST(make_array(Int64(1),Int64(2),Int64(3))) FROM UNNEST([1, 2, 3])",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_33() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM unnest_table u, UNNEST(u.array_col)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @r#"SELECT u.array_col, u.struct_col, "UNNEST(outer_ref(u.array_col))" FROM unnest_table AS u CROSS JOIN LATERAL (SELECT UNNEST(u.array_col) AS "UNNEST(outer_ref(u.array_col))")"#,
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_34() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]) AS t1 (c1)",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT t1.c1 FROM UNNEST([1, 2, 3]) AS t1 (c1)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_35() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]), j1",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT UNNEST(make_array(Int64(1),Int64(2),Int64(3))), j1.j1_id, j1.j1_string FROM UNNEST([1, 2, 3]) CROSS JOIN j1",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_36() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]) u(c1) JOIN j1 ON u.c1 = j1.j1_id",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT u.c1, j1.j1_id, j1.j1_string FROM UNNEST([1, 2, 3]) AS u (c1) INNER JOIN j1 ON (u.c1 = j1.j1_id)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_37() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]) u(c1) UNION ALL SELECT * FROM UNNEST([4,5,6]) u(c1)",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT u.c1 FROM UNNEST([1, 2, 3]) AS u (c1) UNION ALL SELECT u.c1 FROM UNNEST([4, 5, 6]) AS u (c1)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_38() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT UNNEST([1,2,3])",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT * FROM UNNEST([1, 2, 3])",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_39() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT UNNEST([1,2,3]) as c1",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT UNNEST([1, 2, 3]) AS c1",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_40() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT UNNEST([1,2,3]), 1",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT UNNEST([1, 2, 3]) AS UNNEST(make_array(Int64(1),Int64(2),Int64(3))), Int64(1)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_41() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM unnest_table u, UNNEST(u.array_col)",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT u.array_col, u.struct_col, UNNEST(outer_ref(u.array_col)) FROM unnest_table AS u CROSS JOIN UNNEST(u.array_col)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_42() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM unnest_table u, UNNEST(u.array_col) AS t1 (c1)",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT u.array_col, u.struct_col, t1.c1 FROM unnest_table AS u CROSS JOIN UNNEST(u.array_col) AS t1 (c1)",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_43() -> Result<(), DataFusionError> {
    let unparser = CustomDialectBuilder::default()
        .with_unnest_as_table_factor(true)
        .build();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT unnest([1, 2, 3, 4]) from unnest([1, 2, 3]);",
        parser_dialect: GenericDialect {},
        unparser_dialect: unparser,
        expected: @"SELECT UNNEST([1, 2, 3, 4]) AS UNNEST(make_array(Int64(1),Int64(2),Int64(3),Int64(4))) FROM UNNEST([1, 2, 3])",
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_45() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM unnest_table u, UNNEST(u.array_col) AS t1 (c1)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @r#"SELECT u.array_col, u.struct_col, t1.c1 FROM unnest_table AS u CROSS JOIN LATERAL (SELECT UNNEST(u.array_col) AS "UNNEST(outer_ref(u.array_col))") AS t1 (c1)"#,
    );
    Ok(())
}

#[test]
fn roundtrip_statement_with_dialect_special_char_alias() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select min(a) as \"min(a)\" from (select 1 as a)",
        parser_dialect: GenericDialect {},
        unparser_dialect: BigQueryDialect {},
        expected: @"SELECT min(`a`) AS `min_40a_41` FROM (SELECT 1 AS `a`)",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select a as \"a*\", b as \"b@\" from (select 1 as a , 2 as b)",
        parser_dialect: GenericDialect {},
        unparser_dialect: BigQueryDialect {},
        expected: @"SELECT `a` AS `a_42`, `b` AS `b_64` FROM (SELECT 1 AS `a`, 2 AS `b`)",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select a as \"a*\", b , c as \"c@\" from (select 1 as a , 2 as b, 3 as c)",
        parser_dialect: GenericDialect {},
        unparser_dialect: BigQueryDialect {},
        expected: @"SELECT `a` AS `a_42`, `b`, `c` AS `c_64` FROM (SELECT 1 AS `a`, 2 AS `b`, 3 AS `c`)",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select * from (select a as \"a*\", b as \"b@\" from (select 1 as a , 2 as b)) where \"a*\" = 1",
        parser_dialect: GenericDialect {},
        unparser_dialect: BigQueryDialect {},
        expected: @"SELECT `a_42`, `b_64` FROM (SELECT `a` AS `a_42`, `b` AS `b_64` FROM (SELECT 1 AS `a`, 2 AS `b`)) WHERE (`a_42` = 1)",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "select * from (select a as \"a*\", b as \"b@\" from (select 1 as a , 2 as b)) where \"a*\" = 1",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @r#"SELECT "a*", "b@" FROM (SELECT a AS "a*", b AS "b@" FROM (SELECT 1 AS a, 2 AS b)) WHERE ("a*" = 1)"#,
    );
    Ok(())
}

#[test]
fn bigquery_unparses_distinct_and_all_unions_explicitly() -> Result<()> {
    let schema = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
    let scan = |name: &'static str| {
        table_scan(Some(name), &schema, None)?
            .project(vec![col(format!("{name}.id"))])?
            .build()
    };

    let left = scan("left_table")?;
    let right = scan("right_table")?;
    let distinct = LogicalPlanBuilder::from(left.clone())
        .union_distinct(right.clone())?
        .build()?;
    let all = LogicalPlanBuilder::from(left).union(right)?.build()?;

    let dialect = BigQueryDialect::new();
    let distinct_sql = Unparser::new(&dialect).plan_to_sql(&distinct)?.to_string();
    let all_sql = Unparser::new(&dialect).plan_to_sql(&all)?.to_string();

    assert!(
        distinct_sql.contains(" UNION DISTINCT "),
        "BigQuery requires an explicit DISTINCT quantifier: {distinct_sql}"
    );
    assert!(
        all_sql.contains(" UNION ALL "),
        "a logical UNION ALL must retain duplicate rows: {all_sql}"
    );
    assert!(
        !all_sql.contains(" UNION DISTINCT "),
        "UNION ALL must not be rewritten as distinct: {all_sql}"
    );

    let default_sql = Unparser::new(&UnparserDefaultDialect {})
        .plan_to_sql(&distinct)?
        .to_string();
    assert!(
        default_sql.contains(" UNION SELECT "),
        "dialects that accept implicit DISTINCT should retain their rendering: {default_sql}"
    );

    Ok(())
}

#[test]
fn bigquery_omits_numbering_frames_and_retains_aggregate_frames() -> Result<()> {
    let schema = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
    let input = table_scan(Some("window_values"), &schema, None)?.build()?;
    let order_by = vec![col("window_values.id").sort(true, true)];
    let row_number = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: order_by.clone(),
            window_frame: WindowFrame::new(Some(false)),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_num");
    let running_sum = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        params: WindowFunctionParams {
            args: vec![col("window_values.id")],
            partition_by: vec![],
            order_by,
            window_frame: WindowFrame::new(Some(true)),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("running_sum");
    let plan = LogicalPlanBuilder::from(input)
        .window(vec![row_number, running_sum])?
        .build()?;

    let dialect = BigQueryDialect::new();
    let sql = Unparser::new(&dialect).plan_to_sql(&plan)?.to_string();
    assert!(
        sql.contains(
            "row_number() OVER (ORDER BY `window_values`.`id` ASC NULLS FIRST) AS `row_num`"
        ),
        "BigQuery rejects a window frame on ROW_NUMBER: {sql}"
    );
    assert!(
        sql.contains(
            "sum(`window_values`.`id`) OVER (ORDER BY `window_values`.`id` ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS `running_sum`"
        ),
        "aggregate window frames change which rows contribute and must be retained: {sql}"
    );

    let start = sqlparser::ast::WindowFrameBound::Preceding(None);
    let end = sqlparser::ast::WindowFrameBound::CurrentRow;
    for function in [
        "row_number",
        "rank",
        "dense_rank",
        "percent_rank",
        "cume_dist",
        "ntile",
    ] {
        assert!(
            !dialect.window_func_support_window_frame(function, &start, &end),
            "BigQuery does not allow a frame on numbering function {function}"
        );
    }
    assert!(
        dialect.window_func_support_window_frame("sum", &start, &end),
        "aggregate functions must retain their frames"
    );

    Ok(())
}

#[test]
fn test_unnest_logical_plan() -> Result<()> {
    let query = "select unnest(struct_col), unnest(array_col), struct_col, array_col from unnest_table";

    let dialect = GenericDialect {};
    let statement = Parser::new(&dialect)
        .try_with_sql(query)?
        .parse_statement()?;

    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let sql_to_rel = SqlToRel::new(&context);
    let plan = sql_to_rel.sql_statement_to_plan(statement).unwrap();
    assert_snapshot!(
        plan,
        @r"
    Projection: __unnest_placeholder(unnest_table.struct_col).field1 AS unnest_table.struct_col.field1, __unnest_placeholder(unnest_table.struct_col).field2 AS unnest_table.struct_col.field2, __unnest_placeholder(unnest_table.array_col,depth=1) AS UNNEST(unnest_table.array_col), unnest_table.struct_col, unnest_table.array_col
      Unnest: lists[__unnest_placeholder(unnest_table.array_col)|depth=1] structs[__unnest_placeholder(unnest_table.struct_col)]
        Projection: unnest_table.struct_col AS __unnest_placeholder(unnest_table.struct_col), unnest_table.array_col AS __unnest_placeholder(unnest_table.array_col), unnest_table.struct_col, unnest_table.array_col
          TableScan: unnest_table
    "
    );

    Ok(())
}

#[test]
fn test_aggregation_without_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("name", DataType::Utf8, false),
        Field::new("age", DataType::UInt8, false),
    ]);

    let plan = LogicalPlanBuilder::from(
        table_scan(Some("users"), &schema, Some(vec![0, 1]))?.build()?,
    )
    .aggregate(vec![col("name")], vec![sum(col("age"))])?
    .build()?;

    let unparser = Unparser::default();
    let statement = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        statement,
        @r#"SELECT users."name", sum(users.age) FROM users GROUP BY users."name""#
    );

    Ok(())
}

/// return a schema with two string columns: "id" and "value"
fn test_schema() -> Schema {
    Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("value", DataType::Utf8, false),
    ])
}

#[test]
fn test_table_references_in_plan_to_sql_1() {
    let table_name = "catalog.schema.table";
    let schema = test_schema();
    let sql = table_references_in_plan_helper(
        table_name,
        schema,
        vec![col("id"), col("value")],
        &DefaultDialect {},
    );
    assert_snapshot!(
        sql,
        @r#"SELECT "table".id, "table"."value" FROM "catalog"."schema"."table""#
    );
}

#[test]
fn test_table_references_in_plan_to_sql_2() {
    let table_name = "schema.table";
    let schema = test_schema();
    let sql = table_references_in_plan_helper(
        table_name,
        schema,
        vec![col("id"), col("value")],
        &DefaultDialect {},
    );
    assert_snapshot!(
        sql,
        @r#"SELECT "table".id, "table"."value" FROM "schema"."table""#
    );
}

#[test]
fn test_table_references_in_plan_to_sql_3() {
    let table_name = "table";
    let schema = test_schema();
    let sql = table_references_in_plan_helper(
        table_name,
        schema,
        vec![col("id"), col("value")],
        &DefaultDialect {},
    );
    assert_snapshot!(
        sql,
        @r#"SELECT "table".id, "table"."value" FROM "table""#
    );
}

#[test]
fn test_table_references_in_plan_to_sql_4() {
    let table_name = "catalog.schema.table";
    let schema = test_schema();
    let custom_dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .with_identifier_quote_style('"')
        .build();

    let sql = table_references_in_plan_helper(
        table_name,
        schema,
        vec![col("id"), col("value")],
        &custom_dialect,
    );
    assert_snapshot!(
        sql,
        @r#"SELECT "catalog"."schema"."table"."id", "catalog"."schema"."table"."value" FROM "catalog"."schema"."table""#
    );
}

#[test]
fn test_table_references_in_plan_to_sql_5() {
    let table_name = "schema.table";
    let schema = test_schema();
    let custom_dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .with_identifier_quote_style('"')
        .build();

    let sql = table_references_in_plan_helper(
        table_name,
        schema,
        vec![col("id"), col("value")],
        &custom_dialect,
    );
    assert_snapshot!(
        sql,
        @r#"SELECT "schema"."table"."id", "schema"."table"."value" FROM "schema"."table""#
    );
}

#[test]
fn test_table_references_in_plan_to_sql_6() {
    let table_name = "table";
    let schema = test_schema();
    let custom_dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .with_identifier_quote_style('"')
        .build();

    let sql = table_references_in_plan_helper(
        table_name,
        schema,
        vec![col("id"), col("value")],
        &custom_dialect,
    );
    assert_snapshot!(
        sql,
        @r#"SELECT "table"."id", "table"."value" FROM "table""#
    );
}

fn table_references_in_plan_helper(
    table_name: &str,
    table_schema: Schema,
    expr: impl IntoIterator<Item = impl Into<datafusion_expr::select_expr::SelectExpr>>,
    dialect: &impl UnparserDialect,
) -> Statement {
    let plan = table_scan(Some(table_name), &table_schema, None)
        .unwrap()
        .project(expr)
        .unwrap()
        .build()
        .unwrap();
    let unparser = Unparser::new(dialect);
    unparser.plan_to_sql(&plan).unwrap()
}

#[test]
fn test_table_scan_with_none_projection_in_plan_to_sql_1() {
    let schema = test_schema();
    let table_name = "catalog.schema.table";
    let plan = table_scan_with_empty_projection_and_none_projection_helper(
        table_name, schema, None,
    );
    let sql = plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT * FROM "catalog"."schema"."table""#
    );
}

#[test]
fn test_table_scan_with_none_projection_in_plan_to_sql_2() {
    let schema = test_schema();
    let table_name = "schema.table";
    let plan = table_scan_with_empty_projection_and_none_projection_helper(
        table_name, schema, None,
    );
    let sql = plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT * FROM "schema"."table""#
    );
}

#[test]
fn test_table_scan_with_none_projection_in_plan_to_sql_3() {
    let schema = test_schema();
    let table_name = "table";
    let plan = table_scan_with_empty_projection_and_none_projection_helper(
        table_name, schema, None,
    );
    let sql = plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT * FROM "table""#
    );
}

#[test]
fn test_table_scan_with_empty_projection_in_plan_to_sql_1() {
    let schema = test_schema();
    let table_name = "catalog.schema.table";
    let plan = table_scan_with_empty_projection_and_none_projection_helper(
        table_name,
        schema,
        Some(vec![]),
    );
    let sql = plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT 1 FROM "catalog"."schema"."table""#
    );
}

#[test]
fn test_table_scan_with_empty_projection_in_plan_to_sql_2() {
    let schema = test_schema();
    let table_name = "schema.table";
    let plan = table_scan_with_empty_projection_and_none_projection_helper(
        table_name,
        schema,
        Some(vec![]),
    );
    let sql = plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT 1 FROM "schema"."table""#
    );
}

#[test]
fn test_table_scan_with_empty_projection_in_plan_to_sql_3() {
    let schema = test_schema();
    let table_name = "table";
    let plan = table_scan_with_empty_projection_and_none_projection_helper(
        table_name,
        schema,
        Some(vec![]),
    );
    let sql = plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT 1 FROM "table""#
    );
}

#[test]
fn test_table_scan_with_empty_projection_in_plan_to_sql_postgres() {
    let schema = test_schema();
    let table_name = "table";
    let plan = table_scan_with_empty_projection_and_none_projection_helper(
        table_name,
        schema,
        Some(vec![]),
    );
    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT FROM "table""#
    );
}

#[test]
fn test_table_scan_with_empty_projection_in_plan_to_sql_default_dialect() {
    let schema = test_schema();
    let table_name = "table";
    let plan = table_scan_with_empty_projection_and_none_projection_helper(
        table_name,
        schema,
        Some(vec![]),
    );
    let unparser = Unparser::new(&UnparserDefaultDialect {});
    let sql = unparser.plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT 1 FROM "table""#
    );
}

#[test]
fn test_table_scan_with_empty_projection_and_filter_postgres() {
    let schema = test_schema();
    let table_name = "table";
    let plan = table_scan_with_filter_and_fetch(
        Some(table_name),
        &schema,
        Some(vec![]),
        vec![col("id").gt(lit(10))],
        None,
    )
    .unwrap()
    .build()
    .unwrap();
    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT FROM "table" WHERE ("table"."id" > 10)"#
    );
}

#[test]
fn test_table_scan_with_empty_projection_and_filter_default_dialect() {
    let schema = test_schema();
    let table_name = "table";
    let plan = table_scan_with_filter_and_fetch(
        Some(table_name),
        &schema,
        Some(vec![]),
        vec![col("id").gt(lit(10))],
        None,
    )
    .unwrap()
    .build()
    .unwrap();
    let unparser = Unparser::new(&UnparserDefaultDialect {});
    let sql = unparser.plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT 1 FROM "table" WHERE ("table".id > 10)"#
    );
}

#[test]
fn test_unparser_preserves_is_predicate_operands() -> Result<()> {
    let flag = col("flag");
    let expressions = [
        Expr::IsNull(Box::new(!flag.clone())),
        Expr::IsNotNull(Box::new(!flag.clone())),
        Expr::IsTrue(Box::new(!flag.clone())),
        Expr::IsNotTrue(Box::new(!flag.clone())),
        Expr::IsFalse(Box::new(!flag.clone())),
        Expr::IsNotFalse(Box::new(!flag.clone())),
        Expr::IsUnknown(Box::new(!flag.clone())),
        Expr::IsNotUnknown(Box::new(!flag.clone())),
        Expr::IsNull(Box::new(Expr::IsTrue(Box::new(flag.clone())))),
        !Expr::IsNull(Box::new(Expr::IsNotNull(Box::new(flag.clone())))),
        !Expr::IsNull(Box::new(Expr::IsNull(Box::new(flag)))),
    ];
    let mut sql = Vec::new();
    for pretty in [false, true] {
        let unparser = Unparser::new(&UnparserDefaultDialect {}).with_pretty(pretty);
        for expr in &expressions {
            sql.push(format!("pretty={pretty}: {}", unparser.expr_to_sql(expr)?));
        }
    }
    assert_snapshot!("is_predicate_operands", sql.join("\n"));
    Ok(())
}

#[test]
fn test_unparser_preserves_aggregate_projection_scope_guards() -> Result<()> {
    let mut sql = Vec::new();
    for input in [
        "SELECT (SELECT derived_aggregate_1.id FROM person e GROUP BY e.id) FROM person AS derived_aggregate_1",
        "SELECT (SELECT derived_aggregate_1.id + derived_aggregate_2.id FROM person e GROUP BY e.id) FROM person AS derived_aggregate_1 CROSS JOIN person AS derived_aggregate_2",
        "SELECT (SELECT outer_person.id FROM person e GROUP BY e.id) FROM person AS outer_person",
        "SELECT (SELECT derived_aggregate_1.id FROM person e HAVING count(*) > 0) FROM person AS derived_aggregate_1",
        "SELECT (SELECT derived_aggregate_1.id FROM person e WHERE e.id < 0 HAVING count(*) = 0) FROM person AS derived_aggregate_1",
        "SELECT (SELECT derived_aggregate_1.id FROM person e WHERE e.id < 0 HAVING count(*) > 0) FROM person AS derived_aggregate_1",
        "SELECT (SELECT person.age) AS age FROM person GROUP BY person.age",
        "SELECT (SELECT person.age + 1) AS age FROM person GROUP BY person.age",
        "SELECT (SELECT 42) AS k FROM person GROUP BY age",
        "SELECT 42 AS k FROM person GROUP BY ROLLUP(age)",
        "SELECT 42 AS k FROM person l JOIN person r ON l.age = r.age GROUP BY l.id, r.id",
    ] {
        let statement = Parser::new(&GenericDialect {})
            .try_with_sql(input)?
            .parse_statement()?;
        let context = MockContextProvider {
            state: MockSessionState::default().with_aggregate_function(count_udaf()),
        };
        let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;
        sql.push(
            Unparser::new(&UnparserPostgreSqlDialect {})
                .plan_to_sql(&plan)?
                .to_string(),
        );
        if input.contains("ROLLUP") || input.contains("JOIN") {
            if let LogicalPlan::Projection(projection) = &plan {
                let limited = LogicalPlanBuilder::from(projection.input.as_ref().clone())
                    .limit(0, Some(1))?
                    .project(Vec::<Expr>::new())?
                    .build()?;
                sql.push(
                    Unparser::new(&UnparserPostgreSqlDialect {})
                        .plan_to_sql(&limited)?
                        .to_string(),
                );
            }
            let empty = LogicalPlanBuilder::from(plan)
                .project(Vec::<Expr>::new())?
                .build()?;
            sql.push(
                Unparser::new(&UnparserPostgreSqlDialect {})
                    .plan_to_sql(&empty)?
                    .to_string(),
            );
        }
    }
    assert_snapshot!("aggregate_projection_scope_guards", sql.join("\n"));
    Ok(())
}

#[test]
fn test_unparser_preserves_external_correlation_over_global_aggregate() -> Result<()> {
    let schema = Schema::new(vec![Field::new("id", DataType::Int32, false)]);
    let mut sql = Vec::new();
    for alias_reference in [true, false] {
        let reference = out_ref_col(DataType::Int32, "outer_t.id");
        let reference = if alias_reference {
            reference.alias("k")
        } else {
            reference
        };
        let correlated = scalar_subquery(Arc::new(
            LogicalPlanBuilder::empty(true)
                .project(vec![reference])?
                .build()?,
        ));
        for predicate in [col("e.id").gt_eq(lit(0)), col("e.id").lt(lit(0))] {
            let plan = table_scan(Some("e"), &schema, None)?
                .filter(predicate)?
                .aggregate(Vec::<Expr>::new(), vec![max(col("e.id")).alias("id")])?
                .project(vec![correlated.clone()])?
                .build()?;
            sql.push(
                Unparser::new(&UnparserPostgreSqlDialect {})
                    .plan_to_sql(&plan)?
                    .to_string(),
            );
        }
    }
    assert_snapshot!("external_correlation_global_aggregate", sql.join("\n"));
    Ok(())
}

#[test]
fn test_unparser_preserves_pruned_aggregate_rows() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("v", DataType::Int32, true),
    ]);
    let mut sql = Vec::new();
    for group_expr in [vec![], vec![col("v")]] {
        for projection in [Vec::<Expr>::new(), vec![lit(42)]] {
            let plan = table_scan(Some("e"), &schema, None)?
                .aggregate(group_expr.clone(), vec![max(col("id"))])?
                .project(projection)?
                .build()?;
            sql.push(
                Unparser::new(&UnparserDefaultDialect {})
                    .plan_to_sql(&plan)?
                    .to_string(),
            );
        }
    }
    assert_snapshot!("pruned_aggregate_rows", sql.join("\n"));
    Ok(())
}

#[test]
fn test_unparser_preserves_filtered_set_operation_scope() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("v", DataType::Int32, true),
    ]);
    let left = table_scan(Some("e"), &schema, Some(vec![1]))?
        .project(vec![col("e.v")])?
        .build()?;
    let right = table_scan_with_filter_and_fetch(
        Some("e"),
        &schema,
        Some(vec![1]),
        vec![col("e.id").gt(lit(1))],
        None,
    )?
    .project(vec![col("e.v")])?
    .build()?;
    let mut sql = Vec::new();
    for plan in [
        LogicalPlanBuilder::intersect(left.clone(), right.clone(), false)?,
        LogicalPlanBuilder::except(left, right, false)?,
    ] {
        sql.push(
            Unparser::new(&UnparserPostgreSqlDialect {})
                .plan_to_sql(&plan)?
                .to_string(),
        );
    }
    assert_snapshot!("filtered_set_operation_scope", sql.join("\n"));
    Ok(())
}

#[test]
fn test_unparser_propagates_case_expression_errors() -> Result<()> {
    let length = datafusion_expr::create_udf(
        "length",
        vec![DataType::Utf8],
        DataType::Int32,
        Volatility::Immutable,
        Arc::new(|_| internal_err!("unparser fixture is not evaluated")),
    )
    .call(vec![col("s")]);
    let dialect = UnparserMySqlDialect {};
    let unparser = Unparser::new(&dialect);
    for expr in [
        Expr::Case(datafusion_expr::expr::Case {
            expr: None,
            when_then_expr: vec![(Box::new(lit(false)), Box::new(lit(0)))],
            else_expr: Some(Box::new(length.clone())),
        }),
        Expr::Case(datafusion_expr::expr::Case {
            expr: Some(Box::new(length)),
            when_then_expr: vec![(Box::new(lit(0)), Box::new(lit(1)))],
            else_expr: Some(Box::new(lit(2))),
        }),
    ] {
        let err = unparser
            .expr_to_sql(&expr)
            .expect_err("unresolved CASE expressions must propagate their error");
        assert!(
            err.to_string()
                .contains("requires a known string or binary argument type"),
            "{err}"
        );
    }
    Ok(())
}

#[test]
fn test_unparser_preserves_mysql_length_units() -> Result<()> {
    let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
        Field::new("s", DataType::Utf8, true),
        Field::new("b", DataType::Binary, true),
    ]))?);
    let dialect = UnparserMySqlDialect {};
    let unparser = Unparser::new(&dialect).with_schema(schema);
    let mut sql = Vec::new();
    for name in ["s", "b"] {
        let args = [col(name)];
        let expr =
            match dialect.scalar_function_to_sql_overrides(&unparser, "length", &args)? {
                Some(expr) => expr,
                None => unparser.scalar_function_to_sql("length", &args)?,
            };
        sql.push(expr.to_string());
    }
    assert_snapshot!("mysql_length_units", sql.join("\n"));
    Ok(())
}

fn table_scan_with_empty_projection_and_none_projection_helper(
    table_name: &str,
    table_schema: Schema,
    projection: Option<Vec<usize>>,
) -> LogicalPlan {
    table_scan(Some(table_name), &table_schema, projection)
        .unwrap()
        .build()
        .unwrap()
}

// An empty `Projection` node (0 output expressions) arises when, for example,
// `count(*)` is planned over a view/subquery whose columns are all pruned,
// yielding `Projection: <empty> -> TableScan`. It must not be unparsed as an
// empty `SELECT` list for dialects that reject `SELECT FROM t` (e.g. DuckDB):
// fall back to `SELECT 1` just like the bare empty-projection `TableScan`.
fn empty_projection_over_table_helper(
    table_name: &str,
    table_schema: Schema,
) -> LogicalPlan {
    project(
        table_scan(Some(table_name), &table_schema, None)
            .unwrap()
            .build()
            .unwrap(),
        Vec::<Expr>::new(),
    )
    .unwrap()
}

#[test]
fn test_empty_projection_node_in_plan_to_sql_default_dialect() {
    let plan = empty_projection_over_table_helper("table", test_schema());
    let unparser = Unparser::new(&UnparserDefaultDialect {});
    let sql = unparser.plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT 1 FROM "table""#
    );
}

#[test]
fn test_empty_projection_node_in_plan_to_sql_postgres() {
    let plan = empty_projection_over_table_helper("table", test_schema());
    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan).unwrap();
    assert_snapshot!(
        sql,
        @r#"SELECT FROM "table""#
    );
}

#[test]
fn test_empty_projection_under_subquery_alias_default_dialect() {
    let plan = subquery_alias(
        empty_projection_over_table_helper("table", test_schema()),
        "v",
    )
    .unwrap();
    let unparser = Unparser::new(&UnparserDefaultDialect {});
    let sql = unparser.plan_to_sql(&plan).unwrap();
    // The inner empty projection (the view body) is what previously unparsed to
    // the invalid `SELECT FROM "table"`; it now renders as `SELECT 1 FROM "table"`.
    assert_snapshot!(
        sql,
        @r#"SELECT * FROM (SELECT 1 FROM "table") AS v"#
    );
}

#[test]
fn test_pretty_roundtrip() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Utf8, false),
    ]);

    let df_schema = DFSchema::try_from(schema)?;

    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let sql_to_rel = SqlToRel::new(&context);

    let unparser = Unparser::default().with_pretty(true);

    let sql_to_pretty_unparse = vec![
        ("((id < 5) OR (age = 8))", "id < 5 OR age = 8"),
        ("((id + 5) * (age * 8))", "(id + 5) * (age * 8)"),
        ("(3 + (5 * 6) * 3)", "3 + 5 * 6 * 3"),
        ("((3 * (5 + 6)) * 3)", "3 * (5 + 6) * 3"),
        ("((3 AND (5 OR 6)) * 3)", "(3 AND (5 OR 6)) * 3"),
        ("((3 + (5 + 6)) * 3)", "(3 + (5 + 6)) * 3"),
        ("((3 + (5 + 6)) + 3)", "3 + (5 + 6) + 3"),
        ("3 + 5 + 6 + 3", "3 + 5 + 6 + 3"),
        ("3 + (5 + (6 + 3))", "3 + (5 + (6 + 3))"),
        ("3 + ((5 + 6) + 3)", "3 + (5 + 6 + 3)"),
        ("(3 + 5) + (6 + 3)", "3 + 5 + (6 + 3)"),
        ("((3 + 5) + (6 + 3))", "3 + 5 + (6 + 3)"),
        (
            "((id > 10) OR (age BETWEEN 10 AND 20))",
            "id > 10 OR age BETWEEN 10 AND 20",
        ),
        (
            "((id > 10) * (age BETWEEN 10 AND 20))",
            "(id > 10) * (age BETWEEN 10 AND 20)",
        ),
        ("id - (age - 8)", "id - (age - 8)"),
        ("((id - age) - 8)", "id - age - 8"),
        ("(id OR (age - 8))", "id OR age - 8"),
        ("(id / (age - 8))", "id / (age - 8)"),
        ("((id / age) * 8)", "id / age * 8"),
        ("((age + 10) < 20) IS TRUE", "(age + 10 < 20) IS TRUE"),
        (
            "(20 > (age + 5)) IS NOT FALSE",
            "(20 > age + 5) IS NOT FALSE",
        ),
        ("(true AND false) IS FALSE", "(true AND false) IS FALSE"),
        ("true AND (false IS FALSE)", "true AND false IS FALSE"),
    ];

    for (sql, pretty) in sql_to_pretty_unparse.iter() {
        let sql_expr = Parser::new(&GenericDialect {})
            .try_with_sql(sql)?
            .parse_expr()?;
        let expr =
            sql_to_rel.sql_to_expr(sql_expr, &df_schema, &mut PlannerContext::new())?;
        let round_trip_sql = unparser.expr_to_sql(&expr)?.to_string();
        assert_eq!((*pretty).to_string(), round_trip_sql);

        // verify that the pretty string parses to the same underlying Expr
        let pretty_sql_expr = Parser::new(&GenericDialect {})
            .try_with_sql(pretty)?
            .parse_expr()?;

        let pretty_expr = sql_to_rel.sql_to_expr(
            pretty_sql_expr,
            &df_schema,
            &mut PlannerContext::new(),
        )?;

        assert_eq!(expr.to_string(), pretty_expr.to_string());
    }

    Ok(())
}

fn generate_round_trip_statement<D>(dialect: D, sql: &str) -> Statement
where
    D: Dialect,
{
    plan_to_sql(&round_trip_plan(dialect, sql)).unwrap()
}

fn round_trip_plan<D>(dialect: D, sql: &str) -> LogicalPlan
where
    D: Dialect,
{
    let statement = Parser::new(&dialect)
        .try_with_sql(sql)
        .unwrap()
        .parse_statement()
        .unwrap();

    let context = MockContextProvider {
        state: MockSessionState::default()
            .with_aggregate_function(sum_udaf())
            .with_aggregate_function(max_udaf())
            .with_aggregate_function(grouping_udaf())
            .with_window_function(rank_udwf())
            .with_scalar_function(Arc::new(unicode::substr().as_ref().clone()))
            .with_scalar_function(make_array_udf())
            .with_expr_planner(Arc::new(CoreFunctionPlanner::default()))
            .with_expr_planner(Arc::new(UnicodeFunctionPlanner))
            .with_expr_planner(Arc::new(NestedFunctionPlanner))
            .with_expr_planner(Arc::new(FieldAccessPlanner)),
    };
    let sql_to_rel = SqlToRel::new(&context);
    sql_to_rel.sql_statement_to_plan(statement).unwrap()
}

#[test]
fn test_table_scan_alias() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Utf8, false),
    ]);

    let plan = table_scan(Some("t1"), &schema, None)?
        .project(vec![col("id")])?
        .alias("a")?
        .build()?;
    let sql = plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT * FROM (SELECT t1.id FROM t1) AS a"
    );

    let plan = table_scan(Some("t1"), &schema, None)?
        .project(vec![col("id")])?
        .alias("a")?
        .build()?;

    let sql = plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT * FROM (SELECT t1.id FROM t1) AS a"
    );

    let plan = table_scan(Some("t1"), &schema, None)?
        .filter(col("id").gt(lit(5)))?
        .project(vec![col("id")])?
        .alias("a")?
        .build()?;
    let sql = plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT * FROM (SELECT t1.id FROM t1 WHERE (t1.id > 5)) AS a"
    );

    let table_scan_with_two_filter = table_scan_with_filters(
        Some("t1"),
        &schema,
        None,
        vec![col("id").gt(lit(1)), col("age").lt(lit(2))],
    )?
    .project(vec![col("id")])?
    .alias("a")?
    .build()?;
    let table_scan_with_two_filter = plan_to_sql(&table_scan_with_two_filter)?;
    assert_snapshot!(
        table_scan_with_two_filter,
        @"SELECT a.id FROM t1 AS a WHERE ((a.id > 1) AND (a.age < 2))"
    );

    let table_scan_with_fetch =
        table_scan_with_filter_and_fetch(Some("t1"), &schema, None, vec![], Some(10))?
            .project(vec![col("id")])?
            .alias("a")?
            .build()?;
    let table_scan_with_fetch = plan_to_sql(&table_scan_with_fetch)?;
    assert_snapshot!(
        table_scan_with_fetch,
        @"SELECT a.id FROM (SELECT * FROM t1 LIMIT 10) AS a"
    );

    let table_scan_with_pushdown_all = table_scan_with_filter_and_fetch(
        Some("t1"),
        &schema,
        Some(vec![0, 1]),
        vec![col("id").gt(lit(1))],
        Some(10),
    )?
    .project(vec![col("id")])?
    .alias("a")?
    .build()?;
    let table_scan_with_pushdown_all = plan_to_sql(&table_scan_with_pushdown_all)?;
    assert_snapshot!(
        table_scan_with_pushdown_all,
        @"SELECT id FROM (SELECT a.id, a.age FROM t1 AS a WHERE (a.id > 1)) AS a LIMIT 10"
    );
    Ok(())
}

#[test]
fn test_table_scan_pushdown() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Utf8, false),
    ]);
    let scan_with_projection =
        table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let scan_with_projection = plan_to_sql(&scan_with_projection)?;
    assert_snapshot!(
        scan_with_projection,
        @"SELECT t1.id, t1.age FROM t1"
    );

    let scan_with_projection = table_scan(Some("t1"), &schema, Some(vec![1]))?.build()?;
    let scan_with_projection = plan_to_sql(&scan_with_projection)?;
    assert_snapshot!(
        scan_with_projection,
        @"SELECT t1.age FROM t1"
    );

    let scan_with_no_projection = table_scan(Some("t1"), &schema, None)?.build()?;
    let scan_with_no_projection = plan_to_sql(&scan_with_no_projection)?;
    assert_snapshot!(
        scan_with_no_projection,
        @"SELECT * FROM t1"
    );

    let table_scan_with_projection_alias =
        table_scan(Some("t1"), &schema, Some(vec![0, 1]))?
            .alias("ta")?
            .build()?;
    let table_scan_with_projection_alias =
        plan_to_sql(&table_scan_with_projection_alias)?;
    assert_snapshot!(
        table_scan_with_projection_alias,
        @"SELECT ta.id, ta.age FROM t1 AS ta"
    );

    let table_scan_with_projection_alias =
        table_scan(Some("t1"), &schema, Some(vec![1]))?
            .alias("ta")?
            .build()?;
    let table_scan_with_projection_alias =
        plan_to_sql(&table_scan_with_projection_alias)?;
    assert_snapshot!(
        table_scan_with_projection_alias,
        @"SELECT ta.age FROM t1 AS ta"
    );

    let table_scan_with_no_projection_alias = table_scan(Some("t1"), &schema, None)?
        .alias("ta")?
        .build()?;
    let table_scan_with_no_projection_alias =
        plan_to_sql(&table_scan_with_no_projection_alias)?;
    assert_snapshot!(
        table_scan_with_no_projection_alias,
        @"SELECT * FROM t1 AS ta"
    );

    let query_from_table_scan_with_projection = LogicalPlanBuilder::from(
        table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?,
    )
    .project(vec![col("id"), col("age")])?
    .build()?;
    let query_from_table_scan_with_projection =
        plan_to_sql(&query_from_table_scan_with_projection)?;
    assert_snapshot!(
        query_from_table_scan_with_projection,
        @"SELECT t1.id, t1.age FROM t1"
    );

    let query_from_table_scan_with_two_projections = LogicalPlanBuilder::from(
        table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?,
    )
    .project(vec![col("id"), col("age")])?
    .project(vec![wildcard()])?
    .build()?;
    let query_from_table_scan_with_two_projections =
        plan_to_sql(&query_from_table_scan_with_two_projections)?;
    assert_snapshot!(
        query_from_table_scan_with_two_projections,
        // `t1` is enclosed by the un-aliased derived table, so the outer references are
        // left unqualified.
        @"SELECT id, age FROM (SELECT t1.id, t1.age FROM t1) AS t1"
    );

    let table_scan_with_filter = table_scan_with_filters(
        Some("t1"),
        &schema,
        None,
        vec![col("id").gt(col("age"))],
    )?
    .build()?;
    let table_scan_with_filter = plan_to_sql(&table_scan_with_filter)?;
    assert_snapshot!(
        table_scan_with_filter,
        @"SELECT * FROM t1 WHERE (t1.id > t1.age)"
    );

    let table_scan_with_two_filter = table_scan_with_filters(
        Some("t1"),
        &schema,
        None,
        vec![col("id").gt(lit(1)), col("age").lt(lit(2))],
    )?
    .build()?;
    let table_scan_with_two_filter = plan_to_sql(&table_scan_with_two_filter)?;
    assert_snapshot!(
        table_scan_with_two_filter,
        @"SELECT * FROM t1 WHERE ((t1.id > 1) AND (t1.age < 2))"
    );

    let table_scan_with_filter_alias = table_scan_with_filters(
        Some("t1"),
        &schema,
        None,
        vec![col("id").gt(col("age"))],
    )?
    .alias("ta")?
    .build()?;
    let table_scan_with_filter_alias = plan_to_sql(&table_scan_with_filter_alias)?;
    assert_snapshot!(
        table_scan_with_filter_alias,
        @"SELECT * FROM t1 AS ta WHERE (ta.id > ta.age)"
    );

    let table_scan_with_projection_and_filter = table_scan_with_filters(
        Some("t1"),
        &schema,
        Some(vec![0, 1]),
        vec![col("id").gt(col("age"))],
    )?
    .build()?;
    let table_scan_with_projection_and_filter =
        plan_to_sql(&table_scan_with_projection_and_filter)?;
    assert_snapshot!(
        table_scan_with_projection_and_filter,
        @"SELECT t1.id, t1.age FROM t1 WHERE (t1.id > t1.age)"
    );

    let table_scan_with_projection_and_filter = table_scan_with_filters(
        Some("t1"),
        &schema,
        Some(vec![1]),
        vec![col("id").gt(col("age"))],
    )?
    .build()?;
    let table_scan_with_projection_and_filter =
        plan_to_sql(&table_scan_with_projection_and_filter)?;
    assert_snapshot!(
        table_scan_with_projection_and_filter,
        @"SELECT t1.age FROM t1 WHERE (t1.id > t1.age)"
    );

    let table_scan_with_inline_fetch =
        table_scan_with_filter_and_fetch(Some("t1"), &schema, None, vec![], Some(10))?
            .build()?;
    let table_scan_with_inline_fetch = plan_to_sql(&table_scan_with_inline_fetch)?;
    assert_snapshot!(
        table_scan_with_inline_fetch,
        @"SELECT * FROM t1 LIMIT 10"
    );

    let table_scan_with_projection_and_inline_fetch = table_scan_with_filter_and_fetch(
        Some("t1"),
        &schema,
        Some(vec![0, 1]),
        vec![],
        Some(10),
    )?
    .build()?;
    let table_scan_with_projection_and_inline_fetch =
        plan_to_sql(&table_scan_with_projection_and_inline_fetch)?;
    assert_snapshot!(
        table_scan_with_projection_and_inline_fetch,
        @"SELECT t1.id, t1.age FROM t1 LIMIT 10"
    );

    let table_scan_with_all = table_scan_with_filter_and_fetch(
        Some("t1"),
        &schema,
        Some(vec![0, 1]),
        vec![col("id").gt(col("age"))],
        Some(10),
    )?
    .build()?;
    let table_scan_with_all = plan_to_sql(&table_scan_with_all)?;
    assert_snapshot!(
        table_scan_with_all,
        @"SELECT t1.id, t1.age FROM t1 WHERE (t1.id > t1.age) LIMIT 10"
    );

    let table_scan_with_additional_filter = table_scan_with_filters(
        Some("t1"),
        &schema,
        None,
        vec![col("id").gt(col("age"))],
    )?
    .filter(col("id").eq(lit(5)))?
    .build()?;
    let table_scan_with_filter = plan_to_sql(&table_scan_with_additional_filter)?;
    assert_snapshot!(
        table_scan_with_filter,
        @"SELECT * FROM t1 WHERE (t1.id = 5) AND (t1.id > t1.age)"
    );

    Ok(())
}

#[test]
fn test_sort_with_push_down_fetch() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Utf8, false),
    ]);

    let plan = table_scan(Some("t1"), &schema, None)?
        .project(vec![col("id"), col("age")])?
        .sort_with_limit(vec![col("age").sort(true, true)], Some(10))?
        .build()?;

    let sql = plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT t1.id, t1.age FROM t1 ORDER BY t1.age ASC NULLS FIRST LIMIT 10"
    );
    Ok(())
}

#[test]
fn test_sort_with_scalar_fn_and_push_down_fetch() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("search_phrase", DataType::Utf8, false),
        Field::new("event_time", DataType::Utf8, false),
    ]);

    let substr_udf = unicode::substr();

    // Build a plan that mimics the DF52 optimizer output:
    // Projection(search_phrase) → Sort(substr(event_time), fetch=10)
    //   → Projection(search_phrase, event_time) → Filter → TableScan
    // The sort is hoisted onto the statement itself: an ORDER BY inside a derived table
    // is one the remote engine is free to ignore, so the inner projection that only
    // exposed the sort key's column is folded away.
    let plan = table_scan(Some("t1"), &schema, None)?
        .filter(col("search_phrase").not_eq(lit("")))?
        .project(vec![col("search_phrase"), col("event_time")])?
        .sort_with_limit(
            vec![
                substr_udf
                    .call(vec![col("event_time"), lit(1), lit(5)])
                    .sort(true, true),
            ],
            Some(10),
        )?
        .project(vec![col("search_phrase")])?
        .build()?;

    let sql = plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT t1.search_phrase FROM t1 WHERE (t1.search_phrase <> '') ORDER BY substr(t1.event_time, 1, 5) ASC NULLS FIRST LIMIT 10"
    );
    Ok(())
}

#[test]
fn test_join_with_table_scan_filters() -> Result<()> {
    let schema_left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let schema_right = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Utf8, false),
    ]);

    let left_plan = table_scan_with_filters(
        Some("left_table"),
        &schema_left,
        None,
        vec![col("name").like(lit("some_name"))],
    )?
    .alias("left")?
    .build()?;

    let right_plan = table_scan_with_filters(
        Some("right_table"),
        &schema_right,
        None,
        vec![col("age").gt(lit(10))],
    )?
    .build()?;

    let join_plan_with_filter = LogicalPlanBuilder::from(left_plan.clone())
        .join(
            right_plan.clone(),
            datafusion_expr::JoinType::Inner,
            (vec!["left.id"], vec!["right_table.id"]),
            Some(col("left.id").gt(lit(5))),
        )?
        .build()?;

    let sql = plan_to_sql(&join_plan_with_filter)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "left".*, right_table.* FROM left_table AS "left" INNER JOIN right_table ON "left".id = right_table.id AND ("left".id > 5) WHERE "left"."name" LIKE 'some_name' AND (age > 10)"#
    );

    let join_plan_no_filter = LogicalPlanBuilder::from(left_plan.clone())
        .join(
            right_plan,
            datafusion_expr::JoinType::Inner,
            (vec!["left.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;

    let sql = plan_to_sql(&join_plan_no_filter)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "left".*, right_table.* FROM left_table AS "left" INNER JOIN right_table ON "left".id = right_table.id WHERE "left"."name" LIKE 'some_name' AND (age > 10)"#
    );

    let right_plan_with_filter = table_scan_with_filters(
        Some("right_table"),
        &schema_right,
        None,
        vec![col("age").gt(lit(10))],
    )?
    .filter(col("right_table.name").eq(lit("before_join_filter_val")))?
    .build()?;

    let join_plan_multiple_filters = LogicalPlanBuilder::from(left_plan.clone())
        .join(
            right_plan_with_filter,
            datafusion_expr::JoinType::Inner,
            (vec!["left.id"], vec!["right_table.id"]),
            Some(col("left.id").gt(lit(5))),
        )?
        .filter(col("left.name").eq(lit("after_join_filter_val")))?
        .build()?;

    let sql = plan_to_sql(&join_plan_multiple_filters)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "left".*, right_table.* FROM left_table AS "left" INNER JOIN right_table ON "left".id = right_table.id AND ("left".id > 5) WHERE ("left"."name" = 'after_join_filter_val') AND "left"."name" LIKE 'some_name' AND (right_table."name" = 'before_join_filter_val') AND (age > 10)"#
    );

    let right_plan_with_filter_schema = table_scan_with_filters(
        Some("right_table"),
        &schema_right,
        None,
        vec![
            col("right_table.age").gt(lit(10)),
            col("right_table.age").lt(lit(11)),
        ],
    )?
    .build()?;
    let right_plan_with_duplicated_filter =
        LogicalPlanBuilder::from(right_plan_with_filter_schema.clone())
            .filter(col("right_table.age").gt(lit(10)))?
            .build()?;

    let join_plan_duplicated_filter = LogicalPlanBuilder::from(left_plan)
        .join(
            right_plan_with_duplicated_filter,
            datafusion_expr::JoinType::Inner,
            (vec!["left.id"], vec!["right_table.id"]),
            Some(col("left.id").gt(lit(5))),
        )?
        .build()?;

    let sql = plan_to_sql(&join_plan_duplicated_filter)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "left".*, right_table.* FROM left_table AS "left" INNER JOIN right_table ON "left".id = right_table.id AND ("left".id > 5) WHERE "left"."name" LIKE 'some_name' AND (right_table.age > 10) AND (right_table.age < 11)"#
    );

    // Inner join with a scalar subquery in table_scan_filters. The subquery filter should appear in WHERE, not in JOIN ON,
    // since dialects like BigQuery reject subqueries in join predicates.
    let schema_subquery = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let subquery_plan = table_scan(Some("subquery_table"), &schema_subquery, None)?
        .aggregate(vec![] as Vec<Expr>, vec![max(col("subquery_table.id"))])?
        .build()?;
    let right_plan_with_subquery = table_scan_with_filters(
        Some("right_table"),
        &schema_right,
        None,
        vec![col("right_table.id").eq(scalar_subquery(Arc::new(subquery_plan)))],
    )?
    .build()?;

    let left_plan =
        table_scan(Some("left_table"), &schema_left, Some(vec![0, 1]))?.build()?;

    let join_plan_subquery_filter = LogicalPlanBuilder::from(left_plan)
        .join(
            right_plan_with_subquery,
            datafusion_expr::JoinType::Inner,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;

    let sql = plan_to_sql(&join_plan_subquery_filter)?;
    assert_snapshot!(
        sql,
        @r#"SELECT left_table.id, left_table."name", right_table.* FROM left_table INNER JOIN right_table ON left_table.id = right_table.id WHERE (right_table.id = (SELECT max(subquery_table.id) FROM subquery_table))"#
    );

    // Inner join with an IN subquery in table_scan_filters.
    let subquery_plan_in = table_scan(Some("subquery_table"), &schema_subquery, None)?
        .project(vec![col("subquery_table.id")])?
        .build()?;
    let right_plan_with_in = table_scan_with_filters(
        Some("right_table"),
        &schema_right,
        None,
        vec![in_subquery(
            col("right_table.id"),
            Arc::new(subquery_plan_in),
        )],
    )?
    .build()?;

    let left_plan_in =
        table_scan(Some("left_table"), &schema_left, Some(vec![0, 1]))?.build()?;

    let join_plan_in_subquery = LogicalPlanBuilder::from(left_plan_in)
        .join(
            right_plan_with_in,
            datafusion_expr::JoinType::Inner,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;

    let sql = plan_to_sql(&join_plan_in_subquery)?;
    assert_snapshot!(
        sql,
        @r#"SELECT left_table.id, left_table."name", right_table.* FROM left_table INNER JOIN right_table ON left_table.id = right_table.id WHERE right_table.id IN (SELECT subquery_table.id FROM subquery_table)"#
    );

    // Inner join with an EXISTS subquery in table_scan_filters.
    let subquery_plan_exists =
        table_scan(Some("subquery_table"), &schema_subquery, None)?
            .filter(col("subquery_table.id").eq(col("right_table.id")))?
            .build()?;
    let right_plan_with_exists = table_scan_with_filters(
        Some("right_table"),
        &schema_right,
        None,
        vec![exists(Arc::new(subquery_plan_exists))],
    )?
    .build()?;

    let left_plan_exists =
        table_scan(Some("left_table"), &schema_left, Some(vec![0, 1]))?.build()?;

    let join_plan_exists = LogicalPlanBuilder::from(left_plan_exists)
        .join(
            right_plan_with_exists,
            datafusion_expr::JoinType::Inner,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;

    let sql = plan_to_sql(&join_plan_exists)?;
    assert_snapshot!(
        sql,
        @r#"SELECT left_table.id, left_table."name", right_table.* FROM left_table INNER JOIN right_table ON left_table.id = right_table.id WHERE EXISTS (SELECT * FROM subquery_table WHERE (subquery_table.id = right_table.id))"#
    );

    Ok(())
}

#[test]
fn test_outer_join_with_table_scan_filters() -> Result<()> {
    let schema_left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let schema_right = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Int32, false),
    ]);

    let left_with_filter = || {
        table_scan_with_filters(
            Some("left_table"),
            &schema_left,
            Some(vec![0, 1]),
            vec![col("left_table.id").eq(lit("a"))],
        )?
        .build()
    };
    let right_with_filter = || {
        table_scan_with_filters(
            Some("right_table"),
            &schema_right,
            Some(vec![0, 1]),
            vec![col("right_table.age").gt(lit(10))],
        )?
        .build()
    };
    let plain_left =
        || table_scan(Some("left_table"), &schema_left, Some(vec![0, 1]))?.build();
    let plain_right =
        || table_scan(Some("right_table"), &schema_right, Some(vec![0, 1]))?.build();

    // LEFT JOIN, filter on the preserved (left) side: it must land in WHERE.
    // Folding it into `ON` would not remove a single row, because a LEFT JOIN
    // preserves every left row regardless of the `ON` predicate.
    let plan = LogicalPlanBuilder::from(left_with_filter()?)
        .join(
            plain_right()?,
            datafusion_expr::JoinType::Left,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM left_table LEFT OUTER JOIN right_table ON left_table.id = right_table.id WHERE (left_table.id = 'a')"#
    );

    // LEFT JOIN, filter on the non-preserved (right) side: it must stay in
    // `ON`. Moving it to WHERE would discard the null-extended rows and turn
    // the LEFT JOIN into an INNER JOIN.
    let plan = LogicalPlanBuilder::from(plain_left()?)
        .join(
            right_with_filter()?,
            datafusion_expr::JoinType::Left,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM left_table LEFT OUTER JOIN right_table ON left_table.id = right_table.id AND (right_table.age > 10)"#
    );

    // LEFT JOIN with a filter on each side: the two are routed to different
    // clauses, and neither is dropped.
    let plan = LogicalPlanBuilder::from(left_with_filter()?)
        .join(
            right_with_filter()?,
            datafusion_expr::JoinType::Left,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM left_table LEFT OUTER JOIN right_table ON left_table.id = right_table.id AND (right_table.age > 10) WHERE (left_table.id = 'a')"#
    );

    // RIGHT JOIN is the mirror image: the right side is preserved.
    let plan = LogicalPlanBuilder::from(left_with_filter()?)
        .join(
            right_with_filter()?,
            datafusion_expr::JoinType::Right,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM left_table RIGHT OUTER JOIN right_table ON left_table.id = right_table.id AND (left_table.id = 'a') WHERE (right_table.age > 10)"#
    );

    // FULL OUTER JOIN preserves both sides, so neither `ON` nor `WHERE`
    // expresses an input filter correctly. Isolate the filtered input in a
    // derived table so rows rejected by the filter cannot reappear as unmatched
    // rows from the FULL JOIN.
    let plan = LogicalPlanBuilder::from(left_with_filter()?)
        .join(
            plain_right()?,
            datafusion_expr::JoinType::Full,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM (SELECT left_table.id, left_table."name" FROM left_table WHERE (left_table.id = 'a')) AS left_table FULL JOIN right_table ON left_table.id = right_table.id"#
    );

    // The aliased form: the filter is rewritten to the alias on its way out of
    // the scan, and must still land in WHERE.
    let aliased_left = table_scan_with_filters(
        Some("left_table"),
        &schema_left,
        Some(vec![0, 1]),
        vec![col("left_table.id").eq(lit("a"))],
    )?
    .alias("l")?
    .build()?;
    let plan = LogicalPlanBuilder::from(aliased_left)
        .join(
            plain_right()?,
            datafusion_expr::JoinType::Left,
            (vec!["l.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT l.id, l."name", right_table.id, right_table.age FROM left_table AS l LEFT OUTER JOIN right_table ON l.id = right_table.id WHERE (l.id = 'a')"#
    );

    Ok(())
}

#[test]
fn test_interval_lhs_eq() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        "select interval '2 seconds' = interval '2 seconds'",
    );
    assert_snapshot!(
        statement,
        @"SELECT (INTERVAL '2.000000000 SECS' = INTERVAL '2.000000000 SECS')"
    )
}

#[test]
fn test_interval_lhs_lt() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        "select interval '2 seconds' < interval '2 seconds'",
    );
    assert_snapshot!(
        statement,
        @"SELECT (INTERVAL '2.000000000 SECS' < INTERVAL '2.000000000 SECS')"
    )
}

#[test]
fn test_without_offset() {
    let statement = generate_round_trip_statement(MySqlDialect {}, "select 1");
    assert_snapshot!(
        statement,
        @"SELECT 1"
    )
}

#[test]
fn test_cast_to_tinyint() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select cast(3 as tinyint)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserPostgreSqlDialect {},
        expected: @"SELECT CAST(3 AS SMALLINT)",
    );
    Ok(())
}

#[test]
fn test_cast_to_tinyint_default_dialect() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "select cast(3 as tinyint)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT CAST(3 AS TINYINT)",
    );
    Ok(())
}

#[test]
fn test_with_offset0() {
    let statement = generate_round_trip_statement(MySqlDialect {}, "select 1 offset 0");
    assert_snapshot!(
        statement,
        @"SELECT 1 OFFSET 0"
    )
}

#[test]
fn test_with_offset95() {
    let statement = generate_round_trip_statement(MySqlDialect {}, "select 1 offset 95");
    assert_snapshot!(
        statement,
        @"SELECT 1 OFFSET 95"
    )
}

#[test]
fn test_order_by_to_sql_1() {
    // order by aggregation function
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT id, first_name, SUM(id) FROM person GROUP BY id, first_name ORDER BY SUM(id) ASC, first_name DESC, id, first_name LIMIT 10"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.id, person.first_name, sum(person.id) FROM person GROUP BY person.id, person.first_name ORDER BY sum(person.id) ASC NULLS LAST, person.first_name DESC NULLS FIRST, person.id ASC NULLS LAST, person.first_name ASC NULLS LAST LIMIT 10"
    );
}

#[test]
fn test_order_by_to_sql_2() {
    // order by aggregation function alias
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT id, first_name, SUM(id) as total_sum FROM person GROUP BY id, first_name ORDER BY total_sum ASC, first_name DESC, id, first_name LIMIT 10"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.id, person.first_name, sum(person.id) AS total_sum FROM person GROUP BY person.id, person.first_name ORDER BY total_sum ASC NULLS LAST, person.first_name DESC NULLS FIRST, person.id ASC NULLS LAST, person.first_name ASC NULLS LAST LIMIT 10"
    );
}

#[test]
fn test_order_by_to_sql_3() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT id, first_name, substr(first_name,0,5) FROM person ORDER BY id, substr(first_name,0,5)"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.id, person.first_name, substr(person.first_name, 0, 5) FROM person ORDER BY person.id ASC NULLS LAST, substr(person.first_name, 0, 5) ASC NULLS LAST"
    );
}

#[test]
fn test_complex_order_by_with_grouping() -> Result<()> {
    let state = MockSessionState::default().with_aggregate_function(grouping_udaf());

    let context = MockContextProvider { state };
    let sql_to_rel = SqlToRel::new(&context);

    // This SQL is based on a simplified version of the TPC-DS query 36.
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(
            r#"SELECT
            j1_id,
            j1_string,
            grouping(j1_id) + grouping(j1_string) as lochierarchy
        FROM
            j1
        GROUP BY
            ROLLUP (j1_id, j1_string)
        ORDER BY
            grouping(j1_id) + grouping(j1_string) DESC,
            CASE
                WHEN grouping(j1_id) + grouping(j1_string) = 0 THEN j1_id
            END
        LIMIT 100"#,
        )?
        .parse_statement()?;

    let plan = sql_to_rel.sql_statement_to_plan(statement)?;
    let unparser = Unparser::default();
    let sql = unparser.plan_to_sql(&plan)?;
    insta::with_settings!({
        filters => vec![
            // Force a deterministic order for the grouping pairs
            (r#"grouping\(j1\.(?:j1_id|j1_string)\),\s*grouping\(j1\.(?:j1_id|j1_string)\)"#, "grouping(j1.j1_string), grouping(j1.j1_id)")
        ],
    }, {
        assert_snapshot!(
            sql,
            @"SELECT j1.j1_id, j1.j1_string, (grouping(j1.j1_id) + grouping(j1.j1_string)) AS lochierarchy FROM j1 GROUP BY ROLLUP (j1.j1_id, j1.j1_string) ORDER BY lochierarchy DESC NULLS FIRST, CASE WHEN ((grouping(j1.j1_id) + grouping(j1.j1_string)) = 0) THEN j1.j1_id END ASC NULLS LAST LIMIT 100"
        );
    });

    Ok(())
}

/// Regression test: a computed (`BinaryExpr`) SELECT-list alias referenced
/// inside an `ORDER BY` *expression* (e.g. `CASE WHEN`) must be unparsed as the
/// underlying expression, not left as a bare alias column.
///
/// `unproject_sort_expr` previously only re-inlined `ScalarFunction` projection
/// expressions; any other computed expression (here `id + age`) fell through and
/// the alias leaked into the `ORDER BY`. This produces SQL that is invalid under
/// the SQL standard's name-resolution rules for `ORDER BY`: a bare output-column
/// alias is accepted as a top-level sort key, but when the alias appears inside a
/// larger expression, identifiers are resolved against the `FROM` relations only —
/// where the alias does not exist.
///
/// So the buggy output
/// `... ORDER BY CASE WHEN (computed = 0) THEN t1.id END`
/// is rejected by every standard-conforming engine, e.g.:
///   - PostgreSQL: `ERROR: column "computed" does not exist` (SQLSTATE 42703)
///   - DuckDB:     `Binder Error: Referenced column "computed" not found`
///   - MySQL:      `ERROR 1054 (42S22): Unknown column 'computed' in 'order clause'`
///
/// This was the root cause of the `column "lochierarchy" does not exist` failures
/// observed in federated TPC-DS queries (q36 / q70 / q86), where `lochierarchy` is
/// a `grouping(a) + grouping(b)` alias used inside an `ORDER BY CASE WHEN`.
///
/// ```text
///   t1
///  ┌─────┬─────┐    ```sql
///  │ id  │ i32 │      SELECT id + age AS computed, id
///  ├─────┼─────┤      FROM t1
///  │ age │ i32 │      ORDER BY CASE WHEN computed = 0 THEN id END
///  └─────┴─────┘    ```
///
///  ── logical plan ───────────────────────────────────────────────────────────
///   Sort: CASE WHEN computed = 0 THEN id END ASC NULLS FIRST
///     Projection: (id + age) AS computed, id
///       TableScan: t1
///
///  ── unparsed SQL, before the fix (BROKEN) ──────────────────────────────────
///   SELECT (t1.id + t1.age) AS computed, t1.id
///   FROM t1
///   ORDER BY CASE WHEN (computed = 0) THEN t1.id END
///                      ▲
///                      └─ `computed` is a SELECT alias, not a column of t1;
///                         inside an expression the engine resolves it against
///                         FROM only → PostgreSQL: ERROR: column "computed"
///                         does not exist (SQLSTATE 42703)
///
///  ── Unparsed SQL, after the fix (VALID) ────────────────────────────────────
///   SELECT (t1.id + t1.age) AS computed, t1.id
///   FROM t1
///   ORDER BY CASE WHEN ((t1.id + t1.age) = 0) THEN t1.id END
///                       ▲
///                       └─ underlying expression inlined; resolves against t1
///                          → valid on every standard-conforming engine
/// ```
#[test]
fn test_order_by_with_computed_alias_inside_expr() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("age", DataType::Int32, false),
    ]);

    // Build plan:  Sort(CASE WHEN computed = 0 THEN id END)
    //                Projection((id + age) AS computed, id)
    //                  TableScan(t1)
    //
    // `computed` is a BinaryExpr alias in the Projection.  The sort expression
    // references it via col("computed") inside a CASE.  Without the fix the
    // unparser emits `CASE WHEN (computed = 0) THEN t1.id END` which is invalid
    // SQL in PostgreSQL; with the fix it emits
    // `CASE WHEN ((t1.id + t1.age) = 0) THEN t1.id END`.
    let computed_alias = (col("id") + col("age")).alias("computed");
    let case_expr = datafusion_expr::when(col("computed").eq(lit(0i32)), col("id"))
        .end()
        .unwrap();

    let plan = table_scan(Some("t1"), &schema, None)?
        .project(vec![computed_alias, col("id")])?
        .sort(vec![case_expr.sort(true, true)])?
        .build()?;

    let sql = plan_to_sql(&plan)?;
    // The CASE condition must reference the inlined expression, not the bare alias.
    assert_snapshot!(
        sql,
        @"SELECT (t1.id + t1.age) AS computed, t1.id FROM t1 ORDER BY CASE WHEN ((t1.id + t1.age) = 0) THEN t1.id END ASC NULLS FIRST"
    );
    Ok(())
}

/// Regression test: a sort key that is exactly a SELECT-list alias (here for a
/// BinaryExpr referencing a window function output) must be emitted as the bare
/// alias, not inlined.
///
/// Pattern from TPC-DS q12/q20/q98:
///   SELECT ..., sum(ws) * 100 / sum(sum(ws)) OVER (PARTITION BY i_class ...) AS revenueratio
///   FROM ...
///   ORDER BY revenueratio
///
/// A bare output-column alias is a valid top-level ORDER BY key in every
/// dialect, and inlining the aliased expression is harmful: engines that
/// re-plan and re-unparse the received SQL (e.g. a federated remote) can leak
/// the window's internal schema name as a quoted identifier, e.g.
///   ((sum(ws) * 100) / "sum(sum(ws_ext_sales_price)) PARTITION BY [i_class] ...")
/// which the downstream engine rejects (PostgreSQL 42703 / DuckDB Binder Error).
#[test]
fn test_order_by_with_binary_expr_referencing_window_output() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("class", DataType::Utf8, false),
        Field::new("sales_price", DataType::Float64, true),
    ]);

    // GROUP BY class, sum(sales_price) — left unaliased so the window's argument
    // is the raw aggregate-output column (as in q12), which the ORDER BY
    // unprojection must resolve back to the aggregate function call.
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(vec![col("class")], vec![sum(col("sales_price"))])?
        .build()?;
    let agg_col = plan.schema().fields().last().unwrap().name().clone();

    // Build: sum(<agg output>) OVER (PARTITION BY class)
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        params: WindowFunctionParams {
            args: vec![col(agg_col.clone())],
            partition_by: vec![col("class")],
            order_by: vec![],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }));
    // Get the auto-generated window output column name from the schema
    let plan = LogicalPlanBuilder::from(plan)
        .window(vec![window_expr])?
        .build()?;
    let window_col_name = plan.schema().fields().last().unwrap().name().clone();

    // revenueratio = sum(sales_price) * 100 / (sum(sum(sales_price)) OVER (...))
    let revenueratio = ((col(agg_col.clone()) * lit(100i64))
        / col(window_col_name.clone()))
    .alias("revenueratio");

    let plan = LogicalPlanBuilder::from(plan)
        .project(vec![col("class"), revenueratio])?
        .sort(vec![col("revenueratio").sort(true, true)])?
        .build()?;

    let sql_str = plan_to_sql(&plan)?.to_string();
    // The sort key is exactly the projection alias, so ORDER BY must keep the
    // bare alias rather than inlining the window/aggregate expression.
    assert!(
        sql_str.ends_with("ORDER BY revenueratio ASC NULLS FIRST"),
        "ORDER BY should be the bare output-column alias, got: {sql_str}"
    );
    // Neither the window output column nor its nested aggregate argument may
    // appear anywhere as a quoted DataFusion internal identifier (both would
    // be rejected by PostgreSQL as 42703).
    assert!(
        !sql_str.contains(&format!("\"{window_col_name}\"")),
        "leaked the window output identifier, got: {sql_str}"
    );
    assert!(
        !sql_str.contains(&format!("\"{agg_col}\"")),
        "leaked the nested aggregate identifier, got: {sql_str}"
    );
    Ok(())
}

/// Companion to [`test_order_by_with_binary_expr_referencing_window_output`]:
/// when the same window-referencing alias appears *nested* inside a larger
/// ORDER BY expression, keeping the bare alias is not an option (engines
/// resolve identifiers inside expressions against the FROM relations only), so
/// the unparser must inline the aliased expression — resolving the window
/// output column to its full OVER expression and the aggregate-output column
/// nested in the window's argument to the aggregate function call, leaving
/// neither as a quoted DataFusion internal identifier.
#[test]
fn test_order_by_window_output_alias_nested_inside_expr() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("class", DataType::Utf8, false),
        Field::new("sales_price", DataType::Float64, true),
    ]);

    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(vec![col("class")], vec![sum(col("sales_price"))])?
        .build()?;
    let agg_col = plan.schema().fields().last().unwrap().name().clone();

    // Build: sum(<agg output>) OVER (PARTITION BY class)
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        params: WindowFunctionParams {
            args: vec![col(agg_col.clone())],
            partition_by: vec![col("class")],
            order_by: vec![],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }));
    let plan = LogicalPlanBuilder::from(plan)
        .window(vec![window_expr])?
        .build()?;
    let window_col_name = plan.schema().fields().last().unwrap().name().clone();

    let revenueratio = ((col(agg_col.clone()) * lit(100i64))
        / col(window_col_name.clone()))
    .alias("revenueratio");

    // Sort key: CASE WHEN revenueratio = 0 THEN class END — the alias is
    // nested inside a larger expression, so it must be inlined.
    let case_expr =
        datafusion_expr::when(col("revenueratio").eq(lit(0i64)), col("class"))
            .end()
            .unwrap();

    let plan = LogicalPlanBuilder::from(plan)
        .project(vec![col("class"), revenueratio])?
        .sort(vec![case_expr.sort(true, true)])?
        .build()?;

    let sql_str = plan_to_sql(&plan)?.to_string();
    // Scope the ORDER BY assertions to the clause itself: the SELECT list also
    // inlines the window expression, so whole-string checks for OVER / the
    // alias would pass regardless of what the ORDER BY contains.
    let order_by = sql_str
        .split_once("ORDER BY")
        .expect("SQL should contain ORDER BY")
        .1;
    // The sort key must inline the window function expression...
    assert!(
        order_by.to_uppercase().contains("OVER"),
        "ORDER BY should contain an inlined OVER clause, got: {sql_str}"
    );
    // ...with no reference to the SELECT-list alias (engines resolve
    // identifiers inside ORDER BY expressions against FROM relations only)...
    assert!(
        !order_by.contains("revenueratio"),
        "ORDER BY leaked the bare alias inside an expression, got: {sql_str}"
    );
    // ...and no internal identifiers anywhere.
    assert!(
        !sql_str.contains(&format!("\"{window_col_name}\"")),
        "leaked the window output identifier, got: {sql_str}"
    );
    assert!(
        !sql_str.contains(&format!("\"{agg_col}\"")),
        "leaked the nested aggregate identifier, got: {sql_str}"
    );
    Ok(())
}

#[test]
fn test_aggregation_to_sql() {
    let sql = r#"SELECT id, first_name,
        SUM(id) AS total_sum,
        SUM(id) OVER (PARTITION BY first_name ROWS BETWEEN 5 PRECEDING AND 2 FOLLOWING) AS moving_sum,
        SUM(id) FILTER (WHERE id > 50 AND first_name = 'John') OVER (PARTITION BY first_name ROWS BETWEEN 5 PRECEDING AND 2 FOLLOWING) AS filtered_sum,
        MAX(SUM(id)) OVER (PARTITION BY first_name ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS max_total,
        rank() OVER (PARTITION BY grouping(id) + grouping(age), CASE WHEN grouping(age) = 0 THEN id END ORDER BY sum(id) DESC) AS rank_within_parent_1,
        rank() OVER (PARTITION BY grouping(age) + grouping(id), CASE WHEN (CAST(grouping(age) AS BIGINT) = 0) THEN id END ORDER BY sum(id) DESC) AS rank_within_parent_2
        FROM person
        GROUP BY id, first_name"#;
    let statement = generate_round_trip_statement(GenericDialect {}, sql);
    assert_snapshot!(
        statement,
        @"SELECT person.id, person.first_name, sum(person.id) AS total_sum, sum(person.id) OVER (PARTITION BY person.first_name ROWS BETWEEN 5 PRECEDING AND 2 FOLLOWING) AS moving_sum, sum(person.id) FILTER (WHERE ((person.id > 50) AND (person.first_name = 'John'))) OVER (PARTITION BY person.first_name ROWS BETWEEN 5 PRECEDING AND 2 FOLLOWING) AS filtered_sum, max(sum(person.id)) OVER (PARTITION BY person.first_name ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS max_total, rank() OVER (PARTITION BY (grouping(person.id) + grouping(person.age)), CASE WHEN (grouping(person.age) = 0) THEN person.id END ORDER BY sum(person.id) DESC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rank_within_parent_1, rank() OVER (PARTITION BY (grouping(person.age) + grouping(person.id)), CASE WHEN (CAST(grouping(person.age) AS BIGINT) = 0) THEN person.id END ORDER BY sum(person.id) DESC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rank_within_parent_2 FROM person GROUP BY person.id, person.first_name",
    );
}

#[test]
fn test_unnest_to_sql_1() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT unnest(array_col) as u1, struct_col, array_col FROM unnest_table WHERE array_col != NULL ORDER BY struct_col, array_col"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT UNNEST(unnest_table.array_col) AS u1, unnest_table.struct_col, unnest_table.array_col FROM unnest_table WHERE (unnest_table.array_col <> NULL) ORDER BY unnest_table.struct_col ASC NULLS LAST, unnest_table.array_col ASC NULLS LAST"
    );
}

#[test]
fn test_unnest_to_sql_2() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT unnest(make_array(1, 2, 2, 5, NULL)) as u1"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT UNNEST([1, 2, 2, 5, NULL]) AS u1"
    );
}

/// Once nothing reads a derived table's columns, projection pushdown leaves an
/// empty `Projection` over its `Unnest`. The derived table still has one row per
/// element, so a join with it multiplies the other side; unparsing it as
/// `(SELECT 1)` silently returns one row per row of the other side instead.
#[test]
fn test_unnest_under_an_empty_projection_keeps_its_rows() -> Result<()> {
    let plan = round_trip_plan(
        GenericDialect {},
        "SELECT j1.j1_id FROM j1 CROSS JOIN (SELECT unnest(make_array(1, 2, 3)) AS x) AS b",
    );
    let plan = plan
        .transform_up(|plan| match plan {
            LogicalPlan::Projection(projection)
                if matches!(projection.input.as_ref(), LogicalPlan::Unnest(_)) =>
            {
                Ok(Transformed::yes(LogicalPlan::Projection(
                    Projection::try_new(vec![], projection.input)?,
                )))
            }
            plan => Ok(Transformed::yes(plan.recompute_schema()?)),
        })?
        .data;
    assert_snapshot!(
        plan,
        @r"
    Projection: j1.j1_id
      Cross Join:
        TableScan: j1
        SubqueryAlias: b
          Projection:
            Unnest: lists[__unnest_placeholder(make_array(Int64(1),Int64(2),Int64(3)))|depth=1] structs[]
              Projection: make_array(Int64(1), Int64(2), Int64(3)) AS __unnest_placeholder(make_array(Int64(1),Int64(2),Int64(3)))
                EmptyRelation: rows=1
    "
    );

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT j1.j1_id FROM j1 CROSS JOIN (SELECT 1 FROM (SELECT UNNEST([1, 2, 3])) AS __unnest_rows) AS b"
    );
    Ok(())
}

/// An emptied Unnest keeps the shape every other empty projection has, so a
/// UNION of it with one still has operands of one width.
#[test]
fn test_unnest_under_an_empty_projection_unions_with_another_empty_projection()
-> Result<()> {
    let unnest = round_trip_plan(
        GenericDialect {},
        "SELECT unnest(make_array(1, 2)) AS x, unnest(make_array(3, 4)) AS y",
    );
    let mut found = None;
    unnest.apply(|plan| {
        if let LogicalPlan::Unnest(_) = plan {
            found = Some(plan.clone());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let unnest = found.expect("the plan has an Unnest");
    let emptied = LogicalPlan::Projection(Projection::try_new(vec![], Arc::new(unnest))?);
    let table = LogicalPlanBuilder::from(round_trip_plan(
        GenericDialect {},
        "SELECT j1_id FROM j1",
    ))
    .project(Vec::<Expr>::new())?
    .build()?;
    let union = LogicalPlanBuilder::from(emptied).union(table)?.build()?;
    assert_snapshot!(
        plan_to_sql(&union)?,
        @"SELECT 1 FROM (SELECT UNNEST([1, 2]), UNNEST([3, 4])) AS __unnest_rows UNION ALL SELECT 1 FROM (SELECT j1.j1_id FROM j1) AS j1"
    );
    Ok(())
}

#[test]
fn test_join_with_no_conditions() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        "SELECT j1.j1_id, j1.j1_string FROM j1 CROSS JOIN j2",
    );
    assert_snapshot!(
        statement,
        @"SELECT j1.j1_id, j1.j1_string FROM j1 CROSS JOIN j2"
    );
}

#[derive(Debug, PartialEq, Eq, Hash, PartialOrd)]
struct MockUserDefinedLogicalPlan {
    input: LogicalPlan,
}

impl UserDefinedLogicalNodeCore for MockUserDefinedLogicalPlan {
    fn name(&self) -> &str {
        "MockUserDefinedLogicalPlan"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }

    fn schema(&self) -> &DFSchemaRef {
        self.input.schema()
    }

    fn expressions(&self) -> Vec<Expr> {
        vec![]
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MockUserDefinedLogicalPlan")
    }

    fn with_exprs_and_inputs(
        &self,
        _exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        Ok(MockUserDefinedLogicalPlan {
            input: inputs.into_iter().next().unwrap(),
        })
    }
}

struct MockStatementUnparser {}

impl UserDefinedLogicalNodeUnparser for MockStatementUnparser {
    fn unparse_to_statement(
        &self,
        node: &dyn UserDefinedLogicalNode,
        unparser: &Unparser,
    ) -> Result<UnparseToStatementResult> {
        if let Some(plan) = node.as_any().downcast_ref::<MockUserDefinedLogicalPlan>() {
            let input = unparser.plan_to_sql(&plan.input)?;
            Ok(UnparseToStatementResult::Modified(input))
        } else {
            Ok(UnparseToStatementResult::Unmodified)
        }
    }
}

struct UnusedUnparser {}

impl UserDefinedLogicalNodeUnparser for UnusedUnparser {
    fn unparse(
        &self,
        _node: &dyn UserDefinedLogicalNode,
        _unparser: &Unparser,
        _query: &mut Option<&mut QueryBuilder>,
        _select: &mut Option<&mut SelectBuilder>,
        _relation: &mut Option<&mut RelationBuilder>,
    ) -> Result<UnparseWithinStatementResult> {
        panic!("This should not be called");
    }

    fn unparse_to_statement(
        &self,
        _node: &dyn UserDefinedLogicalNode,
        _unparser: &Unparser,
    ) -> Result<UnparseToStatementResult> {
        panic!("This should not be called");
    }
}

#[test]
fn test_unparse_extension_to_statement() -> Result<()> {
    let dialect = GenericDialect {};
    let statement = Parser::new(&dialect)
        .try_with_sql("SELECT * FROM j1")?
        .parse_statement()?;
    let state = MockSessionState::default();
    let context = MockContextProvider { state };
    let sql_to_rel = SqlToRel::new(&context);
    let plan = sql_to_rel.sql_statement_to_plan(statement)?;

    let extension = MockUserDefinedLogicalPlan { input: plan };
    let extension = LogicalPlan::Extension(Extension {
        node: Arc::new(extension),
    });
    let unparser = Unparser::default().with_extension_unparsers(vec![
        Arc::new(MockStatementUnparser {}),
        Arc::new(UnusedUnparser {}),
    ]);
    let sql = unparser.plan_to_sql(&extension)?;
    assert_snapshot!(
        sql,
        @"SELECT j1.j1_id, j1.j1_string FROM j1"
    );

    if let Some(err) = plan_to_sql(&extension).err() {
        assert_contains!(
            err.to_string(),
            "This feature is not implemented: Unsupported extension node: MockUserDefinedLogicalPlan"
        );
    } else {
        panic!("Expected error");
    }
    Ok(())
}

struct MockSqlUnparser {}

impl UserDefinedLogicalNodeUnparser for MockSqlUnparser {
    fn unparse(
        &self,
        node: &dyn UserDefinedLogicalNode,
        unparser: &Unparser,
        _query: &mut Option<&mut QueryBuilder>,
        _select: &mut Option<&mut SelectBuilder>,
        relation: &mut Option<&mut RelationBuilder>,
    ) -> Result<UnparseWithinStatementResult> {
        if let Some(plan) = node.as_any().downcast_ref::<MockUserDefinedLogicalPlan>() {
            let Statement::Query(input) = unparser.plan_to_sql(&plan.input)? else {
                return Ok(UnparseWithinStatementResult::Unmodified);
            };
            let mut derived_builder = DerivedRelationBuilder::default();
            derived_builder.subquery(input);
            derived_builder.lateral(false);
            if let Some(rel) = relation {
                rel.derived(derived_builder);
            }
        }
        Ok(UnparseWithinStatementResult::Modified)
    }
}

#[test]
fn test_unparse_extension_to_sql() -> Result<()> {
    let dialect = GenericDialect {};
    let statement = Parser::new(&dialect)
        .try_with_sql("SELECT * FROM j1")?
        .parse_statement()?;
    let state = MockSessionState::default();
    let context = MockContextProvider { state };
    let sql_to_rel = SqlToRel::new(&context);
    let plan = sql_to_rel.sql_statement_to_plan(statement)?;

    let extension = MockUserDefinedLogicalPlan { input: plan };
    let extension = LogicalPlan::Extension(Extension {
        node: Arc::new(extension),
    });

    let plan = LogicalPlanBuilder::from(extension)
        .project(vec![col("j1_id").alias("user_id")])?
        .build()?;
    let unparser = Unparser::default().with_extension_unparsers(vec![
        Arc::new(MockSqlUnparser {}),
        Arc::new(UnusedUnparser {}),
    ]);
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT j1.j1_id AS user_id FROM (SELECT j1.j1_id, j1.j1_string FROM j1)"
    );

    if let Some(err) = plan_to_sql(&plan).err() {
        assert_contains!(
            err.to_string(),
            "This feature is not implemented: Unsupported extension node: MockUserDefinedLogicalPlan"
        );
    } else {
        panic!("Expected error")
    }
    Ok(())
}

#[test]
fn test_unparse_optimized_multi_union() -> Result<()> {
    let unparser = Unparser::default();

    let schema = Schema::new(vec![
        Field::new("x", DataType::Int32, false),
        Field::new("y", DataType::Utf8, false),
    ]);

    let dfschema = Arc::new(DFSchema::try_from(schema)?);

    let empty = LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: true,
        schema: dfschema.clone(),
    });

    let plan = LogicalPlan::Union(Union {
        inputs: vec![
            project(empty.clone(), vec![lit(1).alias("x"), lit("a").alias("y")])?.into(),
            project(empty.clone(), vec![lit(1).alias("x"), lit("b").alias("y")])?.into(),
            project(empty.clone(), vec![lit(2).alias("x"), lit("a").alias("y")])?.into(),
            project(empty.clone(), vec![lit(2).alias("x"), lit("c").alias("y")])?.into(),
        ],
        schema: dfschema.clone(),
    });
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @"SELECT 1 AS x, 'a' AS y UNION ALL SELECT 1 AS x, 'b' AS y UNION ALL SELECT 2 AS x, 'a' AS y UNION ALL SELECT 2 AS x, 'c' AS y"
    );

    let plan = LogicalPlan::Union(Union {
        inputs: vec![
            project(empty.clone(), vec![lit(1).alias("x"), lit("a").alias("y")])?.into(),
        ],
        schema: dfschema.clone(),
    });

    if let Some(err) = plan_to_sql(&plan).err() {
        assert_contains!(err.to_string(), "UNION operator requires at least 2 inputs");
    } else {
        panic!("Expected error")
    }

    Ok(())
}

/// Test unparse the optimized plan from the following SQL:
/// ```
/// SELECT
///   customer_view.c_custkey,
///   customer_view.c_name,
///   customer_view.custkey_plus
/// FROM
///   (
///     SELECT
///       customer.c_custkey,
///       customer.c_name,
///       customer.custkey_plus
///     FROM
///       (
///         SELECT
///           customer.c_custkey,
///           CAST(customer.c_custkey AS BIGINT) + 1 AS custkey_plus,
///           customer.c_name
///         FROM
///           (
///             SELECT
///               customer.c_custkey AS c_custkey,
///               customer.c_name AS c_name
///             FROM
///               customer
///           ) AS customer
///       ) AS customer
///   ) AS customer_view
/// ```
#[test]
fn test_unparse_subquery_alias_with_table_pushdown() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("c_custkey", DataType::Int32, false),
        Field::new("c_name", DataType::Utf8, false),
    ]);

    let table_scan = table_scan(Some("customer"), &schema, Some(vec![0, 1]))?.build()?;

    let plan = LogicalPlanBuilder::from(table_scan)
        .alias("customer")?
        .project(vec![
            col("customer.c_custkey"),
            cast(col("customer.c_custkey"), DataType::Int64)
                .add(lit(1))
                .alias("custkey_plus"),
            col("customer.c_name"),
        ])?
        .alias("customer")?
        .project(vec![
            col("customer.c_custkey"),
            col("customer.c_name"),
            col("customer.custkey_plus"),
        ])?
        .alias("customer_view")?
        .build()?;

    let unparser = Unparser::default();
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT customer_view.c_custkey, customer_view.c_name, customer_view.custkey_plus FROM (SELECT customer.c_custkey, (CAST(customer.c_custkey AS BIGINT) + 1) AS custkey_plus, customer.c_name FROM (SELECT customer.c_custkey, customer.c_name FROM customer AS customer) AS customer) AS customer_view"
    );
    Ok(())
}

#[test]
fn test_unparse_left_anti_join() -> Result<()> {
    // select t1.d from t1 where c not in (select c from t2)
    let schema = Schema::new(vec![
        Field::new("c", DataType::Int32, false),
        Field::new("d", DataType::Int32, false),
    ]);

    // LeftAnti Join: t1.c = __correlated_sq_1.c
    //   TableScan: t1 projection=[c]
    //   SubqueryAlias: __correlated_sq_1
    //     TableScan: t2 projection=[c]

    let table_scan1 = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let table_scan2 = table_scan(Some("t2"), &schema, Some(vec![0]))?.build()?;
    let subquery = subquery_alias(table_scan2, "__correlated_sq_1")?;
    let plan = LogicalPlanBuilder::from(table_scan1)
        .project(vec![col("t1.d")])?
        .join_on(
            subquery,
            datafusion_expr::JoinType::LeftAnti,
            vec![col("t1.c").eq(col("__correlated_sq_1.c"))],
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "t1"."d" FROM "t1" WHERE NOT EXISTS (SELECT 1 FROM "t2" AS "__correlated_sq_1" WHERE ("t1"."c" = "__correlated_sq_1"."c"))"#
    );
    Ok(())
}

#[test]
fn test_unparse_left_semi_join() -> Result<()> {
    // select t1.d from t1 where c in (select c from t2)
    let schema = Schema::new(vec![
        Field::new("c", DataType::Int32, false),
        Field::new("d", DataType::Int32, false),
    ]);

    // LeftSemi Join: t1.c = __correlated_sq_1.c
    //   TableScan: t1 projection=[c]
    //   SubqueryAlias: __correlated_sq_1
    //     TableScan: t2 projection=[c]

    let table_scan1 = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let table_scan2 = table_scan(Some("t2"), &schema, Some(vec![0]))?.build()?;
    let subquery = subquery_alias(table_scan2, "__correlated_sq_1")?;
    let plan = LogicalPlanBuilder::from(table_scan1)
        .project(vec![col("t1.d")])?
        .join_on(
            subquery,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t1.c").eq(col("__correlated_sq_1.c"))],
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "t1"."d" FROM "t1" WHERE EXISTS (SELECT 1 FROM "t2" AS "__correlated_sq_1" WHERE ("t1"."c" = "__correlated_sq_1"."c"))"#
    );
    Ok(())
}

/// The schema the bounded-`EXISTS` cases below join on.
fn exists_fetch_schema() -> Schema {
    Schema::new(vec![
        Field::new("c", DataType::Int32, false),
        Field::new("d", DataType::Int32, false),
    ])
}

/// A flat schema of non-nullable `Int32` columns, for a build side whose column
/// *names* are what a test varies.
fn int32_schema(names: &[&str]) -> Schema {
    Schema::new(
        names
            .iter()
            .map(|name| Field::new(*name, DataType::Int32, false))
            .collect::<Vec<_>>(),
    )
}

/// The probe side shared by the unqualified-correlation tests: `p`, projected so
/// that both of its output columns carry a bare name.
///
/// That projection is what leaves the join keys built from it unqualified, which
/// is the whole point — a correlation with no qualifier collides on its column
/// name instead.
fn unqualified_probe() -> Result<LogicalPlan> {
    table_scan(Some("p"), &exists_fetch_schema(), Some(vec![0, 1]))?
        .project(vec![col("p.c").alias("c"), col("p.d").alias("d")])?
        .build()
}

/// Builds `<join_type> Join: t1.c = t2.c` with `fetch` rows read from the
/// build side, projecting `t1.d`.
fn exists_join_with_build_side_fetch(
    join_type: datafusion_expr::JoinType,
    fetch: Option<usize>,
) -> Result<LogicalPlan> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan_with_filter_and_fetch(
        Some("t2"),
        &schema,
        Some(vec![0]),
        vec![],
        fetch,
    )?
    .build()?;

    LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.d")])?
        .join_on(build, join_type, vec![col("t1.c").eq(col("t2.c"))])?
        .build()
}

/// A `fetch` on a semi join's build side bounds how much of that side the join
/// reads, so the correlation has to be applied to the bounded rows. Emitting it
/// beside the correlation in the `EXISTS` body instead makes `LIMIT` a no-op —
/// the body is non-empty whenever *any* `t2` row matches, not only when one of
/// the read rows does — and the semi join reports matches the plan never read.
#[test]
fn test_unparse_left_semi_join_scopes_build_side_fetch() -> Result<()> {
    let plan =
        exists_join_with_build_side_fetch(datafusion_expr::JoinType::LeftSemi, Some(5))?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t1"."d" FROM "t1" WHERE EXISTS (SELECT 1 FROM (SELECT "t2"."c" FROM "t2" LIMIT 5) AS "t2" WHERE ("t1"."c" = "t2"."c"))"#
    );
    Ok(())
}

/// The anti join is the mirror image: the unscoped `LIMIT` makes the body
/// non-empty for matches outside the read rows, so `NOT EXISTS` drops rows it
/// should have returned.
#[test]
fn test_unparse_left_anti_join_scopes_build_side_fetch() -> Result<()> {
    let plan =
        exists_join_with_build_side_fetch(datafusion_expr::JoinType::LeftAnti, Some(5))?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t1"."d" FROM "t1" WHERE NOT EXISTS (SELECT 1 FROM (SELECT "t2"."c" FROM "t2" LIMIT 5) AS "t2" WHERE ("t1"."c" = "t2"."c"))"#
    );
    Ok(())
}

/// A mark join carries the same `EXISTS` body into the boolean it projects, so
/// the bound needs the same scope there — an unscoped `LIMIT` marks a row true
/// on the strength of a `t2` row the plan never read.
#[test]
fn test_unparse_left_mark_join_scopes_build_side_fetch() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan_with_filter_and_fetch(
        Some("t2"),
        &schema,
        Some(vec![0]),
        vec![],
        Some(5),
    )?
    .build()?;

    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftMark,
            vec![col("t1.c").eq(col("t2.c"))],
        )?
        .project(vec![col("t1.d")])?
        .filter(col("mark").or(col("t1.d").lt(lit(0))))?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t1"."d" FROM "t1" WHERE (EXISTS (SELECT 1 FROM (SELECT "t2"."c" FROM "t2" LIMIT 5) AS "t2" WHERE ("t1"."c" = "t2"."c")) OR ("t1"."d" < 0))"#
    );
    Ok(())
}

/// A right semi join swaps its inputs before the `EXISTS` body is built, so the
/// side being scoped is `join.left` and the correlation names `join.right`. The
/// scope's name has to follow that swap: taking it from the unswapped side
/// aliases the bounded `t1` rows as `t2` and leaves the correlation naming a
/// `t1` that is no longer in scope, so the subquery does not bind at all.
#[test]
fn test_unparse_right_semi_join_scopes_build_side_fetch() -> Result<()> {
    let plan = exists_join_with_probe_side_fetch(datafusion_expr::JoinType::RightSemi)?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t2"."d" FROM "t2" WHERE EXISTS (SELECT 1 FROM (SELECT "t1"."c" FROM "t1" LIMIT 5) AS "t1" WHERE ("t1"."c" = "t2"."c"))"#
    );
    Ok(())
}

/// `RightMark` returns a record for each record from the *right* input, so like
/// `RightSemi` and `RightAnti` its probe side is `join.right` and the `EXISTS`
/// body is built from `join.left`. Omitting it from that swap unparsed the join
/// against the wrong relation entirely (spiceai/spiceai#13022): the outer query
/// read `t1`, the correlation named the rows the outer query was not selecting,
/// and the projection asked a bounded `t1` for a column it does not carry.
///
/// Bounded, so the swap and the scope are asserted together: the `LIMIT` has to
/// land inside the derived table the `EXISTS` body reads, under the name the
/// correlation uses.
#[test]
fn test_unparse_right_mark_join_swaps_inputs_with_build_side_fetch() -> Result<()> {
    let plan = LogicalPlanBuilder::from(exists_join_with_probe_side_fetch(
        datafusion_expr::JoinType::RightMark,
    )?)
    .filter(col("mark").or(col("t2.d").lt(lit(0))))?
    .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t2"."d" FROM "t2" WHERE (EXISTS (SELECT 1 FROM (SELECT "t1"."c" FROM "t1" LIMIT 5) AS "t1" WHERE ("t1"."c" = "t2"."c")) OR ("t2"."d" < 0))"#
    );
    Ok(())
}

/// The same swap without a bound, so the unscoped shape is pinned too: the outer
/// `FROM` names `join.right` and the `EXISTS` body reads `join.left` directly.
#[test]
fn test_unparse_right_mark_join_swaps_inputs() -> Result<()> {
    let schema = exists_fetch_schema();
    let build = table_scan(Some("t1"), &schema, Some(vec![0]))?.build()?;
    let probe = table_scan(Some("t2"), &schema, Some(vec![0, 1]))?.build()?;

    let plan = LogicalPlanBuilder::from(build)
        .join_on(
            probe,
            datafusion_expr::JoinType::RightMark,
            vec![col("t1.c").eq(col("t2.c"))],
        )?
        .project(vec![col("t2.d")])?
        .filter(col("mark").or(col("t2.d").lt(lit(0))))?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t2"."d" FROM "t2" WHERE (EXISTS (SELECT 1 FROM "t1" WHERE ("t1"."c" = "t2"."c")) OR ("t2"."d" < 0))"#
    );
    Ok(())
}

/// The right anti join takes the same swap, and inherits it from the same place.
#[test]
fn test_unparse_right_anti_join_scopes_build_side_fetch() -> Result<()> {
    let plan = exists_join_with_probe_side_fetch(datafusion_expr::JoinType::RightAnti)?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t2"."d" FROM "t2" WHERE NOT EXISTS (SELECT 1 FROM (SELECT "t1"."c" FROM "t1" LIMIT 5) AS "t1" WHERE ("t1"."c" = "t2"."c"))"#
    );
    Ok(())
}

/// Builds `<join_type> Join: t1.c = t2.c` with the bound on `t1`, the input a
/// right semi or anti join correlates *out of* — its build side.
fn exists_join_with_probe_side_fetch(
    join_type: datafusion_expr::JoinType,
) -> Result<LogicalPlan> {
    let schema = exists_fetch_schema();
    let bounded = table_scan_with_filter_and_fetch(
        Some("t1"),
        &schema,
        Some(vec![0]),
        vec![],
        Some(5),
    )?
    .build()?;
    let correlated = table_scan(Some("t2"), &schema, Some(vec![0, 1]))?.build()?;

    LogicalPlanBuilder::from(bounded)
        .join_on(correlated, join_type, vec![col("t1.c").eq(col("t2.c"))])?
        .project(vec![col("t2.d")])?
        .build()
}

/// Builds `LeftSemi Join: t1.c = s.t2.c` with the build side `s.t2` qualified,
/// optionally bounded, for the fully-qualified-dialect cases below.
fn qualified_build_side_semi_join(fetch: Option<usize>) -> Result<LogicalPlan> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan_with_filter_and_fetch(
        Some(TableReference::partial("s", "t2")),
        &schema,
        Some(vec![0]),
        vec![],
        fetch,
    )?
    .build()?;

    LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t1.c").eq(col("s.t2.c"))],
        )?
        .build()
}

/// A dialect that spells columns in full writes every component of a qualified
/// name in the correlated predicate, but a derived table's alias is a single
/// identifier and can only carry the last one, so the bound cannot be scoped.
///
/// Every shape `exists_scope_name` cannot name is refused, this one included:
/// leaving the bound unscoped binds and runs, silently answering from rows
/// outside the bound. Losing the pushdown is the cheaper failure, and it is the
/// trade `derive_row_limited_scope` already makes.
#[test]
fn test_unparse_semi_join_build_side_fetch_refuses_qualified_full_column_dialect()
-> Result<()> {
    let plan = qualified_build_side_semi_join(Some(5))?;

    let dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .build();
    let err = Unparser::new(&dialect)
        .plan_to_sql(&plan)
        .expect_err("a bound that cannot be scoped must not unparse");
    assert_contains!(
        err.to_string(),
        "not supported for a qualified table name on a dialect that spells columns in full"
    );
    Ok(())
}

/// The refusal above is owed only to the bound. Without one there is nothing to
/// scope and nothing to get wrong, so the same plan and dialect must still
/// unparse — which is why the bound is tested for before the scope is named.
#[test]
fn test_unparse_semi_join_without_fetch_keeps_qualified_full_column_dialect() -> Result<()>
{
    let plan = qualified_build_side_semi_join(None)?;

    let dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .build();
    assert_snapshot!(
        Unparser::new(&dialect).plan_to_sql(&plan)?,
        @r#"SELECT t1.d FROM t1 WHERE EXISTS (SELECT 1 FROM s.t2 WHERE (t1.c = s.t2.c))"#
    );
    Ok(())
}

/// A `Limit` node above the build side bounds it just as a scan `fetch` does,
/// and `OFFSET` picks *which* rows as much as `LIMIT` does — both belong inside
/// the scope, with the correlation outside it.
#[test]
fn test_unparse_left_semi_join_scopes_build_side_limit_node() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t2"), &schema, Some(vec![0]))?
        .limit(2, Some(5))?
        .build()?;

    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t1.c").eq(col("t2.c"))],
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t1"."d" FROM "t1" WHERE EXISTS (SELECT 1 FROM (SELECT "t2"."c" FROM "t2" LIMIT 5 OFFSET 2) AS "t2" WHERE ("t1"."c" = "t2"."c"))"#
    );
    Ok(())
}

/// A build side that is a set operation is already wrapped as a derived table
/// to serve as the `EXISTS` body. Bounding it adds a second scope around that
/// one, and the inner select then has to project the union's columns rather
/// than the `SELECT 1` the outermost body wants.
#[test]
fn test_unparse_left_semi_join_scopes_bounded_set_operation_build_side() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t2"), &schema, Some(vec![0]))?
        .union(table_scan(Some("t3"), &schema, Some(vec![0]))?.build()?)?
        .limit(0, Some(5))?
        .build()?;

    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t1.c").eq(col("t2.c"))],
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?.to_string();
    assert!(
        !sql.contains("SELECT  FROM") && !sql.contains("SELECT FROM"),
        "the scoped body must project something: {sql}"
    );
    assert_snapshot!(
        sql,
        @r#"SELECT "t1"."d" FROM "t1" WHERE EXISTS (SELECT 1 FROM (SELECT * FROM (SELECT "t2"."c" FROM "t2" UNION ALL SELECT "t3"."c" FROM "t3") LIMIT 5) AS "t2" WHERE ("t1"."c" = "t2"."c"))"#
    );
    Ok(())
}

/// Builds `LeftSemi Join: t1.c = t2.c AND t1.d = t3.d` over a `t2 INNER JOIN t3`
/// build side, optionally bounded, so the bounded and unbounded cases below
/// differ only in the bound.
fn multi_relation_build_side_semi_join(fetch: Option<usize>) -> Result<LogicalPlan> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t2"), &schema, Some(vec![0]))?.join_on(
        table_scan(Some("t3"), &schema, Some(vec![0, 1]))?.build()?,
        datafusion_expr::JoinType::Inner,
        vec![col("t2.c").eq(col("t3.c"))],
    )?;
    // Applied only when asked: `limit(0, None)` still inserts a `Limit` node,
    // and the unbounded cases are about a build side that carries no bound.
    let build = match fetch {
        Some(fetch) => build.limit(0, Some(fetch))?,
        None => build,
    }
    .build()?;

    LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t1.c").eq(col("t2.c")), col("t1.d").eq(col("t3.d"))],
        )?
        .build()
}

/// Builds `<join_type> Join: t.c = t.c` where the build side is the same relation
/// as the probe, optionally bounded — the self-join whose correlation carries
/// only a qualifier the probe also answers to.
fn probe_qualified_self_join(
    fetch: Option<usize>,
    join_type: datafusion_expr::JoinType,
) -> Result<LogicalPlan> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan_with_filter_and_fetch(
        Some("t"),
        &schema,
        Some(vec![0]),
        vec![],
        fetch,
    )?
    .build()?;

    LogicalPlanBuilder::from(probe)
        .project(vec![col("t.d")])?
        .join_on(build, join_type, vec![col("t.c").eq(col("t.c"))])?
        .build()
}

/// Builds `LeftSemi Join: t1.c = t3.c` where the probe is `t1 INNER JOIN t` and
/// the build side is `t INNER JOIN t3`, so the two sides share the qualifier `t`
/// while the correlation names neither of them.
///
/// The shared qualifier is what makes capture *possible*; this plan separates
/// that from a correlation actually being captured.
fn overlapping_but_unreferenced_qualifier_semi_join() -> Result<LogicalPlan> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?
        .join_on(
            table_scan(Some("t"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("t1.c").eq(col("t.c"))],
        )?
        .build()?;
    let build = table_scan(Some("t"), &schema, Some(vec![0]))?
        .join_on(
            table_scan(Some("t3"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("t.c").eq(col("t3.c"))],
        )?
        .build()?;

    // `t.c` is kept in the projection deliberately: projecting every column of
    // `t` away would leave the probe's schema carrying no `t` qualifier at all,
    // and the overlap this plan exists to exercise would not be there.
    LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.d"), col("t.c")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t1.c").eq(col("t3.c"))],
        )?
        .build()
}

/// A correlation naming more than one of the build side's own inputs cannot be
/// scoped: one derived table can answer to only one of those names, so no name
/// keeps every reference bound to the relation it came from.
///
/// Leaving the bound beside the correlation is not the safe fallback it looks
/// like. That output is valid SQL — every qualifier still binds, `t1` to the
/// outer query and `t2`/`t3` to the subquery's own inputs — so the database runs
/// it and answers from rows outside the bound, which is the #12595 defect this
/// shape was left holding. Refusing costs the pushdown instead of returning
/// wrong rows.
///
/// Repairing it needs the correlation's qualifiers rewritten to the new scope,
/// tracked by spiceai/spiceai#12840; whoever implements that should expect this
/// refusal to become a scope.
#[test]
fn test_unparse_left_semi_join_refuses_multi_relation_build_side() -> Result<()> {
    let plan = multi_relation_build_side_semi_join(Some(5))?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let err = unparser
        .plan_to_sql(&plan)
        .expect_err("a correlation naming two build-side inputs must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a row bound on an EXISTS-style join's build side is not supported when the correlation names more than one of the build side's inputs"
    );
    Ok(())
}

/// A correlation whose only qualifier is one the probe side also answers to is
/// captured by the subquery's own `FROM "t"`: `"t"."c" = "t"."c"` binds entirely
/// to the inner relation, so the correlation is lost, the `EXISTS` reduces to
/// "this table has a row", and the semi join keeps every probe row. That is
/// valid SQL, so a database runs it and returns those wrong rows.
///
/// Scoping the bound under an invented name does not repair it either — that
/// would rebind the references to the probe, trading one wrong answer for
/// another — so the shape is refused.
///
/// The bounded case is refused by the same bound-independent check as
/// [`test_unparse_left_semi_join_without_fetch_refuses_shadowed_correlation`],
/// which is why both report capture rather than a bound that cannot be scoped.
#[test]
fn test_unparse_left_semi_join_refuses_probe_qualified_correlation() -> Result<()> {
    let plan = probe_qualified_self_join(Some(5), datafusion_expr::JoinType::LeftSemi)?;

    assert_captured_correlation_refused(
        &plan,
        "a probe-qualified correlation must be refused, not shadowed",
    );
    Ok(())
}

/// The same multi-relation correlation, unbounded: no scope is demanded, so the
/// correlation stays in the body's own `WHERE` where it is correct, and both
/// `t2` and `t3` are still in scope there.
///
/// Pins that the refusal above is gated on the bound rather than on the shape of
/// the correlation. Widening it to every multi-relation correlation would cost
/// the pushdown on queries that unparse correctly today.
#[test]
fn test_unparse_left_semi_join_without_fetch_keeps_multi_relation_correlation()
-> Result<()> {
    let plan = multi_relation_build_side_semi_join(None)?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t1"."d" FROM "t1" WHERE EXISTS (SELECT 1 FROM "t2" INNER JOIN "t3" ON ("t2"."c" = "t3"."c") WHERE (("t1"."c" = "t2"."c") AND ("t1"."d" = "t3"."d")))"#
    );
    Ok(())
}

/// The refusal every captured-correlation shape must produce, spelled once.
///
/// Asserted rather than snapshotted: an inline snapshot is keyed by the location
/// of its macro, so one shared by several tests collides between them. Every
/// caller has to produce this identical string, which is what makes sharing it
/// the point — a reword stays a one-place edit.
const CAPTURED_CORRELATION_REFUSAL: &str = "This feature is not implemented: Unparsing an EXISTS-style join is not supported when a FROM the emitted SQL introduces would capture the correlation: it answers to the correlated reference's relation qualifier, or exposes its column name when the reference carries none, or is a relation this unparser cannot read at all, so the reference binds there instead of in the query it was written against";

#[track_caller]
fn assert_captured_correlation_refused(plan: &LogicalPlan, context: &str) {
    assert_captured_correlation_refused_by(
        &Unparser::new(&UnparserPostgreSqlDialect {}),
        plan,
        context,
    );
}

/// [`assert_captured_correlation_refused`] for a shape whose dialect is the point.
#[track_caller]
fn assert_captured_correlation_refused_by(
    unparser: &Unparser,
    plan: &LogicalPlan,
    context: &str,
) {
    let err = unparser.plan_to_sql(plan).expect_err(context);
    assert_eq!(err.to_string(), CAPTURED_CORRELATION_REFUSAL);
}

/// The capture does not need a bound to bite. With no bound at all the same
/// plan used to unparse to
/// `... WHERE EXISTS (SELECT 1 FROM "t" WHERE ("t"."c" = "t"."c"))`, whose inner
/// `FROM "t"` shadows the outer `"t"` — valid SQL that runs and answers from an
/// inner tautology, so a semi or mark join keeps every probe row and an anti
/// join drops every one.
///
/// Nothing about that depends on a row bound, so the refusal is decided by the
/// correlation's qualifiers rather than by the bound, and the unbounded shape is
/// refused on the same terms as the bounded one above.
///
/// Repairing it rather than refusing it needs the correlated qualifiers
/// rewritten to the scope the derived table introduces, tracked by
/// spiceai/spiceai#12840.
#[test]
fn test_unparse_left_semi_join_without_fetch_refuses_shadowed_correlation() -> Result<()>
{
    let plan = probe_qualified_self_join(None, datafusion_expr::JoinType::LeftSemi)?;

    assert_captured_correlation_refused(
        &plan,
        "an unbounded shadowed correlation must be refused, not emitted",
    );
    Ok(())
}

/// The anti join's harm runs the other way and is covered by the same refusal.
///
/// Captured, the correlation is an inner tautology, so `NOT EXISTS` is false for
/// every probe row and the join returns nothing — where a semi join keeps rows it
/// should not, an anti join drops rows it should return. Both are wrong rows, so
/// neither may be emitted.
#[test]
fn test_unparse_left_anti_join_without_fetch_refuses_shadowed_correlation() -> Result<()>
{
    let plan = probe_qualified_self_join(None, datafusion_expr::JoinType::LeftAnti)?;

    assert_captured_correlation_refused(
        &plan,
        "an unbounded shadowed anti-join correlation must be refused",
    );
    Ok(())
}

/// The right semi join reaches the same refusal, covering the join types that
/// swap which input is correlated against.
///
/// The check does not consult that swap — a shared qualifier is shared whichever
/// side is read first — so this covers the join type rather than pinning an
/// orientation. It is here because the swap is easy to reintroduce while
/// reworking this code, and reaching the refusal from both orientations is what
/// says it is not needed.
#[test]
fn test_unparse_right_semi_join_without_fetch_refuses_shadowed_correlation() -> Result<()>
{
    let plan = probe_qualified_self_join(None, datafusion_expr::JoinType::RightSemi)?;

    assert_captured_correlation_refused(
        &plan,
        "a swapped shadowed correlation must be refused too",
    );
    Ok(())
}

/// Builds `LeftSemi Join` correlating `<probe>.c > 0` against a build side aliased
/// `s.a`, which the unparser emits as the single identifier `AS "a"`.
fn qualified_alias_build_side_semi_join(probe_name: &str) -> Result<LogicalPlan> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some(probe_name), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t2"), &schema, Some(vec![0]))?
        .alias("s.a")?
        .build()?;

    LogicalPlanBuilder::from(probe)
        .project(vec![col(format!("{probe_name}.d"))])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col(format!("{probe_name}.c")).gt(lit(0))],
        )?
        .build()
}

/// A derived table's alias is a single identifier however the dialect spells
/// columns, so a *qualified* alias captures under only its last component.
///
/// The build side is aliased `s.a` and emitted `AS "a"`, so an outer relation
/// named `a` is shadowed. Keying the alias off the output schema — which carries
/// the whole `s.a` reference — misses this, because on a fully-qualifying dialect
/// it looks for `s.a` while the SQL only ever says `a`.
#[test]
fn test_unparse_left_semi_join_refuses_capture_by_qualified_alias_last_component()
-> Result<()> {
    let plan = qualified_alias_build_side_semi_join("a")?;

    let dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .build();
    let err = Unparser::new(&dialect)
        .plan_to_sql(&plan)
        .expect_err("an alias emitted as `AS a` must be seen to shadow the outer `a`");
    assert_eq!(err.to_string(), CAPTURED_CORRELATION_REFUSAL);
    Ok(())
}

/// The other direction: `AS "a"` does not shadow an outer `s.a`, so that keeps its
/// pushdown.
///
/// `s.a.c` names schema `s`, table `a`; the alias is an unqualified `a` and does
/// not answer to it, so the reference binds outward. Keying the alias off the
/// schema would have matched `s.a` here and refused correct SQL — the same
/// mismatch as the test above, costing pushdown instead of correctness.
#[test]
fn test_unparse_left_semi_join_keeps_qualified_reference_past_bare_alias() -> Result<()> {
    let plan = qualified_alias_build_side_semi_join("s.a")?;

    let dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .build();
    assert_snapshot!(
        Unparser::new(&dialect).plan_to_sql(&plan)?,
        @"SELECT s.a.d FROM s.a WHERE EXISTS (SELECT 1 FROM t2 AS a WHERE (s.a.c > 0))"
    );
    Ok(())
}

/// An alias the unparser invents for a derived table is in the emitted scope even
/// though it appears nowhere in the plan.
///
/// A relation a user named `derived_limit` cannot be distinguished from the alias
/// `exists_scope_name` hands a bounded build side, so a correlation naming it is
/// refused rather than risk the invented alias capturing it. Refusing costs the
/// pushdown on a pathological table name; emitting risks wrong rows.
#[test]
fn test_unparse_left_semi_join_refuses_correlation_naming_an_invented_alias() -> Result<()>
{
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("derived_limit"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t2"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("derived_limit.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("derived_limit.c").gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a correlation naming an alias the unparser can invent must be refused",
    );
    Ok(())
}

/// Builds `LeftSemi Join` correlating `<probe_name>.c > 0` against an unrelated
/// build side, so the only thing that can capture the reference is an alias the
/// unparser invents for a derived table of its own.
fn invented_alias_collision_semi_join(probe_name: &str) -> Result<LogicalPlan> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some(probe_name), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t2"), &schema, Some(vec![0]))?.build()?;

    LogicalPlanBuilder::from(probe)
        .project(vec![col(format!("{probe_name}.d"))])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col(format!("{probe_name}.c")).gt(lit(0))],
        )?
        .build()
}

/// The aliases the unparser numbers carry the number in the emitted SQL, so that
/// is the name a correlation collides with.
///
/// `SelectBuilder::next_derived_aggregate_alias` emits `derived_aggregate_1`,
/// `derived_aggregate_2`, … — never a bare `derived_aggregate` — so a build side
/// stacking an aggregate writes `AS derived_aggregate_1`, and a relation a user
/// named that is captured by it.
#[test]
fn test_unparse_left_semi_join_refuses_correlation_naming_a_numbered_alias() -> Result<()>
{
    let plan = invented_alias_collision_semi_join("derived_aggregate_1")?;

    assert_captured_correlation_refused(
        &plan,
        "a correlation naming a numbered alias the unparser can invent must be refused",
    );
    Ok(())
}

/// The LATERAL FLATTEN aliases are numbered the same way and reach the emitted
/// `FROM` the same way, so they are reserved on the same terms.
#[test]
fn test_unparse_left_semi_join_refuses_correlation_naming_a_numbered_flatten_alias()
-> Result<()> {
    let plan = invented_alias_collision_semi_join("_unnest_2")?;

    assert_captured_correlation_refused(
        &plan,
        "a correlation naming a numbered FLATTEN alias must be refused",
    );
    Ok(())
}

/// The other direction: the bare prefix is not a name the unparser ever emits,
/// so a relation called `derived_aggregate` keeps its pushdown.
///
/// Reserving the prefix rather than the generated form gets this exactly
/// backwards — it costs the pushdown here, where nothing can capture, while
/// leaving `derived_aggregate_1` open, where something can.
#[test]
fn test_unparse_left_semi_join_keeps_correlation_naming_an_unnumbered_prefix()
-> Result<()> {
    let plan = invented_alias_collision_semi_join("derived_aggregate")?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "derived_aggregate"."d" FROM "derived_aggregate" WHERE EXISTS (SELECT 1 FROM "t2" WHERE ("derived_aggregate"."c" > 0))"#
    );
    Ok(())
}

/// An outer reference is emitted as the same qualified identifier as a plain
/// column, so it is captured the same way and has to be refused the same way.
///
/// `Expr::OuterReferenceColumn` renders through `col_to_sql`, exactly as
/// `Expr::Column` does, so `"t"."c" > 0` lands inside the `EXISTS` body either
/// way and binds to the build side's own `t`. `Expr::column_refs` collects only
/// the plain variant, so a guard built on it walks past this one.
///
/// The predicate is put in the join's filter because that is where
/// `LogicalPlanBuilder` puts a predicate it cannot attribute to a side, and an
/// outer reference names no column either side owns.
#[test]
fn test_unparse_left_semi_join_refuses_shadowed_outer_reference() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?
        .join_on(
            table_scan(Some("t"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("t1.c").eq(col("t.c"))],
        )?
        .build()?;
    let build = table_scan(Some("t"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.d"), col("t.c")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![out_ref_col(DataType::Int32, "t.c").gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a shadowed outer reference must be refused, not emitted",
    );
    Ok(())
}

/// Builds `LeftSemi Join` on an unqualified key: the probe projects `p.c AS c`,
/// and the build side is a relation whose own columns are `build_columns`,
/// joined on its first one.
///
/// The correlation therefore carries no qualifier, and whether the emitted body
/// captures it turns entirely on whether the build relation has a column called
/// `c` — which `build_columns` decides.
fn unqualified_correlation_semi_join(build_columns: &[&str]) -> Result<LogicalPlan> {
    let probe = unqualified_probe()?;
    let build_schema = int32_schema(build_columns);
    let build = table_scan(Some("b"), &build_schema, Some(vec![0]))?.build()?;

    LogicalPlanBuilder::from(probe)
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec!["c"], vec![build_columns[0]]),
            None,
        )?
        .build()
}

/// An unqualified correlated reference is captured by whichever relation in the
/// body exposes its column name, and needs no shared relation to be captured.
///
/// The two sides here are `p` and `b`, which share no relation name — but the
/// probe projects its column to a bare `c` and `b` has a column called `c`, so
/// the body's own `FROM "b"` answers to the reference. Before this was caught,
/// the plan unparsed to
/// `SELECT "p"."c" AS "c", "p"."d" AS "d" FROM "p" WHERE EXISTS (SELECT 1 FROM "b" WHERE ("c" = "c"))`,
/// where both halves bind to `b.c`: the same inner tautology as the self-join,
/// reached without either side naming the other.
///
/// So the scope has to carry the column names the emitted `FROM` exposes and
/// not only the relations it introduces — a qualifier is simply not what an
/// unqualified reference collides with.
#[test]
fn test_unparse_left_semi_join_refuses_unqualified_correlation() -> Result<()> {
    let plan = unqualified_correlation_semi_join(&["c", "d"])?;

    assert_captured_correlation_refused(
        &plan,
        "an unqualified correlation the build side exposes must be refused",
    );
    Ok(())
}

/// The other direction: an unqualified reference to a name the body does not
/// expose binds outward, so it keeps its pushdown.
///
/// Identical to the test above except that `b`'s columns are `e` and `f`. The
/// correlated `c` matches nothing the subquery's `FROM` answers to, so it
/// resolves against the outer query and the SQL is emitted.
///
/// The name has to be absent from the *relation*, not merely unprojected: `b`
/// is emitted bare, so `FROM "b"` exposes every column it has whatever the plan
/// projects — which is why the build side here is a different relation rather
/// than the same one projected differently.
#[test]
fn test_unparse_left_semi_join_keeps_unqualified_reference_the_body_lacks() -> Result<()>
{
    let plan = unqualified_correlation_semi_join(&["e", "f"])?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "p"."c" AS "c", "p"."d" AS "d" FROM "p" WHERE EXISTS (SELECT 1 FROM "b" WHERE ("c" = "b"."e"))"#
    );
    Ok(())
}

/// An unqualified reference in the join's filter that only the build side can
/// mean is a build-side reference, binds inside on purpose, and keeps its
/// pushdown.
///
/// `join.filter` carries no split by side, but it can only reference the join's
/// own two inputs — so a name just one of them exposes is attributable after
/// all. Here `e` belongs to `b` alone, and `("e" > 0)` inside the body is meant
/// for the body's own relation. Testing filter names against the build side
/// outright, rather than against the names both sides answer to, refuses this.
///
/// The qualifier arm is restricted the same way and for the same reason; this
/// is that restriction for names.
#[test]
fn test_unparse_left_semi_join_keeps_build_only_unqualified_filter_name() -> Result<()> {
    let probe = unqualified_probe()?;
    let build_schema = int32_schema(&["e", "f"]);
    // Aliased so the build side's output field is unqualified, which is what
    // leaves the filter's reference to it unqualified too.
    let build = table_scan(Some("b"), &build_schema, Some(vec![0]))?
        .project(vec![col("b.e").alias("e")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("e").gt(lit(0))],
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "p"."c" AS "c", "p"."d" AS "d" FROM "p" WHERE EXISTS (SELECT 1 FROM "b" WHERE ("e" > 0))"#
    );
    Ok(())
}

/// A build relation exposes every column it has, not the projected ones, so an
/// unqualified correlation collides with a name the plan never selects.
///
/// `b` is scanned for `d` alone, but it is emitted bare as `FROM "b"`, and a
/// bare relation answers to all of its columns. Reading the exposed names off
/// the build side's *output* schema reports only `d`, so the correlated `c`
/// reads as unclaimed; the SQL says otherwise. Un-guarded this emits
/// `... EXISTS (SELECT 1 FROM "b" WHERE ("c" = "b"."d"))`, where `"c"` binds to
/// `b.c` and the correlation is gone.
///
/// This is the unqualified counterpart of
/// [`test_unparse_left_semi_join_refuses_capture_by_unprojected_build_relation`],
/// and it is why the scan's own schema is collected as well as the plan's.
#[test]
fn test_unparse_left_semi_join_refuses_unqualified_capture_by_unprojected_column()
-> Result<()> {
    let schema = exists_fetch_schema();
    let probe = unqualified_probe()?;
    let build = table_scan(Some("b"), &schema, Some(vec![1]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec!["c"], vec!["b.d"]),
            None,
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a build column the plan does not project must still be seen to capture",
    );
    Ok(())
}

/// The mirror case: a derived table the unparser invents exposes a name that
/// belongs to no relation in the plan at all.
///
/// `b`'s columns are `x` and `y`; the build side renames `x` to `c` and stacks
/// enough operators that the emitter wraps it, so the body reads
/// `FROM (SELECT "b"."x" AS "c" FROM "b") AS "derived_projection"` — and that
/// derived table answers to `c`. Un-guarded the whole predicate is
/// `("c" = "c")`, both halves binding to `derived_projection.c`: the inner
/// tautology again, so a semi join keeps every probe row.
///
/// No walk over the plan's relations can find that name — it is not a column of
/// `b` — which is why the exposed names start from the build plan's own output
/// schema. A derived table exposes exactly that, whatever it was renamed from.
#[test]
fn test_unparse_left_semi_join_refuses_unqualified_capture_by_renamed_column()
-> Result<()> {
    let probe = unqualified_probe()?;
    let build_schema = int32_schema(&["x", "y"]);
    let build = table_scan(Some("b"), &build_schema, Some(vec![0]))?
        .project(vec![col("b.x").alias("c")])?
        .project(vec![col("c")])?
        .distinct()?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec!["c"], vec!["c"]),
            None,
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a name a derived table renames into the body must be seen to capture",
    );
    Ok(())
}
/// A quoted single-part table relation, the shape every mock below writes.
fn quoted_table(name: &str) -> TableRelationBuilder {
    let mut builder = TableRelationBuilder::default();
    builder.name(ObjectName::from(vec![Ident::with_quote('"', name)]));
    builder
}

/// An extension unparser that writes a table relation of its own choosing into
/// the emitted `FROM`, and optionally cross-joins a second one.
///
/// Both are ordinary uses of what [`UserDefinedLogicalNodeUnparser`] hands out —
/// the `RelationBuilder` for the first, the `SelectBuilder` for the second — and
/// together they are the whole latitude that makes an extension's emitted scope
/// unreadable from the plan: `emitted_scope` walks the inputs, which say nothing
/// about either name.
///
/// `joined` is the axis the tests below differ on, which is why it is a field
/// rather than a second implementation: an enclosing `SubqueryAlias` aliases
/// `relation` alone, so only the joined relation keeps its own name under one.
struct MockRelationWritingUnparser {
    relation: &'static str,
    joined: Option<&'static str>,
}

impl UserDefinedLogicalNodeUnparser for MockRelationWritingUnparser {
    fn unparse(
        &self,
        node: &dyn UserDefinedLogicalNode,
        _unparser: &Unparser,
        _query: &mut Option<&mut QueryBuilder>,
        select: &mut Option<&mut SelectBuilder>,
        relation: &mut Option<&mut RelationBuilder>,
    ) -> Result<UnparseWithinStatementResult> {
        if node
            .as_any()
            .downcast_ref::<MockUserDefinedLogicalPlan>()
            .is_none()
        {
            return Ok(UnparseWithinStatementResult::Unmodified);
        }
        if let Some(rel) = relation {
            rel.table(quoted_table(self.relation));
        }

        // A join rather than a second `push_from`: the emitter treats the FROM
        // list as a stack it pops from and pushes back, so an extra entry makes
        // it pop the wrong one and fail loudly instead. A join is the shape that
        // emits.
        if let Some(joined) = self.joined {
            let cross = sqlparser::ast::Join {
                relation: quoted_table(joined)
                    .build()
                    .map_err(|e| DataFusionError::External(Box::new(e)))?,
                global: false,
                join_operator: sqlparser::ast::JoinOperator::CrossJoin(
                    sqlparser::ast::JoinConstraint::None,
                ),
            };
            if let Some(sel) = select
                && let Some(mut from) = sel.pop_from()
            {
                from.push_join(cross);
                sel.push_from(from);
            }
        }
        Ok(UnparseWithinStatementResult::Modified)
    }
}

/// An extension node whose inputs expose `columns` unqualified, so a join key
/// built from one of them is an unqualified reference into the emitted body.
fn unqualified_extension(columns: &[&str]) -> Result<LogicalPlan> {
    let input = LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(DFSchema::try_from(int32_schema(columns))?),
    });
    Ok(LogicalPlan::Extension(Extension {
        node: Arc::new(MockUserDefinedLogicalPlan { input }),
    }))
}

/// An [`Unparser`] whose extension nodes emit `relation`, plus `joined` if given.
fn extension_unparser(
    relation: &'static str,
    joined: Option<&'static str>,
) -> Unparser<'static> {
    Unparser::new(&UnparserPostgreSqlDialect {}).with_extension_unparsers(vec![Arc::new(
        MockRelationWritingUnparser { relation, joined },
    )])
}

/// `LeftSemi Join` correlating the probe `t` against `build` on `t.c`, with the
/// build half of the pair keyed by `build_key`.
fn extension_capture_semi_join(
    build: LogicalPlan,
    build_key: &str,
) -> Result<LogicalPlan> {
    let probe = table_scan(Some("t"), &exists_fetch_schema(), Some(vec![0, 1]))?
        .project(vec![col("t.d")])?
        .build()?;
    LogicalPlanBuilder::from(probe)
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec!["t.c"], vec![build_key]),
            None,
        )?
        .build()
}

/// An extension node decides its own emitted `FROM`, so the relation it
/// introduces cannot be read from the plan — and the correlation has to be
/// refused rather than cleared against a scope nobody looked at.
///
/// The probe is `t`; the build side is an extension whose *inputs* name no
/// relation at all and whose unparser writes `FROM "t"`. Every part of the walk
/// is misled at once: it finds no qualifier to compare `t.c` with, and the one
/// name it would have needed is not in the plan to be found. Before this was
/// caught, the plan unparsed to
/// `SELECT "t"."d" FROM "t" WHERE EXISTS (SELECT 1 FROM "t" WHERE ("t"."c" = "c"))`,
/// where the outer `"t"."c"` binds to the extension's own `t` and the build half
/// `"c"` binds to the same row: the inner tautology again, so the semi join
/// keeps every probe row.
///
/// Refusing costs the pushdown for every extension on a correlated side,
/// including the ones that would have been correct. Narrowing it needs the
/// extension unparser to report the scope it will emit, which the trait has no
/// way to say.
#[test]
fn test_unparse_left_semi_join_refuses_correlation_captured_by_extension_relation()
-> Result<()> {
    let plan = extension_capture_semi_join(unqualified_extension(&["c"])?, "c")?;

    assert_captured_correlation_refused_by(
        &extension_unparser("t", None),
        &plan,
        "a relation an extension emits must be refused, not cleared unseen",
    );
    Ok(())
}

/// A `SubqueryAlias` over an extension does not make the extension readable, so
/// the alias cannot be taken as the whole of what the body's `FROM` answers to.
///
/// The walk stops at a `SubqueryAlias` on purpose — an alias replaces the name
/// it is given to, so the relations below it are not addressable through it.
/// That reasoning holds for relations the walk can see, and an extension is
/// exactly the one it cannot: the alias reaches the single relation the
/// `RelationBuilder` holds, while the same unparser is handed the
/// `SelectBuilder` and can join a second relation onto the same `FROM`.
///
/// Here the extension writes `safe` for the alias to take and cross-joins `t`,
/// which is also the probe. Before this was caught, the plan unparsed to
/// `SELECT "t"."d" FROM "t" WHERE EXISTS (SELECT 1 FROM "safe" AS "a" CROSS JOIN "t" WHERE ("t"."c" = "a"."k"))`,
/// where `"t"."c"` binds to the joined-in `t` rather than the outer one: the
/// correlation is gone, the `EXISTS` is uncorrelated, and the semi join keeps
/// every probe row whenever that cross join has a row at all.
///
/// This costs the pushdown for an aliased extension that only ever writes its
/// own relation, which would have been correct — the guard runs before any of
/// the body is built, so there is no emitted `FROM` to tell the two apart.
#[test]
fn test_unparse_left_semi_join_refuses_capture_by_an_aliased_extensions_join()
-> Result<()> {
    let build = subquery_alias(unqualified_extension(&["k"])?, "a")?;
    let plan = extension_capture_semi_join(build, "a.k")?;

    assert_captured_correlation_refused_by(
        &extension_unparser("safe", Some("t")),
        &plan,
        "an alias over an extension must not be taken as the whole emitted FROM",
    );
    Ok(())
}

/// The same for a probe side: an outer reference passes through the probe's own
/// `FROM` on its way out, so a probe whose emitted relation cannot be read
/// captures it just as a build side would.
///
/// The reference here names `x`, which neither side's plan holds, so nothing the
/// walk *can* read would refuse it — only the extension's unreadable `FROM "x"`
/// does. Asking the probe scope at all needs a `join.filter`, which is where an
/// [`Expr::OuterReferenceColumn`] reaches past the join.
///
/// [`Expr::OuterReferenceColumn`]: datafusion_expr::Expr::OuterReferenceColumn
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_captured_by_extension_probe()
-> Result<()> {
    let schema = exists_fetch_schema();
    let probe = LogicalPlanBuilder::from(unqualified_extension(&["c", "d"])?)
        .project(vec![col("c"), col("d")])?
        .build()?;
    let build = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![out_ref_col(DataType::Int32, "x.c").gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused_by(
        &extension_unparser("x", None),
        &plan,
        "an outer reference passing through an unreadable probe FROM must be refused",
    );
    Ok(())
}

/// The same rename with nothing stacked on it is folded away, and then the name
/// is exposed nowhere at all — so both halves of the correlation escape outward.
///
/// `b` holds `x` and `y`; the build side renames `x` to `c`, and with no operator
/// above it the emitter folds that projection into the `SELECT 1`. The body is
/// `FROM "b"`, which answers to `x` and `y` and to no `c` whatever. Un-guarded
/// the predicate is `("c" = "c")` with *both* halves binding to the outer
/// `"p"."c"`: the build half was meant to be `b.x`, so the correlation is gone,
/// `EXISTS` asks only whether `b` has a row, and the semi join keeps every probe
/// row.
///
/// The derived-table case above does not cover this one. There the emitted body
/// really does expose the renamed name, and a check that collected the output
/// names only when the emitter wraps the body would still refuse it — while
/// emitting the tautology here. Both arms are why those names are collected
/// whether or not the body is wrapped.
#[test]
fn test_unparse_left_semi_join_refuses_unqualified_capture_by_folded_rename() -> Result<()>
{
    let probe = unqualified_probe()?;
    let build_schema = int32_schema(&["x", "y"]);
    let build = table_scan(Some("b"), &build_schema, Some(vec![0]))?
        .project(vec![col("b.x").alias("c")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec!["c"], vec!["c"]),
            None,
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a rename the emitter folds away must still be seen to capture",
    );
    Ok(())
}

/// An outer reference only the build side answers to is captured, though the
/// probe knows nothing about it.
///
/// A `join.filter` is asked against both scopes because an `Expr::Column` in one
/// can only mean one of the join's own inputs, so a qualifier a single input owns
/// is attributable. An `Expr::OuterReferenceColumn` is not: it reaches past this
/// join to an enclosing query, and nothing about the probe can make it local.
/// Here the probe is `p` and the build is `b`, which share nothing — so asking
/// the probe as well answered "not captured" and emitted
/// `SELECT "p"."d" FROM "p" WHERE EXISTS (SELECT 1 FROM "b" WHERE ("b"."c" > 0))`,
/// where `"b"."c"` binds to the body's own `b`. The reference to the enclosing
/// query is gone, `EXISTS` asks only whether `b` has a positive row, and the semi
/// join keeps every probe row or none.
///
/// [`test_unparse_left_semi_join_refuses_shadowed_outer_reference`] covers the
/// case where both sides answer to the qualifier, which the two-scope test
/// already caught; this is the half it could not.
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_only_the_build_answers_to()
-> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("p"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("p.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![out_ref_col(DataType::Int32, "b.c").gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "an outer reference the build side alone answers to must be seen to capture",
    );
    Ok(())
}

/// The probe's own scope can shadow an outer reference just as the build's can.
///
/// An `OuterReferenceColumn` reaches past this join to an enclosing query, so on
/// its way out it passes through *both* emitted scopes: the `EXISTS` body's
/// `FROM`, and then the enclosing `SELECT`'s. Checking only the build side left
/// the second one open — here the probe is `b`, the build is `c`, and
/// `SELECT "b"."d" FROM "b" WHERE EXISTS (SELECT 1 FROM "c" WHERE ("b"."c" > 0))`
/// was emitted, where `"b"."c"` resolves at the probe's `b` and never reaches the
/// `b` the reference was written against.
///
/// This is the other half of
/// [`test_unparse_left_semi_join_refuses_outer_reference_only_the_build_answers_to`]:
/// neither scope excuses the other, so either one answering is a capture.
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_only_the_probe_answers_to()
-> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("b"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("b.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![out_ref_col(DataType::Int32, "b.c").gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "an outer reference the probe side alone answers to must be seen to capture",
    );
    Ok(())
}

/// A relation whose name folds onto an alias the unparser invents is captured by
/// that alias.
///
/// The build side is wrapped, so the body reads `FROM (...) AS derived_projection`
/// — a name that appears nowhere in the plan, which is why it is recognised by
/// spelling rather than found by the scope walk. Recognising it as written let a
/// probe relation named `DERIVED_PROJECTION` through, and a dialect that emits
/// both unquoted binds them together:
/// `... EXISTS (SELECT 1 FROM (SELECT b.c AS c FROM b) AS derived_projection WHERE (DERIVED_PROJECTION.c > 0))`,
/// where the correlated reference resolves at the invented derived table.
///
/// The invented-alias test therefore has to key its comparison the same way the
/// scope's own qualifiers are keyed; comparing one in emitted form and the other
/// as written is what left the gap.
#[test]
fn test_unparse_left_semi_join_refuses_capture_by_case_folded_invented_alias()
-> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some(r#""DERIVED_PROJECTION""#), &schema, Some(vec![0, 1]))?
        .build()?;
    let build = table_scan(Some("b"), &schema, Some(vec![0]))?
        .project(vec![col("b.c").alias("c")])?
        .project(vec![col("c")])?
        .distinct()?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col(r#""DERIVED_PROJECTION".d"#)])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col(r#""DERIVED_PROJECTION".c"#).gt(lit(0))],
        )?
        .build()?;

    let dialect = CustomDialectBuilder::new()
        .with_requires_derived_table_alias(true)
        .build();
    assert_captured_correlation_refused_by(
        &Unparser::new(&dialect),
        &plan,
        "a relation folding onto an alias the unparser invents must be seen to capture",
    );
    Ok(())
}

/// Two relation names this dialect emits unquoted are one identifier by the time
/// they bind, however the plan spells them.
///
/// The probe is `T` and the build is `t`. A dialect with no identifier quoting
/// writes both bare, and an engine reading the statement case-folds an unquoted
/// identifier — so the body's `FROM t` answers to the outer `T` as well.
/// Comparing the qualifiers as written emitted
/// `SELECT T.d FROM T WHERE EXISTS (SELECT 1 FROM t WHERE (T.c > 0))`, whose
/// `T.c` binds inside: the correlation is gone and the semi join keeps every
/// probe row.
/// Builds `LeftSemi Join: "T".c > 0` where the probe is `T` and the build is `t`
/// — two relations that differ only in case, which is the axis the pair of tests
/// around it varies against the dialect.
fn case_distinct_relations_semi_join() -> Result<LogicalPlan> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some(r#""T""#), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t"), &schema, Some(vec![0]))?.build()?;
    LogicalPlanBuilder::from(probe)
        .project(vec![col(r#""T".d"#)])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col(r#""T".c"#).gt(lit(0))],
        )?
        .build()
}

#[test]
fn test_unparse_left_semi_join_refuses_capture_by_case_folded_unquoted_relation()
-> Result<()> {
    let plan = case_distinct_relations_semi_join()?;

    let dialect = CustomDialectBuilder::new().build();
    assert_captured_correlation_refused_by(
        &Unparser::new(&dialect),
        &plan,
        "two relations this dialect emits unquoted must be seen to collide",
    );
    Ok(())
}

/// The same two relations are refused on a quoting dialect too, and that is a
/// deliberate over-refusal rather than the same finding twice.
///
/// On PostgreSQL `"T"` and `"t"` really are distinct, the body's `FROM "t"` does
/// not answer to `"T"`, and
/// `SELECT "T"."d" FROM "T" WHERE EXISTS (SELECT 1 FROM "t" WHERE ("T"."c" > 0))`
/// binds exactly as written — so refusing costs a pushdown that did not need to
/// be spent.
///
/// It is spent because quoting does not say how the engine compares what was
/// written: DuckDB matches identifiers case-insensitively even quoted, and
/// BigQuery does so for column names while always emitting backticks. Keying on
/// the quote style would therefore keep this pushdown and go on emitting the
/// capture on those dialects, which is the trade the wrong way round. Asking the
/// dialect properly is spiceai/spiceai#13474; until then the fold is
/// unconditional, and this test is what records the price.
#[test]
fn test_unparse_left_semi_join_refuses_case_distinct_quoted_relations() -> Result<()> {
    let plan = case_distinct_relations_semi_join()?;

    assert_captured_correlation_refused_by(
        &Unparser::new(&UnparserPostgreSqlDialect {}),
        &plan,
        "the fold is unconditional, so a quoting dialect is refused as well",
    );
    Ok(())
}

/// A column name the dialect rewrites is compared as it is written, not as the
/// plan holds it.
///
/// `col_to_sql` passes every column name through `Dialect::col_alias_overrides`,
/// and BigQuery rewrites `min(a)` — not a legal identifier there — to
/// `min_40a_41`. The build relation `b` really has a column of that name, so the
/// emitted unqualified reference binds inside the body. Comparing the plan's
/// `min(a)` against the exposed `min_40a_41` reported no collision and emitted
/// ``SELECT ... FROM `p` WHERE EXISTS (SELECT 1 FROM `b` WHERE (`min_40a_41` = `b`.`y`))``,
/// where the correlation is lost and the semi join keeps every probe row.
#[test]
fn test_unparse_left_semi_join_refuses_capture_by_dialect_rewritten_column_name()
-> Result<()> {
    let probe = table_scan(Some("p"), &int32_schema(&["min(a)", "d"]), Some(vec![0, 1]))?
        .project(vec![
            col(r#"p."min(a)""#).alias("min(a)"),
            col("p.d").alias("d"),
        ])?
        .build()?;
    let build = table_scan(
        Some("b"),
        &int32_schema(&["min_40a_41", "y"]),
        Some(vec![0, 1]),
    )?
    .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec!["min(a)"], vec!["b.y"]),
            None,
        )?
        .build()?;

    assert_captured_correlation_refused_by(
        &Unparser::new(&BigQueryDialect {}),
        &plan,
        "a column name the dialect rewrites must be compared in its rewritten form",
    );
    Ok(())
}

/// The same rewrite reaches the body's exposed names, not just the reference.
///
/// Here the build side renames a column to `min(a)` and stacks enough operators
/// that the emitter wraps it, so the derived table carries that column under the
/// name the dialect writes — `min_40a_41`, the same form the probe's reference
/// takes. Comparing the reference only against the columns' *plan* names misses
/// it and emits
/// ``... EXISTS (SELECT 1 FROM (SELECT `b`.`x` AS `min_40a_41` FROM `b`) WHERE (`min_40a_41` = `min_40a_41`))``,
/// both halves binding to the derived table: the inner tautology again.
///
/// This is why each exposed column is tested under both names — its own, which a
/// relation emitted bare answers to, and the rewritten one a derived table
/// carries it under. Which of the two the body will be is not known where the
/// comparison happens.
#[test]
fn test_unparse_left_semi_join_refuses_rewritten_capture_by_derived_table_column()
-> Result<()> {
    let probe = table_scan(Some("p"), &int32_schema(&["min(a)", "d"]), Some(vec![0, 1]))?
        .project(vec![
            col(r#"p."min(a)""#).alias("min(a)"),
            col("p.d").alias("d"),
        ])?
        .build()?;
    let build = table_scan(Some("b"), &int32_schema(&["x", "y"]), Some(vec![0]))?
        .project(vec![col("b.x").alias("min(a)")])?
        .project(vec![col(r#""min(a)""#)])?
        .distinct()?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec!["min(a)"], vec!["min(a)"]),
            None,
        )?
        .build()?;

    assert_captured_correlation_refused_by(
        &Unparser::new(&BigQueryDialect {}),
        &plan,
        "a derived table carrying a column under its rewritten name must be seen to capture",
    );
    Ok(())
}

/// A relation the build side renames is not in the emitted scope under its own
/// name, so a correlation naming it is not captured and must keep its pushdown.
///
/// The build side scans `t` — the probe's own relation — but emits it as
/// `FROM "t" AS "derived"`. An alias *replaces* the name it is given to, so `"t"`
/// is not addressable inside the subquery and `"t"."c" > 0` binds outward,
/// exactly as intended.
///
/// This is why the scope walk stops at a `SubqueryAlias` rather than descending:
/// collecting the renamed `t` would read this as a collision and refuse working
/// SQL.
#[test]
fn test_unparse_left_semi_join_keeps_relation_enclosed_by_build_side_alias() -> Result<()>
{
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t"), &schema, Some(vec![0]))?
        .alias("derived")?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t.c").gt(lit(0))],
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t"."d" FROM "t" WHERE EXISTS (SELECT 1 FROM "t" AS "derived" WHERE ("t"."c" > 0))"#
    );
    Ok(())
}

/// A build side aliased to the probe's own name captures through the alias.
///
/// The enclosed relation is `t2`, which shares nothing with the probe — what
/// collides is the alias the derived table is given. `EXISTS (SELECT 1 FROM
/// (...) AS "t" WHERE ...)` puts `"t"` in the inner scope, so a correlated
/// reference qualified by `t` binds there.
///
/// This is the half of the scope the walk itself supplies: reaching a
/// `SubqueryAlias`, it records that alias as a qualifier and stops there rather
/// than descending to the relation the alias replaces.
#[test]
fn test_unparse_left_semi_join_refuses_capture_by_build_side_alias() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t2"), &schema, Some(vec![0]))?
        .alias("t")?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t.c").gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a build side aliased to the probe's name must be seen to capture",
    );
    Ok(())
}

/// A build side that projects away every column still names its relation in the
/// emitted `FROM`, so it still captures.
///
/// `TableScan t` with `projection=[]` has no qualified output field at all, so
/// reading the scope off the output schema reports it as sharing nothing. The SQL
/// says otherwise: `FROM "t"` is emitted, and a probe-only filter `"t"."c" > 0`
/// binds to that inner `t`. The `EXISTS` then asks whether *any* inner row is
/// positive rather than testing each probe row — one answer for the whole join,
/// so a semi join keeps every probe row or none.
///
/// Before the scope was read from the relations the `FROM` introduces, this
/// unparsed to
/// `SELECT "t"."d" FROM "t" WHERE EXISTS (SELECT 1 FROM "t" WHERE ("t"."c" > 0))`.
#[test]
fn test_unparse_left_semi_join_refuses_capture_by_unprojected_build_relation()
-> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t"), &schema, Some(vec![]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t.c").gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a build relation with no projected columns must still be seen to capture",
    );
    Ok(())
}

/// A dialect that spells columns in full keeps those two relations apart, so
/// there is no capture and the pushdown must survive.
///
/// This is the other half of the finding above: keying the refusal on the bare
/// table name unconditionally refuses this plan, whose SQL binds correctly —
/// `public.t.c` names the outer relation and nothing shadows it. The refusal has
/// to ask the dialect how the qualifier will be spelled, which is why it goes
/// through `emitted_qualifier` rather than reading the `TableReference`.
///
/// The bound is absent deliberately: `exists_scope_name` is consulted only when
/// one is present, so nothing else in this file would refuse this shape, and a
/// guard keyed on the bare name would be the only thing standing between a
/// working pushdown and a query failure.
#[test]
fn test_unparse_left_semi_join_keeps_cross_schema_on_full_column_dialect() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("public.t"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("other.t"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("public.t.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("public.t.c").eq(col("other.t.c"))],
        )?
        .build()?;

    let dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .build();
    assert_snapshot!(
        Unparser::new(&dialect).plan_to_sql(&plan)?,
        @"SELECT public.t.d FROM public.t WHERE EXISTS (SELECT 1 FROM other.t WHERE (public.t.c = other.t.c))"
    );
    Ok(())
}

/// `exists_scope_name`'s probe-qualified arm still has a shape that reaches it,
/// and this pins that it does.
///
/// The correlation is carried entirely by a filter naming only probe relations,
/// and the two sides share no qualifier — so the capture guard returns without
/// refusing, and the bound then demands a scope name that has no build-side
/// relation to take. Without this, that arm has no coverage: the test that used
/// to reach it now stops at the capture guard instead, which is a refusal moving
/// rather than a shape disappearing.
#[test]
fn test_unparse_left_semi_join_refuses_probe_only_filter_with_bound() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan_with_filter_and_fetch(
        Some("t2"),
        &schema,
        Some(vec![0]),
        vec![],
        Some(5),
    )?
    .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t1.c").gt(col("t1.d"))],
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let err = unparser
        .plan_to_sql(&plan)
        .expect_err("a bound with no build-side qualifier to scope must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a row bound on an EXISTS-style join's build side is not supported when the correlation's only qualifier is one the probe side also answers to"
    );
    Ok(())
}

/// Two relations in different schemas that share a table name collide in the
/// emitted SQL even though their `TableReference`s differ.
///
/// On a dialect that does not spell columns in full, a qualified column renders
/// as its relation's last component, so both `public.t.c` and `other.t.c` emit as
/// `"t"."c"` — and inside `FROM "other"."t"` both bind to the inner relation, which
/// is the same tautology as the bare self-join. Comparing the references whole
/// would read these as disjoint and let it through; before this was caught, the
/// plan unparsed to
/// `SELECT "d" FROM "public"."t" WHERE EXISTS (SELECT 1 FROM "other"."t" WHERE ("t"."c" = "t"."c"))`.
#[test]
fn test_unparse_left_semi_join_refuses_cross_schema_name_collision() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("public.t"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("other.t"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("public.t.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("public.t.c").eq(col("other.t.c"))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "relations sharing an emitted name must be refused",
    );
    Ok(())
}

/// A build-side join key naming the shared relation is not a capture, and must
/// keep its pushdown.
///
/// The probe is `t1 INNER JOIN t` and the build side is `t`, so the two share the
/// name `t`, but the key is `(t1.c, t.c)`: only `t1.c` is correlated, and the
/// build half `t.c` is meant to bind to the subquery's own `t` — which is exactly
/// what it does. Refusing here would cost the pushdown on correct SQL, and
/// testing both halves of each pair rather than the correlated one does refuse
/// it, which is what this pins.
#[test]
fn test_unparse_left_semi_join_keeps_build_side_key_on_shared_relation() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?
        .join_on(
            table_scan(Some("t"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("t1.d").eq(col("t.c"))],
        )?
        .build()?;
    let build = table_scan(Some("t"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.d"), col("t.c")])?
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec!["t1.c"], vec!["t.c"]),
            None,
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t1"."d", "t"."c" FROM "t1" INNER JOIN "t" ON ("t1"."d" = "t"."c") WHERE EXISTS (SELECT 1 FROM "t" WHERE ("t1"."c" = "t"."c"))"#
    );
    Ok(())
}

/// The mirror of the capture refusals: a build-half key that only the build
/// side's projection bound, which `SELECT 1` erases.
///
/// The build side outputs `p.c` — `b.x` aliased under the probe's qualifier — so
/// the plan is valid and the key pair is `(p.c, p.c)`. Emitted, the body would be
/// `SELECT 1 FROM "b" WHERE ("p"."c" = "p"."c")`: neither half names `b`, both
/// bind to the outer `p`, and a semi join keeps every probe row with a non-null
/// `c` whenever `b` has a row at all, an anti join none. Before this was caught
/// the plan unparsed to exactly that.
#[test]
fn test_unparse_exists_join_refuses_build_key_bound_only_by_the_build_projection()
-> Result<()> {
    use datafusion_expr::JoinType::{LeftAnti, LeftMark, LeftSemi, RightSemi};
    let probe =
        table_scan(Some("p"), &int32_schema(&["c", "d"]), Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("b"), &int32_schema(&["x"]), Some(vec![0]))?
        .project(vec![col("b.x").alias_qualified(Some("p"), "c")])?
        .build()?;
    let refused = |plan: &LogicalPlan, what: &str| {
        let Err(error) = plan_to_sql(plan) else {
            panic!("{what} must be refused");
        };
        assert_contains!(
            error.to_string(),
            "names an output only the build side's projection binds"
        );
    };
    for join_type in [LeftSemi, LeftAnti, LeftMark] {
        let plan = LogicalPlanBuilder::from(probe.clone())
            .join(build.clone(), join_type, (vec!["p.c"], vec!["p.c"]), None)?
            .build()?;
        refused(&plan, &format!("{join_type:?}"));
    }

    // Swapped inputs: the build side is the left input.
    let plan = LogicalPlanBuilder::from(build.clone())
        .join(probe.clone(), RightSemi, (vec!["p.c"], vec!["p.c"]), None)?
        .build()?;
    refused(&plan, "RightSemi");

    // A row bound on the build side names the body's scope after the key's
    // qualifier — `p` — which then captures the probe half as well.
    let bounded = LogicalPlanBuilder::from(build.clone())
        .limit(0, Some(1))?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe.clone())
        .join(bounded, LeftSemi, (vec!["p.c"], vec!["p.c"]), None)?
        .build()?;
    refused(&plan, "a bounded build side");

    // A renamed output qualified with the build's own relation: `b.c` names a
    // column `b` does not have, so it binds nowhere once the projection is gone.
    let renamed = table_scan(Some("b"), &int32_schema(&["x"]), Some(vec![0]))?
        .project(vec![col("b.x").alias_qualified(Some("b"), "c")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe.clone())
        .join(renamed, LeftSemi, (vec!["p.c"], vec!["b.c"]), None)?
        .build()?;
    refused(&plan, "a rename under the build relation's own qualifier");

    // A named scope preserves the projection output read by the correlation.
    let aliased = table_scan(Some("b"), &int32_schema(&["x"]), Some(vec![0]))?
        .project(vec![col("b.x").alias("c")])?
        .alias("s")?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe.clone())
        .join(aliased, LeftSemi, (vec!["p.c"], vec!["s.c"]), None)?
        .build()?;
    let sql = plan_to_sql(&plan)?.to_string();
    assert_contains!(sql, "AS s WHERE (p.c = s.c)");

    // An alias over an inline join renames its primary relation only —
    // `FROM b AS a CROSS JOIN t` — so a column of the relation beside it,
    // which the alias's schema requalifies as `a.c` all the same, is not one
    // `a` answers to.
    let over_join = table_scan(Some("b"), &int32_schema(&["k"]), Some(vec![0]))?
        .cross_join(
            table_scan(Some("t"), &int32_schema(&["c"]), Some(vec![0]))?.build()?,
        )?
        .alias("a")?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join(over_join, LeftSemi, (vec!["p.c"], vec!["a.c"]), None)?
        .build()?;
    refused(
        &plan,
        "a column beside the relation an inline alias renames",
    );

    Ok(())
}

/// The keys the guard above must keep: a build half naming a column its relation
/// has binds inside whatever the projection did, and one naming a column of the
/// scan an alias is pushed down onto binds through the alias.
#[test]
fn test_unparse_exists_join_keeps_build_key_the_body_answers_to() -> Result<()> {
    use datafusion_expr::JoinType::LeftSemi;
    let probe =
        table_scan(Some("p"), &int32_schema(&["c", "d"]), Some(vec![0, 1]))?.build()?;

    let projected = table_scan(Some("b"), &int32_schema(&["x"]), Some(vec![0]))?
        .project(vec![col("b.x")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe.clone())
        .join(projected, LeftSemi, (vec!["p.c"], vec!["b.x"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT p.c, p.d FROM p WHERE EXISTS (SELECT 1 FROM b WHERE (p.c = b.x))"
    );

    let aliased = table_scan(Some("b"), &int32_schema(&["x"]), Some(vec![0]))?
        .filter(col("b.x").gt(lit(0)))?
        .alias("s")?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe.clone())
        .join(aliased, LeftSemi, (vec!["p.c"], vec!["s.x"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT p.c, p.d FROM p WHERE EXISTS (SELECT 1 FROM b AS s WHERE (s.x > 0) AND (p.c = s.x))"
    );

    // An alias over a bare scan is not pushed down: the projection becomes the
    // derived table's own, so the rename it makes is what `s` answers to.
    let unpushed = table_scan(Some("b"), &int32_schema(&["x"]), None)?
        .project(vec![col("b.x").alias("c")])?
        .alias("s")?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe.clone())
        .join(unpushed, LeftSemi, (vec!["p.c"], vec!["s.c"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT p.c, p.d FROM p WHERE EXISTS (SELECT 1 FROM (SELECT b.x AS c FROM b) AS s WHERE (p.c = s.c))"
    );

    // An alias over an inline join renames its primary relation, whose own
    // column the key names.
    let over_join = table_scan(Some("b"), &int32_schema(&["k"]), Some(vec![0]))?
        .cross_join(
            table_scan(Some("t"), &int32_schema(&["c"]), Some(vec![0]))?.build()?,
        )?
        .alias("a")?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe.clone())
        .join(over_join, LeftSemi, (vec!["p.c"], vec!["a.k"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT p.c, p.d FROM p WHERE EXISTS (SELECT 1 FROM b AS a CROSS JOIN t WHERE (p.c = a.k))"
    );

    // A projection on the primary side of that join is emitted as a derived
    // table the alias then renames, so the rename it makes is what `a` answers
    // to.
    let over_projected_join =
        table_scan(Some("b"), &int32_schema(&["x"]), Some(vec![0]))?
            .project(vec![col("b.x").alias("c")])?
            .cross_join(
                table_scan(Some("t"), &int32_schema(&["y"]), Some(vec![0]))?.build()?,
            )?
            .alias("a")?
            .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join(
            over_projected_join,
            LeftSemi,
            (vec!["p.c"], vec!["a.c"]),
            None,
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT p.c, p.d FROM p WHERE EXISTS (SELECT 1 FROM (SELECT b.x AS c FROM b) AS a CROSS JOIN t WHERE (p.c = a.c))"
    );

    Ok(())
}

/// The same capture through `join.on` rather than `join.filter`.
///
/// A shared-qualifier equality cannot be attributed to two sides, so
/// [`LogicalPlanBuilder::join_on`] puts it in the filter and the other refusals
/// here reach it there. Naming the join keys directly puts the identical
/// predicate in `on` instead, which is a plan the unparser can be handed even
/// though the higher-level builder will not produce it — and the emitted SQL,
/// and so the capture, is the same either way.
#[test]
fn test_unparse_left_semi_join_refuses_shadowed_correlation_in_join_keys() -> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("t"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t.d")])?
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec!["t.c"], vec!["t.c"]),
            None,
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a shadowed correlation in the join keys must be refused too",
    );
    Ok(())
}

/// Sharing a qualifier is not on its own a reason to refuse. Both sides here
/// answer to `t`, but the correlated half of the `on` pair names `t1`, which the
/// build side does not answer to, so nothing is captured and the plan unparses.
///
/// This is the boundary the refusal is drawn on: the correlated reference's own
/// qualifier, not an overlap between the two sides' relations. Refusing on
/// overlap alone would cost the pushdown on federated self-joins that unparse
/// correctly today — the same trade
/// [`test_unparse_left_semi_join_without_fetch_keeps_multi_relation_correlation`]
/// guards from the other direction.
#[test]
fn test_unparse_left_semi_join_keeps_overlapping_but_unreferenced_qualifier() -> Result<()>
{
    let plan = overlapping_but_unreferenced_qualifier_semi_join()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t1"."d", "t"."c" FROM "t1" INNER JOIN "t" ON ("t1"."c" = "t"."c") WHERE EXISTS (SELECT 1 FROM "t" INNER JOIN "t3" ON ("t"."c" = "t3"."c") WHERE ("t1"."c" = "t3"."c"))"#
    );
    Ok(())
}

/// An unbounded build side keeps the flat body: nothing decides which rows
/// survive, so the correlation can stay in the body's own `WHERE` and the extra
/// scope would be noise. Pins that the fix costs nothing when it is not needed.
#[test]
fn test_unparse_left_semi_join_without_fetch_stays_flat() -> Result<()> {
    let plan =
        exists_join_with_build_side_fetch(datafusion_expr::JoinType::LeftSemi, None)?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "t1"."d" FROM "t1" WHERE EXISTS (SELECT 1 FROM "t2" WHERE ("t1"."c" = "t2"."c"))"#
    );
    Ok(())
}

#[test]
fn test_unparse_left_mark_join() -> Result<()> {
    // select t1.d from t1 where t1.d < 0 OR exists (select 1 from t2 where t1.c = t2.c)
    let schema = Schema::new(vec![
        Field::new("c", DataType::Int32, false),
        Field::new("d", DataType::Int32, false),
    ]);
    // Filter: __correlated_sq_1.mark OR t1.d < Int32(0)
    //   Projection: t1.d
    //     LeftMark Join:  Filter: t1.c = __correlated_sq_1.c
    //       TableScan: t1 projection=[c, d]
    //       SubqueryAlias: __correlated_sq_1
    //         TableScan: t2 projection=[c]
    let table_scan1 = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let table_scan2 = table_scan(Some("t2"), &schema, Some(vec![0]))?.build()?;
    let subquery = subquery_alias(table_scan2, "__correlated_sq_1")?;
    let plan = LogicalPlanBuilder::from(table_scan1)
        .join_on(
            subquery,
            datafusion_expr::JoinType::LeftMark,
            vec![col("t1.c").eq(col("__correlated_sq_1.c"))],
        )?
        .project(vec![col("t1.d")])?
        .filter(col("mark").or(col("t1.d").lt(lit(0))))?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "t1"."d" FROM "t1" WHERE (EXISTS (SELECT 1 FROM "t2" AS "__correlated_sq_1" WHERE ("t1"."c" = "__correlated_sq_1"."c")) OR ("t1"."d" < 0))"#
    );
    Ok(())
}

#[test]
fn test_unparse_right_semi_join() -> Result<()> {
    // select t2.c, t2.d from t1 right semi join t2 on t1.c = t2.c where t2.c <= 1
    let schema = Schema::new(vec![
        Field::new("c", DataType::Int32, false),
        Field::new("d", DataType::Int32, false),
    ]);
    // Filter: t2.c <= Int64(1)
    //   RightSemi Join: t1.c = t2.c
    //     TableScan: t1 projection=[c, d]
    //     Projection: t2.c, t2.d
    //       TableScan: t2 projection=[c, d]
    let left = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let right_table_scan = table_scan(Some("t2"), &schema, Some(vec![0, 1]))?.build()?;
    let right = LogicalPlanBuilder::from(right_table_scan)
        .project(vec![col("c"), col("d")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(left)
        .join(
            right,
            datafusion_expr::JoinType::RightSemi,
            (
                vec![Column::from_qualified_name("t1.c")],
                vec![Column::from_qualified_name("t2.c")],
            ),
            None,
        )?
        .filter(col("t2.c").lt_eq(lit(1i64)))?
        .build()?;
    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "t2"."c", "t2"."d" FROM "t2" WHERE ("t2"."c" <= 1) AND EXISTS (SELECT 1 FROM "t1" WHERE ("t1"."c" = "t2"."c"))"#
    );
    Ok(())
}

#[test]
fn test_unparse_right_anti_join() -> Result<()> {
    // select t2.c, t2.d from t1 right anti join t2 on t1.c = t2.c where t2.c <= 1
    let schema = Schema::new(vec![
        Field::new("c", DataType::Int32, false),
        Field::new("d", DataType::Int32, false),
    ]);
    // Filter: t2.c <= Int64(1)
    //   RightAnti Join: t1.c = t2.c
    //     TableScan: t1 projection=[c, d]
    //     Projection: t2.c, t2.d
    //       TableScan: t2 projection=[c, d]
    let left = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?;
    let right_table_scan = table_scan(Some("t2"), &schema, Some(vec![0, 1]))?.build()?;
    let right = LogicalPlanBuilder::from(right_table_scan)
        .project(vec![col("c"), col("d")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(left)
        .join(
            right,
            datafusion_expr::JoinType::RightAnti,
            (
                vec![Column::from_qualified_name("t1.c")],
                vec![Column::from_qualified_name("t2.c")],
            ),
            None,
        )?
        .filter(col("t2.c").lt_eq(lit(1i64)))?
        .build()?;
    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "t2"."c", "t2"."d" FROM "t2" WHERE ("t2"."c" <= 1) AND NOT EXISTS (SELECT 1 FROM "t1" WHERE ("t1"."c" = "t2"."c"))"#
    );
    Ok(())
}

#[test]
fn test_unparse_cross_join_with_table_scan_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    // Cross Join:
    //   SubqueryAlias: t1
    //     TableScan: test projection=[v]
    //   SubqueryAlias: t2
    //     TableScan: test projection=[v]
    let table_scan1 = table_scan(Some("test"), &schema, Some(vec![1]))?.build()?;
    let table_scan2 = table_scan(Some("test"), &schema, Some(vec![1]))?.build()?;
    let plan = LogicalPlanBuilder::from(subquery_alias(table_scan1, "t1")?)
        .cross_join(subquery_alias(table_scan2, "t2")?)?
        .build()?;
    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "t1"."v", "t2"."v" FROM "test" AS "t1" CROSS JOIN "test" AS "t2""#
    );
    Ok(())
}

#[test]
fn test_unparse_inner_join_with_table_scan_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    // Inner Join:
    //   SubqueryAlias: t1
    //     TableScan: test projection=[v]
    //   SubqueryAlias: t2
    //     TableScan: test projection=[v]
    let table_scan1 = table_scan(Some("test"), &schema, Some(vec![1]))?.build()?;
    let table_scan2 = table_scan(Some("test"), &schema, Some(vec![1]))?.build()?;
    let plan = LogicalPlanBuilder::from(subquery_alias(table_scan1, "t1")?)
        .join_on(
            subquery_alias(table_scan2, "t2")?,
            datafusion_expr::JoinType::Inner,
            vec![col("t1.v").eq(col("t2.v"))],
        )?
        .build()?;
    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "t1"."v", "t2"."v" FROM "test" AS "t1" INNER JOIN "test" AS "t2" ON ("t1"."v" = "t2"."v")"#
    );
    Ok(())
}

#[test]
fn test_unparse_asof_join() -> Result<()> {
    let trades_schema = Schema::new(vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("trade_id", DataType::Int32, false),
    ]);
    let prices_schema = Schema::new(vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("price", DataType::Int32, false),
    ]);
    let trades = table_scan(Some("trades"), &trades_schema, None)?
        .alias("t")?
        .build()?;
    let prices = table_scan(Some("prices"), &prices_schema, None)?
        .alias("p")?
        .build()?;
    let plan = LogicalPlanBuilder::from(trades)
        .asof_join_on(
            prices,
            Some(col("t.symbol").eq(col("p.symbol"))),
            col("t.ts").gt_eq(col("p.ts")),
        )?
        .project(vec![col("t.trade_id"), col("p.price")])?
        .build()?;

    assert_snapshot!(plan_to_sql(&plan)?, @r#"SELECT t.trade_id, p.price FROM trades AS t ASOF JOIN prices AS p MATCH_CONDITION ((t.ts >= p.ts)) ON t.symbol = p.symbol"#);
    Ok(())
}

/// Build the three base table scans (`left_table`, `mid_table`, `right_table`)
/// shared by the nested passthrough-projection join unparsing tests.
fn nested_passthrough_join_tables() -> Result<(LogicalPlan, LogicalPlan, LogicalPlan)> {
    let left_schema = Schema::new(vec![
        Field::new("left_id", DataType::Int32, false),
        Field::new("mid_id", DataType::Int32, false),
    ]);
    let mid_schema = Schema::new(vec![
        Field::new("mid_id", DataType::Int32, false),
        Field::new("right_id", DataType::Int32, false),
    ]);
    let right_schema = Schema::new(vec![
        Field::new("right_id", DataType::Int32, false),
        Field::new("value", DataType::Int32, false),
    ]);

    let left = table_scan(Some("left_table"), &left_schema, None)?.build()?;
    let mid = table_scan(Some("mid_table"), &mid_schema, None)?.build()?;
    let right = table_scan(Some("right_table"), &right_schema, None)?.build()?;
    Ok((left, mid, right))
}

#[test]
fn test_unparse_projected_join_unwraps_right_nested_passthrough_projection() -> Result<()>
{
    let (left, mid, right) = nested_passthrough_join_tables()?;

    let nested_right = LogicalPlanBuilder::from(mid)
        .join(
            right,
            datafusion_expr::JoinType::Inner,
            (vec!["mid_table.right_id"], vec!["right_table.right_id"]),
            None,
        )?
        .project(vec![
            col("mid_table.mid_id"),
            col("mid_table.right_id"),
            col("right_table.value"),
        ])?
        .build()?;

    let plan = LogicalPlanBuilder::from(left)
        .join(
            nested_right,
            datafusion_expr::JoinType::Inner,
            (vec!["left_table.mid_id"], vec!["mid_table.mid_id"]),
            None,
        )?
        .project(vec![
            col("left_table.left_id"),
            col("mid_table.mid_id"),
            col("right_table.value"),
        ])?
        .build()?;

    let sql = plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT left_table.left_id, mid_table.mid_id, right_table."value" FROM left_table INNER JOIN (mid_table INNER JOIN right_table ON mid_table.right_id = right_table.right_id) ON left_table.mid_id = mid_table.mid_id"#
    );

    Ok(())
}

#[test]
fn test_unparse_projected_join_unwraps_left_nested_passthrough_projection() -> Result<()>
{
    let (left, mid, right) = nested_passthrough_join_tables()?;

    // Left join input is a qualified passthrough `Projection(Join)`, and the
    // outer join condition (`mid_table.right_id`) references an alias from
    // inside it. The unparser must not wrap this in a derived table that would
    // hide `mid_table.right_id` from the outer condition.
    let nested_left = LogicalPlanBuilder::from(left)
        .join(
            mid,
            datafusion_expr::JoinType::Inner,
            (vec!["left_table.mid_id"], vec!["mid_table.mid_id"]),
            None,
        )?
        .project(vec![
            col("left_table.left_id"),
            col("mid_table.mid_id"),
            col("mid_table.right_id"),
        ])?
        .build()?;

    let plan = LogicalPlanBuilder::from(nested_left)
        .join(
            right,
            datafusion_expr::JoinType::Inner,
            (vec!["mid_table.right_id"], vec!["right_table.right_id"]),
            None,
        )?
        .project(vec![
            col("left_table.left_id"),
            col("mid_table.mid_id"),
            col("right_table.value"),
        ])?
        .build()?;

    let sql = plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT left_table.left_id, mid_table.mid_id, right_table."value" FROM left_table INNER JOIN mid_table ON left_table.mid_id = mid_table.mid_id INNER JOIN right_table ON mid_table.right_id = right_table.right_id"#
    );

    Ok(())
}

#[test]
fn test_unparse_nested_asof_join_inputs() -> Result<()> {
    let (left, mid, right) = nested_passthrough_join_tables()?;
    let nested_left = LogicalPlanBuilder::from(left)
        .asof_join_on(
            mid,
            Some(col("left_table.mid_id").eq(col("mid_table.mid_id"))),
            col("left_table.left_id").gt_eq(col("mid_table.mid_id")),
        )?
        .project(vec![
            col("left_table.left_id"),
            col("mid_table.mid_id"),
            col("mid_table.right_id"),
        ])?
        .build()?;
    let plan = LogicalPlanBuilder::from(nested_left)
        .asof_join_on(
            right,
            Some(col("mid_table.right_id").eq(col("right_table.right_id"))),
            col("mid_table.right_id").gt_eq(col("right_table.right_id")),
        )?
        .project(vec![
            col("left_table.left_id"),
            col("mid_table.mid_id"),
            col("right_table.value"),
        ])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @r#"SELECT left_table.left_id, mid_table.mid_id, right_table."value" FROM left_table ASOF JOIN mid_table MATCH_CONDITION ((left_table.left_id >= mid_table.mid_id)) ON left_table.mid_id = mid_table.mid_id ASOF JOIN right_table MATCH_CONDITION ((mid_table.right_id >= right_table.right_id)) ON mid_table.right_id = right_table.right_id"#);

    let (left, mid, right) = nested_passthrough_join_tables()?;
    let nested_right = LogicalPlanBuilder::from(mid)
        .asof_join_on(
            right,
            Some(col("mid_table.right_id").eq(col("right_table.right_id"))),
            col("mid_table.right_id").gt_eq(col("right_table.right_id")),
        )?
        .project(vec![
            col("mid_table.mid_id"),
            col("mid_table.right_id"),
            col("right_table.value"),
        ])?
        .build()?;
    let plan = LogicalPlanBuilder::from(left)
        .asof_join_on(
            nested_right,
            Some(col("left_table.mid_id").eq(col("mid_table.mid_id"))),
            col("left_table.left_id").gt_eq(col("mid_table.mid_id")),
        )?
        .project(vec![
            col("left_table.left_id"),
            col("mid_table.mid_id"),
            col("right_table.value"),
        ])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @r#"SELECT left_table.left_id, mid_table.mid_id, right_table."value" FROM left_table ASOF JOIN (mid_table ASOF JOIN right_table MATCH_CONDITION ((mid_table.right_id >= right_table.right_id)) ON mid_table.right_id = right_table.right_id) MATCH_CONDITION ((left_table.left_id >= mid_table.mid_id)) ON left_table.mid_id = mid_table.mid_id"#);

    Ok(())
}

#[test]
fn test_unparse_left_semi_join_with_table_scan_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    // LeftSemi Join:
    //   SubqueryAlias: t1
    //     TableScan: test projection=[v]
    //   SubqueryAlias: t2
    //     TableScan: test projection=[v]
    let table_scan1 = table_scan(Some("test"), &schema, Some(vec![1]))?.build()?;
    let table_scan2 = table_scan(Some("test"), &schema, Some(vec![1]))?.build()?;
    let plan = LogicalPlanBuilder::from(subquery_alias(table_scan1, "t1")?)
        .join_on(
            subquery_alias(table_scan2, "t2")?,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t1.v").eq(col("t2.v"))],
        )?
        .build()?;
    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "t1"."v" FROM "test" AS "t1" WHERE EXISTS (SELECT 1 FROM "test" AS "t2" WHERE ("t1"."v" = "t2"."v"))"#
    );
    Ok(())
}

#[test]
fn test_unparse_window() -> Result<()> {
    // SubqueryAlias: t
    // Projection: t.k, t.v, rank() PARTITION BY [t.k] ORDER BY [t.v ASC NULLS LAST] RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW AS r
    //     Filter: rank() PARTITION BY [t.k] ORDER BY [t.v ASC NULLS LAST] RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW = UInt64(1)
    //     WindowAggr: windowExpr=[[rank() PARTITION BY [t.k] ORDER BY [t.v ASC NULLS LAST] RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW]]
    //         TableScan: t projection=[k, v]

    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(rank_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![col("k")],
            order_by: vec![col("v").sort(true, true)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }));
    let table = table_scan(Some("test"), &schema, Some(vec![0, 1]))?.build()?;
    let plan = LogicalPlanBuilder::window_plan(table, vec![window_expr.clone()])?;

    let name = plan.schema().fields().last().unwrap().name().clone();
    let plan = LogicalPlanBuilder::from(plan)
        .filter(col(name.clone()).eq(lit(1i64)))?
        .project(vec![col("k"), col("v"), col(name)])?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "test"."k", "test"."v", "rank() PARTITION BY [test.k] ORDER BY [test.v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING" FROM (SELECT "test"."k" AS "k", "test"."v" AS "v", rank() OVER (PARTITION BY "test"."k" ORDER BY "test"."v" ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS "rank() PARTITION BY [test.k] ORDER BY [test.v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING" FROM "test") AS "test" WHERE ("rank() PARTITION BY [test.k] ORDER BY [test.v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING" = 1)"#
    );

    let unparser = Unparser::new(&UnparserMySqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT `test`.`k`, `test`.`v`, `rank() PARTITION BY [test.k] ORDER BY [test.v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` FROM (SELECT `test`.`k` AS `k`, `test`.`v` AS `v`, rank() OVER (PARTITION BY `test`.`k` ORDER BY `test`.`v` ASC ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS `rank() PARTITION BY [test.k] ORDER BY [test.v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` FROM `test`) AS `test` WHERE (`rank() PARTITION BY [test.k] ORDER BY [test.v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` = 1)"
    );

    let unparser = Unparser::new(&SqliteDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT `test`.`k`, `test`.`v`, `rank() PARTITION BY [test.k] ORDER BY [test.v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` FROM (SELECT `test`.`k` AS `k`, `test`.`v` AS `v`, rank() OVER (PARTITION BY `test`.`k` ORDER BY `test`.`v` ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS `rank() PARTITION BY [test.k] ORDER BY [test.v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` FROM `test`) AS `test` WHERE (`rank() PARTITION BY [test.k] ORDER BY [test.v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` = 1)"
    );

    let unparser = Unparser::new(&DefaultDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT test.k, test.v, rank() OVER (PARTITION BY test.k ORDER BY test.v ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM test QUALIFY (rank() OVER (PARTITION BY test.k ORDER BY test.v ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) = 1)"
    );

    // without table qualifier
    let table = table_scan(Some("test"), &schema, Some(vec![0, 1]))?.build()?;
    let table = LogicalPlanBuilder::from(table)
        .project(vec![col("k").alias("k"), col("v").alias("v")])?
        .build()?;
    let plan = LogicalPlanBuilder::window_plan(table, vec![window_expr])?;

    let name = plan.schema().fields().last().unwrap().name().clone();
    let plan = LogicalPlanBuilder::from(plan)
        .filter(col(name.clone()).eq(lit(1i64)))?
        .project(vec![col("k"), col("v"), col(name)])?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT "k", "v", "rank() PARTITION BY [k] ORDER BY [v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING" FROM (SELECT "k" AS "k", "v" AS "v", rank() OVER (PARTITION BY "k" ORDER BY "v" ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS "rank() PARTITION BY [k] ORDER BY [v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING" FROM (SELECT "test"."k" AS "k", "test"."v" AS "v" FROM "test") AS "derived_projection") AS "__qualify_subquery" WHERE ("rank() PARTITION BY [k] ORDER BY [v ASC NULLS FIRST] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING" = 1)"#
    );

    Ok(())
}

#[test]
fn test_unparse_window_over_aggregate_without_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("time", DataType::Int64, false),
        Field::new("value", DataType::Float64, true),
    ]);
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("time").sort(true, true)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_idx");
    let plan = table_scan(Some("gas"), &schema, None)?
        .aggregate(vec![col("time")], vec![sum(col("value")).alias("sum_n")])?
        .window(vec![window_expr])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT gas."time", sum(gas."value") AS sum_n, row_number() OVER (ORDER BY gas."time" ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS row_idx FROM gas GROUP BY gas."time""#
    );

    Ok(())
}

#[test]
fn test_unparse_filter_on_window_over_aggregate_without_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("time", DataType::Int64, false),
        Field::new("value", DataType::Float64, true),
    ]);
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("time").sort(true, true)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_idx");
    let plan = table_scan(Some("gas"), &schema, None)?
        .aggregate(vec![col("time")], vec![sum(col("value")).alias("sum_n")])?
        .window(vec![window_expr])?
        .filter(col("row_idx").eq(lit(0i64)))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT gas."time", sum(gas."value") AS sum_n, row_number() OVER (ORDER BY gas."time" ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS row_idx FROM gas GROUP BY gas."time" QUALIFY (row_number() OVER (ORDER BY gas."time" ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) = 0)"#
    );

    Ok(())
}

#[test]
fn test_unparse_filter_on_aggregate_output_above_window_without_projection() -> Result<()>
{
    let schema = Schema::new(vec![
        Field::new("time", DataType::Int64, false),
        Field::new("value", DataType::Float64, true),
    ]);
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("time").sort(true, true)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_idx");
    let plan = table_scan(Some("gas"), &schema, None)?
        .aggregate(vec![col("time")], vec![sum(col("value")).alias("sum_n")])?
        .window(vec![window_expr])?
        .filter(col("sum_n").eq(lit(0f64)))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT gas."time", sum(gas."value") AS sum_n, row_number() OVER (ORDER BY gas."time" ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS row_idx FROM gas GROUP BY gas."time" QUALIFY (sum(gas."value") = 0.0)"#
    );

    Ok(())
}

#[test]
fn test_unparse_window_over_table_scan_without_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![col("k")],
            order_by: vec![col("v").sort(true, true)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_idx");
    let plan = table_scan(Some("test"), &schema, None)?
        .window(vec![window_expr])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT *, row_number() OVER (PARTITION BY test.k ORDER BY test.v ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS row_idx FROM test"
    );

    Ok(())
}

#[test]
fn test_unparse_stacked_windows_without_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let row_number_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![col("k")],
            order_by: vec![col("v").sort(true, true)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_idx");
    let rank_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(rank_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("v").sort(false, false)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("rank_idx");
    let plan = table_scan(Some("test"), &schema, None)?
        .window(vec![row_number_expr])?
        .window(vec![rank_expr])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT *, row_number() OVER (PARTITION BY test.k ORDER BY test.v ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS row_idx, rank() OVER (ORDER BY test.v DESC NULLS LAST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS rank_idx FROM test"
    );

    Ok(())
}

#[test]
fn test_unparse_window_over_distinct_without_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("v").sort(true, true)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_idx");
    let plan = table_scan(Some("test"), &schema, None)?
        .distinct()?
        .window(vec![window_expr])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT *, row_number() OVER (ORDER BY derived_window_input.v ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS row_idx FROM (SELECT DISTINCT * FROM test) AS derived_window_input"
    );

    Ok(())
}

#[test]
fn test_unparse_window_over_limit_without_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("v").sort(true, true)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_idx");
    let plan = table_scan(Some("test"), &schema, None)?
        .limit(0, Some(10))?
        .window(vec![window_expr])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT *, row_number() OVER (ORDER BY derived_window_input.v ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS row_idx FROM (SELECT * FROM test LIMIT 10) AS derived_window_input"
    );

    Ok(())
}

#[test]
fn test_unparse_window_over_projection_without_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("v_alias").sort(true, true)],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_idx");
    let plan = table_scan(Some("test"), &schema, None)?
        .project(vec![col("k"), col("v").alias("v_alias")])?
        .window(vec![window_expr])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @"SELECT *, row_number() OVER (ORDER BY derived_window_input.v_alias ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS row_idx FROM (SELECT test.k, test.v AS v_alias FROM test) AS derived_window_input"
    );

    Ok(())
}

#[test]
fn test_unparse_window_over_derived_aggregate_without_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("time", DataType::Int64, false),
        Field::new("value", DataType::Float64, true),
    ]);
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![
                Expr::Column(Column::new(Some(TableReference::bare("agg")), "sum_n"))
                    .sort(true, true),
            ],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("row_idx");
    let plan = table_scan(Some("gas"), &schema, None)?
        .aggregate(vec![col("time")], vec![sum(col("value")).alias("sum_n")])?
        .alias("agg")?
        .window(vec![window_expr])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT *, row_number() OVER (ORDER BY agg.sum_n ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS row_idx FROM (SELECT gas."time", sum(gas."value") AS sum_n FROM gas GROUP BY gas."time") AS agg"#
    );

    Ok(())
}

#[test]
fn test_array_to_sql_postgres() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT [1, 2, 3, 4, 5]",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserPostgreSqlDialect {},
        expected: @"SELECT ARRAY[1, 2, 3, 4, 5]",
    );
    Ok(())
}

#[test]
fn test_like_filter() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT first_name FROM person WHERE first_name LIKE '%John%'"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.first_name FROM person WHERE person.first_name LIKE '%John%'"
    );
}

#[test]
fn test_ilike_filter() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT first_name FROM person WHERE first_name ILIKE '%john%'"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.first_name FROM person WHERE person.first_name ILIKE '%john%'"
    );
}

#[test]
fn test_not_like_filter() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT first_name FROM person WHERE first_name NOT LIKE 'A%'"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.first_name FROM person WHERE person.first_name NOT LIKE 'A%'"
    );
}

#[test]
fn test_not_ilike_filter() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT first_name FROM person WHERE first_name NOT ILIKE 'a%'"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.first_name FROM person WHERE person.first_name NOT ILIKE 'a%'"
    );
}

#[test]
fn test_like_filter_with_escape() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT first_name FROM person WHERE first_name LIKE 'A!_%' ESCAPE '!'"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.first_name FROM person WHERE person.first_name LIKE 'A!_%' ESCAPE '!'"
    );
}

#[test]
fn test_not_like_filter_with_escape() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT first_name FROM person WHERE first_name NOT LIKE 'A!_%' ESCAPE '!'"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.first_name FROM person WHERE person.first_name NOT LIKE 'A!_%' ESCAPE '!'"
    );
}

#[test]
fn test_not_ilike_filter_with_escape() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT first_name FROM person WHERE first_name NOT ILIKE 'A!_%' ESCAPE '!'"#,
    );
    assert_snapshot!(
        statement,
        @"SELECT person.first_name FROM person WHERE person.first_name NOT ILIKE 'A!_%' ESCAPE '!'"
    );
}

#[test]
fn test_struct_expr() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"WITH test AS (SELECT STRUCT(STRUCT('Product Name' as name) as product) AS metadata) SELECT metadata.product FROM test WHERE metadata.product.name  = 'Product Name'"#,
    );
    assert_snapshot!(
        statement,
        @r#"SELECT test."metadata".product FROM (SELECT {product: {"name": 'Product Name'}} AS "metadata") AS test WHERE (test."metadata".product."name" = 'Product Name')"#
    );

    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"WITH test AS (SELECT STRUCT(STRUCT('Product Name' as name) as product) AS metadata) SELECT metadata.product FROM test WHERE metadata['product']['name']  = 'Product Name'"#,
    );
    assert_snapshot!(
        statement,
        @r#"SELECT test."metadata".product FROM (SELECT {product: {"name": 'Product Name'}} AS "metadata") AS test WHERE (test."metadata".product."name" = 'Product Name')"#
    );
}

#[test]
fn test_struct_expr2() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT STRUCT(STRUCT('Product Name' as name) as product)['product']['name']  = 'Product Name';"#,
    );
    assert_snapshot!(
        statement,
        @r#"SELECT ({product: {"name": 'Product Name'}}.product."name" = 'Product Name')"#
    );
}

#[test]
fn test_struct_expr3() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"WITH
                test AS (
                    SELECT
                        STRUCT (
                            STRUCT (
                                STRUCT ('Product Name' as name) as product
                            ) AS metadata
                        ) AS c1
                )
            SELECT
                c1.metadata.product.name
            FROM
                test"#,
    );
    assert_snapshot!(
        statement,
        @r#"SELECT test.c1."metadata".product."name" FROM (SELECT {"metadata": {product: {"name": 'Product Name'}}} AS c1) AS test"#
    );
}

#[test]
fn test_json_access_1() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT j1_string:field FROM j1"#,
    );
    assert_snapshot!(
        statement,
        @r#"SELECT (j1.j1_string : 'field') FROM j1"#
    );
}

#[test]
fn test_json_access_2() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT j1_string:field[0] FROM j1"#,
    );
    assert_snapshot!(
        statement,
        @r#"SELECT (j1.j1_string : 'field[0]') FROM j1"#
    );
}

#[test]
fn test_json_access_3() {
    let statement = generate_round_trip_statement(
        GenericDialect {},
        r#"SELECT j1_string:field.inner1['inner2'] FROM j1"#,
    );
    assert_snapshot!(
        statement,
        @r#"SELECT (j1.j1_string : 'field.inner1[''inner2'']') FROM j1"#
    );
}

/// Roundtrip test for a subquery aggregate with column aliases.
/// Ensures that `subquery_alias_inner_query_and_columns` unwrapping
/// a Projection -> Aggregate still triggers the derived-subquery path.
#[test]
fn roundtrip_subquery_aggregate_with_column_alias() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM (SELECT max(j1_id) FROM j1) AS c(id)",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT c.id FROM (SELECT max(j1.j1_id) FROM j1) AS c (id)",
    );
    Ok(())
}

/// Roundtrip: aggregate over a subquery projection with limit.
#[test]
fn roundtrip_aggregate_over_subquery() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: r#"SELECT __agg_0 AS "min(j1_id)", __agg_1 AS "max(j1_id)" FROM (SELECT min(j1_rename) AS __agg_0, max(j1_rename) AS __agg_1 FROM (SELECT j1_id AS j1_rename FROM j1) AS bla LIMIT 20)"#,
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @r#"SELECT derived_limit.__agg_0 AS "min(j1_id)", derived_limit.__agg_1 AS "max(j1_id)" FROM (SELECT min(bla.j1_rename) AS __agg_0, max(bla.j1_rename) AS __agg_1 FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla) AS derived_limit LIMIT 20"#,
    );
    Ok(())
}

/// Projection → Limit → Aggregate (aliases inlined into Aggregate, no
/// intermediate Projection). Verifies the Limit is folded into the outer
/// SELECT rather than creating a spurious derived subquery.
#[test]
fn test_unparse_aggregate_over_subquery_no_inner_proj() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![
                max(col("bla.j1_rename")).alias("__agg_0"),
                max(col("bla.j1_rename")).alias("__agg_1"),
            ],
        )?
        .limit(0, Some(20))?
        .project(vec![
            col("__agg_0").alias("max1(j1_id)"),
            col("__agg_1").alias("max2(j1_id)"),
        ])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT max(bla.j1_rename) AS "max1(j1_id)", max(bla.j1_rename) AS "max2(j1_id)" FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla LIMIT 20"#);
    Ok(())
}

/// Projection → Aggregate (aliases inlined, no rename in outer Projection).
/// Verifies the aggregate aliases are preserved as output column names.
#[test]
fn test_unparse_aggregate_no_outer_rename() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![
                max(col("bla.j1_rename")).alias("__agg_0"),
                max(col("bla.j1_rename")).alias("__agg_1"),
            ],
        )?
        .project(vec![col("__agg_0"), col("__agg_1")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT max(bla.j1_rename) AS __agg_0, max(bla.j1_rename) AS __agg_1 FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla");
    Ok(())
}

/// Projection → Sort → Aggregate (aliases inlined into Aggregate).
/// Verifies the Sort is folded into the outer SELECT rather than creating
/// a spurious derived subquery.
#[test]
fn test_unparse_aggregate_with_sort_no_inner_proj() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![max(col("bla.j1_rename")).alias("__agg_0")],
        )?
        .sort(vec![col("__agg_0").sort(true, true)])?
        .project(vec![col("__agg_0").alias("max1(j1_id)")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT max(bla.j1_rename) AS "max1(j1_id)" FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla ORDER BY max(bla.j1_rename) ASC NULLS FIRST"#);
    Ok(())
}

/// Projection → Limit → Sort → Aggregate (aliases inlined into Aggregate).
/// The Projection claims the Aggregate through the stacked Limit/Sort;
/// both clauses should fold into the outer SELECT instead of wrapping
/// the Sort in a derived subquery.
#[test]
fn test_unparse_aggregate_with_limit_sort_no_inner_proj() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![max(col("bla.j1_rename")).alias("__agg_0")],
        )?
        .sort(vec![col("__agg_0").sort(true, true)])?
        .limit(0, Some(5))?
        .project(vec![col("__agg_0").alias("max1(j1_id)")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT max(bla.j1_rename) AS "max1(j1_id)" FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla ORDER BY max(bla.j1_rename) ASC NULLS FIRST LIMIT 5"#);
    Ok(())
}

/// Projection → Sort → Limit → Aggregate (aliases inlined into Aggregate).
/// The Sort sits above the Limit — the logical plan applies Limit first
/// and Sort second, which a single `ORDER BY … LIMIT` SELECT cannot
/// express (SQL applies the sort first). The outer Sort folds into the
/// outer SELECT using passthrough column references, while the Limit
/// (and the Aggregate it sits over) goes into a derived subquery.
#[test]
fn test_unparse_aggregate_with_sort_over_limit_no_inner_proj() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![max(col("bla.j1_rename")).alias("__agg_0")],
        )?
        .limit(0, Some(5))?
        .sort(vec![col("__agg_0").sort(true, true)])?
        .project(vec![col("__agg_0").alias("max1(j1_id)")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT __agg_0 AS "max1(j1_id)" FROM (SELECT max(bla.j1_rename) AS __agg_0 FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla LIMIT 5) ORDER BY __agg_0 ASC NULLS FIRST"#);
    Ok(())
}

/// Projection → Limit(10) → Limit(5) → Aggregate. Two stacked Limits
/// merge via `combine_limit` (matching the optimizer's `PushDownLimit`):
/// outer fetch=10, inner fetch=5 → effective fetch=5.
#[test]
fn test_unparse_aggregate_with_repeated_limits_combines() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![max(col("bla.j1_rename")).alias("__agg_0")],
        )?
        .limit(0, Some(10))?
        .limit(0, Some(5))?
        .project(vec![col("__agg_0").alias("max1(j1_id)")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT max(bla.j1_rename) AS "max1(j1_id)" FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla LIMIT 5"#);
    Ok(())
}

/// Projection → Limit(skip=2, fetch=10) → Limit(skip=3, fetch=20)
/// → Aggregate. Two stacked Limits merge via `combine_limit`: combined
/// skip = 3+2=5, combined fetch = min(10, 20-2) = 10.
#[test]
fn test_unparse_aggregate_with_repeated_limits_combines_offset() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![max(col("bla.j1_rename")).alias("__agg_0")],
        )?
        .limit(3, Some(20))?
        .limit(2, Some(10))?
        .project(vec![col("__agg_0").alias("max1(j1_id)")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT max(bla.j1_rename) AS "max1(j1_id)" FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla LIMIT 10 OFFSET 5"#);
    Ok(())
}

/// Limit(skip=2, fetch=3) → Limit(fetch=5) → Sort → scan: the outer limit
/// keeps rows 3 to 5 of the sorted rows. Writing the inner limit's
/// `LIMIT 5` over the outer `LIMIT 3` would keep rows 3 to 7.
#[test]
fn test_unparse_limit_offset_over_limit() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
        .sort(vec![col("j1.j1_id").sort(true, false)])?
        .limit(0, Some(5))?
        .limit(2, Some(3))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id FROM j1 ORDER BY j1.j1_id ASC NULLS LAST LIMIT 3 OFFSET 2");
    Ok(())
}

/// Limit(skip=2, fetch=3) → Sort(fetch=5) → scan, the shape the optimizer
/// gives `ORDER BY … LIMIT 3 OFFSET 2`: rows 3 to 5 of the sorted rows.
#[test]
fn test_unparse_limit_offset_over_sort_with_fetch() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
        .sort_with_limit(vec![col("j1.j1_id").sort(true, false)], Some(5))?
        .limit(2, Some(3))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id FROM j1 ORDER BY j1.j1_id ASC NULLS LAST LIMIT 3 OFFSET 2");
    Ok(())
}

/// Limit(skip=4, fetch=3) → Limit(fetch=5): the inner limit leaves one row
/// past the outer offset, so the combined limit is that one row.
#[test]
fn test_unparse_limit_offset_past_inner_limit() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
        .sort(vec![col("j1.j1_id").sort(true, false)])?
        .limit(0, Some(5))?
        .limit(4, Some(3))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id FROM j1 ORDER BY j1.j1_id ASC NULLS LAST LIMIT 1 OFFSET 4");
    Ok(())
}

/// Limit(fetch=2) → Sort(DESC) → Limit(fetch=5) → Sort(ASC) → scan: the inner
/// limit keeps the five smallest rows and the outer one the two largest of
/// those. One `LIMIT` cannot state both, so the inner limit and its sort become
/// a derived table rather than one limit replacing the other.
#[test]
fn test_unparse_limit_over_sort_over_limit_is_not_merged() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
        .sort(vec![col("j1.j1_id").sort(true, false)])?
        .limit(0, Some(5))?
        .sort(vec![col("j1.j1_id").sort(false, false)])?
        .limit(0, Some(2))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id FROM (SELECT j1.j1_id FROM j1 ORDER BY j1.j1_id ASC NULLS LAST LIMIT 5) AS j1 ORDER BY j1.j1_id DESC NULLS LAST LIMIT 2");
    Ok(())
}

/// Projection → Join → [Projection(j1.j1_id) → Filter → scan j1, scan j2]: the
/// shape the optimizer gives a join whose input drops a column only its
/// filter reads. The join input is unparsed as the scan, so the join's `ON`
/// can still name `j1`; as a derived table it would hide that name.
#[test]
fn test_unparse_join_input_passthrough_projection_over_filtered_scan() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();
    let j2_schema = context
        .get_table_source(TableReference::bare("j2"))?
        .schema();

    let left = table_scan(Some("j1"), &j1_schema, None)?
        .filter(col("j1.j1_id").gt(lit(10)))?
        .project(vec![col("j1.j1_id")])?
        .build()?;
    let right = table_scan(Some("j2"), &j2_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(left)
        .join(
            right,
            datafusion_expr::JoinType::Inner,
            (vec!["j1.j1_id"], vec!["j2.j2_id"]),
            None,
        )?
        .project(vec![col("j1.j1_id"), col("j2.j2_string")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id, j2.j2_string FROM j1 INNER JOIN j2 ON j1.j1_id = j2.j2_id WHERE (j1.j1_id > 10)");
    Ok(())
}

/// Projection → Window → Projection → Window → scan: the inner projection
/// becomes a derived table, and the outer query reads its window column by
/// the name the plan gives it, so the derived table must expose that name.
#[test]
fn test_unparse_derived_projection_names_its_window_column() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let row_number = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("j1.j1_id").sort(true, false)],
            window_frame: WindowFrame::new(Some(false)),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }));
    let row_number_name = row_number.schema_name().to_string();
    let total = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        params: WindowFunctionParams {
            args: vec![col("j1.j1_id")],
            partition_by: vec![],
            order_by: vec![],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }));
    let total_name = total.schema_name().to_string();

    let plan = table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
        .window(vec![row_number])?
        .project(vec![
            col("j1.j1_id"),
            Expr::Column(Column::new_unqualified(&row_number_name)),
        ])?
        .window(vec![total])?
        .project(vec![
            col("j1.j1_id"),
            (Expr::Column(Column::new_unqualified(&row_number_name))
                + Expr::Column(Column::new_unqualified(&total_name)))
            .alias("x"),
        ])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT j1.j1_id, ("row_number() ORDER BY [j1.j1_id ASC NULLS LAST] RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW" + sum(j1.j1_id) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)) AS x FROM (SELECT j1.j1_id, row_number() OVER (ORDER BY j1.j1_id ASC NULLS LAST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS "row_number() ORDER BY [j1.j1_id ASC NULLS LAST] RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW" FROM j1) AS j1"#);
    Ok(())
}

/// Limit(skip=2, fetch=3) → Projection → Limit(fetch=5) → Sort → Aggregate:
/// the outer limit keeps rows 3 to 5 of the inner limit's five rows. The
/// projection folds the inner limit into its own `SELECT`, which already has
/// the outer `LIMIT`/`OFFSET`, so the two cannot both be written there and
/// the plan is refused.
#[test]
fn test_unparse_limit_over_aggregate_projection_with_limit() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, None)?
        .aggregate(vec![col("j1.j1_id")], vec![] as Vec<Expr>)?
        .sort(vec![col("j1.j1_id").sort(true, false)])?
        .limit(0, Some(5))?
        .project(vec![col("j1.j1_id").alias("x")])?
        .limit(2, Some(3))?
        .build()?;

    let err = Unparser::default().plan_to_sql(&plan).unwrap_err();
    insta::assert_snapshot!(err.to_string(), @"This feature is not implemented: Unparsing a row limit below another row limit or sort in the same query is not supported");
    Ok(())
}

/// Projection → Limit(skip=2, fetch=3) → Limit(fetch=5) → Unnest on a dialect
/// that writes UNNEST as `LATERAL FLATTEN`: rows 3 to 5 of the first five.
/// The UNNEST path writes each limit into the same `SELECT`, so the plan is
/// refused rather than unparsed with one limit replacing the other.
#[test]
fn snowflake_flatten_stacked_limits_between_projection_and_unnest()
-> Result<(), DataFusionError> {
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")?
        .limit(0, Some(5))?
        .limit(2, Some(3))?
        .project(vec![col("__unnest_placeholder(items)").alias("item")])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let err = unparser.plan_to_sql(&plan).unwrap_err();
    insta::assert_snapshot!(err.to_string(), @"This feature is not implemented: Unparsing a row limit below another row limit or sort between a projection and an UNNEST is not supported");
    Ok(())
}

/// Limit(1) → Sort(x DESC) → Projection(j1_id AS x) → Sort(j1_id ASC) →
/// Aggregate: the outer sort decides which row the limit keeps (the largest),
/// so the inner sort, which only reorders the same rows, is not written over it.
#[test]
fn test_unparse_outer_sort_over_aggregate_projection_with_sort() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, None)?
        .aggregate(vec![col("j1.j1_id")], vec![] as Vec<Expr>)?
        .sort(vec![col("j1.j1_id").sort(true, false)])?
        .project(vec![col("j1.j1_id").alias("x")])?
        .sort(vec![col("x").sort(false, false)])?
        .limit(0, Some(1))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id AS x FROM j1 GROUP BY j1.j1_id ORDER BY x DESC NULLS LAST LIMIT 1");
    Ok(())
}

/// Limit(3) → Projection → Limit(no skip, no fetch) → Aggregate: the inner
/// limit bounds nothing, so it does not stop the outer `LIMIT` being written.
#[test]
fn test_unparse_limit_over_aggregate_projection_with_unbounded_limit() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, None)?
        .aggregate(vec![col("j1.j1_id")], vec![] as Vec<Expr>)?
        .limit(0, None)?
        .project(vec![col("j1.j1_id").alias("x")])?
        .limit(0, Some(3))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id AS x FROM j1 GROUP BY j1.j1_id LIMIT 3");
    Ok(())
}

/// UNION ALL of `Limit(1) → j1` and `j2`: the limit bounds only the first
/// input, so it is not written as a `LIMIT` on the whole union.
#[test]
fn test_unparse_union_input_limit_stays_on_its_input() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();
    let j2_schema = context
        .get_table_source(TableReference::bare("j2"))?
        .schema();

    let first = table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
        .limit(0, Some(1))?
        .build()?;
    let second = table_scan(Some("j2"), &j2_schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(first).union(second)?.build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT * FROM (SELECT j1.j1_id FROM j1 LIMIT 1) UNION ALL SELECT j2.j2_id FROM j2");
    Ok(())
}

/// UNION ALL of `j1` and a distinct UNION of `j2` and `j3`: the inner union
/// removes duplicates only among its own inputs, so it keeps its grouping.
#[test]
fn test_unparse_distinct_union_input_of_union_all_keeps_its_grouping() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let scan = |name: &str| -> Result<LogicalPlan> {
        let schema = context
            .get_table_source(TableReference::bare(name))?
            .schema();
        table_scan(Some(name), &schema, Some(vec![0]))?.build()
    };
    let inner = LogicalPlanBuilder::from(scan("j2")?)
        .union_distinct(scan("j3")?)?
        .build()?;
    let plan = LogicalPlanBuilder::from(scan("j1")?)
        .union(inner)?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id FROM j1 UNION ALL SELECT * FROM (SELECT j2.j2_id FROM j2 UNION SELECT j3.j3_id FROM j3)");
    Ok(())
}

/// UNION ALL of a `DISTINCT ON` with its own sort and `j2`: that sort picks
/// which row each key keeps, so the input keeps it.
#[test]
fn test_unparse_union_input_distinct_on_keeps_its_sort() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();
    let j2_schema = context
        .get_table_source(TableReference::bare("j2"))?
        .schema();

    let first = table_scan(Some("j1"), &j1_schema, Some(vec![0, 1]))?
        .distinct_on(
            vec![col("j1.j1_id")],
            vec![col("j1.j1_id"), col("j1.j1_string")],
            Some(vec![
                col("j1.j1_id").sort(true, false),
                col("j1.j1_string").sort(false, false),
            ]),
        )?
        .build()?;
    let second = table_scan(Some("j2"), &j2_schema, Some(vec![0, 1]))?.build()?;
    let plan = LogicalPlanBuilder::from(first).union(second)?.build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT * FROM (SELECT DISTINCT ON (j1.j1_id) j1.j1_id, j1.j1_string FROM j1 ORDER BY j1.j1_id ASC NULLS LAST, j1.j1_string DESC NULLS LAST) UNION ALL SELECT j2.j2_id, j2.j2_string FROM j2");
    Ok(())
}

/// Limit(1) → Sort(v DESC) → DistinctOn(k, sort k ASC): the outer sort picks
/// the row with the largest `v` among the distinct ones, which one `SELECT`
/// whose `ORDER BY` must lead with the `DISTINCT ON` key cannot state.
#[test]
fn test_unparse_sort_over_distinct_on_with_sort_is_refused() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .distinct_on(
            vec![col("t.k")],
            vec![col("t.k"), col("t.v")],
            Some(vec![
                col("t.k").sort(true, false),
                col("t.v").sort(false, false),
            ]),
        )?
        .sort(vec![col("t.v").sort(false, false)])?
        .limit(0, Some(1))?
        .build()?;

    let err = Unparser::default().plan_to_sql(&plan).unwrap_err();
    insta::assert_snapshot!(err.to_string(), @"This feature is not implemented: Unparsing a sort above a DISTINCT ON with its own sort in the same query is not supported");
    Ok(())
}

/// Limit(3) → Sort → Limit(fetch=NULL) → scan: a `NULL` fetch bounds nothing,
/// so the inner limit neither is refused nor replaces the outer `LIMIT 3`.
#[test]
fn test_unparse_null_fetch_limit_under_sort_and_limit() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
        .limit_by_expr(None, Some(lit(datafusion_common::ScalarValue::Int64(None))))?
        .sort(vec![col("j1.j1_id").sort(true, false)])?
        .limit(0, Some(3))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id FROM j1 ORDER BY j1.j1_id ASC NULLS LAST LIMIT 3");
    Ok(())
}

/// Limit(3) → Projection → Limit(skip=0) → Aggregate: `OFFSET 0` skips
/// nothing, so it does not replace the outer limit.
#[test]
fn test_unparse_zero_offset_limit_under_limit() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
        .sort(vec![col("j1.j1_id").sort(true, false)])?
        .limit_by_expr(Some(lit(0_i64)), None)?
        .project(vec![col("j1.j1_id")])?
        .limit(2, Some(3))?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id FROM (SELECT j1.j1_id FROM j1 ORDER BY j1.j1_id ASC NULLS LAST) AS j1 LIMIT 3 OFFSET 2");
    Ok(())
}

/// Sort(DESC) → Limit(fetch=5) → Sort(ASC) → scan: the limit keeps the five
/// smallest rows, which the outer sort then reverses. `ORDER BY … LIMIT 5` in
/// one `SELECT` would keep the five largest, so the limit and the sort under it
/// become a derived table under the scan's own name, which the outer `ORDER BY`
/// still reads.
#[test]
fn test_unparse_sort_over_limit_is_derived() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let plan = table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
        .sort(vec![col("j1.j1_id").sort(true, false)])?
        .limit(0, Some(5))?
        .sort(vec![col("j1.j1_id").sort(false, false)])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?;
    insta::assert_snapshot!(sql, @"SELECT j1.j1_id FROM (SELECT j1.j1_id FROM j1 ORDER BY j1.j1_id ASC NULLS LAST LIMIT 5) AS j1 ORDER BY j1.j1_id DESC NULLS LAST");
    Ok(())
}

/// Projection → Limit(1) → Sort(DESC) → Sort(ASC) → Unnest on a dialect that
/// writes UNNEST as `LATERAL FLATTEN`: the outer sort decides the order, so the
/// limit keeps the largest value.
#[test]
fn snowflake_flatten_outer_sort_over_inner_sort() -> Result<(), DataFusionError> {
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")?
        .sort(vec![col("__unnest_placeholder(items)").sort(true, false)])?
        .sort(vec![col("__unnest_placeholder(items)").sort(false, false)])?
        .limit(0, Some(1))?
        .project(vec![col("__unnest_placeholder(items)").alias("item")])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let sql = unparser.plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT "_unnest_1"."VALUE" AS "item" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1" ORDER BY "_unnest_1"."VALUE" DESC NULLS LAST LIMIT 1"#);
    Ok(())
}

/// Projection → Sort → Limit(no skip, no fetch) → Unnest: the limit bounds
/// nothing, so the sort above it is still written.
#[test]
fn snowflake_flatten_sort_over_unbounded_limit() -> Result<(), DataFusionError> {
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")?
        .limit(0, None)?
        .sort(vec![col("__unnest_placeholder(items)").sort(true, false)])?
        .project(vec![col("__unnest_placeholder(items)").alias("item")])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let sql = unparser.plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT "_unnest_1"."VALUE" AS "item" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1" ORDER BY "_unnest_1"."VALUE" ASC NULLS LAST"#);
    Ok(())
}

/// Projection → Sort(DESC) → Sort(ASC) → Aggregate. Two stacked Sorts
/// fold into a single ORDER BY using the outermost (top) Sort's order;
/// the inner Sort is reordered by the outer one and is therefore
/// redundant.
#[test]
fn test_unparse_aggregate_with_repeated_sorts_keeps_outermost() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![max(col("bla.j1_rename")).alias("__agg_0")],
        )?
        .sort(vec![col("__agg_0").sort(false, false)])?
        .sort(vec![col("__agg_0").sort(true, true)])?
        .project(vec![col("__agg_0").alias("max1(j1_id)")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT max(bla.j1_rename) AS "max1(j1_id)" FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla ORDER BY max(bla.j1_rename) ASC NULLS FIRST"#);
    Ok(())
}

/// Projection → Sort(ASC) → Limit(10) → Sort(DESC) → Aggregate. The
/// inner Sort determines which rows the Limit keeps and the outer Sort
/// re-orders the kept rows — a single SELECT cannot express that, so
/// the outer Sort folds into the outer SELECT (passthrough refs) and
/// the Limit + inner Sort + Aggregate go into a derived subquery.
#[test]
fn test_unparse_aggregate_with_sort_limit_sort_uses_derived_subquery() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![max(col("bla.j1_rename")).alias("__agg_0")],
        )?
        .sort(vec![col("__agg_0").sort(false, false)])?
        .limit(0, Some(10))?
        .sort(vec![col("__agg_0").sort(true, true)])?
        .project(vec![col("__agg_0").alias("max1(j1_id)")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT __agg_0 AS "max1(j1_id)" FROM (SELECT max(bla.j1_rename) AS __agg_0 FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla ORDER BY max(bla.j1_rename) DESC NULLS LAST LIMIT 10) ORDER BY __agg_0 ASC NULLS FIRST"#);
    Ok(())
}

/// Projection -> Limit(non-literal fetch) -> Sort { fetch = 5 } -> Aggregate.
/// The outer Limit is non-literal so it can't be combined with the inner
/// Sort's fetch=5. The walk must stop before absorbing the Sort so its
/// fetch survives as `LIMIT 5` in the derived subquery, while the
/// non-literal outer Limit applies on the outer SELECT.
#[test]
fn test_unparse_aggregate_with_non_literal_limit_over_sort_with_fetch() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();

    let scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(scan)
        .project(vec![col("j1.j1_id").alias("j1_rename")])?
        .alias("bla")?
        .aggregate(
            vec![] as Vec<Expr>,
            vec![max(col("bla.j1_rename")).alias("__agg_0")],
        )?
        .sort_with_limit(vec![col("__agg_0").sort(true, true)], Some(5))?
        .limit_by_expr(None, Some(cast(lit(7_i64), DataType::Int32)))?
        .project(vec![col("__agg_0").alias("max1(j1_id)")])?
        .build()?;

    let sql = Unparser::default().plan_to_sql(&plan)?.to_string();
    insta::assert_snapshot!(sql, @r#"SELECT __agg_0 AS "max1(j1_id)" FROM (SELECT max(bla.j1_rename) AS __agg_0 FROM (SELECT j1.j1_id AS j1_rename FROM j1) AS bla ORDER BY max(bla.j1_rename) ASC NULLS FIRST LIMIT 5) LIMIT CAST(7 AS INTEGER)"#);
    Ok(())
}

/// Test that unparsing a manually constructed join with a subquery aggregate
/// preserves the MAX aggregate function.
///
/// Builds the equivalent of:
///   SELECT j1.j1_string FROM j1
///     JOIN (SELECT max(j2_id) AS max_id FROM j2) AS b
///     ON j1.j1_id = b.max_id
#[test]
fn test_unparse_manual_join_with_subquery_aggregate() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();
    let j2_schema = context
        .get_table_source(TableReference::bare("j2"))?
        .schema();

    // Build the right side: SELECT max(j2_id) AS max_id FROM j2
    let right_scan = table_scan(Some("j2"), &j2_schema, None)?.build()?;
    let right_agg = LogicalPlanBuilder::from(right_scan)
        .aggregate(
            vec![] as Vec<Expr>,
            vec![max(col("j2.j2_id")).alias("max_id")],
        )?
        .build()?;
    let right_subquery = subquery_alias(right_agg, "b")?;

    // Build the full plan: SELECT j1.j1_string FROM j1 JOIN (...) AS b ON j1.j1_id = b.max_id
    let left_scan = table_scan(Some("j1"), &j1_schema, None)?.build()?;
    let plan = LogicalPlanBuilder::from(left_scan)
        .join(
            right_subquery,
            datafusion_expr::JoinType::Inner,
            (
                vec![Column::from_qualified_name("j1.j1_id")],
                vec![Column::from_qualified_name("b.max_id")],
            ),
            None,
        )?
        .project(vec![col("j1.j1_string")])?
        .build()?;

    let unparser = Unparser::default();
    let sql = unparser.plan_to_sql(&plan)?.to_string();
    let sql_upper = sql.to_uppercase();
    assert!(
        sql_upper.contains("MAX("),
        "Unparsed SQL should preserve the MAX aggregate function call, got: {sql}"
    );

    Ok(())
}

/// Regression test for https://github.com/apache/datafusion/issues/21490
///
/// When the outer Projection excludes a Sort column whose definition only
/// exists as an alias in the inner Projection, the Unparser must inline the
/// underlying expression into ORDER BY rather than emitting the now-missing
/// alias name.
#[test]
fn test_sort_on_aliased_column_dropped_by_outer_projection() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("X", DataType::Utf8, true),
        Field::new("Y", DataType::Utf8, true),
        Field::new("Z", DataType::Utf8, true),
    ]);

    // Build:
    //   Projection: [a, b]                         -- outer: excludes sort column "c"
    //     Sort: [c DESC, fetch=1]                   -- references alias "c"
    //       Projection: [X AS a, Y AS b, Z AS c]    -- defines alias "c"
    //         SubqueryAlias: t
    //           TableScan: phys_table [X, Y, Z]
    let plan = table_scan(Some("phys_table"), &schema, None)?
        .alias("t")?
        .project(vec![
            Expr::Column(Column::new(Some(TableReference::bare("t")), "X")).alias("a"),
            Expr::Column(Column::new(Some(TableReference::bare("t")), "Y")).alias("b"),
            Expr::Column(Column::new(Some(TableReference::bare("t")), "Z")).alias("c"),
        ])?
        .sort_with_limit(
            vec![Expr::Column(Column::new_unqualified("c")).sort(false, true)],
            Some(1),
        )?
        .project(vec![
            Expr::Column(Column::new_unqualified("a")),
            Expr::Column(Column::new_unqualified("b")),
        ])?
        .build()?;

    let unparser = Unparser::default();
    let sql = unparser.plan_to_sql(&plan)?;

    // ORDER BY must reference the physical column, not the dropped alias.
    assert_snapshot!(
        sql,
        @r#"SELECT t."X" AS a, t."Y" AS b FROM phys_table AS t ORDER BY t."Z" DESC NULLS FIRST LIMIT 1"#
    );

    Ok(())
}

#[test]
fn snowflake_unnest_to_lateral_flatten_simple() -> Result<(), DataFusionError> {
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3])",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "_unnest_1"."VALUE" FROM LATERAL FLATTEN(INPUT => [1, 2, 3]) AS "_unnest_1""#,
    );
    Ok(())
}

#[test]
fn snowflake_unnest_to_lateral_flatten_with_cross_join() -> Result<(), DataFusionError> {
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]), j1",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "_unnest_1"."VALUE", "j1"."j1_id", "j1"."j1_string" FROM LATERAL FLATTEN(INPUT => [1, 2, 3]) AS "_unnest_1" CROSS JOIN "j1""#,
    );
    Ok(())
}

#[test]
fn snowflake_unnest_to_lateral_flatten_cross_join_inline() -> Result<(), DataFusionError>
{
    // Cross join with two inline UNNEST sources — both produce valid FLATTEN.
    // NOTE: UNNEST(table.column) is NOT tested with Snowflake because
    // LATERAL FLATTEN(INPUT => col) requires the column to be a Snowflake
    // VARIANT/ARRAY type, which cannot be validated at unparse time.
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]) u(c1) JOIN j1 ON u.c1 = j1.j1_id",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        // NOTE: SELECT correctly uses VALUE, but the JOIN ON condition
        // still references the original column alias (c1) because join
        // filters are rendered outside reconstruct_select_statement.
        expected: @r#"SELECT "u"."VALUE", "j1"."j1_id", "j1"."j1_string" FROM LATERAL FLATTEN(INPUT => [1, 2, 3]) AS "u" INNER JOIN "j1" ON ("u"."c1" = "j1"."j1_id")"#,
    );
    Ok(())
}

// --- Edge case tests for Snowflake FLATTEN ---

#[test]
fn snowflake_flatten_implicit_from() -> Result<(), DataFusionError> {
    // UNNEST in SELECT clause (no explicit FROM UNNEST) — implicit table factor
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT UNNEST([1,2,3])",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "_unnest_1"."VALUE" FROM LATERAL FLATTEN(INPUT => [1, 2, 3]) AS "_unnest_1""#,
    );
    Ok(())
}

#[test]
fn snowflake_flatten_string_array() -> Result<(), DataFusionError> {
    // String array unnest
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST(['a','b','c'])",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "_unnest_1"."VALUE" FROM LATERAL FLATTEN(INPUT => ['a', 'b', 'c']) AS "_unnest_1""#,
    );
    Ok(())
}

#[test]
fn snowflake_flatten_select_unnest_with_alias() -> Result<(), DataFusionError> {
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT UNNEST([1,2,3]) as c1",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "_unnest_1"."VALUE" AS "c1" FROM LATERAL FLATTEN(INPUT => [1, 2, 3]) AS "_unnest_1""#,
    );
    Ok(())
}

#[test]
fn snowflake_flatten_select_unnest_plus_literal() -> Result<(), DataFusionError> {
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT UNNEST([1,2,3]), 1",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "_unnest_1"."VALUE", "Int64(1)" FROM LATERAL FLATTEN(INPUT => [1, 2, 3]) AS "_unnest_1""#,
    );
    Ok(())
}

#[test]
fn snowflake_flatten_from_unnest_with_table_alias() -> Result<(), DataFusionError> {
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM UNNEST([1,2,3]) AS t1 (c1)",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "t1"."VALUE" FROM LATERAL FLATTEN(INPUT => [1, 2, 3]) AS "t1""#,
    );
    Ok(())
}

#[test]
fn snowflake_flatten_unnest_from_subselect() -> Result<(), DataFusionError> {
    // UNNEST operating on an array column produced by a subselect.
    // Uses unnest_table which has array_col (List<Int64>).
    // The filter uses array_col IS NOT NULL — a simple predicate
    // that doesn't involve struct types (which Snowflake FLATTEN can't handle).
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT UNNEST(array_col) FROM (SELECT array_col FROM unnest_table WHERE array_col IS NOT NULL LIMIT 3)",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "_unnest_1"."VALUE" FROM (SELECT "unnest_table"."array_col" FROM "unnest_table" WHERE "unnest_table"."array_col" IS NOT NULL LIMIT 3) AS "unnest_table" CROSS JOIN LATERAL FLATTEN(INPUT => "unnest_table"."array_col") AS "_unnest_1""#,
    );
    Ok(())
}

/// Dummy scalar UDF for testing — takes a string and returns List<Int64>.
/// Simulates any UDF that extracts an array from a column (e.g. parsing
/// JSON, splitting a delimited string, etc.).
#[derive(Debug, PartialEq, Eq, Hash)]
struct ExtractArrayUdf {
    signature: Signature,
}

impl ExtractArrayUdf {
    fn new() -> Self {
        Self {
            signature: Signature::exact(vec![DataType::Utf8], Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for ExtractArrayUdf {
    fn name(&self) -> &str {
        "extract_array"
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::List(Arc::new(Field::new_list_field(
            DataType::Int64,
            true,
        ))))
    }
    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        unimplemented!("test stub")
    }
}

#[test]
fn snowflake_flatten_unnest_udf_result() -> Result<(), DataFusionError> {
    // UNNEST on a UDF result: extract_array(col) returns List<Int64>,
    // then UNNEST flattens it. This exercises the path where the FLATTEN
    // INPUT is a UDF call rather than a bare column reference.
    let sql = "SELECT UNNEST(extract_array(j1_string)) AS items FROM j1 LIMIT 5";

    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(sql)?
        .parse_statement()?;

    let state = MockSessionState::default()
        .with_aggregate_function(max_udaf())
        .with_aggregate_function(min_udaf())
        .with_scalar_function(Arc::new(ScalarUDF::new_from_impl(ExtractArrayUdf::new())))
        .with_expr_planner(Arc::new(CoreFunctionPlanner::default()))
        .with_expr_planner(Arc::new(NestedFunctionPlanner))
        .with_expr_planner(Arc::new(FieldAccessPlanner));

    let context = MockContextProvider { state };
    let sql_to_rel = SqlToRel::new(&context);
    let plan = sql_to_rel
        .sql_statement_to_plan(statement)
        .unwrap_or_else(|e| panic!("Failed to parse sql: {sql}\n{e}"));

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let result = unparser.plan_to_sql(&plan)?;
    let actual = result.to_string();

    insta::assert_snapshot!(actual, @r#"SELECT "_unnest_1"."VALUE" AS "items" FROM "j1" CROSS JOIN LATERAL FLATTEN(INPUT => extract_array("j1"."j1_string")) AS "_unnest_1" LIMIT 5"#);
    Ok(())
}

#[test]
fn snowflake_flatten_limit_between_projection_and_unnest() -> Result<(), DataFusionError>
{
    // Build: Projection → Limit → Unnest → Projection → TableScan
    // The optimizer can insert a Limit between the outer Projection and the
    // Unnest. The FLATTEN code path must look through transparent nodes
    // (Limit, Sort) to find the Unnest.
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")?
        .limit(0, Some(5))? // Limit BETWEEN outer Projection and Unnest
        .project(vec![col("__unnest_placeholder(items)").alias("item")])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let result = unparser.plan_to_sql(&plan)?;
    let actual = result.to_string();

    // Must contain LATERAL FLATTEN — the Limit must not prevent FLATTEN detection
    insta::assert_snapshot!(actual, @r#"SELECT "_unnest_1"."VALUE" AS "item" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1" LIMIT 5"#);
    Ok(())
}

#[test]
fn snowflake_flatten_sort_between_projection_and_unnest() -> Result<(), DataFusionError> {
    // Build: Projection → Sort → Unnest → Projection → TableScan
    // Same as Limit test but with Sort instead.
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")?
        .sort(vec![col("__unnest_placeholder(items)").sort(true, true)])?
        .project(vec![col("__unnest_placeholder(items)").alias("item")])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let result = unparser.plan_to_sql(&plan)?;
    let actual = result.to_string();

    // Must contain LATERAL FLATTEN — the Sort must not prevent FLATTEN detection
    insta::assert_snapshot!(actual, @r#"SELECT "_unnest_1"."VALUE" AS "item" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1" ORDER BY "_unnest_1"."VALUE" ASC NULLS FIRST"#);
    Ok(())
}

#[test]
fn snowflake_flatten_limit_between_projection_and_unnest_with_subquery_alias()
-> Result<(), DataFusionError> {
    // Build: Projection → Limit → Unnest → SubqueryAlias → Projection → TableScan
    // Combines the Limit and SubqueryAlias transparent node patterns.
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .alias("t")?
        .unnest_column("__unnest_placeholder(items)")?
        .limit(0, Some(10))?
        .project(vec![col("__unnest_placeholder(items)").alias("item")])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let result = unparser.plan_to_sql(&plan)?;
    let actual = result.to_string();

    insta::assert_snapshot!(actual, @r#"SELECT "_unnest_1"."VALUE" AS "item" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1" LIMIT 10"#);
    Ok(())
}

#[test]
fn snowflake_flatten_composed_expression_wrapping_unnest() -> Result<(), DataFusionError>
{
    // Build: Projection(CAST(placeholder AS Int64) AS item_id) → Unnest → Projection → TableScan
    // The outer Projection wraps the unnest output in a function call.
    // The FLATTEN code path must detect the placeholder inside the function
    // and still emit LATERAL FLATTEN.
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")?
        .project(vec![
            cast(col("__unnest_placeholder(items)"), DataType::Int64).alias("item_id"),
        ])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let result = unparser.plan_to_sql(&plan)?;
    let actual = result.to_string();

    // Must contain LATERAL FLATTEN despite the placeholder being inside CAST
    insta::assert_snapshot!(actual, @r#"SELECT CAST("_unnest_1"."VALUE" AS BIGINT) AS "item_id" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1""#);
    Ok(())
}

#[test]
fn snowflake_flatten_composed_expression_with_limit() -> Result<(), DataFusionError> {
    // Combines both bugs: composed expression + Limit between Projection and Unnest
    // Build: Projection(CAST(placeholder AS Int64) AS item_id) → Limit → Unnest → Projection → TableScan
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")?
        .limit(0, Some(5))?
        .project(vec![
            cast(col("__unnest_placeholder(items)"), DataType::Int64).alias("item_id"),
        ])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let result = unparser.plan_to_sql(&plan)?;
    let actual = result.to_string();

    insta::assert_snapshot!(actual, @r#"SELECT CAST("_unnest_1"."VALUE" AS BIGINT) AS "item_id" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1" LIMIT 5"#);
    Ok(())
}

#[test]
fn snowflake_flatten_multi_expression_projection() -> Result<(), DataFusionError> {
    // Build: Projection([CAST(placeholder AS Int64) AS a, CAST(placeholder AS Utf8) AS b])
    //          → Unnest → Projection → TableScan
    // The outer Projection has TWO expressions — both reference the placeholder.
    // The FLATTEN code path must fire even when p.expr.len() > 1.
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")?
        .project(vec![
            cast(col("__unnest_placeholder(items)"), DataType::Int64).alias("a"),
            cast(col("__unnest_placeholder(items)"), DataType::Utf8).alias("b"),
        ])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let result = unparser.plan_to_sql(&plan)?;
    let actual = result.to_string();

    insta::assert_snapshot!(actual, @r#"SELECT CAST("_unnest_1"."VALUE" AS BIGINT) AS "a", CAST("_unnest_1"."VALUE" AS VARCHAR) AS "b" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1""#);
    Ok(())
}

#[test]
fn snowflake_flatten_multi_expression_with_limit() -> Result<(), DataFusionError> {
    // Multi-expression + Limit between Projection and Unnest
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")?
        .limit(0, Some(10))?
        .project(vec![
            cast(col("__unnest_placeholder(items)"), DataType::Int64).alias("a"),
            cast(col("__unnest_placeholder(items)"), DataType::Utf8).alias("b"),
        ])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let result = unparser.plan_to_sql(&plan)?;
    let actual = result.to_string();

    insta::assert_snapshot!(actual, @r#"SELECT CAST("_unnest_1"."VALUE" AS BIGINT) AS "a", CAST("_unnest_1"."VALUE" AS VARCHAR) AS "b" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1" LIMIT 10"#);
    Ok(())
}

#[test]
fn snowflake_unnest_through_subquery_alias() -> Result<(), DataFusionError> {
    // Build: Projection → Unnest → SubqueryAlias → Projection → TableScan
    // This simulates the plan produced when a virtual/passthrough table
    // wraps the source in a SubqueryAlias, which sits between the Unnest
    // and its inner Projection.

    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);

    let plan = table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .alias("t")? // SubqueryAlias — this is what breaks
        .unnest_column("__unnest_placeholder(items)")?
        .project(vec![col("__unnest_placeholder(items)").alias("item")])?
        .build()?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    let result = unparser.plan_to_sql(&plan)?;
    let sql_str = result.to_string();

    // Should contain LATERAL FLATTEN, not error
    insta::assert_snapshot!(sql_str, @r#"SELECT "_unnest_1"."VALUE" AS "item" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1""#);
    Ok(())
}

#[test]
fn snowflake_flatten_cross_join_unnest_table_column() -> Result<(), DataFusionError> {
    // Single CROSS JOIN UNNEST from a table column with user-provided alias.
    // Column references into the FLATTEN alias use .VALUE.
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT * FROM multi_array_table CROSS JOIN UNNEST(column_a) AS a (a)",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "multi_array_table"."column_a", "multi_array_table"."column_b", "a"."VALUE" FROM "multi_array_table" CROSS JOIN LATERAL FLATTEN(INPUT => "multi_array_table"."column_a") AS "a""#,
    );
    Ok(())
}

#[test]
fn roundtrip_approx_percentile_cont_within_group() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT approx_percentile_cont(0.5) WITHIN GROUP (ORDER BY salary) FROM person",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT approx_percentile_cont(0.5) WITHIN GROUP (ORDER BY person.salary ASC NULLS LAST) FROM person",
    );
    Ok(())
}

#[test]
fn roundtrip_percentile_cont_within_group() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY salary) FROM person",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY person.salary ASC NULLS LAST) FROM person",
    );
    Ok(())
}

#[test]
fn roundtrip_approx_percentile_cont_within_group_with_centroids()
-> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT approx_percentile_cont(0.9, 200) WITHIN GROUP (ORDER BY salary * 2 DESC) FROM person",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT approx_percentile_cont(0.9, 200) WITHIN GROUP (ORDER BY (person.salary * 2) DESC NULLS FIRST) FROM person",
    );
    Ok(())
}

/// Ordered aggregates spell their ordering in one of two ways: an argument-list
/// clause (`array_agg(x ORDER BY y)`) or a `WITHIN GROUP` clause. The
/// `roundtrip_*_within_group` tests above cover the `WITHIN GROUP` variant;
/// this covers the argument-list variant.
#[test]
fn roundtrip_ordered_aggregate_order_by() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT first_name, last_value(age ORDER BY salary) FROM person GROUP BY first_name",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT person.first_name, last_value(person.age ORDER BY person.salary ASC NULLS LAST) FROM person GROUP BY person.first_name",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT first_name, first_value(age ORDER BY salary DESC) FROM person GROUP BY first_name",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT person.first_name, first_value(person.age ORDER BY person.salary DESC NULLS FIRST) FROM person GROUP BY person.first_name",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT first_name, array_agg(age ORDER BY salary) FROM person GROUP BY first_name",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT person.first_name, array_agg(person.age ORDER BY person.salary ASC NULLS LAST) FROM person GROUP BY person.first_name",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT first_name, string_agg(CAST(age AS VARCHAR), ',' ORDER BY salary) FROM person GROUP BY first_name",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT person.first_name, string_agg(CAST(person.age AS VARCHAR), ',' ORDER BY person.salary ASC NULLS LAST) FROM person GROUP BY person.first_name",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT first_name, array_agg(DISTINCT age ORDER BY salary, id) FROM person GROUP BY first_name",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT person.first_name, array_agg(DISTINCT person.age ORDER BY person.salary ASC NULLS LAST, person.id ASC NULLS LAST) FROM person GROUP BY person.first_name",
    );
    Ok(())
}

#[test]
fn snowflake_flatten_multiple_unnest_cross_join() -> Result<(), DataFusionError> {
    // Realistic Snowflake pattern:
    //   SELECT a, b
    //   FROM multi_array_table
    //   CROSS JOIN UNNEST(column_a) AS a
    //   CROSS JOIN UNNEST(column_b) AS b
    //
    // Each CROSS JOIN UNNEST should produce a separate LATERAL FLATTEN
    // with a distinct alias so they don't collide in the same FROM clause.
    let snowflake = SnowflakeDialect::new();
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT a.a, b.b FROM multi_array_table CROSS JOIN UNNEST(column_a) AS a (a) CROSS JOIN UNNEST(column_b) AS b (b)",
        parser_dialect: GenericDialect {},
        unparser_dialect: snowflake,
        expected: @r#"SELECT "a"."VALUE", "b"."VALUE" FROM "multi_array_table" CROSS JOIN LATERAL FLATTEN(INPUT => "multi_array_table"."column_a") AS "a" CROSS JOIN LATERAL FLATTEN(INPUT => "multi_array_table"."column_b") AS "b""#,
    );
    Ok(())
}
/// Regression test for chained `INTERSECT`/`EXCEPT` (e.g. TPC-DS q38).
///
/// When both intersect/except branches share identical column qualifiers, the
/// planner requalifies the inputs as `left`/`right` subquery aliases and lowers
/// the set operation to a `LeftSemi`/`LeftAnti` join. For a 3-way chain the
/// build (right) side of the *outer* join is a complex plan
/// (`Distinct(Projection(Join))`). Previously the unparser merged that plan's
/// projection, joins, DISTINCT and WHERE into the shared outer SELECT while the
/// generated `EXISTS` captured only the base relation. That produced a spurious
/// join on the outer FROM and correlated references to tables not in scope
/// (Postgres: `missing FROM-clause entry for table "left"`).
///
/// The build side must now be emitted as a self-contained subquery: each
/// `EXISTS` carries its own `FROM ... JOIN ...` so every column reference
/// resolves.
#[test]
fn test_unparse_chained_intersect_build_side_is_self_contained() -> Result<()> {
    let branch = "SELECT DISTINCT p.first_name, o.order_id \
                  FROM person p JOIN orders o ON p.id = o.customer_id";
    let query = format!("{branch} INTERSECT {branch} INTERSECT {branch}");

    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(&query)?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    let sql = unparser.plan_to_sql(&plan)?;
    assert_snapshot!(
        sql,
        @r#"SELECT DISTINCT * FROM (SELECT DISTINCT "p"."first_name", "o"."order_id" FROM "person" AS "p" INNER JOIN "orders" AS "o" ON ("p"."id" = "o"."customer_id")) AS "left" WHERE EXISTS (SELECT 1 FROM (SELECT DISTINCT "p"."first_name", "o"."order_id" FROM "person" AS "p" INNER JOIN "orders" AS "o" ON ("p"."id" = "o"."customer_id")) AS "right" WHERE ("left"."first_name" IS NOT DISTINCT FROM "right"."first_name") AND ("left"."order_id" IS NOT DISTINCT FROM "right"."order_id")) AND EXISTS (SELECT 1 FROM "person" AS "p" INNER JOIN "orders" AS "o" ON ("p"."id" = "o"."customer_id") WHERE ("left"."first_name" IS NOT DISTINCT FROM "p"."first_name") AND ("left"."order_id" IS NOT DISTINCT FROM "o"."order_id"))"#
    );
    Ok(())
}

#[test]
fn test_projected_exists_inputs_keep_subquery_repeatability_guard() -> Result<()> {
    let body = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .project(vec![random().alias("d")])?
        .build()?;
    let comparison = Expr::SetComparison(datafusion_expr::expr::SetComparison::new(
        Box::new(lit(0.5)),
        datafusion_expr::Subquery {
            subquery: Arc::new(body),
            outer_ref_columns: vec![],
            spans: datafusion_common::Spans::new(),
        },
        datafusion_expr::Operator::Gt,
        datafusion_expr::expr::SetQuantifier::All,
    ));
    let projected = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![comparison.alias("inner_c")])?
        .alias("inner")?
        .project(vec![col("inner.inner_c").alias("c")])?
        .alias("q")?
        .build()?;
    let plain = table_scan(
        Some("p"),
        &Schema::new(vec![Field::new("c", DataType::Boolean, false)]),
        Some(vec![0]),
    )?
    .build()?;
    for (probe, build, probe_key, build_key) in [
        (plain.clone(), projected.clone(), "p.c", "q.c"),
        (projected, plain, "q.c", "p.c"),
    ] {
        let plan = LogicalPlanBuilder::from(probe)
            .join(
                build,
                datafusion_expr::JoinType::LeftSemi,
                (vec![probe_key], vec![build_key]),
                None,
            )?
            .build()?;
        let error = Unparser::new(&UnparserMySqlDialect {})
            .plan_to_sql(&plan)
            .expect_err(
                "MySQL cannot promise one evaluation of derived subquery outputs",
            );
        assert_contains!(error.to_string(), "evaluates the expression again");
    }
    Ok(())
}

#[test]
fn test_unparse_projected_set_operation_scopes() -> Result<()> {
    let schema = Schema::new(vec![Field::new("id", DataType::Int32, true)]);
    let input = |name: &str, shape: u8| -> Result<LogicalPlan> {
        let scan = table_scan(Some("person"), &schema, Some(vec![0]))?;
        let input = if shape == 3 {
            scan.project(vec![col("person.id").alias("z")])?
                .alias("inner")?
                .project(vec![col("inner.z").alias("x")])?
        } else {
            scan.project(vec![col("person.id").alias("x")])?
        };
        let input = if shape == 2 {
            input.project(vec![col("x")])?
        } else {
            input
        };
        let input = if shape > 0 {
            input.filter(col("x").gt(lit(0)))?
        } else {
            input
        };
        input.alias(name)?.build()
    };
    for shape in [0, 1, 2, 3] {
        for distinct in [false, true] {
            for join_type in [
                datafusion_expr::JoinType::LeftSemi,
                datafusion_expr::JoinType::LeftAnti,
            ] {
                let probe = if distinct {
                    LogicalPlanBuilder::from(input("left", shape)?)
                        .distinct()?
                        .build()?
                } else {
                    input("left", shape)?
                };
                let plan = LogicalPlanBuilder::from(probe)
                    .join(
                        input("right", shape)?,
                        join_type,
                        (vec!["left.x"], vec!["right.x"]),
                        None,
                    )?
                    .build()?;
                let output = Unparser::new(&UnparserPostgreSqlDialect {})
                    .plan_to_sql(&plan)?
                    .to_string();
                assert!(output.contains("AS \"left\""), "{output}");
                assert!(output.contains("AS \"right\""), "{output}");
                let statement = Parser::new(&GenericDialect {})
                    .try_with_sql(&output)?
                    .parse_statement()?;
                let context = MockContextProvider {
                    state: MockSessionState::default(),
                };
                SqlToRel::new(&context).sql_statement_to_plan(statement)?;
            }
        }
    }
    Ok(())
}

#[test]
fn test_projected_exists_inputs_name_computed_outputs() -> Result<()> {
    let schema = Schema::new(vec![Field::new("id", DataType::Int32, true)]);
    let input = |name: &str| -> Result<LogicalPlan> {
        table_scan(Some("person"), &schema, Some(vec![0]))?
            .project(vec![col("person.id") + lit(1)])?
            .alias(name)?
            .build()
    };
    let probe = input("left")?;
    let build = input("right")?;
    let field = probe.schema().field(0).name().clone();
    let plan = LogicalPlanBuilder::from(probe)
        .join(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (
                vec![Column::new(Some("left"), field.clone())],
                vec![Column::new(Some("right"), field)],
            ),
            None,
        )?
        .build()?;
    let output = Unparser::new(&UnparserPostgreSqlDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(&output)?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    SqlToRel::new(&context).sql_statement_to_plan(statement)?;
    Ok(())
}

#[test]
fn test_sql_unsigned_negation_uses_the_checked_signed_result_schema() -> Result<()> {
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql("SELECT -CAST('18446744073709551615' AS BIGINT UNSIGNED) AS n")?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;
    assert_eq!(plan.schema().field(0).data_type(), &DataType::Int64);
    Ok(())
}

#[test]
fn test_projected_exists_build_expression_names() -> Result<()> {
    let probe = table_scan(Some("p"), &int32_schema(&["c"]), Some(vec![0]))?.build()?;
    let computed = table_scan(Some("b"), &int32_schema(&["x", "y"]), Some(vec![0, 1]))?
        .project(vec![col("b.x") + col("b.y")])?
        .alias("s")?
        .build()?;
    let scalar = scalar_subquery(Arc::new(
        LogicalPlanBuilder::empty(true)
            .project(vec![out_ref_col(DataType::Int32, "b.x").alias("v")])?
            .build()?,
    ));
    let correlated = table_scan(Some("b"), &int32_schema(&["x", "y"]), Some(vec![0, 1]))?
        .project(vec![scalar.alias("c")])?
        .alias("s")?
        .build()?;
    let bounded = table_scan(Some("b"), &int32_schema(&["x", "y"]), Some(vec![0, 1]))?
        .project(vec![col("b.x") + col("b.y"), col("b.x")])?
        .sort(vec![col("b.x").sort(true, true)])?
        .limit(0, Some(1))?
        .alias("s")?
        .build()?;
    let mut sql = Vec::new();
    for build in [computed, correlated, bounded] {
        let name = build.schema().field(0).name().clone();
        let plan = LogicalPlanBuilder::from(probe.clone())
            .join(
                build,
                datafusion_expr::JoinType::LeftSemi,
                (
                    vec![Column::new(Some("p"), "c")],
                    vec![Column::new(Some("s"), name)],
                ),
                None,
            )?
            .build()?;
        sql.push(
            Unparser::new(&UnparserPostgreSqlDialect {})
                .plan_to_sql(&plan)?
                .to_string(),
        );
    }
    assert_snapshot!("projected_exists_build_expression_names", sql.join("\n"));
    Ok(())
}

#[test]
fn test_projected_exists_volatile_build_is_refused() -> Result<()> {
    let probe_schema = Schema::new(vec![Field::new("c", DataType::Float64, false)]);
    let probe = table_scan(Some("p"), &probe_schema, Some(vec![0]))?.build()?;
    let build = table_scan(Some("b"), &int32_schema(&["x"]), Some(vec![0]))?
        .project(vec![random().alias("r")])?
        .alias("s")?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftMark,
            vec![col("p.c").lt(col("s.r"))],
        )?
        .filter(col("s.mark").or(col("p.c").lt(lit(0.0))))?
        .project(vec![col("p.c")])?
        .build()?;
    match Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan) {
        Ok(sql) => panic!("unsafe SQL: {sql}"),
        Err(error) => {
            assert_contains!(error.to_string(), "volatile build");
        }
    }
    Ok(())
}

#[test]
fn test_exists_build_checks_aggregate_and_window_signature_volatility() -> Result<()> {
    let schema = Schema::new(vec![Field::new("x", DataType::Float64, false)]);
    let probe = table_scan(Some("p"), &schema, Some(vec![0]))?.build()?;
    for volatility in [
        Volatility::Volatile,
        Volatility::Stable,
        Volatility::Immutable,
    ] {
        let aggregate = Arc::new(datafusion_expr::create_udaf(
            "signature_aggregate",
            vec![DataType::Float64],
            Arc::new(DataType::Float64),
            volatility,
            Arc::new(|_| internal_err!("unparser fixture is not executed")),
            Arc::new(vec![DataType::Float64]),
        ));
        let window = Arc::new(datafusion_expr::create_udwf(
            "signature_window",
            DataType::Float64,
            Arc::new(DataType::Float64),
            volatility,
            Arc::new(|| internal_err!("unparser fixture is not executed")),
        ));
        let aggregate_expr = aggregate.call(vec![col("b.x")]);
        let aggregate_window = Expr::WindowFunction(Box::new(WindowFunction::new(
            WindowFunctionDefinition::AggregateUDF(aggregate),
            vec![col("b.x")],
        )));
        let window_expr = Expr::WindowFunction(Box::new(WindowFunction::new(
            WindowFunctionDefinition::WindowUDF(window),
            vec![col("b.x")],
        )));
        let build_aggregate = table_scan(Some("b"), &schema, Some(vec![0]))?
            .aggregate(Vec::<Expr>::new(), vec![aggregate_expr.alias("r")])?
            .alias("s")?
            .build()?;
        let mut builds = vec![build_aggregate];
        for expression in [aggregate_window, window_expr] {
            builds.push(
                table_scan(Some("b"), &schema, Some(vec![0]))?
                    .window(vec![expression.alias("r")])?
                    .project(vec![col("r")])?
                    .alias("s")?
                    .build()?,
            );
        }
        for build in builds {
            let plan = LogicalPlanBuilder::from(probe.clone())
                .join_on(
                    build,
                    datafusion_expr::JoinType::LeftMark,
                    vec![col("p.x").lt(col("s.r"))],
                )?
                .filter(col("s.mark").or(col("p.x").lt(lit(0.0))))?
                .project(vec![col("p.x")])?
                .build()?;
            if volatility == Volatility::Volatile {
                assert_volatile_exists_build_refused(
                    &plan,
                    &UnparserPostgreSqlDialect {},
                );
            } else {
                let sql = Unparser::new(&UnparserPostgreSqlDialect {})
                    .plan_to_sql(&plan)?
                    .to_string();
                assert_contains!(sql, "EXISTS");
            }
        }
    }
    Ok(())
}

#[test]
fn test_exists_build_checks_nested_and_pushed_volatility() -> Result<()> {
    let schema = int32_schema(&["a"]);
    let probe = table_scan(Some("p"), &schema, Some(vec![0]))?.build()?;
    let scalar = scalar_subquery(Arc::new(
        LogicalPlanBuilder::empty(true)
            .project(vec![random().alias("r")])?
            .build()?,
    ));
    let nested = table_scan(Some("b"), &schema, Some(vec![0]))?
        .project(vec![col("b.a"), scalar.alias("r")])?
        .build()?;
    let pushed = table_scan_with_filters(
        Some("b"),
        &schema,
        Some(vec![0]),
        vec![random().lt(lit(0.5))],
    )?
    .build()?;
    let comparison_body = table_scan(Some("v"), &schema, Some(vec![0]))?
        .project(vec![random().alias("d")])?
        .build()?;
    let comparison = Expr::SetComparison(datafusion_expr::expr::SetComparison::new(
        Box::new(lit(0.5)),
        datafusion_expr::Subquery {
            subquery: Arc::new(comparison_body),
            outer_ref_columns: vec![],
            spans: datafusion_common::Spans::new(),
        },
        datafusion_expr::Operator::Gt,
        datafusion_expr::expr::SetQuantifier::All,
    ));
    let nested_comparison = table_scan(Some("b"), &schema, Some(vec![0]))?
        .project(vec![col("b.a"), comparison.alias("r")])?
        .build()?;
    let aggregate = table_scan(Some("b"), &schema, Some(vec![0]))?
        .aggregate(vec![col("b.a")], vec![max(random()).alias("r")])?
        .build()?;
    for build in [nested, pushed, nested_comparison, aggregate] {
        let plan = LogicalPlanBuilder::from(probe.clone())
            .join_on(
                build,
                datafusion_expr::JoinType::LeftSemi,
                vec![col("p.a").eq(col("b.a"))],
            )?
            .build()?;
        assert_volatile_exists_build_refused(&plan, &UnparserPostgreSqlDialect {});
    }
    // Probe-side values are produced by the outer query, independently of the build.
    let volatile_probe = volatile_projection("p")?.alias("p")?.build()?;
    let build_schema = Schema::new(vec![Field::new("r", DataType::Float64, false)]);
    let stable_build = table_scan(Some("b"), &build_schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(volatile_probe)
        .join_on(
            stable_build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("p.r").eq(col("b.r"))],
        )?
        .build()?;
    let sql = Unparser::new(&UnparserPostgreSqlDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(sql.contains("random()"), "{sql}");
    assert!(sql.contains("EXISTS"), "{sql}");
    Ok(())
}

fn unparse_with_dialect(sql: &str, dialect: &dyn UnparserDialect) -> Result<String> {
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(sql)?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;
    Ok(Unparser::new(dialect).plan_to_sql(&plan)?.to_string())
}

/// `INTERSECT` and `EXCEPT` treat two NULLs as the same value, so the
/// `EXISTS`/`NOT EXISTS` they are unparsed to must correlate with a null-safe
/// comparison: with `=`, every row with a NULL in a compared column is dropped
/// from an `INTERSECT` and kept by an `EXCEPT` (spiceai/spiceai#14941).
#[test]
fn test_unparse_intersect_except_match_nulls() -> Result<()> {
    let left = "SELECT j1_string FROM j1";
    let right = "SELECT j2_string FROM j2";

    assert_snapshot!(
        unparse_with_dialect(&format!("{left} INTERSECT {right}"), &UnparserPostgreSqlDialect {})?,
        @r#"SELECT DISTINCT "j1"."j1_string" FROM "j1" WHERE EXISTS (SELECT 1 FROM "j2" WHERE ("j1"."j1_string" IS NOT DISTINCT FROM "j2"."j2_string"))"#
    );
    assert_snapshot!(
        unparse_with_dialect(&format!("{left} EXCEPT {right}"), &UnparserPostgreSqlDialect {})?,
        @r#"SELECT DISTINCT "j1"."j1_string" FROM "j1" WHERE NOT EXISTS (SELECT 1 FROM "j2" WHERE ("j1"."j1_string" IS NOT DISTINCT FROM "j2"."j2_string"))"#
    );
    // MySQL has no `IS NOT DISTINCT FROM`; its null-safe equality is `<=>`.
    assert_snapshot!(
        unparse_with_dialect(&format!("{left} INTERSECT {right}"), &UnparserMySqlDialect {})?,
        @"SELECT DISTINCT `j1`.`j1_string` FROM `j1` WHERE EXISTS (SELECT 1 FROM `j2` WHERE (`j1`.`j1_string` <=> `j2`.`j2_string`))"
    );
    Ok(())
}

/// A join that matches NULL keys is unparsed with a null-safe `ON`, and a
/// `USING` constraint — which compares with `=` — is rewritten to that `ON`.
#[test]
fn test_unparse_join_matching_null_keys() -> Result<()> {
    use datafusion_expr::JoinType;
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, true),
        Field::new("v", DataType::Int32, true),
    ]);
    let right = table_scan(Some("b"), &schema, None)?.build()?;
    let unparse = |join_type, using: bool| -> Result<String> {
        let builder = table_scan(Some("a"), &schema, None)?;
        let plan = if using {
            builder.join_using(right.clone(), join_type, vec!["id".into()])?
        } else {
            builder.join(right.clone(), join_type, (vec!["a.id"], vec!["b.id"]), None)?
        }
        .build()?;
        let LogicalPlan::Join(mut join) = plan else {
            return internal_err!("expected a join");
        };
        join.null_equality = NullEquality::NullEqualsNull;
        let plan = LogicalPlanBuilder::from(LogicalPlan::Join(join))
            .project(vec![col("a.v")])?
            .build()?;
        Ok(plan_to_sql(&plan)?.to_string())
    };

    assert_snapshot!(
        unparse(JoinType::Inner, false)?,
        @"SELECT a.v FROM a INNER JOIN b ON (a.id IS NOT DISTINCT FROM b.id)"
    );
    assert_snapshot!(
        unparse(JoinType::Left, true)?,
        @"SELECT a.v FROM a LEFT OUTER JOIN b ON (a.id IS NOT DISTINCT FROM b.id)"
    );
    Ok(())
}

/// A `Filter` above a row limit must not be flattened into the same `SELECT`
/// as that limit: SQL evaluates `WHERE` before `LIMIT`, so the flattened form
/// means the opposite of the plan and can return rows the plan excludes.
#[test]
fn test_filter_above_limit_gets_its_own_scope() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    // Take 5 rows, then keep the matching ones. The limit belongs in a derived
    // table, named after the relation the surviving predicate is qualified by.
    let plan = table_scan(Some("t"), &schema, None)?
        .limit(0, Some(5))?
        .filter(col("id").eq(lit("a")))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.id, t."name" FROM (SELECT * FROM t LIMIT 5) AS t WHERE (t.id = 'a')"#
    );

    // An OFFSET is evaluated at the same point as a LIMIT, so a skip-only
    // limit reorders against the predicate in exactly the same way.
    let plan = table_scan(Some("t"), &schema, None)?
        .limit(3, None)?
        .filter(col("id").eq(lit("a")))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.id, t."name" FROM (SELECT * FROM t OFFSET 3) AS t WHERE (t.id = 'a')"#
    );

    Ok(())
}

/// Builds `count(<col>)` with the aggregate-function stub used across these tests.
fn count_col(name: &str) -> Expr {
    use datafusion_expr::expr::{AggregateFunction, AggregateFunctionParams};
    Expr::AggregateFunction(AggregateFunction {
        func: count_udaf(),
        params: AggregateFunctionParams {
            args: vec![col(name)],
            distinct: false,
            filter: None,
            order_by: vec![],
            null_treatment: None,
        },
    })
}

/// A SELECT carries a single grouping, so an aggregate stacked directly on top of
/// another has to be unparsed as a derived table. This is the plan
/// `single_distinct_to_groupby` produces for `count(DISTINCT b)`: an outer
/// `count(alias1)` over an inner `GROUP BY b AS alias1`. Folding both into one SELECT
/// emits `count(alias1)` against the base table, where `alias1` does not exist — and
/// where a column of that name happens to exist, the DISTINCT is silently dropped.
#[test]
fn stacked_aggregate_is_unparsed_as_a_derived_table() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::UInt32, false),
        Field::new("b", DataType::UInt32, false),
    ]);

    // count(DISTINCT b) — the outer aggregate groups by nothing.
    let plan = table_scan(Some("test"), &schema, None)?
        .aggregate(vec![col("test.b").alias("alias1")], Vec::<Expr>::new())?
        .aggregate(Vec::<Expr>::new(), vec![count_col("alias1")])?
        .project(vec![col("COUNT(alias1)").alias("count(DISTINCT test.b)")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT COUNT(alias1) AS "count(DISTINCT test.b)" FROM (SELECT test.b AS alias1 FROM test GROUP BY test.b) AS derived_aggregate_1"#
    );

    // a, count(DISTINCT b) ... GROUP BY a — the outer aggregate keeps its own grouping,
    // which must not absorb the inner one.
    let plan = table_scan(Some("test"), &schema, None)?
        .aggregate(
            vec![col("test.a"), col("test.b").alias("alias1")],
            Vec::<Expr>::new(),
        )?
        .aggregate(vec![col("test.a")], vec![count_col("alias1")])?
        .project(vec![
            col("test.a"),
            col("COUNT(alias1)").alias("count(DISTINCT test.b)"),
        ])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_aggregate_1.a, COUNT(alias1) AS "count(DISTINCT test.b)" FROM (SELECT test.a, test.b AS alias1 FROM test GROUP BY test.a, test.b) AS derived_aggregate_1 GROUP BY derived_aggregate_1.a"#
    );

    // A lone aggregate is still folded into the SELECT it belongs to.
    let plan = table_scan(Some("test"), &schema, None)?
        .aggregate(vec![col("test.a")], vec![count_col("test.b")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT test.a, COUNT(test.b) FROM test GROUP BY test.a"
    );

    Ok(())
}

/// Once the inner aggregate becomes a derived table, the enclosing SELECT reads from that
/// derived table and not from `test`, so a reference still qualified by `test` binds to
/// nothing. DataFusion re-plans such a query, but PostgreSQL answers 42703 and DuckDB a
/// Binder Error, so the failure surfaces as a driver error on a federated pushdown.
#[test]
fn stacked_aggregate_requalifies_every_clause_onto_the_derived_table() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::UInt32, false),
        Field::new("b", DataType::UInt32, false),
    ]);
    let stacked = || -> Result<LogicalPlanBuilder> {
        table_scan(Some("test"), &schema, None)?.aggregate(
            vec![col("test.a"), col("test.b").alias("alias1")],
            Vec::<Expr>::new(),
        )
    };

    // GROUP BY on a bare qualified column.
    let plan = stacked()?
        .aggregate(vec![col("test.a")], vec![count_col("alias1")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_aggregate_1.a, COUNT(alias1) FROM (SELECT test.a, test.b AS alias1 FROM test GROUP BY test.a, test.b) AS derived_aggregate_1 GROUP BY derived_aggregate_1.a"
    );

    // A qualifier nested inside a grouping expression is reached too — the projection and
    // the GROUP BY have to agree, or the GROUP BY no longer covers the selected expression.
    let plan = stacked()?
        .aggregate(vec![col("test.a") + lit(1u32)], vec![count_col("alias1")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT (derived_aggregate_1.a + 1), COUNT(alias1) FROM (SELECT test.a, test.b AS alias1 FROM test GROUP BY test.a, test.b) AS derived_aggregate_1 GROUP BY (derived_aggregate_1.a + 1)"
    );

    // HAVING is built from a Filter above the aggregate and was never swept.
    let plan = stacked()?
        .aggregate(vec![col("test.a")], vec![count_col("alias1")])?
        .filter(col("test.a").gt(lit(1u32)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_aggregate_1.a, COUNT(alias1) FROM (SELECT test.a, test.b AS alias1 FROM test GROUP BY test.a, test.b) AS derived_aggregate_1 GROUP BY derived_aggregate_1.a HAVING (derived_aggregate_1.a > 1)"
    );

    // A query-level ORDER BY is reached by the existing dangling-identifier sweep, which
    // runs later and strips the qualifier rather than repointing it. It binds either way;
    // this pins that the two mechanisms do not fight over the same clause.
    let plan = stacked()?
        .aggregate(vec![col("test.a")], vec![count_col("alias1")])?
        .sort(vec![col("test.a").sort(true, false)])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_aggregate_1.a, COUNT(alias1) FROM (SELECT test.a, test.b AS alias1 FROM test GROUP BY test.a, test.b) AS derived_aggregate_1 GROUP BY derived_aggregate_1.a ORDER BY a ASC NULLS LAST"
    );

    Ok(())
}

/// The derived table is aliased for every dialect, so a dialect that also *requires* the
/// alias must not end up with a second one, and its references resolve the same way.
#[test]
fn stacked_aggregate_requalifies_onto_a_required_derived_table_alias() -> Result<()> {
    struct AliasedDerivedTableDialect {}
    impl UnparserDialect for AliasedDerivedTableDialect {
        fn identifier_quote_style(&self, _: &str) -> Option<char> {
            None
        }
        fn requires_derived_table_alias(&self) -> bool {
            true
        }
    }

    let schema = Schema::new(vec![
        Field::new("a", DataType::UInt32, false),
        Field::new("b", DataType::UInt32, false),
    ]);
    let plan = table_scan(Some("test"), &schema, None)?
        .aggregate(
            vec![col("test.a"), col("test.b").alias("alias1")],
            Vec::<Expr>::new(),
        )?
        .aggregate(vec![col("test.a")], vec![count_col("alias1")])?
        .filter(col("test.a").gt(lit(1u32)))?
        .build()?;

    let unparser = Unparser::new(&AliasedDerivedTableDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @"SELECT derived_aggregate_1.a, COUNT(alias1) FROM (SELECT test.a, test.b AS alias1 FROM test GROUP BY test.a, test.b) AS derived_aggregate_1 GROUP BY derived_aggregate_1.a HAVING (derived_aggregate_1.a > 1)"
    );

    Ok(())
}

/// A join shares one `SelectBuilder` across both sides, and the join is recorded on it only
/// after the left side has been walked — so at the point the derived table is built, this
/// SELECT reads from more than one relation even though nothing on the builder says so yet.
/// A reference qualified by the *other* side must keep its qualifier, and one pointed at the
/// derived table must name it rather than go bare, since `a` here is ambiguous between the
/// two relations.
#[test]
fn stacked_aggregate_under_a_join_leaves_the_other_side_qualified() -> Result<()> {
    let left = Schema::new(vec![
        Field::new("a", DataType::UInt32, false),
        Field::new("b", DataType::UInt32, false),
    ]);
    // `other` deliberately repeats the column name `a`.
    let right = Schema::new(vec![Field::new("a", DataType::UInt32, false)]);

    let inner_aggregate = table_scan(Some("test"), &left, None)?
        .aggregate(vec![col("test.a")], Vec::<Expr>::new())?
        .build()?;

    let plan = LogicalPlanBuilder::from(inner_aggregate)
        .join_on(
            table_scan(Some("other"), &right, None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("test.a").eq(col("other.a"))],
        )?
        .aggregate(vec![col("other.a")], vec![count_col("test.a")])?
        .build()?;

    // `COUNT(derived_aggregate_1.a)` and `GROUP BY "other".a` stay distinguishable. Reducing
    // either to a bare `a` would make the query ambiguous, and group by the wrong column.
    //
    // The join's `ON` still reads `test.a`: it is built as part of the join and attached
    // after this SELECT's clauses, so it is not among the clauses that are swept. That is
    // unchanged by the requalification and is tracked as spiceai/spiceai#12695; pinning it
    // here keeps the gap visible rather than silent.
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "other".a, COUNT(derived_aggregate_1.a) FROM (SELECT test.a FROM test GROUP BY test.a) AS derived_aggregate_1 INNER JOIN "other" ON (test.a = "other".a) GROUP BY "other".a"#
    );

    Ok(())
}

/// Both sides of a join can carry a stacked aggregate, and one `SelectBuilder` walks both,
/// so both derive a table into the same FROM clause. Their aliases have to differ on two
/// counts: a repeated name is a duplicate table name most engines reject outright, and —
/// the quieter half — each side requalifies its own references onto its own alias, so a
/// shared name would collapse the two sides' distinct columns onto one qualifier and group
/// by whichever side was walked first.
#[test]
fn stacked_aggregates_on_both_join_sides_get_distinct_aliases() -> Result<()> {
    let left = Schema::new(vec![
        Field::new("a", DataType::UInt32, false),
        Field::new("b", DataType::UInt32, false),
    ]);
    // `other` deliberately repeats the column name `a`, so a collapsed qualifier would
    // still bind — and silently read the wrong side — rather than fail loudly.
    let right = Schema::new(vec![Field::new("a", DataType::UInt32, false)]);

    let left_aggregate = table_scan(Some("test"), &left, None)?
        .aggregate(vec![col("test.a")], Vec::<Expr>::new())?
        .build()?;
    let right_aggregate = table_scan(Some("other"), &right, None)?
        .aggregate(vec![col("other.a")], Vec::<Expr>::new())?
        .build()?;

    let plan = LogicalPlanBuilder::from(left_aggregate)
        .join_on(
            right_aggregate,
            datafusion_expr::JoinType::Inner,
            vec![col("test.a").eq(col("other.a"))],
        )?
        .aggregate(vec![col("other.a")], vec![count_col("test.a")])?
        .build()?;

    // `COUNT` keeps the left side and `GROUP BY` the right, each through its own alias.
    // The join's `ON` still reads the pre-derivation qualifiers, which is the gap tracked
    // as spiceai/spiceai#12695 and is pinned here rather than left silent.
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_aggregate_2.a, COUNT(derived_aggregate_1.a) FROM (SELECT test.a FROM test GROUP BY test.a) AS derived_aggregate_1 INNER JOIN (SELECT "other".a FROM "other" GROUP BY "other".a) AS derived_aggregate_2 ON (test.a = "other".a) GROUP BY derived_aggregate_2.a"#
    );

    Ok(())
}

/// A correlated subquery references an enclosing query's relation by a qualifier that is
/// indistinguishable, by name, from one addressing this SELECT's own relation — here both
/// are `test.a`. Rewriting inside the subquery would repoint it at the derived table and
/// silently change which column it reads, so an expression holding a subquery is left
/// alone entirely.
///
/// The cost is visible below: the `test.a` on the left of the comparison is this SELECT's
/// own and would otherwise be requalified, but it shares an expression with the subquery
/// and so keeps its qualifier. That is the pre-existing output for this shape, not a
/// regression, and it is the conservative direction — an unbindable qualifier is a loud
/// error at the remote engine, whereas a repointed correlated reference returns wrong rows.
#[test]
fn stacked_aggregate_leaves_a_correlated_outer_reference_alone() -> Result<()> {
    let outer = Schema::new(vec![
        Field::new("a", DataType::UInt32, false),
        Field::new("b", DataType::UInt32, false),
    ]);
    let inner = Schema::new(vec![Field::new("c", DataType::UInt32, false)]);

    // HAVING count(alias1) > (SELECT count(other.c) FROM other WHERE other.c = test.a)
    let correlated = scalar_subquery(Arc::new(
        table_scan(Some("other"), &inner, None)?
            .filter(col("other.c").eq(out_ref_col(DataType::UInt32, "test.a")))?
            .aggregate(Vec::<Expr>::new(), vec![count_col("other.c")])?
            .build()?,
    ));

    let plan = table_scan(Some("test"), &outer, None)?
        .aggregate(
            vec![col("test.a"), col("test.b").alias("alias1")],
            Vec::<Expr>::new(),
        )?
        .aggregate(vec![col("test.a")], vec![count_col("alias1")])?
        .filter(col("test.a").gt(correlated))?
        .build()?;

    // `other.c = test.a` inside the subquery still reads the outer `test.a`, which is the
    // property that matters. `GROUP BY a` shows the requalification still runs on the
    // clauses that hold no subquery.
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_aggregate_1.a, COUNT(alias1) FROM (SELECT test.a, test.b AS alias1 FROM test GROUP BY test.a, test.b) AS derived_aggregate_1 GROUP BY derived_aggregate_1.a HAVING (test.a > (SELECT COUNT("other".c) FROM "other" WHERE ("other".c = test.a)))"#
    );

    Ok(())
}

/// A `Sort` that has to be emitted below the SELECT list must not end up inside a
/// derived table: SQL does not require an enclosing query to honour the ORDER BY of
/// a derived table, so the rows come back in an arbitrary order.
#[test]
fn order_by_over_non_projected_field_stays_top_level() -> Result<()> {
    // Sort key is an expression over a column the SELECT list does not project.
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM person ORDER BY age + 1 DESC",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT person.id FROM person ORDER BY (person.age + 1) DESC NULLS FIRST",
    );

    // Same, with the sort key an expression over an aggregate that is not selected.
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id, first_name FROM person GROUP BY id, first_name ORDER BY max(age) + 1 DESC",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT person.id, person.first_name FROM person GROUP BY person.id, person.first_name ORDER BY (max(person.age) + 1) DESC NULLS FIRST",
    );

    // A plain non-projected column already worked; keep it covered so the
    // generalisation above cannot regress it.
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT id FROM person ORDER BY age DESC",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT person.id FROM person ORDER BY person.age DESC NULLS FIRST",
    );

    Ok(())
}

/// A `Sort` carrying a `fetch` renders that fetch as the query's `LIMIT`, so a
/// predicate above it reorders in the same way. It cannot take the same fix: a
/// derived table's row order is not carried out to the query selecting from
/// it, so moving the sort inside one would repair the row set and lose the
/// ordering the plan promises.
#[test]
fn test_filter_above_a_sort_fetch_is_refused() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let plan = table_scan(Some("t"), &schema, None)?
        .sort_with_limit(vec![col("id").sort(true, false)], Some(5))?
        .filter(col("id").eq(lit("a")))?
        .build()?;
    let error =
        plan_to_sql(&plan).expect_err("a filter above a sort fetch cannot be unparsed");
    assert_contains!(error.to_string(), "after a sort's fetch");

    Ok(())
}

/// The two predicate sources around a limit are applied at different times: a
/// `TableScan`'s own filters run before the scan's rows reach the limit, a
/// `Filter` node above the limit runs after. Both are accumulated into the
/// same `WHERE` while the walk is inside one `SELECT`, so the split has to
/// come from where each one is unparsed, not from the clause it lands in.
#[test]
fn test_scan_filter_stays_below_the_limit_it_precedes() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let plan = table_scan_with_filters(
        Some("t"),
        &schema,
        None,
        vec![col("name").eq(lit("z"))],
    )?
    .limit(0, Some(5))?
    .filter(col("id").eq(lit("a")))?
    .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.id, t."name" FROM (SELECT * FROM t WHERE (t."name" = 'z') LIMIT 5) AS t WHERE (t.id = 'a')"#
    );

    Ok(())
}

/// The new scope is only for a predicate that sits *above* the limit. A
/// predicate below it is already in the order SQL evaluates, and a limit with
/// no predicate above it has nothing to reorder against — neither may grow a
/// derived table.
#[test]
fn test_limit_without_a_predicate_above_it_stays_flat() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    // Filter below the limit: keep the matching rows, then take 5 of them —
    // which is what a single `SELECT ... WHERE ... LIMIT` already means.
    let plan = table_scan(Some("t"), &schema, None)?
        .filter(col("id").eq(lit("a")))?
        .limit(0, Some(5))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT * FROM t WHERE (t.id = 'a') LIMIT 5"#
    );

    // No predicate at all.
    let plan = table_scan(Some("t"), &schema, None)?
        .limit(0, Some(5))?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @r#"SELECT * FROM t LIMIT 5"#);

    // A sort without a fetch contributes no limit, so a predicate above it is
    // still evaluated first either way.
    let plan = table_scan(Some("t"), &schema, None)?
        .sort(vec![col("id").sort(true, false)])?
        .filter(col("id").eq(lit("a")))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT * FROM t WHERE (t.id = 'a') ORDER BY t.id ASC NULLS LAST"#
    );

    Ok(())
}

/// `HAVING` is evaluated before `LIMIT` too, so an aggregate-referencing
/// filter above a limit reorders in the same way a `WHERE` does — but it
/// cannot be lifted out the way a `WHERE` can, because the aggregate it
/// references is only nameable in the `SELECT` that computes it. Refusing is
/// the only answer that is neither reversed nor unbindable.
#[test]
fn test_having_above_limit_is_refused() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(vec![col("name")], vec![count(col("id"))])?
        .limit(0, Some(5))?
        .filter(col("COUNT(t.id)").gt(lit(1i64)))?
        .build()?;
    let error =
        plan_to_sql(&plan).expect_err("a HAVING above a limit cannot be unparsed");
    assert_contains!(
        error.to_string(),
        "HAVING or QUALIFY predicate that is applied after a row limit"
    );

    // The same aggregate with the limit above the filter is the order SQL
    // already means, and still unparses.
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(vec![col("name")], vec![count(col("id"))])?
        .filter(col("COUNT(t.id)").gt(lit(1i64)))?
        .limit(0, Some(5))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t."name", COUNT(t.id) FROM t GROUP BY t."name" HAVING (COUNT(t.id) > 1) LIMIT 5"#
    );

    Ok(())
}

/// The generated SQL has to mean what the plan meant, and the derived table
/// has to be addressable by the predicate left outside it. Planning the SQL
/// back proves both: an unresolvable qualifier would fail to plan, and a
/// reordered one would come back with the limit above the filter.
#[test]
fn test_filter_above_limit_round_trips() -> Result<()> {
    let schema = Schema::new(vec![Field::new("id", DataType::UInt32, false)]);
    let plan = table_scan(Some("person"), &schema, None)?
        .limit(0, Some(5))?
        .filter(col("id").gt(lit(5u32)))?
        .build()?;

    let sql = plan_to_sql(&plan)?;
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(&sql.to_string())?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let replanned = SqlToRel::new(&context).sql_statement_to_plan(statement)?;

    let displayed = replanned.display_indent().to_string();
    let filter_at = displayed
        .find("Filter:")
        .expect("re-planned SQL should still filter");
    let limit_at = displayed
        .find("Limit:")
        .expect("re-planned SQL should still limit");
    assert!(
        filter_at < limit_at,
        "the limit must stay below the filter, got:\n{displayed}"
    );

    Ok(())
}

/// A limited subtree that reads two relations cannot become a derived table
/// the outer predicate can still address: both qualifiers leave scope, and no
/// single name replaces them. Refuse, rather than reverse the two or emit a
/// predicate with nothing to bind to.
#[test]
fn test_filter_above_limit_over_a_join_is_refused() -> Result<()> {
    let left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);
    let right = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Int32, false),
    ]);

    let plan = LogicalPlanBuilder::from(table_scan(Some("a"), &left, None)?.build()?)
        .join(
            table_scan(Some("b"), &right, None)?.build()?,
            datafusion_expr::JoinType::Inner,
            (vec!["a.id"], vec!["b.id"]),
            None,
        )?
        .limit(0, Some(5))?
        .filter(col("a.name").eq(lit("x")))?
        .build()?;
    let error = plan_to_sql(&plan)
        .expect_err("a filter above a limit over a join cannot be unparsed");
    assert_contains!(error.to_string(), "limited input is a single table scan");

    Ok(())
}

/// A `SubqueryAlias` under the limit already supplies the name the outer
/// predicate is qualified by, so it is the name the derived table takes.
#[test]
fn test_filter_above_limit_keeps_a_subquery_alias() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let plan = table_scan(Some("t"), &schema, None)?
        .alias("x")?
        .limit(0, Some(5))?
        .filter(col("x.name").eq(lit("q")))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT x.id, x."name" FROM (SELECT * FROM t AS x LIMIT 5) AS x WHERE (x."name" = 'q')"#
    );

    Ok(())
}

/// A limit on one join input is that input's own, and the derived table it
/// becomes contributes only that input's columns to the enclosing `SELECT`
/// list. A wildcard there would expand to every relation in the `FROM`,
/// returning the other side's columns twice.
#[test]
fn test_filter_above_a_limited_join_input_keeps_the_join_schema() -> Result<()> {
    let left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);
    let right = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Int32, false),
    ]);

    let limited_left = table_scan(Some("a"), &left, Some(vec![0, 1]))?
        .limit(0, Some(5))?
        .build()?;
    let plan = LogicalPlanBuilder::from(limited_left)
        .join(
            table_scan(Some("b"), &right, Some(vec![0, 1]))?.build()?,
            datafusion_expr::JoinType::Inner,
            (vec!["a.id"], vec!["b.id"]),
            None,
        )?
        .filter(col("a.name").eq(lit("x")))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT a.id, a."name", b.id, b.age FROM (SELECT a.id, a."name" FROM a LIMIT 5) AS a INNER JOIN b ON a.id = b.id WHERE (a."name" = 'x')"#
    );

    Ok(())
}

/// The derived table's columns are named by the enclosing query, which only
/// works if the derived query names them the same way. A projection breaks
/// that: an unaliased expression is a column the derived query never names,
/// and two aliases differing only by a qualifier collapse onto one SQL name.
#[test]
fn test_filter_above_limit_over_a_projection_is_refused() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);

    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("a").add(col("b"))])?
        .limit(0, Some(5))?
        .filter(col("t.a + t.b").gt(lit(1i32)))?
        .build()?;
    let error = plan_to_sql(&plan)
        .expect_err("a filter above a limited projection cannot be unparsed");
    assert_contains!(error.to_string(), "limited input is a single table scan");

    Ok(())
}

/// A sort below the limit orders what the plan returns just as surely as one
/// above it, and a derived table does not carry its row order out. It is the
/// one clause that may wrap a scan and still not be safe to move inside.
#[test]
fn test_filter_above_a_limited_sort_is_refused() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let plan = table_scan(Some("t"), &schema, None)?
        .sort(vec![col("id").sort(true, false)])?
        .limit(0, Some(5))?
        .filter(col("id").eq(lit("a")))?
        .build()?;
    let error =
        plan_to_sql(&plan).expect_err("a filter above a limited sort cannot be unparsed");
    assert_contains!(error.to_string(), "limited input is a single table scan");

    Ok(())
}

/// A dialect that spells columns in full leaves the outer predicate qualified
/// by every part of the table's path, while a derived table can only be
/// aliased by one identifier. The predicate would be left naming a path that
/// is no longer in scope.
#[test]
fn test_filter_above_limit_is_refused_for_a_fully_qualified_column() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);
    let dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .with_identifier_quote_style('"')
        .build();

    let plan = table_scan(Some("catalog.schema.t"), &schema, None)?
        .limit(0, Some(5))?
        .filter(col("id").eq(lit("a")))?
        .build()?;
    let error = Unparser::new(&dialect)
        .plan_to_sql(&plan)
        .expect_err("a fully qualified predicate cannot survive the alias");
    assert_contains!(error.to_string(), "dialect that spells columns in full");

    // A bare table name has nothing to lose, so the same dialect renders it.
    let plan = table_scan(Some("t"), &schema, None)?
        .limit(0, Some(5))?
        .filter(col("id").eq(lit("a")))?
        .build()?;
    assert_snapshot!(
        Unparser::new(&dialect).plan_to_sql(&plan)?,
        @r#"SELECT "t"."id", "t"."name" FROM (SELECT * FROM "t" LIMIT 5) AS "t" WHERE ("t"."id" = 'a')"#
    );

    Ok(())
}

/// Join inputs are walked with one shared `SelectBuilder`, so a predicate on
/// it need not be an ancestor of the node being unparsed. A `HAVING` from one
/// input must not make the other input's limit unrenderable.
#[test]
fn test_a_sibling_having_does_not_refuse_the_other_inputs_limit() -> Result<()> {
    let left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);
    let right = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Int32, false),
    ]);

    let grouped_left = table_scan(Some("a"), &left, None)?
        .aggregate(vec![col("id")], vec![count(col("name"))])?
        .filter(col("COUNT(a.name)").gt(lit(1i64)))?
        .build()?;
    let limited_right = table_scan(Some("b"), &right, Some(vec![0, 1]))?
        .limit(0, Some(5))?
        .build()?;
    let plan = LogicalPlanBuilder::from(grouped_left)
        .join(
            limited_right,
            datafusion_expr::JoinType::Inner,
            (vec!["a.id"], vec!["b.id"]),
            None,
        )?
        .build()?;

    plan_to_sql(&plan).expect("a sibling's HAVING is not this limit's predicate");

    Ok(())
}

/// A scan can project no columns, and then there is no column list to name
/// the derived table's output with.
#[test]
fn test_filter_above_limit_over_an_empty_projection_is_refused() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);

    let plan = table_scan(Some("t"), &schema, Some(vec![]))?
        .limit(0, Some(5))?
        .filter(lit(true))?
        .build()?;
    let error = plan_to_sql(&plan)
        .expect_err("a limited scan with no columns cannot be unparsed");
    assert_contains!(error.to_string(), "projecting no columns");

    Ok(())
}

#[test]
fn test_join_filter_nested_under_null_extending_join() -> Result<()> {
    // When an enclosing RIGHT JOIN null-extends a nested left input, a predicate
    // from that input must not reach the SELECT-global `WHERE`: `WHERE` runs
    // after every join and would discard the preserved right-side rows. It
    // belongs in the enclosing join's `ON` because the left input is not
    // preserved. FULL JOIN differs because it preserves both inputs.
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let a = table_scan_with_filters(
        Some("a"),
        &schema,
        Some(vec![0]),
        vec![col("a.id").eq(lit("x"))],
    )?
    .build()?;
    let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;

    let nested_under_outer = |inner_join_type, outer_join_type| -> Result<String> {
        let inner = LogicalPlanBuilder::from(a.clone())
            .join(
                b.clone(),
                inner_join_type,
                (vec!["a.id"], vec!["b.id"]),
                None,
            )?
            .build()?;
        let outer = LogicalPlanBuilder::from(inner)
            .join(
                c.clone(),
                outer_join_type,
                (vec!["a.id"], vec!["c.id"]),
                None,
            )?
            .build()?;
        Ok(plan_to_sql(&outer)?.to_string())
    };

    assert_snapshot!(
        nested_under_outer(
            datafusion_expr::JoinType::Inner,
            datafusion_expr::JoinType::Right,
        )?,
        @"SELECT a.id, b.id, c.id FROM a INNER JOIN b ON a.id = b.id RIGHT OUTER JOIN c ON a.id = c.id AND (a.id = 'x')"
    );
    assert_snapshot!(
        nested_under_outer(
            datafusion_expr::JoinType::Left,
            datafusion_expr::JoinType::Right,
        )?,
        @"SELECT a.id, b.id, c.id FROM a LEFT OUTER JOIN b ON a.id = b.id RIGHT OUTER JOIN c ON a.id = c.id AND (a.id = 'x')"
    );

    // A FULL JOIN also null-extends its left input, but unlike a RIGHT JOIN it
    // preserves that input. Hoisting the predicate into ON would make
    // filtered-out left rows reappear as unmatched rows, and leaving it in
    // WHERE would discard the unmatched right rows the FULL JOIN preserves. The
    // predicate stays with the scan it filters, in a derived table of its own.
    assert_snapshot!(
        nested_under_outer(
            datafusion_expr::JoinType::Inner,
            datafusion_expr::JoinType::Full,
        )?,
        @"SELECT a.id, b.id, c.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a INNER JOIN b ON a.id = b.id FULL JOIN c ON a.id = c.id"
    );

    Ok(())
}

/// A `FULL JOIN` input that is itself a join keeps every scan filter in that
/// scan's own derived table, whatever the nested join's type and depth: the
/// nested join's `ON` and `WHERE` placements both belong to the enclosing
/// query, where `WHERE` would discard the rows the `FULL JOIN` preserves.
#[test]
fn full_join_input_that_is_a_join_keeps_its_scan_filters_scoped() -> Result<()> {
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let filtered = |name: &str| -> Result<LogicalPlan> {
        table_scan_with_filters(
            Some(name),
            &schema,
            Some(vec![0]),
            vec![col(format!("{name}.id")).eq(lit("x"))],
        )?
        .build()
    };
    let plain = |name: &str| -> Result<LogicalPlan> {
        table_scan(Some(name), &schema, Some(vec![0]))?.build()
    };
    let join = |left: LogicalPlan,
                right: LogicalPlan,
                join_type: datafusion_expr::JoinType,
                left_key: &str,
                right_key: &str|
     -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(left)
            .join(right, join_type, (vec![left_key], vec![right_key]), None)?
            .build()
    };
    use datafusion_expr::JoinType::{Full, Inner, Left, Right};

    // Both scans of the nested inner join carry a filter; each keeps its own.
    let plan = join(
        join(filtered("a")?, filtered("b")?, Inner, "a.id", "b.id")?,
        plain("c")?,
        Full,
        "a.id",
        "c.id",
    )?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a INNER JOIN (SELECT b.id FROM b WHERE (b.id = 'x')) AS b ON a.id = b.id FULL JOIN c ON a.id = c.id"
    );

    // A nested LEFT JOIN would route its non-preserved side's filter to `ON`
    // and its preserved side's to `WHERE`; below a FULL JOIN both stay scoped.
    let plan = join(
        join(filtered("a")?, filtered("b")?, Left, "a.id", "b.id")?,
        plain("c")?,
        Full,
        "a.id",
        "c.id",
    )?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a LEFT OUTER JOIN (SELECT b.id FROM b WHERE (b.id = 'x')) AS b ON a.id = b.id FULL JOIN c ON a.id = c.id"
    );

    // A nested RIGHT JOIN hoists what its left input contributes into its own
    // `ON`; with the filter scoped at the scan there is nothing to hoist.
    let plan = join(
        join(filtered("a")?, plain("b")?, Right, "a.id", "b.id")?,
        plain("c")?,
        Full,
        "a.id",
        "c.id",
    )?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a RIGHT OUTER JOIN b ON a.id = b.id FULL JOIN c ON a.id = c.id"
    );

    // Two levels down.
    let plan = join(
        join(
            join(filtered("a")?, plain("b")?, Inner, "a.id", "b.id")?,
            plain("c")?,
            Inner,
            "b.id",
            "c.id",
        )?,
        plain("d")?,
        Full,
        "c.id",
        "d.id",
    )?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id, d.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a INNER JOIN b ON a.id = b.id INNER JOIN c ON b.id = c.id FULL JOIN d ON c.id = d.id"
    );

    // A FULL JOIN nested in a FULL JOIN's input.
    let plan = join(
        join(filtered("a")?, plain("b")?, Full, "a.id", "b.id")?,
        plain("c")?,
        Full,
        "a.id",
        "c.id",
    )?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a FULL JOIN b ON a.id = b.id FULL JOIN c ON a.id = c.id"
    );

    // A predicate above the FULL JOIN is the enclosing query's own and stays
    // in its `WHERE`; only what the inputs contribute is kept out of it.
    let plan = LogicalPlanBuilder::from(join(
        join(filtered("a")?, plain("b")?, Inner, "a.id", "b.id")?,
        plain("c")?,
        Full,
        "a.id",
        "c.id",
    )?)
    .filter(col("c.id").eq(lit("y")))?
    .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a INNER JOIN b ON a.id = b.id FULL JOIN c ON a.id = c.id WHERE (c.id = 'y')"
    );

    // A projection the join walk cannot see past, over a filtered scan: the
    // projection is folded into the query and the scan keeps its filters in a
    // derived table of its own, directly under the FULL JOIN and inside a
    // nested join alike.
    let projected = |name: &str| -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(filtered(name)?)
            .project(vec![
                col(format!("{name}.id")),
                col(format!("{name}.id")).is_not_null().alias("present"),
            ])?
            .build()
    };
    let plan = join(projected("a")?, plain("c")?, Full, "a.id", "c.id")?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, a.id IS NOT NULL AS present, c.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a FULL JOIN c ON a.id = c.id"
    );
    let plan = join(
        join(projected("a")?, plain("b")?, Inner, "a.id", "b.id")?,
        plain("c")?,
        Full,
        "a.id",
        "c.id",
    )?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, a.id IS NOT NULL AS present, b.id, c.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a INNER JOIN b ON a.id = b.id FULL JOIN c ON a.id = c.id"
    );

    // Once the FULL JOIN's inputs are walked, a sibling join above it routes
    // its scan filters as it always did.
    let plan = join(
        join(
            join(filtered("a")?, plain("b")?, Inner, "a.id", "b.id")?,
            plain("c")?,
            Full,
            "a.id",
            "c.id",
        )?,
        filtered("d")?,
        Inner,
        "c.id",
        "d.id",
    )?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id, d.id FROM (SELECT a.id FROM a WHERE (a.id = 'x')) AS a INNER JOIN b ON a.id = b.id FULL JOIN c ON a.id = c.id INNER JOIN d ON c.id = d.id WHERE (d.id = 'x')"
    );

    Ok(())
}

/// The predicate above a `FULL JOIN` stays in place while the join's inputs are
/// walked: a row-limited input reads it to decide that it needs a scope of its
/// own. Taking it out for the walk would let the limit escape onto the
/// enclosing query. A mark join as the input is refused instead: the `EXISTS`
/// that would replace its mark is never NULL, but the mark is on a row the
/// FULL JOIN null-extends, so a null-sensitive predicate above the join would
/// answer differently.
#[test]
fn full_join_leaves_the_enclosing_predicate_in_place_for_its_inputs() -> Result<()> {
    use datafusion_expr::JoinType::{Full, LeftMark, Right};
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, true)]);
    let a = table_scan(Some("a"), &schema, Some(vec![0]))?.build()?;
    let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
    let x = table_scan(Some("x"), &schema, Some(vec![0]))?.build()?;

    // A limited input, and a predicate above the join, with no projection to
    // force the limit into a scope of its own.
    let limited = LogicalPlanBuilder::from(a.clone())
        .limit(0, Some(1))?
        .build()?;
    let plan = LogicalPlanBuilder::from(limited)
        .join(b.clone(), Full, (vec!["a.id"], vec!["b.id"]), None)?
        .filter(col("b.id").is_not_null())?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id FROM (SELECT a.id FROM a LIMIT 1) AS a FULL JOIN b ON a.id = b.id WHERE b.id IS NOT NULL"
    );

    // The same limited input one level down, on the left of a nested RIGHT
    // JOIN — whose hoist would otherwise set the predicate aside for its walk.
    let limited = LogicalPlanBuilder::from(a.clone())
        .limit(0, Some(1))?
        .build()?;
    let plan = LogicalPlanBuilder::from(limited)
        .join(b.clone(), Right, (vec!["a.id"], vec!["b.id"]), None)?
        .join(c.clone(), Full, (vec!["a.id"], vec!["c.id"]), None)?
        .filter(col("c.id").is_not_null())?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id FROM (SELECT a.id FROM a LIMIT 1) AS a RIGHT OUTER JOIN b ON a.id = b.id FULL JOIN c ON a.id = c.id WHERE c.id IS NOT NULL"
    );

    // A mark join as the FULL JOIN's input is refused, whatever reads the
    // mark: `WHERE x.mark` happens to treat NULL and FALSE alike, but
    // `WHERE NOT x.mark` keeps a null-extended row in the plan (NOT NULL is
    // NULL, dropped) and would keep it in SQL (NOT FALSE is TRUE), so the
    // shape is refused before the predicate is looked at.
    for predicate in [col("x.mark"), !col("x.mark"), col("x.mark").is_null()] {
        let marked = LogicalPlanBuilder::from(a.clone())
            .join(x.clone(), LeftMark, (vec!["a.id"], vec!["x.id"]), None)?
            .build()?;
        let plan = LogicalPlanBuilder::from(marked)
            .join(c.clone(), Full, (vec!["a.id"], vec!["c.id"]), None)?
            .filter(predicate)?
            .build()?;
        let error = plan_to_sql(&plan)
            .expect_err("a mark join as a FULL JOIN input must be refused");
        assert_contains!(
            error.to_string(),
            "Unparsing a semi, anti or mark join as a FULL JOIN input is not supported"
        );
    }

    Ok(())
}

/// A nested inner join's `ON` and `WHERE` are interchangeable only within the
/// scope holding both. Below a `FULL JOIN` the `WHERE` is the `FULL JOIN`'s, so
/// a conjunct carrying a subquery, which an inner join would otherwise move to
/// `WHERE` for the dialects that refuse it in `ON`, stays in `ON`.
#[test]
fn full_join_input_inner_join_keeps_its_subquery_conjunct_in_on() -> Result<()> {
    use datafusion_expr::JoinType::{Full, Inner};
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let a = table_scan(Some("a"), &schema, Some(vec![0]))?.build()?;
    let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
    let allowed = table_scan(Some("allowed"), &schema, Some(vec![0]))?
        .project(vec![col("allowed.id")])?
        .build()?;
    let inner = LogicalPlanBuilder::from(a)
        .join(
            b,
            Inner,
            (vec!["a.id"], vec!["b.id"]),
            Some(in_subquery(col("a.id"), Arc::new(allowed))),
        )?
        .build()?;
    let plan = LogicalPlanBuilder::from(inner.clone())
        .join(c.clone(), Full, (vec!["a.id"], vec!["c.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id FROM a INNER JOIN b ON a.id = b.id AND a.id IN (SELECT allowed.id FROM allowed) FULL JOIN c ON a.id = c.id"
    );

    // The same inner join not under a FULL JOIN still moves the conjunct.
    let plan = LogicalPlanBuilder::from(inner)
        .join(c, Inner, (vec!["a.id"], vec!["c.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id FROM a INNER JOIN b ON a.id = b.id INNER JOIN c ON a.id = c.id WHERE a.id IN (SELECT allowed.id FROM allowed)"
    );

    Ok(())
}

/// A predicate on a `FULL JOIN` input that no scan of the input applies has no
/// clause: `WHERE` discards the rows the `FULL JOIN` preserves. Refused rather
/// than emitted there.
#[test]
fn full_join_input_predicate_not_on_a_scan_is_refused() -> Result<()> {
    use datafusion_expr::JoinType::{Full, Left, LeftSemi};
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let a = table_scan(Some("a"), &schema, Some(vec![0]))?.build()?;
    let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
    let x = table_scan(Some("x"), &schema, Some(vec![0]))?.build()?;

    // A filter above the nested join, reading both of its sides.
    let filtered_join = LogicalPlanBuilder::from(a.clone())
        .join(b, Left, (vec!["a.id"], vec!["b.id"]), None)?
        .filter(col("a.id").not_eq(col("b.id")))?
        .build()?;
    let plan = LogicalPlanBuilder::from(filtered_join)
        .join(c.clone(), Full, (vec!["a.id"], vec!["c.id"]), None)?
        .build()?;
    let error = plan_to_sql(&plan).expect_err("the predicate has no clause");
    assert_contains!(
        error.to_string(),
        "predicate on a FULL JOIN input that is not applied by one of its table scans"
    );

    // A filtered scan reached through a row limit rather than a projection,
    // with no select list taken: the limited join input is derived under the
    // scan's own name, so its filters and its `LIMIT` both stay in that scope.
    let limited = table_scan_with_filters(
        Some("a"),
        &schema,
        Some(vec![0]),
        vec![col("a.id").eq(lit("x"))],
    )?
    .limit(0, Some(1))?
    .build()?;
    let plan = LogicalPlanBuilder::from(limited)
        .join(c.clone(), Full, (vec!["a.id"], vec!["c.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, c.id FROM (SELECT a.id FROM a WHERE (a.id = 'x') LIMIT 1) AS a FULL JOIN c ON a.id = c.id"
    );

    // A semi join's EXISTS is a predicate on the enclosing WHERE.
    let semi = LogicalPlanBuilder::from(a)
        .join(x, LeftSemi, (vec!["a.id"], vec!["x.id"]), None)?
        .build()?;
    let plan = LogicalPlanBuilder::from(semi)
        .join(c, Full, (vec!["a.id"], vec!["c.id"]), None)?
        .build()?;
    let error = plan_to_sql(&plan).expect_err("the EXISTS has no clause");
    assert_contains!(
        error.to_string(),
        "semi, anti or mark join as a FULL JOIN input is not supported"
    );

    Ok(())
}

/// The inner `Projection` may define an alias that only the `Sort` uses. Hoisting the
/// `Sort` drops that alias, so every reference to it -- including one nested inside a
/// larger sort expression -- has to be replaced by the expression it named.
#[test]
fn order_by_nested_reference_to_dropped_alias() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("age", DataType::Int64, false),
    ]);
    let plan = table_scan(Some("person"), &schema, None)?
        .project(vec![col("id"), (col("age") * lit(2)).alias("doubled")])?
        .sort(vec![(col("doubled") + lit(1)).sort(false, true)])?
        .project(vec![col("id")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT person.id FROM person ORDER BY ((person.age * 2) + 1) DESC NULLS FIRST"
    );

    Ok(())
}

#[test]
fn test_join_filter_nested_under_right_join_using() -> Result<()> {
    // USING cannot carry the predicate contributed by the non-preserved left
    // input. It must be downgraded to an equivalent ON constraint before the
    // predicate is appended; returning the predicate to the SELECT-global
    // WHERE would discard unmatched rows from the preserved right input.
    let id_schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let b_schema = Schema::new(vec![Field::new("b_id", DataType::Utf8, false)]);
    let a = table_scan_with_filters(
        Some("a"),
        &id_schema,
        Some(vec![0]),
        vec![col("a.id").eq(lit("x"))],
    )?
    .build()?;
    let b = table_scan(Some("b"), &b_schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("c"), &id_schema, Some(vec![0]))?.build()?;

    let inner = LogicalPlanBuilder::from(a)
        .join(
            b,
            datafusion_expr::JoinType::Inner,
            (vec!["a.id"], vec!["b.b_id"]),
            None,
        )?
        .build()?;
    let outer = LogicalPlanBuilder::from(inner)
        .join_using(
            c,
            datafusion_expr::JoinType::Right,
            vec![Column::new_unqualified("id")],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&outer)?,
        @"SELECT a.id, b.b_id, c.id FROM a INNER JOIN b ON a.id = b.b_id RIGHT OUTER JOIN c ON a.id = c.id AND (a.id = 'x')"
    );

    Ok(())
}

/// A `fetch` pushed into a join input bounds that input, not the join's output,
/// so it has to be emitted as a derived table. Dropping it asks the remote
/// engine for the whole table and joins over it.
#[test]
fn test_join_input_with_pushed_down_fetch() -> Result<()> {
    let schema_left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);
    let schema_right = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Int32, false),
    ]);

    let scan_with_fetch = |name: &'static str, schema: &Schema, filters: Vec<Expr>| {
        table_scan_with_filter_and_fetch(
            Some(name),
            schema,
            Some(vec![0, 1]),
            filters,
            Some(5),
        )
    };

    // Left input: filter and fetch both move into the subquery. Keeping the
    // filter outside would apply it after the limit, which returns fewer rows.
    let plan = LogicalPlanBuilder::from(
        scan_with_fetch(
            "left_table",
            &schema_left,
            vec![col("left_table.id").eq(lit("a"))],
        )?
        .build()?,
    )
    .join(
        table_scan(Some("right_table"), &schema_right, Some(vec![0, 1]))?.build()?,
        datafusion_expr::JoinType::Inner,
        (vec!["left_table.id"], vec!["right_table.id"]),
        None,
    )?
    .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM (SELECT left_table.id, left_table."name" FROM left_table WHERE (left_table.id = 'a') LIMIT 5) AS left_table INNER JOIN right_table ON left_table.id = right_table.id"#
    );

    // Right input: the same, on the other side of the join.
    let plan = LogicalPlanBuilder::from(
        table_scan(Some("left_table"), &schema_left, Some(vec![0, 1]))?.build()?,
    )
    .join(
        scan_with_fetch(
            "right_table",
            &schema_right,
            vec![col("right_table.age").gt(lit(30))],
        )?
        .build()?,
        datafusion_expr::JoinType::Inner,
        (vec!["left_table.id"], vec!["right_table.id"]),
        None,
    )?
    .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM left_table INNER JOIN (SELECT right_table.id, right_table.age FROM right_table WHERE (right_table.age > 30) LIMIT 5) AS right_table ON left_table.id = right_table.id"#
    );

    // A fetch with no filter still needs the subquery.
    let plan = LogicalPlanBuilder::from(
        scan_with_fetch("left_table", &schema_left, vec![])?.build()?,
    )
    .join(
        table_scan(Some("right_table"), &schema_right, Some(vec![0, 1]))?.build()?,
        datafusion_expr::JoinType::Inner,
        (vec!["left_table.id"], vec!["right_table.id"]),
        None,
    )?
    .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM (SELECT left_table.id, left_table."name" FROM left_table LIMIT 5) AS left_table INNER JOIN right_table ON left_table.id = right_table.id"#
    );

    // Both inputs limited: each gets its own subquery.
    let plan = LogicalPlanBuilder::from(
        scan_with_fetch("left_table", &schema_left, vec![])?.build()?,
    )
    .join(
        scan_with_fetch("right_table", &schema_right, vec![])?.build()?,
        datafusion_expr::JoinType::Inner,
        (vec!["left_table.id"], vec!["right_table.id"]),
        None,
    )?
    .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM (SELECT left_table.id, left_table."name" FROM left_table LIMIT 5) AS left_table INNER JOIN (SELECT right_table.id, right_table.age FROM right_table LIMIT 5) AS right_table ON left_table.id = right_table.id"#
    );

    Ok(())
}

/// The clause a filter belongs in depends on the join type, but a limited input
/// is always its own subquery — including on a side whose filter would
/// otherwise have to stay in `ON`, and on a side of a `FULL JOIN`.
#[test]
fn test_outer_join_input_with_pushed_down_fetch() -> Result<()> {
    let schema_left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);
    let schema_right = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Int32, false),
    ]);

    let mut rendered = String::new();
    for join_type in [
        datafusion_expr::JoinType::Left,
        datafusion_expr::JoinType::Right,
        datafusion_expr::JoinType::Full,
    ] {
        let plan = LogicalPlanBuilder::from(
            table_scan(Some("left_table"), &schema_left, Some(vec![0, 1]))?.build()?,
        )
        .join(
            table_scan_with_filter_and_fetch(
                Some("right_table"),
                &schema_right,
                Some(vec![0, 1]),
                vec![col("right_table.age").gt(lit(30))],
                Some(5),
            )?
            .build()?,
            join_type,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;

        rendered.push_str(&plan_to_sql(&plan)?.to_string());
        rendered.push('\n');
    }

    // In all three the filter and the limit are inside the subquery: nothing is
    // left for the enclosing `ON` or `WHERE` to re-apply after the limit.
    assert_snapshot!(
        rendered,
        @r#"
    SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM left_table LEFT OUTER JOIN (SELECT right_table.id, right_table.age FROM right_table WHERE (right_table.age > 30) LIMIT 5) AS right_table ON left_table.id = right_table.id
    SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM left_table RIGHT OUTER JOIN (SELECT right_table.id, right_table.age FROM right_table WHERE (right_table.age > 30) LIMIT 5) AS right_table ON left_table.id = right_table.id
    SELECT left_table.id, left_table."name", right_table.id, right_table.age FROM left_table FULL JOIN (SELECT right_table.id, right_table.age FROM right_table WHERE (right_table.age > 30) LIMIT 5) AS right_table ON left_table.id = right_table.id
    "#
    );

    Ok(())
}

/// An aliased scan keeps its alias, so the columns the enclosing query
/// references still resolve.
#[test]
fn test_aliased_join_input_with_pushed_down_fetch() -> Result<()> {
    let schema_left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);
    let schema_right = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Int32, false),
    ]);

    let plan = LogicalPlanBuilder::from(
        table_scan_with_filter_and_fetch(
            Some("left_table"),
            &schema_left,
            Some(vec![0, 1]),
            vec![col("left_table.id").eq(lit("a"))],
            Some(5),
        )?
        .alias("l")?
        .build()?,
    )
    .join(
        table_scan(Some("right_table"), &schema_right, Some(vec![0, 1]))?.build()?,
        datafusion_expr::JoinType::Inner,
        (vec!["l.id"], vec!["right_table.id"]),
        None,
    )?
    .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT l.id, l."name", right_table.id, right_table.age FROM (SELECT l.id, l."name" FROM left_table AS l WHERE (l.id = 'a') LIMIT 5) AS l INNER JOIN right_table ON l.id = right_table.id"#
    );

    Ok(())
}

/// Text alone does not prove the limit survived: plan the generated SQL back
/// and check that the limit is still bound to the one input, above that scan
/// and below the join.
#[test]
fn test_join_input_fetch_survives_replanning() -> Result<()> {
    let schema_j1 = Schema::new(vec![
        Field::new("j1_id", DataType::Int32, false),
        Field::new("j1_string", DataType::Utf8, false),
    ]);
    let schema_j2 = Schema::new(vec![
        Field::new("j2_id", DataType::Int32, false),
        Field::new("j2_string", DataType::Utf8, false),
    ]);

    let plan = LogicalPlanBuilder::from(
        table_scan_with_filter_and_fetch(
            Some("j1"),
            &schema_j1,
            Some(vec![0, 1]),
            vec![col("j1.j1_id").gt(lit(1))],
            Some(5),
        )?
        .build()?,
    )
    .join(
        table_scan(Some("j2"), &schema_j2, Some(vec![0, 1]))?.build()?,
        datafusion_expr::JoinType::Inner,
        (vec!["j1.j1_id"], vec!["j2.j2_id"]),
        None,
    )?
    .build()?;

    let sql = plan_to_sql(&plan)?;
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(&sql.to_string())?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let replanned = SqlToRel::new(&context).sql_statement_to_plan(statement)?;

    assert_snapshot!(
        replanned,
        @r"
    Projection: j1.j1_id, j1.j1_string, j2.j2_id, j2.j2_string
      Inner Join:  Filter: j1.j1_id = j2.j2_id
        SubqueryAlias: j1
          Limit: skip=0, fetch=5
            Projection: j1.j1_id, j1.j1_string
              Filter: j1.j1_id > Int64(1)
                TableScan: j1
        TableScan: j2
    "
    );

    Ok(())
}

/// The scan applies its own filters before its `fetch`; a `Filter` node above
/// the scan applies afterwards. Both end up in the derived table, but they
/// cannot share one `SELECT` — `WHERE` is evaluated before `LIMIT`, so a
/// single scope would silently filter first.
#[test]
fn test_join_input_filter_above_pushed_down_fetch() -> Result<()> {
    let schema_left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let schema_right = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Int32, false),
    ]);

    let left = table_scan_with_filter_and_fetch(
        Some("left_table"),
        &schema_left,
        Some(vec![0, 1]),
        vec![col("left_table.v").gt(lit(1))],
        Some(5),
    )?
    .filter(col("left_table.id").eq(lit("a")))?
    .build()?;

    let plan = LogicalPlanBuilder::from(left)
        .join(
            table_scan(Some("right_table"), &schema_right, Some(vec![0, 1]))?.build()?,
            datafusion_expr::JoinType::Inner,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, left_table.v, right_table.id, right_table.age FROM (SELECT * FROM (SELECT left_table.id, left_table.v FROM left_table WHERE (left_table.v > 1) LIMIT 5) AS left_table WHERE (left_table.id = 'a')) AS left_table INNER JOIN right_table ON left_table.id = right_table.id"#
    );

    Ok(())
}

/// A scan filter may name a column the projection prunes. Rebuilding the input
/// keeps the original projection and lets the filter reference the wider source
/// schema, which is what SQL allows too.
#[test]
fn test_join_input_fetch_with_pruned_filter_column() -> Result<()> {
    let schema_left = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
    ]);
    let schema_right = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);

    let left = table_scan_with_filter_and_fetch(
        Some("left_table"),
        &schema_left,
        Some(vec![0]),
        vec![col("left_table.name").eq(lit("x"))],
        Some(5),
    )?
    .build()?;

    let plan = LogicalPlanBuilder::from(left)
        .join(
            table_scan(Some("right_table"), &schema_right, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            (vec!["left_table.id"], vec!["right_table.id"]),
            None,
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT left_table.id, right_table.id FROM (SELECT left_table.id FROM left_table WHERE (left_table."name" = 'x') LIMIT 5) AS left_table INNER JOIN right_table ON left_table.id = right_table.id"#
    );

    Ok(())
}

#[test]
fn test_filter_on_unnamed_projection_output_binds() -> Result<()> {
    // A `Filter` whose predicate references a `Projection` output that the
    // projection does not name. The projected expression carries the logical
    // name `t.a + t.b`, which is not an identifier any relation exposes, so
    // emitting it as one produces SQL no engine can bind.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b"))])?
        .filter(col("t.a + t.b").gt(lit(1)))?
        .build()?;

    let sql = plan_to_sql(&plan)?;
    assert_snapshot!(sql, @r#"SELECT (t.a + t.b) FROM t WHERE ((t.a + t.b) > 1)"#);
    Ok(())
}

#[test]
fn test_filter_on_aliased_projection_output_is_inlined() -> Result<()> {
    // An alias names the output in the `SELECT` list, but a `WHERE` in the same
    // `SELECT` binds against the relations read, not against that list —
    // PostgreSQL and MySQL reject `WHERE (s > 1)` outright, and the engines that
    // accept it resolve it by repeating the expression. So the expression is
    // inlined, exactly as for an output the projection leaves unnamed.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);

    let aliased = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b")).alias("s")])?
        .filter(col("s").gt(lit(1)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&aliased)?,
        @r#"SELECT (t.a + t.b) AS s FROM t WHERE ((t.a + t.b) > 1)"#
    );

    // A renamed column is an alias too: `WHERE (s > 1)` would not bind, and the
    // column it renames is what the relation carries.
    let renamed = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").alias("s")])?
        .filter(col("s").gt(lit(1)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&renamed)?,
        @r#"SELECT t.a AS s FROM t WHERE (t.a > 1)"#
    );
    Ok(())
}

#[test]
fn test_filter_on_bare_column_projection_output_is_unchanged() -> Result<()> {
    // A bare column keeps the name it already had, which the relation carries,
    // so there is nothing to repair.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let bare_column = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a")])?
        .filter(col("t.a").gt(lit(1)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&bare_column)?,
        @r#"SELECT t.a FROM t WHERE (t.a > 1)"#
    );
    Ok(())
}

#[test]
fn test_filter_on_unnamed_projection_output_used_twice() -> Result<()> {
    // Every reference to the output is inlined, not just the first.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b"))])?
        .filter(
            col("t.a + t.b")
                .gt(lit(1))
                .and(col("t.a + t.b").lt(lit(10))),
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT (t.a + t.b) FROM t WHERE (((t.a + t.b) > 1) AND ((t.a + t.b) < 10))"#
    );
    Ok(())
}

#[test]
fn test_stacked_filters_on_unnamed_projection_output() -> Result<()> {
    // Stacked filters collapse into one `WHERE`, so the projection is still the
    // one this predicate refers to and both predicates are repaired.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b"))])?
        .filter(col("t.a + t.b").gt(lit(1)))?
        .filter(col("t.a + t.b").lt(lit(10)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT (t.a + t.b) FROM t WHERE ((t.a + t.b) < 10) AND ((t.a + t.b) > 1)"#
    );
    Ok(())
}

/// The volatile call the cases below project.
fn random() -> Expr {
    datafusion_functions::math::random().call(vec![])
}

fn assert_volatile_exists_build_refused(
    plan: &LogicalPlan,
    dialect: &dyn UnparserDialect,
) {
    match Unparser::new(dialect).plan_to_sql(plan) {
        Ok(sql) => panic!("volatile build needs independent materialization: {sql}"),
        Err(error) => {
            assert_contains!(error.to_string(), "volatile build");
        }
    }
}

/// `Projection(<table>.a, random() AS r)` over a one-column scan of `table`: the
/// projection whose output `r` the cases below filter on.
fn volatile_projection(table: &str) -> Result<LogicalPlanBuilder> {
    table_scan(Some(table), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col(format!("{table}.a")), random().alias("r")])
}

#[test]
fn test_filter_on_unnamed_volatile_projection_output_is_scoped() -> Result<()> {
    // A volatile output has no faithful form in the `SELECT` that computes it.
    // The `WHERE` cannot read the `SELECT` list's name for it, and repeating the
    // expression there draws a second value, so the predicate would filter on a
    // value the `SELECT` list never showed. The projection therefore becomes a
    // derived table, whose output the predicate reads by name from the `SELECT`
    // above it: one evaluation, and a reference that binds.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![random()])?
        .filter(col("random()").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "random()" FROM (SELECT random() AS "random()" FROM t) WHERE ("random()" > 0.5)"#
    );
    Ok(())
}

#[test]
fn test_filter_on_aliased_volatile_projection_output_is_scoped() -> Result<()> {
    // The alias is what the enclosing `SELECT` reads the output by. This is the
    // shape `SELECT * FROM (SELECT a, random() AS r FROM t) WHERE r > 0.5` plans
    // to, since the optimizer cannot push a filter through a volatile
    // projection: emitted beside the projection as `WHERE (r > 0.5)`, PostgreSQL
    // rejects the alias and SQLite and DuckDB evaluate `random()` again for it,
    // returning rows whose `r` the predicate never saw.
    let plan = volatile_projection("t")?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE (r > 0.5)"
    );
    Ok(())
}

#[test]
fn test_filter_on_volatile_projection_output_over_a_limit_is_scoped() -> Result<()> {
    // The bound below the projection keeps its own scope, and the projection
    // still gets the one the predicate needs above it.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .limit(0, Some(5))?
        .project(vec![col("t.a"), random().alias("r")])?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT derived_limit.a, random() AS r FROM t AS derived_limit LIMIT 5) AS t WHERE (r > 0.5)"
    );
    Ok(())
}

#[test]
fn test_filter_on_volatile_output_reads_its_other_references_from_the_scope() -> Result<()>
{
    // Every reference in the predicate now reads from the derived table, so a
    // reference still qualified by the relation inside it — `t.a` — would bind to
    // nothing. It is unqualified along with the volatile one. An outer reference
    // names an enclosing query rather than this one, and keeps its qualifier.
    let plan = volatile_projection("t")?
        .filter(
            col("t.a")
                .gt(lit(1))
                .and(col("r").gt(lit(0.5)))
                .and(col("r").lt(out_ref_col(DataType::Float64, "o.x"))),
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE (((a > 1) AND (r > 0.5)) AND (r < o.x))"
    );
    Ok(())
}

#[test]
fn test_filter_on_volatile_output_refuses_two_outputs_of_one_name() -> Result<()> {
    // Two outputs that differ only by qualifier cannot be told apart once the
    // derived table has replaced the qualifiers, so the shape is refused rather
    // than emitted with an ambiguous reference.
    let schema = int32_schema(&["a"]);
    let plan = table_scan(Some("t1"), &schema, Some(vec![0]))?
        .join_on(
            table_scan(Some("t2"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("t1.a").eq(col("t2.a"))],
        )?
        .project(vec![col("t1.a"), col("t2.a"), random().alias("r")])?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    let err = plan_to_sql(&plan).expect_err("two outputs named a must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the projection has two outputs named a"
    );
    Ok(())
}

#[test]
fn test_subquery_alias_filter_on_volatile_output_derives_the_alias() -> Result<()> {
    // `SELECT * FROM (SELECT a, random() AS r FROM t) sq WHERE sq.r > 0.5`. The
    // alias pushdown would fold the projection into the enclosing `SELECT` and
    // requalify the reference as `sq.r`, a column no relation exposes. A volatile
    // output declines the pushdown, so the aliased plan is emitted as the derived
    // table it names, with the predicate reading `r` from outside it.
    let plan = volatile_projection("t")?
        .filter(col("r").gt(lit(0.5)))?
        .alias("sq")?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT * FROM (SELECT t.a, random() AS r FROM t) AS sq WHERE (r > 0.5)"#
    );
    Ok(())
}

#[test]
fn test_subquery_alias_filter_on_aliased_projection_output_is_inlined() -> Result<()> {
    // The same pushdown, on an output that can be repeated: the expression is
    // inlined before the alias rewriter requalifies its columns, so the predicate
    // reads the relation the folded `SELECT` actually has.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b")).alias("s")])?
        .filter(col("s").gt(lit(1)))?
        .alias("sq")?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT (sq.a + sq.b) AS s FROM (SELECT sq.a, sq.b FROM t AS sq) AS sq WHERE ((sq.a + sq.b) > 1)"#
    );
    Ok(())
}

/// `Projection(t.a, random() AS r)` with two filters stacked on it, `first` nearer
/// the projection and `second` above it.
fn stacked_filters_over_volatile_projection(
    first: Expr,
    second: Expr,
) -> Result<LogicalPlan> {
    volatile_projection("t")?
        .filter(first)?
        .filter(second)?
        .build()
}

#[test]
fn test_stacked_filters_on_a_volatile_projection_output_are_scoped_together() -> Result<()>
{
    // The stack is emitted as one `WHERE`, so every filter in it moves above the
    // derived table with the one that reads the volatile output — a filter left
    // beside the projection would put `t.a` in a `WHERE` whose `FROM` no longer
    // exposes `t`. Whichever of the two reads the volatile output.
    let volatile_on_top = stacked_filters_over_volatile_projection(
        col("t.a").gt(lit(1)),
        col("r").gt(lit(0.5)),
    )?;
    assert_snapshot!(
        plan_to_sql(&volatile_on_top)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE ((r > 0.5) AND (a > 1))"
    );

    let volatile_below = stacked_filters_over_volatile_projection(
        col("r").gt(lit(0.5)),
        col("t.a").gt(lit(1)),
    )?;
    assert_snapshot!(
        plan_to_sql(&volatile_below)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE ((a > 1) AND (r > 0.5))"
    );
    Ok(())
}

#[test]
fn test_filter_on_volatile_output_holding_a_subquery_is_refused() -> Result<()> {
    // A subquery in the predicate may correlate against the relation the derived
    // table would hide, and its outer references cannot be told from ones that
    // reach further out, so the shape is refused rather than rebound blindly.
    let schema = int32_schema(&["a"]);
    let subquery = Arc::new(table_scan(Some("u"), &schema, Some(vec![0]))?.build()?);
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a"), random().alias("r")])?
        .filter(col("r").gt(lit(0.5)).and(exists(subquery)))?
        .build()?;

    let err =
        plan_to_sql(&plan).expect_err("a predicate holding a subquery must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the predicate holds a subquery"
    );
    Ok(())
}

/// The refusal a dialect whose derived tables do not fix a volatile value must produce
/// for every shape that would read one through a derived table, spelled once.
const VOLATILE_SCOPE_REFUSAL: &str = "This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported for this dialect: its engine evaluates the expression again for the predicate instead of reading the value the SELECT list produced, and would return rows the predicate should have excluded";

#[test]
fn test_filter_on_volatile_output_is_refused_where_a_derived_table_does_not_fix_it()
-> Result<()> {
    // SQLite flattens the derived table and evaluates `random()` again for the
    // predicate, and MySQL merges it the same way, so the scope that repairs the
    // shape elsewhere returns wrong rows there. Every route to that scope is
    // refused on such a dialect: the filter that would build it, the filter
    // already above a derived projection, and the alias pushdown that would
    // otherwise decline into one.
    for dialect in [
        &SqliteDialect {} as &dyn UnparserDialect,
        &UnparserMySqlDialect {},
    ] {
        refuses_every_route_to_the_volatile_scope(dialect)?;
    }
    Ok(())
}

fn refuses_every_route_to_the_volatile_scope(
    dialect: &dyn UnparserDialect,
) -> Result<()> {
    let unparser = Unparser::new(dialect);
    let projection = || volatile_projection("t");

    let scoped_here = projection()?.filter(col("r").gt(lit(0.5)))?.build()?;
    let err = unparser
        .plan_to_sql(&scoped_here)
        .expect_err("a filter that would build the scope must be refused");
    assert_eq!(err.to_string(), VOLATILE_SCOPE_REFUSAL);

    let already_derived = projection()?
        .filter(col("r").gt(lit(0.5)))?
        .project(vec![col("t.a")])?
        .build()?;
    let err = unparser
        .plan_to_sql(&already_derived)
        .expect_err("a filter above a derived projection must be refused");
    assert_eq!(err.to_string(), VOLATILE_SCOPE_REFUSAL);

    let aliased = projection()?
        .filter(col("r").gt(lit(0.5)))?
        .alias("sq")?
        .build()?;
    let err = unparser.plan_to_sql(&aliased).expect_err(
        "an alias pushdown that would decline into the scope must be refused",
    );
    assert_eq!(err.to_string(), VOLATILE_SCOPE_REFUSAL);

    // The filter above the alias, under a taken SELECT list: the shape Spice's
    // federation path presents for `SELECT * FROM (…) sq WHERE sq.r > 0.5`.
    let above_the_alias = projection()?
        .alias("sq")?
        .filter(col("sq.r").gt(lit(0.5)))?
        .project(vec![col("sq.a"), col("sq.r")])?
        .build()?;
    let err = unparser
        .plan_to_sql(&above_the_alias)
        .expect_err("a filter above the alias reading the output must be refused");
    assert_eq!(err.to_string(), VOLATILE_SCOPE_REFUSAL);

    // The filter above the alias with the list free: scoped here, and gated.
    let above_the_alias_free_list = projection()?
        .alias("sq")?
        .filter(col("sq.r").gt(lit(0.5)))?
        .build()?;
    let err = unparser.plan_to_sql(&above_the_alias_free_list).expect_err(
        "a filter above the alias under a free list reading the output must be refused",
    );
    assert_eq!(err.to_string(), VOLATILE_SCOPE_REFUSAL);

    // The filter below an unfetched sort: lowered beneath it, and gated.
    let below_a_sort = projection()?
        .sort(vec![col("t.a").sort(true, true)])?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;
    let err = unparser
        .plan_to_sql(&below_a_sort)
        .expect_err("a filter below a sort reading the output must be refused");
    assert_eq!(err.to_string(), VOLATILE_SCOPE_REFUSAL);

    // The filter above a DISTINCT: read through it, and gated.
    let above_a_distinct = projection()?
        .distinct()?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;
    let err = unparser
        .plan_to_sql(&above_a_distinct)
        .expect_err("a filter above a DISTINCT reading the output must be refused");
    assert_eq!(err.to_string(), VOLATILE_SCOPE_REFUSAL);
    Ok(())
}

#[test]
fn test_filter_above_a_subquery_alias_on_a_volatile_output_binds_to_the_alias()
-> Result<()> {
    // The same shape on a dialect whose derived tables fix the value: the alias arm
    // derives the projection and the filter reads `sq.r` from it, evaluated once, so
    // nothing needs rewriting — only the dialect gate above applies.
    let plan = volatile_projection("t")?
        .alias("sq")?
        .filter(col("sq.r").gt(lit(0.5)))?
        .project(vec![col("sq.a"), col("sq.r")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT sq.a, sq.r FROM (SELECT sq.a, random() AS r FROM t AS sq) AS sq WHERE (sq.r > 0.5)"#
    );
    Ok(())
}

#[test]
fn test_filter_on_a_scalar_subquery_output_is_scoped() -> Result<()> {
    // `Expr::is_volatile` does not look inside a subquery, so `(SELECT random())`
    // reads as repeatable while repeating it draws a second value. An output
    // holding a subquery is therefore never inlined: it takes the scope a
    // volatile output takes, and is evaluated once.
    let schema = int32_schema(&["a"]);
    let random_row = table_scan(Some("u"), &schema, Some(vec![0]))?
        .project(vec![random()])?
        .build()?;
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![
            col("t.a"),
            scalar_subquery(Arc::new(random_row)).alias("r"),
        ])?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, (SELECT random() FROM u) AS r FROM t) AS t WHERE (r > 0.5)"
    );
    Ok(())
}

#[test]
fn test_subquery_alias_filter_under_a_projection_keeps_the_output_reference() -> Result<()>
{
    // With the enclosing SELECT list already taken, the aliased projection becomes
    // a derived table exposing `s`, so the predicate keeps reading `s` — inlining
    // `sq.a + sq.b` there would name columns the derived table hides.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b")).alias("s")])?
        .filter(col("s").gt(lit(1)))?
        .alias("sq")?
        .project(vec![col("sq.s")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT sq.s FROM (SELECT (sq.a + sq.b) AS s FROM t AS sq) AS sq WHERE (sq.s > 1)"#
    );
    Ok(())
}

#[test]
fn test_clauses_above_a_scoped_filter_read_the_derived_outputs() -> Result<()> {
    // A sort above the stack has already put `ORDER BY (t.a + 1)` on the query
    // before the stack is found to need the scope; the filter above that sort
    // joins the stack beneath it. The ORDER BY was written against `t`, which the
    // derived table now hides, so it is re-pointed at the derived outputs along
    // with the predicates.
    let plan = volatile_projection("t")?
        .filter(col("r").gt(lit(0.5)))?
        .sort(vec![col("t.a").add(lit(1)).sort(true, false)])?
        .filter(col("t.a").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE ((a > 1) AND (r > 0.5)) ORDER BY (a + 1) ASC NULLS LAST"
    );
    Ok(())
}

#[test]
fn test_filter_on_volatile_output_is_refused_inside_a_join_input() -> Result<()> {
    // A join walks both inputs into one SELECT, so the derived table the scope
    // builds would sit beside `u`: the `ON` would still name the hidden `t`, and
    // `a` is exposed by both sides. Refused rather than emitted ambiguous.
    let schema = int32_schema(&["a"]);
    let left = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a"), random().alias("r")])?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;
    let joined = LogicalPlanBuilder::from(left).join_on(
        table_scan(Some("u"), &schema, Some(vec![0]))?.build()?,
        datafusion_expr::JoinType::Inner,
        vec![col("t.a").eq(col("u.a"))],
    )?;

    let err = plan_to_sql(&joined.clone().build()?)
        .expect_err("a scoped join input must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the projection is an input of a join"
    );

    // An enclosing projection takes the SELECT list first, and the input projection
    // becomes a derived table beside `u` all the same — the predicate would land in
    // the shared `WHERE` as a bare `r`, so the refusal must not depend on the list
    // being free.
    let err = plan_to_sql(&joined.project(vec![col("t.a"), col("u.a")])?.build()?)
        .expect_err("a scoped join input under a projection must be refused too");
    assert!(
        err.to_string()
            .ends_with("when the projection is an input of a join"),
        "{err}"
    );
    Ok(())
}

#[test]
fn test_filter_on_volatile_output_is_refused_under_a_clause_holding_a_subquery()
-> Result<()> {
    // A filter above the DISTINCT has already put `t.a > 1 AND EXISTS (...)` in
    // the WHERE. The rewrite that re-points clauses at the derived table skips an
    // expression holding a subquery, so `t.a` there would keep naming the hidden
    // relation — refused, rather than emitted unbindable.
    let schema = int32_schema(&["a"]);
    let subquery = Arc::new(table_scan(Some("u"), &schema, Some(vec![0]))?.build()?);
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a"), random().alias("r")])?
        .filter(col("r").gt(lit(0.5)))?
        .distinct()?
        .filter(col("t.a").gt(lit(1)).and(exists(subquery)))?
        .build()?;

    let err =
        plan_to_sql(&plan).expect_err("a subquery in a clause above must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when a clause above it holds a subquery"
    );
    Ok(())
}

#[test]
fn test_filter_holding_a_subquery_above_a_sort_joins_the_stack_and_is_refused()
-> Result<()> {
    // The same filter above a sort is lowered beneath it, into the stack over the
    // projection, where the scope refuses a predicate holding a subquery itself.
    let schema = int32_schema(&["a"]);
    let subquery = Arc::new(table_scan(Some("u"), &schema, Some(vec![0]))?.build()?);
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a"), random().alias("r")])?
        .filter(col("r").gt(lit(0.5)))?
        .sort(vec![col("t.a").sort(true, false)])?
        .filter(col("t.a").gt(lit(1)).and(exists(subquery)))?
        .build()?;

    let err =
        plan_to_sql(&plan).expect_err("a subquery in the lowered stack must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the predicate holds a subquery"
    );
    Ok(())
}

#[test]
fn test_filter_on_volatile_output_is_refused_on_an_exists_build_side() -> Result<()> {
    // The EXISTS body is built with a builder of its own and the correlation
    // `t.a = u.a` is appended after it, so a scoped build side would leave that
    // predicate naming the `u` the derived table hides. Refused, for semi and
    // anti joins alike.
    let schema = int32_schema(&["a"]);
    for join_type in [
        datafusion_expr::JoinType::LeftSemi,
        datafusion_expr::JoinType::LeftAnti,
    ] {
        let build = table_scan(Some("u"), &schema, Some(vec![0]))?
            .project(vec![col("u.a"), random().alias("r")])?
            .filter(col("r").gt(lit(0.5)))?
            .build()?;
        let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
            .join_on(build, join_type, vec![col("t.a").eq(col("u.a"))])?
            .build()?;

        let err =
            plan_to_sql(&plan).expect_err("a scoped EXISTS build side must be refused");
        assert_eq!(
            err.to_string(),
            "This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the projection is the build side of an EXISTS-style join",
            "{join_type:?}"
        );
    }
    Ok(())
}

#[test]
fn test_derived_table_filter_on_a_named_output_is_inlined() -> Result<()> {
    // Naming a derived table's unnamed outputs happens before the derived plan is
    // unparsed, so the filter inside it meets the output as an alias. It is
    // inlined all the same: `WHERE ("t.a + t.b" > 1)` beside the `SELECT` list
    // that names it does not bind (spiceai/spiceai#13445).
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b"))])?
        .filter(col("t.a + t.b").gt(lit(1)))?
        .limit(0, Some(5))?
        .project(vec![col("t.a + t.b")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "t.a + t.b" FROM (SELECT (t.a + t.b) AS "t.a + t.b" FROM t WHERE ((t.a + t.b) > 1) LIMIT 5)"#
    );
    Ok(())
}

#[test]
fn test_derived_projection_output_is_named() -> Result<()> {
    // The `Filter` sits above the projection rather than beside it, so the
    // projection becomes a derived table and the predicate keeps the reference
    // instead of inlining what produces it. The reference is the output's logical
    // name, which the derived table only carries once the projection names it.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b"))])?
        .filter(col("t.a + t.b").gt(lit(1)))?
        .project(vec![col("t.a + t.b")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "t.a + t.b" FROM (SELECT (t.a + t.b) AS "t.a + t.b" FROM t) WHERE ("t.a + t.b" > 1)"#
    );
    Ok(())
}

#[test]
fn test_derived_limit_output_is_named() -> Result<()> {
    // A row limit puts the projection in a scope of its own for a reason of its
    // own, and the outer reference is unbindable there for the same reason.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b"))])?
        .limit(0, Some(5))?
        .project(vec![col("t.a + t.b")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_limit."t.a + t.b" FROM (SELECT (derived_limit.a + derived_limit.b) AS "t.a + t.b" FROM t AS derived_limit) AS derived_limit LIMIT 5"#
    );
    Ok(())
}

#[test]
fn test_derived_literal_output_is_named() -> Result<()> {
    // A literal is named by the engine too, so a reference to one from the
    // enclosing scope needs the same repair.
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![lit(1)])?
        .filter(col("Int32(1)").gt(lit(0)))?
        .project(vec![col("Int32(1)")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "Int32(1)" FROM (SELECT 1 AS "Int32(1)" FROM t) WHERE ("Int32(1)" > 0)"#
    );
    Ok(())
}

#[test]
fn test_derived_volatile_output_is_named_and_evaluated_once() -> Result<()> {
    // A volatile output is left in place rather than inlined, since inlining
    // evaluates it a second time and answers the query with rows the `SELECT`
    // list never saw. Naming the output binds the reference *and* keeps the
    // single evaluation, so the scope the derived table provides repairs the
    // case that inlining cannot.
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![random()])?
        .filter(col("random()").gt(lit(0.5)))?
        .project(vec![col("random()")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "random()" FROM (SELECT random() AS "random()" FROM t) WHERE ("random()" > 0.5)"#
    );
    Ok(())
}

#[test]
fn test_derived_output_under_sort_and_distinct_is_named() -> Result<()> {
    // The nodes between the derived table and the projection carry the output's
    // name out unchanged, so the projection below is still the one that has to
    // name it — including for the `ORDER BY` inside the derived table, which
    // refers to the output by the same name the enclosing scope does.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b"))])?
        .distinct()?
        .sort(vec![col("t.a + t.b").sort(true, false)])?
        .limit(0, Some(5))?
        .project(vec![col("t.a + t.b")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "t.a + t.b" FROM (SELECT DISTINCT (t.a + t.b) AS "t.a + t.b" FROM t ORDER BY "t.a + t.b" ASC NULLS LAST LIMIT 5)"#
    );
    Ok(())
}

#[test]
fn test_derived_output_under_subquery_alias_is_named() -> Result<()> {
    // The subquery alias renames the relation, not the output, so the name the
    // enclosing scope uses is still the one the projection reports — and the
    // requalification of the expression onto the alias happens after the output
    // has been named, so the two do not have to agree on the expression's spelling.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = LogicalPlanBuilder::from(
        table_scan(Some("t"), &schema, Some(vec![0, 1]))?
            .project(vec![col("t.a").add(col("t.b"))])?
            .alias("s")?
            .build()?,
    )
    .limit(0, Some(5))?
    .project(vec![Expr::Column(Column::new(
        Some(TableReference::bare("s")),
        "t.a + t.b",
    ))])?
    .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT s."t.a + t.b" FROM (SELECT (s.a + s.b) AS "t.a + t.b" FROM (SELECT s.a, s.b FROM t AS s) AS s LIMIT 5) AS s"#
    );
    Ok(())
}

#[test]
fn test_derived_output_under_distinct_on_with_sort_is_named() -> Result<()> {
    // `DISTINCT ON` carries its own `ORDER BY`, and rebuilding the node from the
    // expressions a plan reports drops it — `LogicalPlan::with_new_exprs` asserts
    // it was not asked to. Replacing only the input keeps every other field, so a
    // plan with sort expressions is named rather than panicked on.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b")), col("t.a")])?
        .distinct_on(
            vec![col("t.a")],
            vec![col("t.a + t.b"), col("t.a")],
            Some(vec![col("t.a").sort(true, false)]),
        )?
        .limit(0, Some(5))?
        .project(vec![col("t.a + t.b")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "t.a + t.b" FROM (SELECT DISTINCT ON (t.a) "t.a + t.b", t.a FROM (SELECT (t.a + t.b) AS "t.a + t.b", t.a FROM t) AS t ORDER BY t.a ASC NULLS LAST LIMIT 5) AS t"#
    );
    Ok(())
}

#[test]
fn test_derived_computed_distinct_on_output_is_named() -> Result<()> {
    // A `DISTINCT ON` emits its own `select_expr` as the `SELECT` list, so a
    // computed one is an unnamed output of the derived table even with no
    // projection beneath to name — the projection under a `DISTINCT ON` is
    // flattened into the same `SELECT` rather than exposed as a scope.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .distinct_on(
            vec![col("t.a")],
            vec![col("t.a").add(col("t.b"))],
            Some(vec![col("t.a").sort(true, false)]),
        )?
        .limit(0, Some(5))?
        .project(vec![col("t.a + t.b")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "t.a + t.b" FROM (SELECT DISTINCT ON (t.a) (t.a + t.b) AS "t.a + t.b" FROM t ORDER BY t.a ASC NULLS LAST LIMIT 5)"#
    );
    Ok(())
}

#[test]
fn test_distinct_on_output_is_not_named_over_its_own_key() -> Result<()> {
    // Naming an output must not change what another clause resolves to. PostgreSQL
    // resolves a bare name in `DISTINCT ON` and `ORDER BY` against the output list
    // before the input columns, so aliasing this output to "a + b" would rebind
    // `DISTINCT ON ("a + b")` from the input column (t.c) to the sum — the same rows
    // grouped by a different key. Leaving it unnamed keeps the enclosing reference
    // unbound, which is the pre-existing bug rather than a new wrong answer. Fixing
    // both needs the key emitted unambiguously: spiceai/spiceai#13444.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1, 2]))?
        .project(vec![
            col("t.a").alias("a"),
            col("t.b").alias("b"),
            col("t.c").alias("a + b"),
        ])?
        .distinct_on(
            vec![col("a + b")],
            vec![col("a").add(col("b"))],
            Some(vec![col("a + b").sort(true, false)]),
        )?
        .limit(0, Some(5))?
        .project(vec![col("a + b")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "a + b" FROM (SELECT DISTINCT ON ("a + b") (a + b) FROM (SELECT t.a AS a, t.b AS b, t.c AS "a + b" FROM t) ORDER BY "a + b" ASC NULLS LAST LIMIT 5)"#
    );
    Ok(())
}

#[test]
fn test_distinct_on_output_is_not_named_over_a_case_folded_key() -> Result<()> {
    // The same capture, reached by a spelling the key does not match byte-for-byte.
    // Quoting does not say how the engine compares what was written — DuckDB matches
    // identifiers case-insensitively even quoted — so naming this output "a + b" over a
    // key spelled "A + B" rebinds `DISTINCT ON ("A + B")` there just as an exact match
    // would. The comparison folds for that reason; on a case-sensitive dialect it
    // over-refuses, which costs an unbound reference rather than rows.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Int32, false),
    ]);
    // Built rather than parsed: `col()` lowercases an unquoted identifier, which would
    // erase the very case difference under test.
    let key = Expr::Column(Column::new_unqualified("A + B"));
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1, 2]))?
        .project(vec![
            col("t.a").alias("a"),
            col("t.b").alias("b"),
            col("t.c").alias("A + B"),
        ])?
        .distinct_on(
            vec![key.clone()],
            vec![col("a").add(col("b"))],
            Some(vec![key.clone().sort(true, false)]),
        )?
        .limit(0, Some(5))?
        // The enclosing projection is what makes the `DISTINCT ON` a derived table whose
        // outputs another scope binds, which is the only shape the naming pass runs on. It
        // binds the sum by the name the node's schema gives it — the very name an alias
        // would spell, and the one a case-folding engine matches the key against.
        .project(vec![Expr::Column(Column::new_unqualified("a + b"))])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "a + b" FROM (SELECT DISTINCT ON ("A + B") (a + b) FROM (SELECT t.a AS a, t.b AS b, t.c AS "A + B" FROM t) ORDER BY "A + B" ASC NULLS LAST LIMIT 5)"#
    );
    Ok(())
}

#[test]
fn test_distinct_on_output_is_named_over_a_qualified_key() -> Result<()> {
    // The counterpart to the test above, and the assumption that keeps its skip
    // narrow: only a *bare* key can be captured by an output alias. A qualified one
    // survives emission as `d."a + b"`, which resolves to the relation in both
    // clauses whatever the output list holds — so naming still applies here.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Int32, false),
    ]);
    let key = Expr::Column(Column::new(Some(TableReference::bare("d")), "a + b"));
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1, 2]))?
        .project(vec![
            col("t.a").alias("a"),
            col("t.b").alias("b"),
            col("t.c").alias("a + b"),
        ])?
        .alias("d")?
        .distinct_on(
            vec![key.clone()],
            vec![col("d.a").add(col("d.b"))],
            Some(vec![key.clone().sort(true, false)]),
        )?
        .limit(0, Some(5))?
        .project(vec![col("d.a + d.b")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "d.a + d.b" FROM (SELECT DISTINCT ON (d."a + b") (d.a + d.b) AS "d.a + d.b" FROM (SELECT d.a AS a, d.b AS b, d.c AS "a + b" FROM t AS d) AS d ORDER BY d."a + b" ASC NULLS LAST LIMIT 5)"#
    );
    Ok(())
}

#[test]
fn test_distinct_on_output_is_not_named_over_a_correlated_key() -> Result<()> {
    // The same capture, reached by the other expression that emits a bare name. A
    // correlated key is an `Expr::OuterReferenceColumn`, which unparses through the
    // very same `col_to_sql` as `Expr::Column` and so emits `"a + b"` with nothing to
    // distinguish it — leaving the enclosing scope's resolution just as free to bind
    // the key to an output aliased that way. Reserving only `Expr::Column` would let
    // the alias back in through this variant.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Int32, false),
    ]);
    let key = Expr::OuterReferenceColumn(
        Arc::new(Field::new("a + b", DataType::Int32, false)),
        Column::new_unqualified("a + b"),
    );
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1, 2]))?
        .project(vec![
            col("t.a").alias("a"),
            col("t.b").alias("b"),
            col("t.c").alias("a + b"),
        ])?
        .distinct_on(
            vec![key.clone()],
            vec![col("a").add(col("b"))],
            Some(vec![key.clone().sort(true, false)]),
        )?
        .limit(0, Some(5))?
        // As in the sibling tests, this enclosing projection is what makes the
        // `DISTINCT ON` a derived table, which is the only shape the naming pass runs
        // on at all.
        .project(vec![Expr::Column(Column::new_unqualified("a + b"))])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "a + b" FROM (SELECT DISTINCT ON ("a + b") (a + b) FROM (SELECT t.a AS a, t.b AS b, t.c AS "a + b" FROM t) ORDER BY "a + b" ASC NULLS LAST LIMIT 5)"#
    );
    Ok(())
}

#[test]
fn test_named_derived_projection_outputs_are_unchanged() -> Result<()> {
    // An alias and a bare column already carry the name the enclosing scope
    // uses, so neither is renamed and neither picks up a redundant alias.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b")).alias("s"), col("t.b")])?
        .filter(col("s").gt(lit(1)))?
        .project(vec![col("s"), col("t.b")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT s, t.b FROM (SELECT (t.a + t.b) AS s, t.b FROM t) AS t WHERE (s > 1)"
    );
    Ok(())
}

#[test]
fn test_derived_output_name_carrying_a_quote_is_escaped() -> Result<()> {
    // The name comes from the plan, so it can carry any character a literal or a
    // column name can — including the quote that delimits the identifier it is
    // emitted as. Both the alias and the reference to it escape it, so neither
    // closes the identifier early and injects into the statement.
    let schema = Schema::new(vec![Field::new("a", DataType::Utf8, false)]);
    let hostile = r#"Utf8("x" OR 1=1 --")"#;
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![lit("x\" OR 1=1 --")])?
        .filter(col(hostile).is_not_null())?
        .project(vec![col(hostile)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "Utf8(""x"" OR 1=1 --"")" FROM (SELECT 'x" OR 1=1 --' AS "Utf8(""x"" OR 1=1 --"")" FROM t) WHERE "Utf8(""x"" OR 1=1 --"")" IS NOT NULL"#
    );
    Ok(())
}

/// The plan `Projection(s."<expr>") -> SubqueryAlias(s) -> Projection(<expr>) ->
/// TableScan(t)`, whose unnamed output is the shape this file is about.
fn subquery_alias_over_pushed_down_scan(output: Expr) -> Result<LogicalPlan> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let aliased = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![output])?
        .alias("s")?
        .build()?;
    // Read rather than spelled: this is the name the enclosing scope holds for
    // the output, and the whole question is whether the emitted relation still
    // answers to it. Spelling it here would let a test pass by agreeing with
    // itself.
    let outer_name = aliased.schema().field(0).name().clone();
    LogicalPlanBuilder::from(aliased)
        .project(vec![Expr::Column(Column::new(
            Some(TableReference::bare("s")),
            outer_name,
        ))])?
        .build()
}

#[test]
fn test_subquery_alias_over_pushed_down_scan_is_named_by_the_alias() -> Result<()> {
    // The scan pushdown requalifies the projection onto the subquery alias before
    // the derived table is built, so the name the relation can report for the
    // output — `s.a + s.b` — is not the one the enclosing scope uses for it,
    // `t.a + t.b`. Each is right for its own scope, so naming the output cannot
    // close the gap and the reference used to bind to nothing; the enclosing
    // scope says what it calls the columns instead, on the alias it attaches.
    let plan = subquery_alias_over_pushed_down_scan(col("t.a").add(col("t.b")))?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT s."t.a + t.b" FROM (SELECT (s.a + s.b) FROM t AS s) AS s ("t.a + t.b")"#
    );
    Ok(())
}

#[test]
fn test_subquery_alias_column_list_escapes_a_quote_in_an_output_name() -> Result<()> {
    // The names on that list come from the plan, so one can carry the quote that
    // delimits the identifier it is emitted as. Both the list and the reference
    // to it escape it, so neither closes the identifier early and injects into
    // the statement.
    let plan = subquery_alias_over_pushed_down_scan(
        lit("x\" OR 1=1 --").eq(lit("y")).and(col("t.a").gt(lit(0))),
    )?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT s."Utf8(""x"" OR 1=1 --"") = Utf8(""y"") AND t.a > Int32(0)" FROM (SELECT (('x" OR 1=1 --' = 'y') AND (s.a > 0)) FROM t AS s) AS s ("Utf8(""x"" OR 1=1 --"") = Utf8(""y"") AND t.a > Int32(0)")"#
    );
    Ok(())
}

#[test]
fn test_subquery_alias_over_pushed_down_scan_keeps_a_named_output_unaliased() -> Result<()>
{
    // The control for the two above: an output the pushdown does not rename needs
    // no list, and must not grow one. The column list is what tells the walk the
    // alias names the relation's outputs, so producing one where nothing is
    // unbindable would strip qualifiers from references that were binding
    // perfectly well.
    let plan =
        subquery_alias_over_pushed_down_scan(col("t.a").add(col("t.b")).alias("sum"))?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT s."sum" FROM (SELECT (s.a + s.b) AS "sum" FROM t AS s) AS s"#
    );
    Ok(())
}

#[test]
fn test_subquery_alias_with_a_free_select_list_gets_no_column_list() -> Result<()> {
    // The same alias and the same rename, with no outer projection to take the
    // `SELECT` list. The rewritten projection is then merged into this select and
    // the relation the alias lands on is the bare scan — whose columns the emitted
    // expression still names, and whose width is not the alias's. Attaching a list
    // here renamed the scan's columns out from under `(s.a + s.b)` and named one
    // column where the relation exposes two:
    //   SELECT (s.a + s.b) FROM (SELECT s.a, s.b FROM t AS s) AS s ("t.a + t.b")
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b"))])?
        .alias("s")?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT (s.a + s.b) FROM (SELECT s.a, s.b FROM t AS s) AS s"
    );
    Ok(())
}

#[test]
fn test_subquery_alias_over_pushed_down_scan_on_dialect_without_column_list() -> Result<()>
{
    // A dialect that cannot spell a column list in a table alias (SQLite) has an
    // established fallback — inject the names into the inner projection — and it
    // is reached here too. Pinned rather than asserted correct: what it renders is
    // the measure of whether that fallback covers this shape.
    let plan = subquery_alias_over_pushed_down_scan(col("t.a").add(col("t.b")))?;

    let dialect = CustomDialectBuilder::default()
        .with_supports_column_alias_in_table_alias(false)
        .with_identifier_quote_style('"')
        .build();
    assert_snapshot!(
        Unparser::new(&dialect).plan_to_sql(&plan)?,
        @r#"SELECT "s"."t.a + t.b" FROM (SELECT ("s"."a" + "s"."b") AS "t.a + t.b" FROM "t" AS "s") AS "s""#
    );
    Ok(())
}

/// A scan of `t (a, b)` projected out of table order, as `[b, a]`, under a bare
/// subquery alias — the shape the column list must never be offered to.
///
/// With the `SELECT` list taken, the pushdown drops the scan's projection, so
/// the rewritten scan reports its columns in table order while the alias reports
/// them in projection order. The names differ positionally, yet nothing was
/// renamed and every reference binds by name. A list here would rename `t`'s
/// columns positionally instead — `t AS s (b, a)` — so `s.b` would read `t.a`:
/// wrong rows, not a failed statement.
fn reordered_scan_under_alias(
    filters: Vec<Expr>,
    fetch: Option<usize>,
) -> Result<LogicalPlanBuilder> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    table_scan_with_filter_and_fetch(
        Some("t"),
        &schema,
        Some(vec![1, 0]),
        filters,
        fetch,
    )?
    .alias("s")
}

#[test]
fn test_subquery_alias_over_reordered_scan_gets_no_column_list() -> Result<()> {
    let plan = reordered_scan_under_alias(vec![], None)?
        .project(vec![col("s.b"), col("s.a")])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT s.b, s.a FROM t AS s");

    // A pushed-down filter wraps the rewritten scan; it is looked through, and
    // the scan under it still gets no list.
    let plan = reordered_scan_under_alias(vec![col("t.a").gt(lit(1))], None)?
        .project(vec![col("s.b")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT s.b FROM t AS s WHERE (s.a > 1)"
    );
    Ok(())
}

#[test]
fn test_subquery_alias_over_reordered_scan_with_fetch_gets_no_column_list() -> Result<()>
{
    // A row limit makes the scan a derived table — `SELECT *`, in table order —
    // and a list on that derived table would rename the same way.
    let plan = reordered_scan_under_alias(vec![], Some(10))?
        .project(vec![col("s.b")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT s.b FROM (SELECT * FROM t AS s LIMIT 10) AS s"
    );
    Ok(())
}

#[test]
fn test_nested_subquery_alias_over_reordered_scan_gets_no_column_list() -> Result<()> {
    // The pushdown wraps the rewritten scan in the outer alias; that wrapper is
    // looked through too.
    let plan = reordered_scan_under_alias(vec![], None)?
        .alias("u")?
        .project(vec![col("u.b")])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT u.b FROM t AS u");
    Ok(())
}

#[test]
fn test_subquery_alias_over_filtered_pushed_down_projection_is_named_by_the_alias()
-> Result<()> {
    // The control in the other direction: a filter between the alias and the
    // projection is also a wrapper the pushdown adds, and the relation under it
    // still exposes the projection's outputs, so the renamed one still gets its
    // name from the alias.
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let aliased = table_scan(Some("t"), &schema, Some(vec![0, 1]))?
        .project(vec![col("t.a").add(col("t.b")), col("t.a")])?
        .filter(col("t.a").gt(lit(1)))?
        .alias("s")?
        .build()?;
    let outer_name = aliased.schema().field(0).name().clone();
    let plan = LogicalPlanBuilder::from(aliased)
        .project(vec![
            Expr::Column(Column::new(Some(TableReference::bare("s")), outer_name)),
            col("s.a"),
        ])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT s."t.a + t.b", s.a FROM (SELECT (s.a + s.b), s.a FROM t AS s) AS s ("t.a + t.b", a) WHERE (s.a > 1)"#
    );
    Ok(())
}

#[test]
fn test_qualified_join_input_fetch_refused_on_full_qualified_col_dialect() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("value", DataType::Utf8, false),
    ]);
    let other = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);

    let join_with_fetched_input = |name: &str| -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(
            table_scan_with_filter_and_fetch(
                Some(name),
                &schema,
                Some(vec![0, 1]),
                vec![],
                Some(5),
            )?
            .build()?,
        )
        .join(
            table_scan(Some("other"), &other, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            (vec![format!("{name}.id")], vec!["other.id".to_string()]),
            None,
        )?
        .build()
    };

    let dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .build();
    let unparser = Unparser::new(&dialect);

    // The derived table can only be aliased `table`, while this dialect spells
    // the join condition `catalog.schema.table.id` — a relation the derived
    // table no longer brings into scope.
    let err = unparser
        .plan_to_sql(&join_with_fetched_input("catalog.schema.table")?)
        .expect_err("a qualified name must not unparse to an unresolvable alias");
    assert_contains!(
        err.to_string(),
        "not supported for a qualified table name on a dialect that spells columns in full"
    );

    // A single-component name loses nothing to the alias, so the guard must
    // not fire on it even on this dialect.
    assert_snapshot!(
        unparser.plan_to_sql(&join_with_fetched_input("t")?)?,
        @"SELECT t.id, t.value, other.id FROM (SELECT t.id, t.value FROM t LIMIT 5) AS t INNER JOIN other ON t.id = other.id"
    );
    Ok(())
}

/// `LeftSemi Join` whose equi-join key carries a reference reaching past the
/// join, on the half named by `outer_ref_side`.
///
/// Built through `join_with_expr_keys` because that is the only route that
/// admits one: `find_valid_equijoin_key_pair` decides which input a key belongs
/// to from `Expr::column_refs`, which collects `Expr::Column` alone, so
/// `p.x + outer_ref(p.c)` reads as belonging to `p` with the outer reference
/// never examined. Each key pairs a local column of its own side with the outer
/// reference, since a key of only outer references owns no input and is routed
/// to the filter instead.
fn outer_reference_in_join_key(
    outer_ref_side: OnHalf,
    outer_ref: &str,
) -> Result<LogicalPlan> {
    let schema = int32_schema(&["x", "c"]);
    let probe = table_scan(Some("p"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("b"), &schema, Some(vec![0, 1]))?.build()?;
    let outer = out_ref_col(DataType::Int32, outer_ref);
    let (left, right) = match outer_ref_side {
        OnHalf::Probe => (col("p.x") + outer, col("b.x")),
        OnHalf::Build => (col("p.x"), col("b.x") + outer),
    };
    LogicalPlanBuilder::from(probe)
        .join_with_expr_keys(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (vec![left], vec![right]),
            None,
        )?
        .build()
}

/// Which half of an `on` pair a test puts its outer reference on.
///
/// Not `JoinSide` — `datafusion_common::JoinSide` is a different, public thing.
enum OnHalf {
    Probe,
    Build,
}

/// A reference reaching past the join, in the build half of an `on` pair, binds
/// to the body's own `FROM`.
///
/// The build half is not the correlated one, so the side split skips it — right
/// for an `Expr::Column`, which belongs to that input on purpose, and wrong for
/// an outer reference, which belongs to neither and is only passing through.
/// Before this was caught, the plan unparsed to
/// `SELECT "p"."x", "p"."c" FROM "p" WHERE EXISTS (SELECT 1 FROM "b" WHERE ("p"."x" = ("b"."x" + "b"."c")))`,
/// where the `out_ref_col("b.c")` written for an enclosing query binds to the
/// subquery's own `b` instead.
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_in_build_half_of_a_key()
-> Result<()> {
    let plan = outer_reference_in_join_key(OnHalf::Build, "b.c")?;

    assert_captured_correlation_refused(
        &plan,
        "an outer reference the body's own FROM answers to must be refused",
    );
    Ok(())
}

/// The same reference in the probe half, captured by the *probe's* emitted
/// `FROM` rather than the build's.
///
/// `out_ref_col("p.c")` is on its way past the outer query as well, so the
/// probe shadowing it is as much a capture as the build shadowing it — the
/// build side here answers to nothing it names. Before this was caught, the
/// plan unparsed to
/// `SELECT "p"."x", "p"."c" FROM "p" WHERE EXISTS (SELECT 1 FROM "b" WHERE (("p"."x" + "p"."c") = "b"."x"))`,
/// where the `"p"."x"` correlation binds outward correctly and the `"p"."c"`
/// beside it stops one scope short of where it was written to reach.
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_in_probe_half_of_a_key()
-> Result<()> {
    let plan = outer_reference_in_join_key(OnHalf::Probe, "p.c")?;

    assert_captured_correlation_refused(
        &plan,
        "an outer reference the probe's own FROM answers to must be refused",
    );
    Ok(())
}

/// The bound on the fix: asking both halves is for outer references only, and
/// an ordinary `Expr::Column` keeps the side split.
///
/// An outer reference naming a relation neither side emits is not captured, so
/// this plan has to unparse — and it unparses with the local `p.x`/`b.x`
/// columns in the same pair, which is what would break if the both-halves pass
/// applied the `Expr::Column` rule to them as well.
#[test]
fn test_unparse_left_semi_join_keeps_outer_reference_neither_side_answers_to()
-> Result<()> {
    let plan = outer_reference_in_join_key(OnHalf::Build, "elsewhere.c")?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(
        unparser.plan_to_sql(&plan)?,
        @r#"SELECT "p"."x", "p"."c" FROM "p" WHERE EXISTS (SELECT 1 FROM "b" WHERE ("p"."x" = ("b"."x" + "elsewhere"."c")))"#
    );
    Ok(())
}

/// The narrowing to outer references is what keeps the side split, and this is
/// the shape that needs it: one `on` half carrying an outer reference *and* a
/// plain column that both sides answer to.
///
/// The probe is `t1 INNER JOIN t` and the build side is `t INNER JOIN t3`, so
/// both emitted `FROM`s answer to `t`. The build half of the key is
/// `t.c + outer_ref(elsewhere.c)`: the `t.c` is an ordinary build-side column
/// binding inside on purpose, and the outer reference names a relation neither
/// side emits. Asking this half about *every* reference rather than only the
/// ones reaching past the join applies the `Expr::Column` rule to `t.c`, which
/// both scopes answer to, and refuses a plan that unparses correctly.
///
/// So the pass over both halves has to be narrowed by reference kind and not
/// merely by which halves it reads — a distinction no plan without both kinds
/// in one half can show.
#[test]
fn test_unparse_left_semi_join_keeps_shared_relation_column_beside_an_outer_reference()
-> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("t1"), &schema, Some(vec![0, 1]))?
        .join_on(
            table_scan(Some("t"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("t1.d").eq(col("t.c"))],
        )?
        .build()?;
    let build = table_scan(Some("t"), &schema, Some(vec![0]))?
        .join_on(
            table_scan(Some("t3"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("t.c").eq(col("t3.c"))],
        )?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t1.c"), col("t1.d")])?
        .join_with_expr_keys(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (
                vec![col("t1.c")],
                vec![col("t.c") + out_ref_col(DataType::Int32, "elsewhere.c")],
            ),
            None,
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// A `LeftSemi` join whose build side is a `UNNEST` planned by `SqlToRel`,
/// correlated by an unqualified reference named `VALUE`.
///
/// The build side has to come from `SqlToRel` rather than `LogicalPlanBuilder`:
/// the `LATERAL FLATTEN` path fires only for a projection carrying a
/// `__unnest_placeholder` column, which `RecursiveUnnestRewriter` builds during
/// SQL planning. A hand-built `Unnest` takes a different path and would pin
/// nothing.
///
/// The correlation lives in `join.filter` and names only the probe, so every
/// identifier the body emits binds — there is no dangling build-half reference
/// to mask the capture behind a statement that would fail anyway.
fn unnest_build_side_correlated_by(correlation: Expr) -> Result<LogicalPlan> {
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql("SELECT UNNEST([1,2,3])")?
        .parse_statement()?;
    let state = MockSessionState::default()
        .with_scalar_function(make_array_udf())
        .with_expr_planner(Arc::new(NestedFunctionPlanner))
        .with_expr_planner(Arc::new(FieldAccessPlanner))
        .with_expr_planner(Arc::new(CoreFunctionPlanner::default()));
    let build =
        SqlToRel::new(&MockContextProvider { state }).sql_statement_to_plan(statement)?;

    let probe_schema = Schema::new(vec![
        Field::new("VALUE", DataType::Int32, false),
        Field::new("d", DataType::Int32, false),
    ]);
    let probe = table_scan(Some("p"), &probe_schema, Some(vec![0, 1]))?
        .project(vec![
            Expr::Column(Column::new(Some(TableReference::bare("p")), "VALUE"))
                .alias("VALUE"),
            col("p.d").alias("d"),
        ])?
        .build()?;

    LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![correlation],
        )?
        .build()
}

/// A Snowflake `LATERAL FLATTEN` relation exposes column names the plan does
/// not hold, so the scope cannot be read off the plan at all.
///
/// `FLATTEN` presents its output as `VALUE` (and Snowflake's other FLATTEN
/// columns), while the plan carries the unnest under its own generated name.
/// Nothing a walk collects can contain `VALUE`, so an unqualified correlation on
/// that name passes every check and then binds to the FLATTEN. Before this was
/// caught, the plan unparsed to
/// `SELECT "p"."VALUE" AS "VALUE", "p"."d" AS "d" FROM "p" WHERE EXISTS (SELECT 1 FROM LATERAL FLATTEN(INPUT => [1, 2, 3]) AS "_unnest_1" WHERE ("VALUE" > 0))`,
/// where `("VALUE" > 0)` was written against the probe's `p.VALUE` and binds to
/// `_unnest_1.VALUE` instead. Every element of `[1, 2, 3]` is greater than zero,
/// so the `EXISTS` is unconditionally true and the semi join keeps every probe
/// row.
///
/// The *qualifier* `_unnest_1` was already covered, by the invented-alias list.
/// It is the column names that are not, and listing them here would mean
/// writing Snowflake's FLATTEN output schema into this walk — under-refusing the
/// moment that schema grows. So the scope says it cannot be read.
#[test]
fn test_unparse_left_semi_join_refuses_correlation_captured_by_a_flatten_relation()
-> Result<()> {
    let plan = unnest_build_side_correlated_by(
        Expr::Column(Column::new(None::<TableReference>, "VALUE")).gt(lit(0)),
    )?;

    assert_captured_correlation_refused_by(
        &Unparser::new(&SnowflakeDialect::new()),
        &plan,
        "a correlation the FLATTEN relation's own columns answer to must be refused",
    );
    Ok(())
}

/// The other direction: the same plan on a dialect that emits `UNNEST` as a bare
/// table factor keeps its pushdown.
///
/// BigQuery's `UNNEST([...])` introduces no name and no `VALUE` column, so the
/// correlation has nothing in the body to collide with and binds outward as
/// written. That is why the refusal is keyed on the dialect emitting `FLATTEN`
/// rather than on the `Unnest` node alone.
#[test]
fn test_unparse_left_semi_join_keeps_unnest_build_side_without_flatten() -> Result<()> {
    let plan = unnest_build_side_correlated_by(
        Expr::Column(Column::new(None::<TableReference>, "VALUE")).gt(lit(0)),
    )?;

    let unparser = Unparser::new(&BigQueryDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// The bound on the FLATTEN refusal: it costs the *unqualified* references
/// only, and a qualified correlation over the same build side keeps its
/// pushdown.
///
/// `LATERAL FLATTEN(...) AS "_unnest_1"` answers to exactly one name, and the
/// emitter picks it — so a reference qualified by anything else cannot bind
/// there, and one qualified by `_unnest_1` is caught by the invented-alias list
/// instead. Only an unqualified reference is undecidable, because the FLATTEN's
/// column names are the part the plan does not hold.
///
/// So `p.VALUE` binds outward as written even though the body contains a
/// FLATTEN, and the scope is `Readable` with an unknown column list rather than
/// unreadable outright — a distinction that costs nothing to keep and every
/// qualified Snowflake semi join to lose.
#[test]
fn test_unparse_left_semi_join_keeps_qualified_correlation_over_a_flatten_relation()
-> Result<()> {
    let plan = unnest_build_side_correlated_by(
        Expr::Column(Column::new(Some(TableReference::bare("p")), "VALUE")).gt(lit(0)),
    )?;

    let snowflake = SnowflakeDialect::new();
    let unparser = Unparser::new(&snowflake);
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// A relation the user happened to name like an alias the unparser invents is
/// still a relation, and a build-local filter reference to it binds inside the
/// body on purpose.
///
/// `derived_limit` is one of the seven names the emitter uses for derived tables
/// of its own, so a reference qualified by it might be captured — but only if
/// the emitter actually introduces one *and* the reference was meant to reach
/// outward. Here `derived_limit` is the build relation itself and the reference
/// is in `join.filter`, which the probe does not answer to: it is the same
/// build-local reference `keeps_build_only_unqualified_filter_name` allows,
/// wearing a reserved name.
///
/// So the invented-alias answer counts as the build side answering and then
/// follows the ordinary attribution, rather than refusing outright. Refusing
/// here would fail the query, not fall back — see the summary — for the sole
/// reason that someone named a table after one of our internal aliases.
#[test]
fn test_unparse_left_semi_join_keeps_build_local_filter_on_a_reserved_relation_name()
-> Result<()> {
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("p"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("derived_limit"), &schema, Some(vec![0, 1]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("derived_limit.c").gt(lit(0))],
        )?
        .build()?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// The mirror of the test above, and what keeps the invented-alias answer
/// load-bearing rather than redundant once it stopped refusing on sight.
///
/// Here `derived_limit` is the **probe** relation, and the filter reference to it
/// has to reach outward. The build side answers to nothing it names, so the
/// ordinary attribution alone would allow it — while the emitter may well wrap
/// the build side as `derived_limit` directly in that reference's way, which is
/// a name no scope can see because it is in no plan. Counting the invented-alias
/// answer as the build side answering is what keeps this refused.
///
/// Together with the build-relation case, this is why the answer is folded into
/// `captured_by_build` rather than either returned early or dropped: returning
/// early refuses the build-local reference, and dropping it emits this one.
#[test]
fn test_unparse_left_semi_join_refuses_probe_only_reserved_name_in_a_filter() -> Result<()>
{
    let schema = exists_fetch_schema();
    let probe = table_scan(Some("derived_limit"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("b"), &schema, Some(vec![0, 1]))?.build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("derived_limit.c").gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a probe-side reference an invented alias could shadow must be refused",
    );
    Ok(())
}

/// The derived table an empty projection over an `Unnest` is emitted as is named
/// by the unparser, like the `derived_*` aliases, so a probe-side reference that
/// spells that name must be refused: inside the `EXISTS` body the reference
/// would bind to the derived table's passthrough column instead of the probe.
#[test]
fn test_unparse_left_semi_join_refuses_probe_reference_an_unnest_rows_table_captures()
-> Result<()> {
    let probe =
        table_scan(Some("__unnest_rows"), &exists_fetch_schema(), None)?.build()?;
    let source = Schema::new(vec![
        Field::new("c", DataType::Int32, false),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new_list_field(DataType::Int32, true))),
            true,
        ),
    ]);
    let unnest = table_scan(Some("source"), &source, None)?
        .project(vec![
            col("source.c"),
            col("source.items").alias("__unnest_placeholder(items)"),
        ])?
        .unnest_column("__unnest_placeholder(items)")?
        .build()?;
    let build = LogicalPlan::Projection(Projection::try_new(vec![], Arc::new(unnest))?);
    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("__unnest_rows.c").gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a probe-side reference the __unnest_rows derived table could shadow must be refused",
    );
    Ok(())
}

/// The plan an explicit `EXISTS` test reads: `__unnest_rows` (columns `c`, `d`)
/// filtered by `EXISTS (body)`, where `body` is `wrap` applied to an empty
/// projection over an `Unnest` of `source.items` that keeps `source.c`.
fn exists_over_empty_unnest(
    wrap: impl FnOnce(LogicalPlan) -> Result<LogicalPlan>,
) -> Result<LogicalPlan> {
    let source = Schema::new(vec![
        Field::new("c", DataType::Int32, false),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new_list_field(DataType::Int32, true))),
            true,
        ),
    ]);
    let unnest = table_scan(Some("source"), &source, None)?
        .project(vec![
            col("source.c"),
            col("source.items").alias("__unnest_placeholder(items)"),
        ])?
        .unnest_column("__unnest_placeholder(items)")?
        .build()?;
    let empty = LogicalPlan::Projection(Projection::try_new(vec![], Arc::new(unnest))?);
    table_scan(Some("__unnest_rows"), &exists_fetch_schema(), None)?
        .filter(exists(Arc::new(wrap(empty)?)))?
        .build()
}

/// Asserts `plan` is refused for `reference` on a dialect that names every
/// derived table, one that does not, and Snowflake, whose `FLATTEN` exposes a
/// column, `VALUE`, the plan has no field for.
#[track_caller]
fn assert_exists_over_empty_unnest_refused(
    plan: &LogicalPlan,
    reference: &str,
    carries: &str,
) {
    let snowflake = SnowflakeDialect::new();
    for unparser in [
        Unparser::new(&UnparserPostgreSqlDialect {}),
        Unparser::new(&UnparserDefaultDialect {}),
        Unparser::new(&snowflake),
    ] {
        let err = unparser
            .plan_to_sql(plan)
            .map(|sql| sql.to_string())
            .expect_err(reference);
        assert_eq!(
            err.to_string(),
            format!(
                "This feature is not implemented: Unparsing an empty projection over an UNNEST is not supported when the outer reference {reference} carries {carries}"
            )
        );
    }
}

/// An explicit `EXISTS` reaches the derived table an empty projection over an
/// `Unnest` is emitted as through a `Filter`, not a semi join, so its outer
/// reference must meet a guard of its own. Before the guard, the PostgreSQL
/// unparse of the qualified case was
/// `SELECT * FROM "__unnest_rows" WHERE EXISTS (SELECT FROM (SELECT "source"."c", UNNEST("source"."items") FROM "source") AS "__unnest_rows" WHERE ("__unnest_rows"."c" > 0))`,
/// whose `"__unnest_rows"."c"` binds to the derived table's passthrough column
/// instead of the enclosing query's. The derived table is named on every
/// dialect, so the qualified reference is refused on one that does not name
/// every derived table as well. An unqualified reference is refused whatever its
/// name: `c` is a column the derived table exposes, and on Snowflake so is
/// `VALUE`, which the plan never names.
#[test]
fn test_unparse_exists_refuses_outer_reference_an_unnest_rows_table_captures()
-> Result<()> {
    for reference in ["__unnest_rows.c", "c", "VALUE"] {
        // Built unnormalized, so `VALUE` keeps the spelling Snowflake gives it.
        let column = if reference.contains('.') {
            Column::from(reference)
        } else {
            Column::new_unqualified(reference)
        };
        let plan = exists_over_empty_unnest(|empty| {
            LogicalPlanBuilder::from(empty)
                .filter(out_ref_col(DataType::Int32, column).gt(lit(0)))?
                .build()
        })?;
        let carries = if reference.contains('.') {
            "the name the unparser gives the derived table"
        } else {
            "no qualifier, so a column the derived table exposes can take it"
        };
        assert_exists_over_empty_unnest_refused(&plan, reference, carries);
    }
    Ok(())
}

/// The same capture one subquery further down. SQL resolves the inner body's
/// outer reference from the inside out, so it reaches the `__unnest_rows`
/// derived table before the enclosing query. Before the guard followed the
/// subqueries a clause holds, the PostgreSQL unparse was
/// `SELECT * FROM "__unnest_rows" WHERE EXISTS (SELECT FROM (SELECT "source"."c", UNNEST("source"."items") FROM "source") AS "__unnest_rows" WHERE EXISTS (SELECT * FROM "z" WHERE ("z"."k" = "__unnest_rows"."c")))`.
#[test]
fn test_unparse_exists_refuses_nested_outer_reference_an_unnest_rows_table_captures()
-> Result<()> {
    let plan = exists_over_empty_unnest(|empty| {
        let inner = table_scan(Some("z"), &int32_schema(&["k"]), None)?
            .filter(col("z.k").eq(out_ref_col(DataType::Int32, "__unnest_rows.c")))?
            .build()?;
        LogicalPlanBuilder::from(empty)
            .filter(exists(Arc::new(inner)))?
            .build()
    })?;
    assert_exists_over_empty_unnest_refused(
        &plan,
        "__unnest_rows.c",
        "the name the unparser gives the derived table",
    );
    Ok(())
}

/// The guard refuses only a reference the derived table can take: one qualified
/// with a relation this `FROM` does not have reaches the enclosing query, so the
/// body keeps its rows in the derived table and the plan unparses.
#[test]
fn test_unparse_exists_keeps_outer_reference_to_another_relation_over_unnest_rows()
-> Result<()> {
    let plan = exists_over_empty_unnest(|empty| {
        LogicalPlanBuilder::from(empty)
            .filter(out_ref_col(DataType::Int32, "outer_t.c").gt(lit(0)))?
            .build()
    })?;
    let sql = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?;
    assert_eq!(
        sql.to_string(),
        r#"SELECT * FROM "__unnest_rows" WHERE EXISTS (SELECT FROM (SELECT "source"."c", UNNEST("source"."items") FROM "source") AS "__unnest_rows" WHERE ("outer_t"."c" > 0))"#
    );
    Ok(())
}

/// `LeftSemi` join whose build side is `build` behind the alias `a`, correlated
/// by the unqualified reference `correlated_name`.
fn aliased_build_side_unqualified_correlation(
    build: LogicalPlan,
    correlated_name: &str,
) -> Result<LogicalPlan> {
    let probe = unqualified_probe()?;
    let build = subquery_alias(build, "a")?;
    LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![
                Expr::Column(Column::new(None::<TableReference>, correlated_name))
                    .gt(lit(0)),
            ],
        )?
        .build()
}

/// An alias replaces the names below it, not the columns, so the walk cannot
/// stop collecting columns where it stops collecting qualifiers.
///
/// The build side is `t` behind `AS "a"`, projected down to `x` alone, and the
/// correlation is an unqualified `c` — a column `t` has and the aliased plan
/// does not output. The emitter writes the side as an aliased *scan*, so
/// `FROM "t" AS "a"` answers to every column `t` has, `c` included. Before this
/// was caught, the plan unparsed to
/// `SELECT "p"."c" AS "c", "p"."d" AS "d" FROM "p" WHERE EXISTS (SELECT 1 FROM "t" AS "a" WHERE ("c" > 0))`,
/// where `("c" > 0)` was written against the probe's `p.c` and binds to `t.c`.
///
/// The alias is the entire difference: the same plan without it is refused,
/// because the scan's own schema is collected at the top level. That is what
/// makes this a boundary the walk was jumping rather than a missing arm — the
/// column names are gathered at the plan's root and at its leaf scans, and an
/// alias sits between the two.
#[test]
fn test_unparse_left_semi_join_refuses_unqualified_capture_behind_an_alias() -> Result<()>
{
    let inner = table_scan(Some("t"), &int32_schema(&["x", "c"]), Some(vec![0]))?
        .project(vec![col("t.x")])?
        .build()?;
    let plan = aliased_build_side_unqualified_correlation(inner, "c")?;

    assert_captured_correlation_refused(
        &plan,
        "a column the aliased relation exposes must be seen through the alias",
    );
    Ok(())
}

/// The other half of the same boundary: a name the aliased plan *renames into*
/// the body, which no relation below the alias has at all.
///
/// The alias deliberately is **not** the build plan's root — a rename above it
/// puts `c` out of the root schema, which is otherwise collected at the top
/// level and would cover this case for the wrong reason. `t` holds `x` and `y`;
/// the aliased side renames `x` to `c`; the projection above renames that to
/// `renamed`. So the emitted derived table answers to `c` while neither `t` nor
/// the build plan's output has it, and only the aliased subtree's own output
/// schema says so.
///
/// A first version of this test put the alias at the root, and the neuter that
/// drops the output-schema collection killed nothing — the top-level push was
/// carrying it. That is the whole reason for the shape here.
#[test]
fn test_unparse_left_semi_join_refuses_renamed_capture_behind_an_inner_alias()
-> Result<()> {
    let inner = table_scan(Some("t"), &int32_schema(&["x", "y"]), Some(vec![0]))?
        .project(vec![col("t.x").alias("c")])?
        .build()?;
    let build = LogicalPlanBuilder::from(subquery_alias(inner, "a")?)
        .project(vec![col("a.c").alias("renamed")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(unqualified_probe()?)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![Expr::Column(Column::new(None::<TableReference>, "c")).gt(lit(0))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a name the aliased plan renames into the body must be seen through the alias",
    );
    Ok(())
}

/// And the direction that must keep its pushdown: an unqualified reference to a
/// name nothing behind the alias answers to, neither as a column of the scan nor
/// as an output of the aliased plan.
///
/// Without this the fix above could have been "refuse every unqualified
/// correlation whenever the build side carries an alias", which no other test
/// here would notice.
#[test]
fn test_unparse_left_semi_join_keeps_unqualified_name_absent_behind_an_alias()
-> Result<()> {
    let inner = table_scan(Some("t"), &int32_schema(&["x", "y"]), Some(vec![0, 1]))?
        .project(vec![col("t.x"), col("t.y")])?
        .build()?;
    let plan = aliased_build_side_unqualified_correlation(inner, "c")?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// A semi join from `public.t` to `other.t` whose filter is a nested `EXISTS`
/// carrying `outer_ref(<outer_relation>.c)`.
fn nested_exists_outer_reference(outer_relation: &str) -> Result<LogicalPlan> {
    nested_subquery_outer_reference(outer_relation, exists)
}

/// [`nested_exists_outer_reference`] for the other subquery-bearing expressions:
/// `wrap` decides which one holds the subquery, and the reference the subquery
/// carries is the same either way.
fn nested_subquery_outer_reference(
    outer_relation: &str,
    wrap: impl FnOnce(Arc<LogicalPlan>) -> Expr,
) -> Result<LogicalPlan> {
    let schema = int32_schema(&["c", "d"]);
    let probe = table_scan(
        Some(TableReference::partial("public", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let build = table_scan(
        Some(TableReference::partial("other", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let inner = table_scan(Some("z"), &int32_schema(&["k"]), Some(vec![0]))?
        .filter(
            col("z.k").eq(out_ref_col(DataType::Int32, format!("{outer_relation}.c"))),
        )?
        .build()?;

    LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![wrap(Arc::new(inner))],
        )?
        .build()
}

/// An outer reference held by a *nested* subquery is invisible to a walk over
/// the predicate, and it passes through the `EXISTS` body this join introduces.
///
/// `Expr::apply_children` returns `Continue` for `Exists` and `ScalarSubquery`
/// without descending, so the plan inside one is never reached and the outer
/// references it carries — held separately on `Subquery::outer_ref_columns` —
/// are seen by nothing. `Expr::contains_outer` reports `false` for this
/// predicate; the walk that looks for captures sees an empty set of references.
///
/// Here the reference names `public.t`, the probe. On a dialect that spells
/// neither qualifier in full the body introduces `FROM "other"."t"`, and the
/// nested `"t"."c"` resolves against the innermost scope answering to `t` —
/// which is now `other.t`. Before this was caught, the plan unparsed to
/// `SELECT "c", "d" FROM "public"."t" WHERE EXISTS (SELECT 1 FROM "other"."t" WHERE EXISTS (SELECT "z"."k" FROM "z" WHERE ("z"."k" = "t"."c")))`,
/// where the innermost comparison reads `other.t.c` against itself rather than
/// against the row the query was written to correlate with.
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_held_by_a_nested_subquery()
-> Result<()> {
    let plan = nested_exists_outer_reference("public.t")?;

    assert_captured_correlation_refused(
        &plan,
        "an outer reference a nested subquery holds must be refused",
    );
    Ok(())
}

/// The other direction: a nested subquery whose outer reference names a relation
/// neither side of this join introduces keeps its pushdown.
///
/// `elsewhere.c` passes through both emitted scopes untouched, so there is
/// nothing for it to collide with and the correlation still reaches whatever
/// enclosing query it was written against. Without this, the fix above could
/// have been "refuse every join whose filter holds a subquery", which nothing
/// else here would catch.
#[test]
fn test_unparse_left_semi_join_keeps_nested_outer_reference_neither_side_answers_to()
-> Result<()> {
    let plan = nested_exists_outer_reference("elsewhere")?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// The case the pre-check is actually load-bearing for: a subquery-held outer
/// reference that only the **probe** shadows.
///
/// The build side is `b`, which answers to nothing the reference names, so the
/// probe-half pass — which asks the build scope alone — clears it. Only asking
/// the probe scope refuses it, and the probe scope is built only if this half
/// is noticed to carry such a reference. `Expr::contains_outer` says `false`
/// here, because the reference lives on the subquery.
#[test]
fn test_unparse_left_semi_join_refuses_probe_shadowed_reference_in_a_key_subquery()
-> Result<()> {
    let schema = int32_schema(&["c", "d"]);
    let probe = table_scan(Some("p"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(Some("b"), &schema, Some(vec![0, 1]))?.build()?;
    let inner = table_scan(Some("z"), &int32_schema(&["k"]), Some(vec![0]))?
        .filter(col("z.k").eq(out_ref_col(DataType::Int32, "p.c")))?
        .project(vec![col("z.k")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join_with_expr_keys(
            build,
            datafusion_expr::JoinType::LeftSemi,
            (
                vec![col("p.c") + scalar_subquery(Arc::new(inner))],
                vec![col("b.c")],
            ),
            None,
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a subquery-held reference the probe's own FROM shadows must be refused",
    );
    Ok(())
}

/// The [`Subquery`] `scalar_subquery` builds for `plan`, whose
/// `outer_ref_columns` it populates.
///
/// [`Expr::SetComparison`] has no constructor function that does that, and a
/// hand-built `Subquery` with an empty `outer_ref_columns` would make the test
/// below pass for the wrong reason — there would be no reference to find.
///
/// [`Subquery`]: datafusion_expr::Subquery
fn populated_subquery(plan: Arc<LogicalPlan>) -> datafusion_expr::Subquery {
    match scalar_subquery(plan) {
        Expr::ScalarSubquery(subquery) => subquery,
        other => panic!("scalar_subquery built {other}"),
    }
}

/// `Expr::InSubquery` holds a subquery the same way `Exists` does, and the walk
/// reaches neither: `Expr::apply_children` descends into the compared
/// expression only, never into the subquery's plan.
///
/// The same shadowing as
/// `test_unparse_left_semi_join_refuses_outer_reference_held_by_a_nested_subquery`,
/// so what this adds is that the variant is answered for at all.
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_held_by_a_nested_in_subquery()
-> Result<()> {
    let plan =
        nested_subquery_outer_reference("public.t", |inner| in_subquery(lit(1), inner))?;

    assert_captured_correlation_refused(
        &plan,
        "an outer reference an IN subquery holds must be refused",
    );
    Ok(())
}

/// `Expr::SetComparison` — `= ANY`, `> ALL` — is the fourth subquery-bearing
/// variant, and it is reached no more than the other three.
///
/// It is the one with no `expr_fn` constructor, so it is also the one most
/// easily left out of a match written from that module's exports.
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_held_by_a_nested_set_comparison()
-> Result<()> {
    let plan = nested_subquery_outer_reference("public.t", |inner| {
        Expr::SetComparison(datafusion_expr::expr::SetComparison::new(
            Box::new(lit(1)),
            populated_subquery(inner),
            datafusion_expr::Operator::Gt,
            datafusion_expr::expr::SetQuantifier::Any,
        ))
    })?;

    assert_captured_correlation_refused(
        &plan,
        "an outer reference a set-comparison subquery holds must be refused",
    );
    Ok(())
}

/// A semi join from `public.t` to `other.t` whose filter is an `EXISTS` with a
/// further `EXISTS` nested inside it for each entry in `bodies`, the innermost
/// correlating on `outer_ref(<outer_relation>.c)`.
///
/// `bodies` names the relation each intermediate body selects from, outermost
/// first, which is how a test says where the correlation's qualifier is answered
/// — by one of those bodies, or by nothing until it reaches the join.
fn nested_exists_bodies(
    bodies: &[TableReference],
    outer_relation: &str,
) -> Result<LogicalPlan> {
    let schema = int32_schema(&["c", "d"]);
    let probe = table_scan(
        Some(TableReference::partial("public", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let build = table_scan(
        Some(TableReference::partial("other", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;

    let mut subquery = table_scan(Some("z"), &int32_schema(&["k"]), Some(vec![0]))?
        .filter(
            col("z.k").eq(out_ref_col(DataType::Int32, format!("{outer_relation}.c"))),
        )?
        .build()?;
    for body in bodies.iter().rev() {
        subquery = table_scan(Some(body.clone()), &schema, Some(vec![0, 1]))?
            .filter(exists(Arc::new(subquery)))?
            .build()?;
    }

    LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![exists(Arc::new(subquery))],
        )?
        .build()
}

/// An outer reference held two subqueries down is on no list the predicate's own
/// walk sees, and it still passes through the `EXISTS` body this join introduces.
///
/// Every site that builds [`Subquery::outer_ref_columns`] uses
/// `LogicalPlan::all_out_ref_exprs`, which collects over the plan's own
/// expressions and its `inputs()` — and `inputs()` excludes subqueries, while
/// `Expr` traversal reports a subquery-bearing expression as a leaf. So the
/// intermediate body's list is *empty*: reading it alone reports no reference to
/// examine, and the walk clears a plan it never looked at.
///
/// Here the correlation names `public.t`, the probe, and the body this join
/// emits introduces `FROM "other"."t"`. On a dialect that does not spell columns
/// in full both are written `"t"`, so the innermost `"t"."c"` binds to the
/// nearest enclosing scope answering to `t` — `other.t` — rather than to the row
/// the query was written to correlate with. Before this was caught, the plan
/// unparsed to
/// `SELECT "c", "d" FROM "public"."t" WHERE EXISTS (SELECT 1 FROM "other"."t" WHERE EXISTS (SELECT "w"."c", "w"."d" FROM "w" WHERE EXISTS (SELECT "z"."k" FROM "z" WHERE ("z"."k" = "t"."c"))))`,
/// which is valid SQL that runs and compares an inner row with itself.
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_held_two_subqueries_down()
-> Result<()> {
    let plan = nested_exists_bodies(&[TableReference::bare("w")], "public.t")?;

    assert_captured_correlation_refused(
        &plan,
        "an outer reference held two subqueries down must be refused",
    );
    Ok(())
}

/// The other direction, and the reason the descent above cannot simply collect
/// every nested list: a nested subquery's outer references are relative to the
/// scope enclosing *it*, which is usually the body one level out rather than
/// anything past this join.
///
/// The correlation names `public.t` and the body holding it selects from
/// `public.t`, so `"t"."c"` binds to that body — exactly where the plan says it
/// should, and never reaching this join at all. A union of the nested lists
/// cannot tell this apart from the case above, and would refuse it; the refusal
/// is a hard error rather than a different emission, so it would trade wrong SQL
/// for a wrong error on a query that unparses correctly today.
#[test]
fn test_unparse_left_semi_join_keeps_nested_reference_the_enclosing_body_answers_to()
-> Result<()> {
    let plan =
        nested_exists_bodies(&[TableReference::partial("public", "t")], "public.t")?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// The descent is not two levels deep but every level: the same reference held
/// three subqueries down, past two bodies neither of which answers to it, is
/// still captured by the one this join emits.
#[test]
fn test_unparse_left_semi_join_refuses_outer_reference_held_three_subqueries_down()
-> Result<()> {
    let plan = nested_exists_bodies(
        &[TableReference::bare("w"), TableReference::bare("v")],
        "public.t",
    )?;

    assert_captured_correlation_refused(
        &plan,
        "an outer reference held three subqueries down must be refused",
    );
    Ok(())
}

/// And the bodies that answer are asked at every level too, not just the
/// outermost one.
///
/// `w` does not answer to `public.t`, but the body nested inside it does, so the
/// correlation binds there and this join never sees it. Testing only the
/// outermost body's scope would report the reference as still travelling and
/// refuse a plan that unparses correctly.
#[test]
fn test_unparse_left_semi_join_keeps_reference_an_inner_body_answers_to() -> Result<()> {
    let plan = nested_exists_bodies(
        &[
            TableReference::bare("w"),
            TableReference::partial("public", "t"),
        ],
        "public.t",
    )?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// The body that answers need not be the innermost one either: the scopes
/// between a reference and this join are asked as a chain, not one at a time.
///
/// `w` encloses the correlation and does not answer to it, and `public.t`
/// encloses `w` and does. The reference binds to that outer body, so it never
/// reaches this join — a chain rebuilt at each level from the enclosing body
/// alone would forget `public.t` and refuse it.
#[test]
fn test_unparse_left_semi_join_keeps_reference_an_outer_body_answers_to() -> Result<()> {
    let plan = nested_exists_bodies(
        &[
            TableReference::partial("public", "t"),
            TableReference::bare("w"),
        ],
        "public.t",
    )?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// A body whose emitted `FROM` the plan does not describe consumes *nothing*.
///
/// The scope built for such a body is [`EmittedScope::Unreadable`], which the
/// capture test reads as answering to every reference — the direction that
/// refuses there. Read the same way here it would do the opposite, because a
/// consumed reference is one that is never examined: the correlation would be
/// dropped on the strength of a name nobody knows, and the capture the join's own
/// scopes would have refused is emitted instead.
#[test]
fn test_unparse_left_semi_join_refuses_nested_reference_an_unreadable_body_cannot_place()
-> Result<()> {
    let schema = int32_schema(&["c", "d"]);
    let probe = table_scan(
        Some(TableReference::partial("public", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let build = table_scan(
        Some(TableReference::partial("other", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let innermost = table_scan(Some("z"), &int32_schema(&["k"]), Some(vec![0]))?
        .filter(col("z.k").eq(out_ref_col(DataType::Int32, "public.t.c")))?
        .build()?;
    let body = LogicalPlanBuilder::from(unqualified_extension(&["c", "d"])?)
        .filter(exists(Arc::new(innermost)))?
        .build()?;

    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![exists(Arc::new(body))],
        )?
        .build()?;

    assert_captured_correlation_refused_by(
        &extension_unparser("ext", None),
        &plan,
        "a nested reference an unreadable body cannot place must be refused",
    );
    Ok(())
}

/// A semi join from `public.t` to `other.t` whose filter is an `EXISTS` over a
/// body selecting from `a` joined to `joined`, correlating on
/// `outer_ref(public.t.c)` from a further `EXISTS` nested inside it.
///
/// `joined` is what a test varies: the reference's emitted qualifier collides
/// with the body's own `FROM` either way, and whether that collision is the
/// relation the plan named is the whole difference.
fn nested_exists_over_joined_body(joined: TableReference) -> Result<LogicalPlan> {
    let schema = int32_schema(&["c", "d"]);
    let probe = table_scan(
        Some(TableReference::partial("public", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let build = table_scan(
        Some(TableReference::partial("other", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let innermost = table_scan(Some("z"), &int32_schema(&["k"]), Some(vec![0]))?
        .filter(col("z.k").eq(out_ref_col(DataType::Int32, "public.t.c")))?
        .build()?;
    let body = LogicalPlanBuilder::from(
        table_scan(Some("a"), &schema, Some(vec![0, 1]))?.build()?,
    )
    .join_on(
        table_scan(Some(joined.clone()), &schema, Some(vec![0, 1]))?.build()?,
        datafusion_expr::JoinType::Inner,
        vec![col("a.c").eq(Expr::Column(Column::new(Some(joined), "c")))],
    )?
    .filter(exists(Arc::new(innermost)))?
    .build()?;

    LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![exists(Arc::new(body))],
        )?
        .build()
}

/// A body that answers to the reference without naming the relation it names
/// captures it, and the capture is decided before this join emits anything.
///
/// The correlation names `public.t`; the body selects from `mid.t`. On a dialect
/// that does not spell columns in full both are written `"t"`, so the emitted
/// `"t"."c"` resolves against `"mid"."t"` — an unrelated relation that merely
/// spells the same — and the comparison reads a row of `mid.t` against itself.
/// Reading a collision as the reference having arrived would drop it here
/// unexamined and emit
/// `... WHERE EXISTS (SELECT 1 FROM "other"."t" WHERE EXISTS (SELECT ... FROM "a" INNER JOIN "mid"."t" ON ("a"."c" = "t"."c") WHERE EXISTS (SELECT "z"."k" FROM "z" WHERE ("z"."k" = "t"."c"))))`,
/// which is valid SQL that runs and answers from that self-comparison.
#[test]
fn test_unparse_left_semi_join_refuses_nested_reference_a_body_captures_by_spelling()
-> Result<()> {
    let plan = nested_exists_over_joined_body(TableReference::partial("mid", "t"))?;

    assert_captured_correlation_refused(
        &plan,
        "a body colliding with the reference without naming its relation captures it",
    );
    Ok(())
}

/// The control the refusal above must not swallow: the same collision, by the
/// relation the plan actually named.
///
/// The body selects from `public.t`, which is where `outer_ref(public.t.c)` was
/// sent, so `"t"."c"` resolves exactly as the plan intends and this join never
/// sees the reference. Refusing every colliding body alike would refuse this too,
/// on SQL that binds correctly.
#[test]
fn test_unparse_left_semi_join_keeps_nested_reference_a_joined_body_names() -> Result<()>
{
    let plan = nested_exists_over_joined_body(TableReference::partial("public", "t"))?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// An `EXISTS` body that is a set operation, with the nested correlation in one
/// branch and `colliding` scanned by the other.
///
/// The branch holding the correlation selects from the very relation the
/// correlation names, so the reference binds there and never travels to the join.
fn nested_exists_over_union_body(colliding: TableReference) -> Result<LogicalPlan> {
    let schema = int32_schema(&["c", "d"]);
    let probe = table_scan(
        Some(TableReference::partial("public", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let build = table_scan(
        Some(TableReference::partial("other", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let innermost = table_scan(Some("z"), &int32_schema(&["k"]), Some(vec![0]))?
        .filter(col("z.k").eq(out_ref_col(DataType::Int32, "public.t.c")))?
        .build()?;
    let holding = table_scan(
        Some(TableReference::partial("public", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .filter(exists(Arc::new(innermost)))?
    .build()?;
    let body = LogicalPlanBuilder::from(holding)
        .union(table_scan(Some(colliding), &schema, Some(vec![0, 1]))?.build()?)?
        .build()?;

    LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![exists(Arc::new(body))],
        )?
        .build()
}

/// A set-operation body is emitted as one `SELECT` per branch, so a relation in
/// one branch is not in scope for a correlation held by another.
///
/// The branch holding the nested `EXISTS` selects from `public.t`, exactly where
/// `outer_ref(public.t.c)` was sent, so `"t"."c"` binds inside that branch and the
/// join never sees the reference. The sibling branch selects from `mid.t`, which
/// on this dialect is also written `"t"` — but it is emitted in a `SELECT` of its
/// own, whose `FROM` the first branch's `WHERE` cannot see. Scoping the two
/// branches as one body reads that sibling as a relation the reference could
/// resolve against and refuses SQL that binds correctly.
#[test]
fn test_unparse_left_semi_join_keeps_nested_reference_a_sibling_branch_names()
-> Result<()> {
    let plan = nested_exists_over_union_body(TableReference::partial("mid", "t"))?;

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_snapshot!(unparser.plan_to_sql(&plan)?);
    Ok(())
}

/// The control the branch-scoping above must not swallow: a collision inside the
/// branch that holds the correlation is still a capture.
///
/// Splitting the body per branch narrows each scope, and narrowing it past the
/// branch's own `FROM` would stop reporting captures the emitter really does
/// write. Here the sibling branch names `public.t` while the holding branch scans
/// `mid.t`, so the nested `"t"."c"` resolves against that `mid.t` — a relation the
/// correlation does not name — and the comparison answers from a row of `mid.t`
/// read against itself.
#[test]
fn test_unparse_left_semi_join_refuses_nested_reference_its_own_branch_captures()
-> Result<()> {
    let schema = int32_schema(&["c", "d"]);
    let probe = table_scan(
        Some(TableReference::partial("public", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let build = table_scan(
        Some(TableReference::partial("other", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let innermost = table_scan(Some("z"), &int32_schema(&["k"]), Some(vec![0]))?
        .filter(col("z.k").eq(out_ref_col(DataType::Int32, "public.t.c")))?
        .build()?;
    let holding = table_scan(
        Some(TableReference::partial("mid", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .filter(exists(Arc::new(innermost)))?
    .build()?;
    let body = LogicalPlanBuilder::from(holding)
        .union(
            table_scan(
                Some(TableReference::partial("public", "t")),
                &schema,
                Some(vec![0, 1]),
            )?
            .build()?,
        )?
        .build()?;
    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![exists(Arc::new(body))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a branch colliding with the correlation it holds captures it",
    );
    Ok(())
}

/// The body's scope is the whole body, not the subtree beneath the node holding
/// the correlation — because that is the scope the *statement* has.
///
/// The nested `EXISTS` sits under a filter over `a` alone, with `mid.t` joined in
/// above it, so the subtree holding it knows only `a`. The emitter nonetheless
/// hoists the predicate to the body's own `WHERE`, emitting
/// `FROM "a" INNER JOIN "mid"."t" ON (…) WHERE EXISTS (…)`, where `"t"."c"`
/// resolves against `"mid"."t"` — a relation `far.t` is not. Neither side of this
/// join answers to the reference, so nothing downstream would refuse it: reading
/// the holding node's subtree as the scope reports a reference still travelling
/// outward and emits the capture.
#[test]
fn test_unparse_left_semi_join_refuses_nested_reference_captured_above_its_own_node()
-> Result<()> {
    let schema = int32_schema(&["c", "d"]);
    let probe = table_scan(
        Some(TableReference::partial("public", "p")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let build = table_scan(
        Some(TableReference::partial("other", "b")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let innermost = table_scan(Some("z"), &int32_schema(&["k"]), Some(vec![0]))?
        .filter(col("z.k").eq(out_ref_col(DataType::Int32, "far.t.c")))?
        .build()?;
    let body = LogicalPlanBuilder::from(
        table_scan(Some("a"), &schema, Some(vec![0, 1]))?
            .filter(exists(Arc::new(innermost)))?
            .build()?,
    )
    .join_on(
        table_scan(
            Some(TableReference::partial("mid", "t")),
            &schema,
            Some(vec![0, 1]),
        )?
        .build()?,
        datafusion_expr::JoinType::Inner,
        vec![col("a.c").eq(col("mid.t.c"))],
    )?
    .build()?;

    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![exists(Arc::new(body))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a reference the body captures above the node holding it must be refused",
    );
    Ok(())
}

/// A relation the emitter buries behind a derived table of its own is not one a
/// nested reference can be said to have arrived at.
///
/// The body is a `Window` over a `Projection` over `far.t`, which the emitter
/// renders as `FROM (SELECT "c", "d" FROM "far"."t") AS "derived_projection"` —
/// a fixed alias in place of whatever the plan called the relation. The plan
/// still says `far.t` plainly, so a scope collected from the plan alone reports
/// the reference as bound there and stops examining it; nothing after that would
/// look at it again, and this join's build side is `other.t`, whose emitted
/// component is the same `t` the reference is spelled with.
///
/// The refusal is a price, not a repair. Rendered, this plan's SQL happens to
/// bind correctly — the body's own `FROM` is aliased `"t"`, which re-supplies the
/// component the derived table took away, so the innermost `"t"."c"` resolves to
/// the row the correlation meant. Whether that holds is a property of aliases the
/// emitter chooses after this guard has run, so the guard cannot rely on it, and
/// being wrong the other way emits the capture instead of refusing it. This
/// records which way it errs.
#[test]
fn test_unparse_left_semi_join_refuses_nested_reference_behind_a_derived_window_input()
-> Result<()> {
    let schema = int32_schema(&["c", "d"]);
    let probe = table_scan(
        Some(TableReference::partial("public", "p")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let build = table_scan(
        Some(TableReference::partial("other", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .build()?;
    let innermost = table_scan(Some("z"), &int32_schema(&["k"]), Some(vec![0]))?
        .filter(col("z.k").eq(out_ref_col(DataType::Int32, "far.t.c")))?
        .build()?;

    let projected = table_scan(
        Some(TableReference::partial("far", "t")),
        &schema,
        Some(vec![0, 1]),
    )?
    .project(vec![col("far.t.c"), col("far.t.d")])?
    .build()?;
    let window_expr = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        params: WindowFunctionParams {
            args: vec![col("c")],
            partition_by: vec![],
            order_by: vec![],
            window_frame: WindowFrame::new(None),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }));
    let body = LogicalPlanBuilder::from(projected)
        .window(vec![window_expr])?
        .filter(exists(Arc::new(innermost)))?
        .build()?;

    let plan = LogicalPlanBuilder::from(probe)
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![exists(Arc::new(body))],
        )?
        .build()?;

    assert_captured_correlation_refused(
        &plan,
        "a nested reference behind a derived table the emitter invents must not be \
         read as having arrived",
    );
    Ok(())
}

/// Builds a `LeftSemi` join whose build side is `SubqueryAlias(join_type(safe, t))`
/// and whose correlation is qualified by `t` — the relation the alias does *not*
/// rename.
///
/// The two joined relations are given disjoint column names on purpose. A shared
/// name makes the planner insert a renaming projection, and the alias is then
/// emitted as a derived table, which hides both relations and is the very case
/// this shape has to be kept distinct from.
fn aliased_join_build_side(join_on: Vec<Expr>) -> Result<LogicalPlan> {
    let probe =
        table_scan(Some("t"), &exists_fetch_schema(), Some(vec![0, 1]))?.build()?;

    let joined = table_scan(Some("t"), &int32_schema(&["c"]), Some(vec![0]))?.build()?;
    let inner = table_scan(Some("safe"), &int32_schema(&["k"]), Some(vec![0]))?
        .join_on(joined, datafusion_expr::JoinType::Inner, join_on)?
        .build()?;

    let build = LogicalPlan::SubqueryAlias(datafusion_expr::SubqueryAlias::try_new(
        Arc::new(inner),
        "a",
    )?);

    LogicalPlanBuilder::from(probe)
        .project(vec![col("t.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t.c").eq(col("a.k"))],
        )?
        .build()
}

/// An alias over a join renames one relation, not the join, so the relations
/// beside the renamed one stay addressable and can capture the correlation.
///
/// SQL has no syntax for naming a join, so an alias over one is emitted either as
/// a derived table — which does hide everything below it — or, for the join types
/// `requires_derived_subquery` declines to wrap, by renaming the primary relation
/// in place. This is the second shape:
///
/// ```sql
/// SELECT "t"."d" FROM "t"
/// WHERE EXISTS (SELECT 1 FROM "safe" AS "a" CROSS JOIN "t" WHERE ("t"."c" = "a"."k"))
/// ```
///
/// That is valid SQL, and every database runs it. `"t"."c"` was written against
/// the outer `"t"`, but the subquery's own `FROM` now introduces `"t"`, so it
/// binds there instead: the correlation is gone, the `EXISTS` asks only whether
/// the cross join has a row, and the semi join keeps probe rows it must drop.
/// Wrong rows, with nothing to report them.
///
/// Refused rather than repaired, on the same terms as every other capture this
/// guard finds.
#[test]
fn test_unparse_left_semi_join_refuses_capture_by_a_relation_beside_an_alias()
-> Result<()> {
    // No join condition, so this emits `CROSS JOIN` and nothing in the emitted
    // `ON` names the aliased relation: the SQL below is valid as well as wrong.
    let plan = aliased_join_build_side(vec![])?;

    assert_captured_correlation_refused(
        &plan,
        "a relation the build-side alias does not rename must be seen to capture",
    );
    Ok(())
}

/// The same shape with an inner join, so the refusal is not read as peculiar to
/// `CROSS JOIN`: what decides it is the alias having more than one relation to
/// replace, which is true of every join type `requires_derived_subquery` leaves
/// on the inline path.
#[test]
fn test_unparse_left_semi_join_refuses_capture_beside_an_aliased_inner_join() -> Result<()>
{
    let plan = aliased_join_build_side(vec![col("safe.k").eq(col("t.c"))])?;

    assert_captured_correlation_refused(
        &plan,
        "an inner join beside the aliased relation must be seen to capture too",
    );
    Ok(())
}

/// A schema-qualified `FROM` introduces the bare table name as a correlation
/// name, so it captures a reference qualified that way.
///
/// `FROM s.t2` is addressed as `t2` as readily as `s.t2` — that is how SQL
/// scopes a qualified relation, not a quirk of any one engine. Keying the scope
/// off the emitted qualifier alone looks only for `s.t2`, so a correlation
/// written against an *outer* `t2` matches nothing and reads as reaching
/// outward:
///
/// ```sql
/// SELECT t2.d FROM t2 WHERE EXISTS (SELECT 1 FROM s.t2 WHERE (t2.c = s.t2.c))
/// ```
///
/// Valid SQL, and wrong: `t2.c` binds to the subquery's own `s.t2`, so the
/// predicate compares the inner row with itself and the correlation is gone.
///
/// The full key is kept beside the bare one, so this does not merge `s1.t` with
/// `s2.t` — a correlation naming one of those still fails to match the other.
#[test]
fn test_unparse_left_semi_join_refuses_capture_by_a_qualified_scans_bare_name()
-> Result<()> {
    let schema = exists_fetch_schema();
    // The probe is named `t2`: the bare last component of the build's `s.t2`.
    let probe = table_scan(Some("t2"), &schema, Some(vec![0, 1]))?.build()?;
    let build = table_scan(
        Some(TableReference::partial("s", "t2")),
        &schema,
        Some(vec![0]),
    )?
    .build()?;

    let plan = LogicalPlanBuilder::from(probe)
        .project(vec![col("t2.d")])?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t2.c").eq(col("s.t2.c"))],
        )?
        .build()?;

    assert_captured_correlation_refused_by(
        &Unparser::new(
            &CustomDialectBuilder::default()
                .with_full_qualified_col(true)
                .build(),
        ),
        &plan,
        "a qualified scan's bare name must be seen to capture",
    );
    Ok(())
}

/// A body spelled like the reference's relation but not identical to it is not
/// where the reference arrives, so crediting it drops the reference unexamined.
///
/// Deciding a reference *binds* to an enclosing body ends the enquiry into it —
/// the scopes past that one, which may capture it, are never asked. Every other
/// comparison in this guard folds case, because calling two identifiers the same
/// there costs a pushdown; folding here costs rows instead. On PostgreSQL a body
/// selecting from `"PUBLIC"."T"` does not resolve a reference written against
/// `"public"."t"`, but folded the two are one relation, and this was emitted:
///
/// ```sql
/// SELECT "c", "d" FROM "public"."t"
/// WHERE EXISTS (SELECT 1 FROM "other"."t"
///   WHERE EXISTS (SELECT "c", "d" FROM "PUBLIC"."T"
///     WHERE EXISTS (SELECT "z"."k" FROM "z" WHERE ("z"."k" = "t"."c"))))
/// ```
///
/// `"t"."c"` reaches no `"public"."t"` from there — it binds to the nearest
/// enclosing `FROM` that answers to `t`, which is a relation this join emits.
///
/// The exact comparison declines the arrival, so the reference goes on to be
/// examined and is refused as the capture it is. On a dialect that really does
/// bind the two alike the same strictness costs a pushdown, which is the trade
/// every other name in this guard already makes.
#[test]
fn test_unparse_left_semi_join_refuses_nested_reference_a_case_distinct_body_only_folds_onto()
-> Result<()> {
    let plan =
        nested_exists_bodies(&[TableReference::partial("PUBLIC", "T")], "public.t")?;

    assert_captured_correlation_refused(
        &plan,
        "a body that only case-folds onto the reference's relation must not be read as its home",
    );
    Ok(())
}

/// The `Projection` over `Aggregate` shape a grouped card plans to: group by a
/// truncated timestamp, then project a *wrapped* form of that same grouping
/// expression. The projection reads the aggregate's own output columns, whose names
/// come from the schema rather than being spelled here.
fn projection_wrapping_a_grouping_expr() -> Result<LogicalPlan> {
    let schema = Schema::new(vec![
        Field::new(
            "funded_ts",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
            true,
        ),
        Field::new("tok", DataType::Utf8, true),
    ]);
    let grouped = table_scan(Some("advances"), &schema, None)?
        .aggregate(
            vec![datafusion_functions::expr_fn::date_trunc(
                lit("week"),
                col("advances.funded_ts"),
            )],
            vec![count(lit(1i64))],
        )?
        .build()?;
    let mut outputs = grouped.schema().columns().into_iter();
    let group_output = outputs.next().expect("the grouping expression's output");
    let count_output = outputs.next().expect("the aggregate's output");
    LogicalPlanBuilder::from(grouped)
        .project(vec![
            cast(
                cast(Expr::Column(group_output), DataType::Date32),
                DataType::Utf8,
            )
            .alias("week_start"),
            Expr::Column(count_output).alias("advances_funded"),
        ])?
        .build()
}

/// A dialect that resolves `GROUP BY` against whole select items only gets the
/// aggregate in a scope of its own.
///
/// Flattened, the statement puts the grouping expression bare in `GROUP BY` and
/// wrapped in the select list, and `GoogleSQL` refuses it outright: "SELECT list
/// expression references column funded_ts which is neither grouped nor
/// aggregated". The whole statement fails, not one row of it.
///
/// The scope is asserted, not just that a statement comes out, because the two
/// cheaper renderings parse and return the wrong rows. `GROUP BY <output alias>`
/// and `GROUP BY <ordinal>` group by the value the projection computes, so a
/// projection that is not injective over the grouping expression collapses
/// distinct groups into one and sums their aggregates.
#[test]
fn test_projection_wrapping_a_grouping_expr_scopes_the_aggregate() -> Result<()> {
    let plan = projection_wrapping_a_grouping_expr()?;
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();

    let grouping_at = sql
        .find("GROUP BY")
        .unwrap_or_else(|| panic!("a GROUP BY in: {sql}"));
    let depth = sql[..grouping_at].chars().fold(0i32, |d, c| match c {
        '(' => d + 1,
        ')' => d - 1,
        _ => d,
    });
    assert!(
        depth >= 1,
        "the grouping has to be a scope of its own for this dialect: {sql}"
    );
    // The grouping expression must be rendered only inside the scope. Asserted on
    // the rendered call rather than on the base column, because the dialect
    // sanitises the derived output's alias out of the schema name, which spells the
    // base column inside it.
    let outer_select = &sql[..sql
        .find("FROM")
        .unwrap_or_else(|| panic!("a FROM in: {sql}"))];
    assert!(
        !outer_select.contains("TIMESTAMP_TRUNC"),
        "the outer select list still re-derives the grouping expression, which is what \
         this dialect cannot bind against its GROUP BY: {sql}"
    );
    // Non-vacuity: a scope that dropped the grouping or the aggregate would satisfy
    // both assertions above.
    assert!(
        sql[grouping_at..].contains("ISOWEEK") || sql.contains("TIMESTAMP_TRUNC"),
        "the scope has to carry the grouping expression: {sql}"
    );
    assert!(
        sql.to_uppercase().contains("COUNT("),
        "the scope has to carry the aggregate: {sql}"
    );
    Ok(())
}

/// A dialect that does resolve `GROUP BY` against sub-expressions keeps the single
/// `SELECT`, so the scope above is not paid where it buys nothing.
#[test]
fn test_projection_wrapping_a_grouping_expr_stays_flat_where_it_binds() -> Result<()> {
    let plan = projection_wrapping_a_grouping_expr()?;
    let sql = Unparser::new(&UnparserPostgreSqlDialect {})
        .plan_to_sql(&plan)?
        .to_string();

    let grouping_at = sql
        .find("GROUP BY")
        .unwrap_or_else(|| panic!("a GROUP BY in: {sql}"));
    let depth = sql[..grouping_at].chars().fold(0i32, |d, c| match c {
        '(' => d + 1,
        ')' => d - 1,
        _ => d,
    });
    assert_eq!(depth, 0, "PostgreSQL binds the wrapped select item: {sql}");
    Ok(())
}

/// A grouping expression that is a bare column needs no scope, in any dialect: a
/// column reference is matched wherever it appears. Without this the scope would be
/// paid on most grouped statements a `BigQuery` connector emits.
#[test]
fn test_projection_wrapping_a_grouped_column_stays_flat() -> Result<()> {
    let schema = Schema::new(vec![Field::new("tok", DataType::Utf8, true)]);
    let grouped = table_scan(Some("advances"), &schema, None)?
        .aggregate(vec![col("advances.tok")], vec![count(lit(1i64))])?
        .build()?;
    let mut outputs = grouped.schema().columns().into_iter();
    let group_output = outputs.next().expect("the grouped column's output");
    let count_output = outputs.next().expect("the aggregate's output");
    let plan = LogicalPlanBuilder::from(grouped)
        .project(vec![
            cast(Expr::Column(group_output), DataType::Utf8).alias("k"),
            Expr::Column(count_output).alias("n"),
        ])?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    let grouping_at = sql
        .find("GROUP BY")
        .unwrap_or_else(|| panic!("a GROUP BY in: {sql}"));
    let depth = sql[..grouping_at].chars().fold(0i32, |d, c| match c {
        '(' => d + 1,
        ')' => d - 1,
        _ => d,
    });
    assert_eq!(
        depth, 0,
        "a grouped column reference is matched nested, so no scope is needed: {sql}"
    );
    Ok(())
}

/// A wrapped *aggregate* is legal in every dialect — `CAST(min(t) AS DATE)` is not
/// an ungrouped column reference — so it must not trigger the scope either.
#[test]
fn test_projection_wrapping_an_aggregate_stays_flat() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new(
            "funded_ts",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
            true,
        ),
        Field::new("tok", DataType::Utf8, true),
    ]);
    let grouped = table_scan(Some("advances"), &schema, None)?
        .aggregate(
            vec![col("advances.tok")],
            vec![datafusion_functions_aggregate::expr_fn::min(col(
                "advances.funded_ts",
            ))],
        )?
        .build()?;
    let mut outputs = grouped.schema().columns().into_iter();
    let group_output = outputs.next().expect("the grouped column's output");
    let min_output = outputs.next().expect("the aggregate's output");
    let plan = LogicalPlanBuilder::from(grouped)
        .project(vec![
            Expr::Column(group_output).alias("tok"),
            cast(Expr::Column(min_output), DataType::Date32).alias("first_day"),
        ])?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    let grouping_at = sql
        .find("GROUP BY")
        .unwrap_or_else(|| panic!("a GROUP BY in: {sql}"));
    let depth = sql[..grouping_at].chars().fold(0i32, |d, c| match c {
        '(' => d + 1,
        ')' => d - 1,
        _ => d,
    });
    assert_eq!(depth, 0, "a wrapped aggregate needs no scope: {sql}");
    Ok(())
}

/// `SUM(v) OVER (ORDER BY k …)` with the frame `frame` and the NULL placement
/// `asc`/`nulls_first`. `k` is nullable, which is the case the placement decides.
fn windowed_sum(frame: WindowFrame, asc: bool, nulls_first: bool) -> Result<LogicalPlan> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]);
    let windowed = Expr::from(WindowFunction {
        fun: WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        params: WindowFunctionParams {
            args: vec![col("t.v")],
            partition_by: vec![],
            order_by: vec![datafusion_expr::expr::Sort::new(
                col("t.k"),
                asc,
                nulls_first,
            )],
            window_frame: frame,
            null_treatment: None,
            filter: None,
            distinct: false,
        },
    });
    table_scan(Some("t"), &schema, None)?
        .window(vec![windowed])?
        .build()
}

/// Builds `<window fn>(t.v) OVER (ORDER BY t.k <frame>)` for a named window
/// function, so a dialect's framing decision can be read off the rendered
/// `OVER` clause.
fn windowed_call(
    fun: WindowFunctionDefinition,
    args: Vec<Expr>,
    frame: WindowFrame,
) -> Result<LogicalPlan> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]);
    let windowed = Expr::from(WindowFunction {
        fun,
        params: WindowFunctionParams {
            args,
            partition_by: vec![],
            order_by: vec![datafusion_expr::expr::Sort::new(col("t.k"), true, false)],
            window_frame: frame,
            null_treatment: None,
            filter: None,
            distinct: false,
        },
    });
    table_scan(Some("t"), &schema, None)?
        .window(vec![windowed])?
        .build()
}

/// `BigQuery` refuses a framing clause on `LEAD` and `LAG`, so the frame is
/// dropped for those two — but kept for the navigation functions that do accept
/// one, because dropping theirs would change which rows contribute rather than
/// fix a rejection.
#[test]
fn test_bigquery_drops_the_frame_only_from_lead_and_lag() -> Result<()> {
    let rows = WindowFrame::new_bounds(
        datafusion_expr::window_frame::WindowFrameUnits::Rows,
        datafusion_expr::window_frame::WindowFrameBound::Preceding(
            datafusion_common::ScalarValue::UInt64(None),
        ),
        datafusion_expr::window_frame::WindowFrameBound::CurrentRow,
    );
    let rendered = |fun: WindowFunctionDefinition, args: Vec<Expr>| -> Result<String> {
        let plan = windowed_call(fun, args, rows.clone())?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };

    for (name, fun) in [
        (
            "LEAD",
            WindowFunctionDefinition::WindowUDF(
                datafusion_functions_window::lead_lag::lead_udwf(),
            ),
        ),
        (
            "LAG",
            WindowFunctionDefinition::WindowUDF(
                datafusion_functions_window::lead_lag::lag_udwf(),
            ),
        ),
    ] {
        let sql = rendered(fun, vec![col("t.v")])?;
        assert!(
            !sql.contains("ROWS BETWEEN"),
            "{name} refuses a framing clause, so none may be emitted: {sql}"
        );
        // Non-vacuity: the window and its ordering still have to be there.
        assert!(
            sql.contains("OVER (ORDER BY `t`.`k`"),
            "{name} keeps its window and ordering: {sql}"
        );
    }

    // The control: a navigation function that accepts a frame keeps it, so the
    // frame is not dropped from every window function.
    let kept = rendered(
        WindowFunctionDefinition::WindowUDF(
            datafusion_functions_window::nth_value::first_value_udwf(),
        ),
        vec![col("t.v")],
    )?;
    assert!(
        kept.contains("ROWS BETWEEN"),
        "FIRST_VALUE accepts a frame, so dropping it would change the rows: {kept}"
    );

    Ok(())
}

/// A dialect that accepts only its own NULL placement inside a `RANGE` frame gets
/// the placement as a leading `IS NULL` key, and keeps the rows the plan asked for.
///
/// `GoogleSQL` rejects `NULLS LAST` with `ASC` and `NULLS FIRST` with `DESC` there,
/// and an `ORDER BY` with no explicit frame implies `RANGE` for an aggregate — so
/// the plain `SUM(x) OVER (ORDER BY x)` a plan normalizes to `ASC NULLS LAST` was
/// refused outright.
///
/// Dropping the clause is not the fix and is worse than the failure: `GoogleSQL`
/// defaults to NULLs *first* ascending where `DataFusion` defaults to last, so a
/// dropped clause moves the NULL rows to the other end of the ordering and changes
/// which rows each frame covers. Measured against real BigQuery on
/// `k ∈ {1, 2, NULL, 3}`, `v ∈ {10, 20, 7, 5}`: the placement the plan asks for
/// gives `(NULL,42) (1,10) (2,30) (3,35)`, and dropping it gives
/// `(NULL,7) (1,17) (2,37) (3,42)`.
#[test]
fn test_range_window_nulls_placement_becomes_a_leading_key() -> Result<()> {
    for (asc, nulls_first, direction) in [(true, false, "ASC"), (false, true, "DESC")] {
        let plan = windowed_sum(WindowFrame::new(Some(false)), asc, nulls_first)?;
        let sql = Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string();

        assert!(
            sql.contains(&format!("`k` IS NULL {direction}")),
            "the NULL placement has to be spelled as a leading key ordered \
             {direction}: {sql}"
        );
        assert!(
            !sql.contains("NULLS LAST") && !sql.contains("NULLS FIRST"),
            "no NULLS clause may survive inside the RANGE frame, which is what \
             BigQuery refuses: {sql}"
        );
        // Non-vacuity: the key itself, its direction and the frame all have to
        // remain, or the statement orders or frames differently.
        assert!(
            sql.contains(&format!(
                "`k` {direction} RANGE BETWEEN UNBOUNDED PRECEDING"
            )) || sql.contains(&format!("`k` {direction} RANGE")),
            "the ordering key and its frame have to survive: {sql}"
        );
    }
    Ok(())
}

/// The placement is rewritten only where the dialect would refuse it. Four
/// controls: its own default placement, a `ROWS` frame, a dialect that accepts any
/// placement, and a `RANGE` frame carrying an offset bound — the last cannot take a
/// second `ORDER BY` key at all ("a RANGE-based window with OFFSET PRECEDING or
/// OFFSET FOLLOWING boundaries must have exactly one ORDER BY key").
#[test]
fn test_range_window_nulls_placement_left_alone_where_it_binds() -> Result<()> {
    let range = WindowFrame::new(Some(false));
    let rows = WindowFrame::new_bounds(
        datafusion_expr::window_frame::WindowFrameUnits::Rows,
        datafusion_expr::window_frame::WindowFrameBound::Preceding(
            datafusion_common::ScalarValue::UInt64(None),
        ),
        datafusion_expr::window_frame::WindowFrameBound::CurrentRow,
    );
    let offset_range = WindowFrame::new_bounds(
        datafusion_expr::window_frame::WindowFrameUnits::Range,
        datafusion_expr::window_frame::WindowFrameBound::Preceding(
            datafusion_common::ScalarValue::UInt64(Some(1)),
        ),
        datafusion_expr::window_frame::WindowFrameBound::CurrentRow,
    );

    // BigQuery's own default placement, a ROWS frame, and an offset RANGE frame.
    for (label, frame, asc, nulls_first) in [
        ("its own default placement", range.clone(), true, true),
        ("a ROWS frame", rows, true, false),
        ("an offset RANGE frame", offset_range, true, false),
    ] {
        let sql = Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&windowed_sum(frame, asc, nulls_first)?)?
            .to_string();
        assert!(
            !sql.contains("IS NULL"),
            "{label}: no leading key is needed here, and adding one to an offset \
             RANGE frame is rejected outright: {sql}"
        );
    }

    // A dialect that accepts any placement keeps the clause it was given.
    let sql = Unparser::new(&UnparserPostgreSqlDialect {})
        .plan_to_sql(&windowed_sum(range, true, false)?)?
        .to_string();
    assert!(
        sql.contains("NULLS LAST") && !sql.contains("IS NULL"),
        "a dialect that can spell the placement must keep spelling it: {sql}"
    );
    Ok(())
}

/// Grouping on a bare column as well as a computed expression: the projection
/// reads the bare column *qualified*, and that qualifier names a relation the new
/// scope encloses. It has to be requalified onto the scope, or the reference binds
/// to nothing.
#[test]
fn test_a_scoped_aggregate_requalifies_a_qualified_group_output() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Utf8, true),
        Field::new(
            "ts",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
            true,
        ),
    ]);
    let grouped = table_scan(Some("t"), &schema, None)?
        .aggregate(
            vec![
                col("t.a"),
                datafusion_functions::expr_fn::date_trunc(lit("week"), col("t.ts")),
            ],
            vec![count(lit(1i64))],
        )?
        .build()?;
    let outputs = grouped.schema().columns();
    let plan = LogicalPlanBuilder::from(grouped)
        .project(vec![
            Expr::Column(outputs[0].clone()).alias("a"),
            cast(Expr::Column(outputs[1].clone()), DataType::Date32).alias("wk"),
        ])?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    let outer_select = &sql[..sql
        .find("FROM")
        .unwrap_or_else(|| panic!("a FROM in: {sql}"))];
    assert!(
        !outer_select.contains("`t`.`a`"),
        "the outer select still names the enclosed relation, which binds to \
         nothing: {sql}"
    );
    assert!(
        outer_select.contains("`a`"),
        "the grouped column still has to be selected: {sql}"
    );
    Ok(())
}

/// Shapes the scope cannot describe keep the rendering they have today rather than
/// being paired up wrongly or failing to build. Both were found by review and
/// confirmed by rendering them.
#[test]
fn test_the_aggregate_scope_declines_shapes_it_cannot_name() -> Result<()> {
    // A ROLLUP is one `Expr::GroupingSet` covering several outputs, and adds an
    // internal grouping-id output, so the scope's positional pairing does not
    // describe it: it recorded the wrong output as the computed one.
    let rollup_schema = Schema::new(vec![
        Field::new("a", DataType::Utf8, true),
        Field::new(
            "ts",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
            true,
        ),
    ]);
    let rollup = table_scan(Some("t"), &rollup_schema, None)?
        .aggregate(
            vec![Expr::GroupingSet(datafusion_expr::GroupingSet::Rollup(
                vec![
                    col("t.a"),
                    datafusion_functions::expr_fn::date_trunc(lit("week"), col("t.ts")),
                ],
            ))],
            vec![count(lit(1i64))],
        )?
        .build()?;
    let outputs = rollup.schema().columns();
    let plan = LogicalPlanBuilder::from(rollup)
        .project(vec![
            cast(Expr::Column(outputs[1].clone()), DataType::Date32).alias("wk"),
        ])?
        .build()?;
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        !sql.contains("derived_aggregate") && sql.contains("ROLLUP"),
        "a grouping set has to keep its flat rendering: {sql}"
    );

    // Grouping a join by two outputs the schema tells apart only by qualifier: the
    // scope names its outputs by the name the schema reports, which drops the
    // qualifier, so naming both would collide and the rewrite would fail to build.
    let left = table_scan(
        Some("l"),
        &Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new(
                "ts",
                DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
                true,
            ),
        ]),
        None,
    )?;
    let right = table_scan(
        Some("r"),
        &Schema::new(vec![Field::new("id", DataType::Int64, true)]),
        None,
    )?
    .build()?;
    let joined = left
        .cross_join(right)?
        .aggregate(
            vec![
                col("l.id"),
                col("r.id"),
                datafusion_functions::expr_fn::date_trunc(lit("week"), col("l.ts")),
            ],
            vec![count(lit(1i64))],
        )?
        .build()?;
    let outputs = joined.schema().columns();
    let plan = LogicalPlanBuilder::from(joined)
        .project(vec![
            cast(Expr::Column(outputs[2].clone()), DataType::Date32).alias("wk"),
        ])?
        .build()?;
    // Before the guard this returned "Schema contains duplicate unqualified field
    // name id" — a query that rendered before stopped rendering at all.
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        !sql.contains("derived_aggregate"),
        "duplicate output names have to keep the flat rendering: {sql}"
    );
    Ok(())
}

/// A volatile window sort key is left alone: the leading key would evaluate it a
/// second time, and could then order by a different value than the key it is
/// placing NULLs within.
#[test]
fn test_a_volatile_range_window_key_keeps_its_nulls_clause() -> Result<()> {
    let plan = {
        let schema = Schema::new(vec![Field::new("v", DataType::Int64, true)]);
        let windowed = Expr::from(WindowFunction {
            fun: WindowFunctionDefinition::AggregateUDF(sum_udaf()),
            params: WindowFunctionParams {
                args: vec![col("t.v")],
                partition_by: vec![],
                order_by: vec![datafusion_expr::expr::Sort::new(
                    datafusion_functions::expr_fn::random(),
                    true,
                    false,
                )],
                window_frame: WindowFrame::new(Some(false)),
                null_treatment: None,
                filter: None,
                distinct: false,
            },
        });
        table_scan(Some("t"), &schema, None)?
            .window(vec![windowed])?
            .build()?
    };
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        !sql.contains("IS NULL"),
        "a volatile key must not be evaluated twice: {sql}"
    );
    Ok(())
}

/// The leading key tests the whole sort expression for NULL.
#[test]
fn test_range_window_leading_key_keeps_the_sort_expression_together() -> Result<()> {
    let schema = Schema::new(vec![Field::new("v", DataType::Int64, true)]);
    let windowed = Expr::from(WindowFunction {
        fun: WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        params: WindowFunctionParams {
            args: vec![col("t.v")],
            partition_by: vec![],
            order_by: vec![datafusion_expr::expr::Sort::new(
                col("t.v").gt(lit(1)),
                true,
                false,
            )],
            window_frame: WindowFrame::new(Some(false)),
            null_treatment: None,
            filter: None,
            distinct: false,
        },
    });
    let plan = table_scan(Some("t"), &schema, None)?
        .window(vec![windowed])?
        .build()?;
    for (pretty, expected) in [
        (
            false,
            "ORDER BY (`t`.`v` > 1) IS NULL ASC, (`t`.`v` > 1) ASC",
        ),
        (true, "ORDER BY (`t`.`v` > 1) IS NULL ASC, `t`.`v` > 1 ASC"),
    ] {
        let sql = Unparser::new(&BigQueryDialect {})
            .with_pretty(pretty)
            .plan_to_sql(&plan)?
            .to_string();
        assert!(sql.contains(expected), "{sql}");
    }
    Ok(())
}

/// A `HAVING` already on this `SELECT` was classified against the aggregate below
/// and names an expression only the `SELECT` that computes it can name, so the
/// scope is declined rather than stranding it.
///
/// Found by review and confirmed by rendering: before the guard this emitted
/// `… FROM (SELECT … GROUP BY …) AS derived_aggregate_1 HAVING (count(1) > 1)` — a
/// `HAVING` on a `SELECT` that no longer aggregates.
#[test]
fn test_a_having_above_the_projection_declines_the_aggregate_scope() -> Result<()> {
    let schema = Schema::new(vec![Field::new(
        "ts",
        DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
        true,
    )]);
    let grouped = table_scan(Some("t"), &schema, None)?
        .aggregate(
            vec![datafusion_functions::expr_fn::date_trunc(
                lit("week"),
                col("t.ts"),
            )],
            vec![count(lit(1i64))],
        )?
        .build()?;
    let outputs = grouped.schema().columns();
    let aggregate_output = outputs[1].name.clone();
    // The aggregate output is passed through unaliased, so the `Filter` above can
    // unproject it into a `HAVING` before this projection is reached.
    let plan = LogicalPlanBuilder::from(grouped)
        .project(vec![
            cast(Expr::Column(outputs[0].clone()), DataType::Date32).alias("wk"),
            Expr::Column(outputs[1].clone()),
        ])?
        .filter(col(aggregate_output).gt(lit(1i64)))?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        sql.contains("HAVING"),
        "the grouped predicate has to survive: {sql}"
    );
    assert!(
        !sql.contains("derived_aggregate"),
        "the aggregate must stay in the SELECT its HAVING names: {sql}"
    );
    Ok(())
}

/// `BigQuery` has no timezone qualifier on a timestamp type: `TIMESTAMP` is the
/// absolute instant and `DATETIME` the civil date-and-time, so the Arrow zone has
/// to select the type rather than decorate it.
///
/// The shape here is the one a dashboard card plans to — a `DATETIME` column
/// compared against a value the source SQL wrote `CAST(x AS TIMESTAMP)` for, which
/// DataFusion types tz-naive. Rendering that cast as `TIMESTAMP` gives the two
/// sides no common supertype and `BigQuery` refuses the whole statement with "No
/// matching signature for operator >= for argument types: DATETIME, TIMESTAMP".
/// Both operands must land on the same type.
///
/// The tz-aware arm is the guard: a zone-carrying cast must keep emitting
/// `TIMESTAMP`, so this cannot be "fixed" by sending every timestamp to
/// `DATETIME` and re-breaking the instant-typed columns.
#[test]
fn test_bigquery_timestamp_cast_follows_the_arrow_timezone() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new(
            "accepted_at",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
        Field::new(
            "decided_at",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
    ]);

    for (cast_type, expected_cast, description) in [
        (
            DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
            "DATETIME",
            "a tz-naive cast is BigQuery's civil type",
        ),
        (
            DataType::Timestamp(
                arrow::datatypes::TimeUnit::Nanosecond,
                Some("UTC".into()),
            ),
            "TIMESTAMP",
            "a zone-carrying cast is BigQuery's instant type",
        ),
    ] {
        let plan = table_scan(Some("ao"), &schema, None)?
            .filter(col("ao.accepted_at").gt_eq(cast(col("ao.decided_at"), cast_type)))?
            .build()?;

        let sql = Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string();

        assert!(
            sql.contains(&format!("AS {expected_cast})")),
            "{description}: expected a cast to {expected_cast} in: {sql}"
        );
    }

    Ok(())
}

/// A timestamp *literal* is emitted as text that either carries a zone offset or
/// does not, so its cast target has to agree with the string and not only with the
/// Arrow type.
///
/// `BigQuery` reads neither spelling loosely: an offset-bearing string cast to
/// `DATETIME` is rejected ("Invalid datetime string"), and a bare civil string cast
/// to `TIMESTAMP` is silently read as UTC, which is the wrong type to compare
/// against a `DATETIME` column. Every other dialect must keep the rendering it
/// had, which is what makes this a `BigQuery` fix and not a change to the shared
/// literal path.
#[test]
fn test_bigquery_timestamp_literal_cast_follows_the_offset_it_renders() -> Result<()> {
    let naive = lit(datafusion_common::ScalarValue::TimestampNanosecond(
        Some(1_757_934_000_123_456_789),
        None,
    ));
    let aware = lit(datafusion_common::ScalarValue::TimestampNanosecond(
        Some(1_757_934_000_123_456_789),
        Some("+00:00".into()),
    ));

    let bigquery = Unparser::new(&BigQueryDialect {});
    assert!(
        bigquery
            .expr_to_sql(&naive)?
            .to_string()
            .ends_with("AS DATETIME)"),
        "a literal with no offset is the civil type"
    );
    assert!(
        bigquery
            .expr_to_sql(&aware)?
            .to_string()
            .ends_with("AS TIMESTAMP)"),
        "a literal carrying an offset is the instant type"
    );

    // PostgreSQL ignores the offset in the text when it casts to `TIMESTAMP`, and
    // DuckDB compares the result in the zone of the session.
    let cast_target = |sql: String| sql.rsplit_once("' ").map(|(_, t)| t.to_string());
    for dialect in [
        &UnparserPostgreSqlDialect {} as &dyn UnparserDialect,
        &datafusion_sql::unparser::dialect::DuckDBDialect::new(),
    ] {
        let unparser = Unparser::new(dialect);
        assert_eq!(
            cast_target(unparser.expr_to_sql(&naive)?.to_string()).as_deref(),
            Some("AS TIMESTAMP)")
        );
        assert_eq!(
            cast_target(unparser.expr_to_sql(&aware)?.to_string()).as_deref(),
            Some("AS TIMESTAMP WITH TIME ZONE)")
        );
    }

    // The zone does not reach the cast target in the other dialects.
    for dialect in [
        &UnparserDefaultDialect {} as &dyn UnparserDialect,
        &UnparserMySqlDialect {},
        &SqliteDialect {},
    ] {
        let unparser = Unparser::new(dialect);
        assert_eq!(
            cast_target(unparser.expr_to_sql(&naive)?.to_string()),
            cast_target(unparser.expr_to_sql(&aware)?.to_string()),
            "the shared literal path must not gain a zone-dependent cast target"
        );
    }

    Ok(())
}

/// Spark and Databricks have no `TIMESTAMP WITH TIME ZONE` type, and their dialects
/// set no timestamp type of their own, so the default has to be plain `TIMESTAMP`.
#[test]
fn test_default_dialect_casts_a_zoned_timestamp_literal_to_timestamp() -> Result<()> {
    let literal = lit(datafusion_common::ScalarValue::TimestampSecond(
        Some(1_704_067_200),
        Some("+00:00".into()),
    ));
    assert_eq!(
        Unparser::new(&UnparserDefaultDialect {})
            .expr_to_sql(&literal)?
            .to_string(),
        "CAST('2024-01-01T00:00:00+00:00' AS TIMESTAMP)"
    );
    Ok(())
}

/// DataFusion's internal name for a function is not always the name the target
/// engine answers to. `BigQuery` has no `btrim` and no `now`, and says so —
/// "Function not found: btrim; Did you mean trim?" — which fails the whole
/// statement.
///
/// `btrim` is DataFusion's name for the SQL-standard `TRIM(BOTH ...)`, and
/// `BigQuery`'s `TRIM` trims both ends and takes the optional character set in the
/// same position, so the rename is the entire translation. `now()` carries the
/// session timezone, which is unset by default, so its declared type is the civil
/// one and `CURRENT_DATETIME` is the match — `CURRENT_TIMESTAMP` is an instant,
/// which a `DATETIME` column has no common supertype with.
///
/// The one-sided trims are the guard: `ltrim`/`rtrim` mean something different
/// from `TRIM`, and `BigQuery` matches function names case-insensitively so they
/// already resolve. Renaming them would silently start trimming the other end.
#[test]
fn test_bigquery_renames_only_the_functions_it_cannot_resolve() -> Result<()> {
    use datafusion_functions::datetime::expr_fn as datetime_fn;
    use datafusion_functions::string::expr_fn as string_fn;

    let unparser = Unparser::new(&BigQueryDialect {});

    for (expr, expected, description) in [
        (
            string_fn::btrim(vec![col("s")]),
            "TRIM(`s`)",
            "btrim is BigQuery's TRIM",
        ),
        (
            string_fn::btrim(vec![col("s"), lit("xy")]),
            "TRIM(`s`, 'xy')",
            "the character set keeps its position",
        ),
        (
            datetime_fn::now(),
            "CURRENT_DATETIME()",
            "now() carries the session timezone, unset by default, so its              declared type is the civil one",
        ),
    ] {
        assert_eq!(
            unparser.expr_to_sql(&expr)?.to_string(),
            expected,
            "{description}"
        );
    }

    // The one-sided trims must come through untouched.
    for (expr, name) in [
        (string_fn::ltrim(vec![col("s")]), "ltrim"),
        (string_fn::rtrim(vec![col("s")]), "rtrim"),
    ] {
        let sql = unparser.expr_to_sql(&expr)?.to_string();
        assert!(
            sql.to_lowercase().starts_with(name),
            "{name} trims one end and must not be rewritten to TRIM: {sql}"
        );
    }

    Ok(())
}

/// DataFusion types `date - date` as an `Int64` count of days. BigQuery types
/// `DATE - DATE` as an `INTERVAL`, so the bare operator hands the plan's integer
/// day count to BigQuery as a duration. Whatever the plan does with it next then
/// fails: comparing it to a number gives "No matching signature for operator <
/// for argument types: INTERVAL, INT64", and casting it gives "Invalid cast from
/// INTERVAL to INT64".
///
/// `DATE_DIFF(lhs, rhs, DAY)` is the same quantity with the type the plan means.
///
/// The negative arms carry the weight here. The unparser has no schema, so the
/// rewrite fires only where both operands prove their own date type. A bare
/// column of date type is left alone deliberately: the alternative is guessing,
/// and `date - interval` is a different, legitimate expression that BigQuery
/// accepts and that a date difference would destroy.
#[test]
fn test_bigquery_date_subtraction_becomes_a_day_count() -> Result<()> {
    let unparser = Unparser::new(&BigQueryDialect {});

    let date_difference = cast(col("created_at"), DataType::Date32)
        - cast(col("funding_date"), DataType::Date32);

    assert_eq!(
        unparser.expr_to_sql(&date_difference)?.to_string(),
        "DATE_DIFF(CAST(`created_at` AS DATE), CAST(`funding_date` AS DATE), DAY)",
        "two date operands are a day count"
    );

    // Wrapped in the integer cast the reporting statements apply. The day count is
    // already INT64, so the cast is a no-op rather than the rejected INTERVAL cast.
    assert_eq!(
        unparser
            .expr_to_sql(&cast(date_difference.clone(), DataType::Int32))?
            .to_string(),
        "CAST(DATE_DIFF(CAST(`created_at` AS DATE), CAST(`funding_date` AS DATE), DAY) \
         AS INTEGER)",
        "the integer cast applies to the day count"
    );

    // Negative arms: none of these are a date difference and all must keep `-`.
    let interval = lit(datafusion_common::ScalarValue::IntervalMonthDayNano(Some(
        arrow::datatypes::IntervalMonthDayNano::new(0, 1, 0),
    )));
    for (expr, description) in [
        (
            cast(col("d"), DataType::Date32) - interval,
            "date minus interval is a date, not a day count",
        ),
        (col("a") - col("b"), "bare columns do not prove a date type"),
        (
            cast(col("a"), DataType::Int64) - cast(col("b"), DataType::Int64),
            "numeric operands are ordinary arithmetic",
        ),
        (
            cast(col("a"), DataType::Date32) + cast(col("b"), DataType::Date32),
            "only subtraction is a difference",
        ),
    ] {
        let sql = unparser.expr_to_sql(&expr)?.to_string();
        assert!(!sql.contains("DATE_DIFF"), "{description}: {sql}");
    }

    // Every other dialect keeps the operator.
    assert_eq!(
        Unparser::new(&UnparserDefaultDialect {})
            .expr_to_sql(&date_difference)?
            .to_string(),
        "(CAST(created_at AS DATE) - CAST(funding_date AS DATE))",
        "the rewrite is BigQuery's, not the shared path's"
    );

    Ok(())
}

/// The date rewrites need the operands' types, and expression unparsing has no
/// schema. A plan node does, so the types are made explicit there first.
///
/// These are the two shapes the expression-only rule cannot reach: a subtraction
/// where one side is a bare date column, and an integer cast of one. Both are
/// day counts in the plan; BigQuery refuses the first as `INTERVAL` against
/// `INT64` and the second outright ("Invalid cast from DATE to INT64").
///
/// `UNIX_DATE` is the day number DataFusion means by casting a `Date32` to an
/// integer — zero at the epoch, negative before it — so the two spellings agree
/// on every date, not just the ones a test happens to pick.
#[test]
fn test_bigquery_reads_date_operand_types_from_the_plan() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new(
            "requested_at",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
        Field::new("repayment_date", DataType::Date32, true),
        Field::new("chosen_date", DataType::Date32, true),
        Field::new("decided_on", DataType::Date32, true),
        Field::new("amount", DataType::Int64, true),
        Field::new("label", DataType::Utf8, true),
    ]);

    // One explicit cast, one bare date column.
    let plan = table_scan(Some("p"), &schema, None)?
        .project(vec![
            (cast(col("p.requested_at"), DataType::Date32) - col("p.repayment_date"))
                .alias("dpd"),
        ])?
        .build()?;
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        sql.contains("DATE_DIFF(") && !sql.contains(" - "),
        "a bare date column still makes a day count: {sql}"
    );

    // Integer casts of two bare date columns.
    let plan = table_scan(Some("r"), &schema, None)?
        .project(vec![
            (cast(col("r.chosen_date"), DataType::Int32)
                - cast(col("r.decided_on"), DataType::Int32))
            .alias("term_days"),
        ])?
        .build()?;
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        sql.matches("UNIX_DATE(").count() == 2,
        "each date-to-integer cast is a day number: {sql}"
    );
    assert!(
        !sql.contains("AS INTEGER"),
        "no cast from DATE to an integer may survive: {sql}"
    );

    // Negative arms: nothing here is a date, and all must keep their cast or
    // operator. A string cast to an integer especially must not become a day
    // number.
    for (projection, description) in [
        (
            cast(col("n.amount"), DataType::Int32).alias("a"),
            "an integer cast of a number",
        ),
        (
            cast(col("n.label"), DataType::Int64).alias("a"),
            "an integer cast of a string",
        ),
        (
            (col("n.amount") - lit(1i64)).alias("a"),
            "numeric subtraction",
        ),
        (
            (col("n.repayment_date")
                - lit(datafusion_common::ScalarValue::IntervalMonthDayNano(Some(
                    arrow::datatypes::IntervalMonthDayNano::new(0, 1, 0),
                ))))
            .alias("a"),
            "a date minus an interval, which is a date",
        ),
    ] {
        let plan = table_scan(Some("n"), &schema, None)?
            .project(vec![projection])?
            .build()?;
        let sql = Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string();
        assert!(
            !sql.contains("UNIX_DATE") && !sql.contains("DATE_DIFF"),
            "{description} is not a day count: {sql}"
        );
    }

    // The pass is BigQuery's: no other dialect sees a changed plan.
    let plan = table_scan(Some("p"), &schema, None)?
        .project(vec![
            (cast(col("p.requested_at"), DataType::Date32) - col("p.repayment_date"))
                .alias("dpd"),
        ])?
        .build()?;
    assert_eq!(
        Unparser::new(&UnparserDefaultDialect {})
            .plan_to_sql(&plan)?
            .to_string(),
        "SELECT (CAST(p.requested_at AS DATE) - p.repayment_date) AS dpd FROM p",
        "the shared path keeps the operator and adds no cast"
    );

    Ok(())
}

/// `to_unixtime` and `to_timestamp` have no single BigQuery counterpart: the
/// right spelling depends on the operand's type, so a rename cannot do it.
///
/// `UNIX_SECONDS` takes only a `TIMESTAMP` and refuses a `DATETIME` ("No matching
/// signature for function UNIX_SECONDS"), so a civil operand is read as an
/// instant in UTC first — the reading DataFusion gives a tz-naive timestamp and a
/// date. Going the other way, BigQuery has no `TIMESTAMP(int)` ("No matching
/// signature for function TIMESTAMP"); `TIMESTAMP_SECONDS` is the integer form,
/// and its result is an instant, so it is brought back to the civil type
/// `to_timestamp` declares.
///
/// An operand whose type is not evident keeps the old rendering rather than
/// getting a guessed one — the string arms below, where DataFusion's parsing
/// rules are not BigQuery's.
#[test]
fn test_bigquery_unix_time_conversions_follow_the_operand_type() -> Result<()> {
    use datafusion_functions::datetime::expr_fn as datetime_fn;

    let schema = Schema::new(vec![
        Field::new(
            "naive_at",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
        Field::new(
            "aware_at",
            DataType::Timestamp(
                arrow::datatypes::TimeUnit::Microsecond,
                Some("UTC".into()),
            ),
            true,
        ),
        Field::new("opened_on", DataType::Date32, true),
        Field::new("secs", DataType::Int64, true),
        Field::new("label", DataType::Utf8, true),
    ]);

    let rendered = |expr: Expr| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .project(vec![expr.alias("v")])?
            .build()?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };

    // A civil operand is read as an instant; an instant is used as it is.
    assert!(
        rendered(datetime_fn::to_unixtime(vec![col("t.naive_at")]))?
            .contains("UNIX_SECONDS(TIMESTAMP("),
        "a tz-naive operand has to become an instant first"
    );
    assert!(
        rendered(datetime_fn::to_unixtime(vec![col("t.opened_on")]))?
            .contains("UNIX_SECONDS(TIMESTAMP("),
        "a date operand has to become an instant first"
    );
    let aware = rendered(datetime_fn::to_unixtime(vec![col("t.aware_at")]))?;
    assert!(
        aware.contains("UNIX_SECONDS(") && !aware.contains("UNIX_SECONDS(TIMESTAMP("),
        "an instant operand needs no conversion: {aware}"
    );

    // Integer seconds keep the civil return type the plan declares.
    assert!(
        rendered(datetime_fn::to_timestamp(vec![col("t.secs")]))?
            .contains("DATETIME(TIMESTAMP_SECONDS("),
        "integer seconds are TIMESTAMP_SECONDS, returned as the civil type"
    );

    // Negative arms: a string operand is left exactly as it was.
    for expr in [
        datetime_fn::to_unixtime(vec![col("t.label")]),
        datetime_fn::to_timestamp(vec![col("t.label")]),
    ] {
        let sql = rendered(expr)?;
        assert!(
            !sql.contains("UNIX_SECONDS")
                && !sql.contains("TIMESTAMP_SECONDS")
                && !sql.contains("DATETIME("),
            "a string operand must not get a guessed conversion: {sql}"
        );
    }

    // No other dialect is touched.
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![
            datetime_fn::to_unixtime(vec![col("t.naive_at")]).alias("v"),
        ])?
        .build()?;
    assert_eq!(
        Unparser::new(&UnparserDefaultDialect {})
            .plan_to_sql(&plan)?
            .to_string(),
        "SELECT to_unixtime(t.naive_at) AS v FROM t",
        "the shared path keeps DataFusion's own spelling"
    );

    Ok(())
}

/// DataFusion leaves a mismatched comparison in the plan and coerces at
/// execution: it reads a tz-naive timestamp against a tz-aware one as UTC, and a
/// string against a number by reading the string as that number. `BigQuery` has
/// no common supertype for either pair and refuses the whole statement, so the
/// comparison has to be made to agree first.
///
/// The naive side is cast to the other side's zone, which on epoch-based values
/// is a no-op and is the reading DataFusion already gives — confirmed against
/// BigQuery, where `CAST(DATETIME '1970-01-02' AS TIMESTAMP)` equals
/// `TIMESTAMP '1970-01-02+00'`. So the rows do not move; only the SQL says what
/// was already meant.
///
/// The matched-pair arms are the guard: a comparison whose sides already agree
/// must not collect a cast, and no other dialect may see a changed plan.
#[test]
fn test_bigquery_mismatched_comparison_is_made_to_agree() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new(
            "aware",
            DataType::Timestamp(
                arrow::datatypes::TimeUnit::Microsecond,
                Some("UTC".into()),
            ),
            true,
        ),
        Field::new(
            "naive",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
        Field::new("num", DataType::Int64, true),
        Field::new("txt", DataType::Utf8, true),
        Field::new("flt", DataType::Float64, true),
    ]);

    let rendered = |expr: Expr, dialect: &dyn UnparserDialect| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .filter(expr)?
            .build()?;
        Ok(Unparser::new(dialect).plan_to_sql(&plan)?.to_string())
    };

    // Either order gets the naive side converted, and only that side.
    for expr in [
        col("t.aware").gt_eq(col("t.naive")),
        col("t.naive").gt_eq(col("t.aware")),
    ] {
        let sql = rendered(expr, &BigQueryDialect {})?;
        assert!(
            sql.contains("CAST(`t`.`naive` AS TIMESTAMP)"),
            "the civil side has to become an instant: {sql}"
        );
        assert!(
            !sql.contains("CAST(`t`.`aware`"),
            "the instant side is already agreeing and must be left alone: {sql}"
        );
    }

    // Sides that already agree collect nothing.
    for expr in [
        col("t.aware").gt_eq(col("t.aware")),
        col("t.naive").gt_eq(col("t.naive")),
    ] {
        let sql = rendered(expr, &BigQueryDialect {})?;
        assert!(
            !sql.contains("CAST("),
            "a matched pair needs no conversion: {sql}"
        );
    }

    // A number against text is the same shape, and the target type is
    // DataFusion's own coercion: it reads the text as the number.
    for expr in [col("t.num").eq(col("t.txt")), col("t.txt").eq(col("t.num"))] {
        let sql = rendered(expr, &BigQueryDialect {})?;
        assert!(
            sql.contains("CAST(`t`.`txt` AS BIGINT)"),
            "the text side has to be read as the number: {sql}"
        );
        assert!(
            !sql.contains("CAST(`t`.`num`"),
            "the numeric side is already the common type: {sql}"
        );
    }

    // A pair the engine coerces on its own is left alone rather than dressed up.
    let coercible = rendered(col("t.num").eq(col("t.flt")), &BigQueryDialect {})?;
    assert!(
        !coercible.contains("CAST("),
        "INT64 against FLOAT64 needs no help: {coercible}"
    );

    // Every other dialect keeps the comparison it had.
    assert_eq!(
        rendered(
            col("t.aware").gt_eq(col("t.naive")),
            &UnparserDefaultDialect {}
        )?,
        "SELECT * FROM t WHERE (t.aware >= t.naive)",
        "only a dialect that refuses the mix rewrites it"
    );

    Ok(())
}

/// BigQuery holds microseconds and its client refuses a longer literal outright
/// rather than rounding it: seven or more sub-second digits come back as "Invalid
/// timestamp: '...'" and fail the statement. A `now()` folded at plan time
/// carries nanoseconds, so a statement whose own SQL holds no literal can still
/// be handed one it will not accept.
///
/// Six digits and fewer pass through untouched, and no other dialect is capped,
/// so a nanosecond literal still reaches an engine that can store it.
#[test]
fn test_bigquery_timestamp_literal_is_truncated_to_microseconds() -> Result<()> {
    let bigquery = Unparser::new(&BigQueryDialect {});

    for (scalar, expected, description) in [
        (
            datafusion_common::ScalarValue::TimestampNanosecond(
                Some(1_776_177_802_860_544_307),
                Some("UTC".into()),
            ),
            "'2026-04-14T14:43:22.860544+00:00'",
            "nanoseconds are cut to microseconds",
        ),
        (
            datafusion_common::ScalarValue::TimestampNanosecond(
                Some(1_776_177_802_860_544_307),
                None,
            ),
            "'2026-04-14 14:43:22.860544'",
            "the civil form is cut the same way",
        ),
        (
            datafusion_common::ScalarValue::TimestampMicrosecond(
                Some(1_776_177_802_860_544),
                Some("UTC".into()),
            ),
            "'2026-04-14T14:43:22.860544+00:00'",
            "a literal already within range is untouched",
        ),
        (
            datafusion_common::ScalarValue::TimestampMillisecond(
                Some(1_776_177_802_860),
                Some("UTC".into()),
            ),
            "'2026-04-14T14:43:22.860+00:00'",
            "fewer digits are not padded",
        ),
    ] {
        let sql = bigquery.expr_to_sql(&lit(scalar))?.to_string();
        assert!(sql.contains(expected), "{description}: {sql}");
    }

    // No other dialect is capped: a nanosecond literal survives in full.
    let nanos = lit(datafusion_common::ScalarValue::TimestampNanosecond(
        Some(1_776_177_802_860_544_307),
        Some("UTC".into()),
    ));
    for dialect in [
        &UnparserDefaultDialect {} as &dyn UnparserDialect,
        &UnparserPostgreSqlDialect {},
    ] {
        let sql = Unparser::new(dialect).expr_to_sql(&nanos)?.to_string();
        assert!(
            sql.contains(".860544307"),
            "an uncapped dialect keeps every digit: {sql}"
        );
    }

    Ok(())
}

/// A bare literal is not a portable `GROUP BY` key. `BigQuery` refuses one
/// outright ("Cannot GROUP BY literal values"), and an engine that reads a bare
/// integer there as a select-list ordinal groups by something other than the
/// constant the plan meant. Casting the literal to the type it already has is
/// accepted everywhere and cannot be read as an ordinal.
///
/// The key is kept rather than dropped. Measured on BigQuery over a table
/// filtered to nothing: `GROUP BY CAST('x' AS STRING)` returns no rows, where
/// dropping the last key leaves a global aggregate returning one row of zeros.
#[test]
fn test_constant_group_by_keys_are_cast_to_their_own_type() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("g", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]);

    let grouped = |keys: Vec<Expr>| -> Result<LogicalPlan> {
        table_scan(Some("t"), &schema, None)?
            .aggregate(keys, vec![count(lit(1i64))])?
            .build()
    };

    // A constant beside a real key: both are grouping keys, and the constant is
    // no longer a bare literal.
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&grouped(vec![lit("POOLED"), col("t.g")])?)?
        .to_string();
    let group_by_clause = &sql[sql.find("GROUP BY").expect("a GROUP BY")..];
    assert!(
        group_by_clause.contains("`t`.`g`"),
        "the real key has to survive: {sql}"
    );
    assert!(
        group_by_clause.contains("CAST('POOLED' AS STRING)"),
        "the constant key has to be cast, not dropped: {sql}"
    );

    // Every dialect gains this, since a bare integer would be read as an
    // ordinal and grouping by a constant means the same everywhere.
    for dialect in [
        &UnparserDefaultDialect {} as &dyn UnparserDialect,
        &UnparserPostgreSqlDialect {},
    ] {
        let sql = Unparser::new(dialect)
            .plan_to_sql(&grouped(vec![lit(1i64), col("t.g")])?)?
            .to_string();
        let group_by_clause = &sql[sql.find("GROUP BY").expect("a GROUP BY")..];
        assert!(
            !group_by_clause.contains("BY 1,") && !group_by_clause.ends_with("BY 1"),
            "a bare integer key would be read as an ordinal: {sql}"
        );
        assert!(
            group_by_clause.contains("CAST(1 AS"),
            "the constant key is cast to the type it already has: {sql}"
        );
    }

    Ok(())
}

/// A comparison needs both sides' types to agree on one, so an operand whose
/// type cannot be read leaves the pair alone. A function call's type follows
/// from its arguments, and without resolving it an instant compared against
/// `date_trunc(...)` kept its zone disagreement and `BigQuery` refused the
/// statement with "No matching signature for operator >= ... TIMESTAMP,
/// DATETIME".
#[test]
fn test_bigquery_agrees_a_comparison_against_a_function_call() -> Result<()> {
    let schema = Schema::new(vec![Field::new(
        "instant",
        DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, Some("UTC".into())),
        true,
    )]);

    let civil_call = datafusion_functions::expr_fn::date_trunc(
        lit("month"),
        cast(
            col("t.instant"),
            DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
        ),
    );
    let plan = table_scan(Some("t"), &schema, None)?
        .filter(col("t.instant").gt_eq(civil_call))?
        .project(vec![col("t.instant")])?
        .build()?;
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();

    assert!(
        sql.matches("CAST(").count() >= 2,
        "both sides of the comparison have to be brought to one type: {sql}"
    );

    // The shape the corpus actually holds: the call is wrapped in an operator, so
    // the type has to survive that too.
    let shifted = table_scan(Some("t"), &schema, None)?
        .filter(col("t.instant").gt_eq(
            datafusion_functions::expr_fn::date_trunc(
                lit("month"),
                cast(
                    col("t.instant"),
                    DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
                ),
            ) - lit(datafusion_common::ScalarValue::IntervalMonthDayNano(Some(
                arrow::datatypes::IntervalMonthDayNano::new(11, 0, 0),
            ))),
        ))?
        .project(vec![col("t.instant")])?
        .build()?;
    let shifted_sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&shifted)?
        .to_string();
    assert!(
        shifted_sql.matches("CAST(").count() >= 2,
        "an operator over the call must not hide its type: {shifted_sql}"
    );

    // And the shape as the plan actually holds it: the argument is a date where
    // the signature declares a timestamp, so the type is only readable once the
    // arguments are coerced through the signature. The two asserts above both
    // passed while this one failed, because they wrote the cast by hand.
    let uncast = table_scan(Some("t"), &schema, None)?
        .filter(
            col("t.instant").gt_eq(datafusion_functions::expr_fn::date_trunc(
                lit("month"),
                datafusion_functions::expr_fn::current_date(),
            )),
        )?
        .project(vec![col("t.instant")])?
        .build()?;
    let uncast_sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&uncast)?
        .to_string();
    assert!(
        uncast_sql.contains("CAST("),
        "an argument needing coercion must not make the call unreadable: {uncast_sql}"
    );

    Ok(())
}

/// The federation optimizer pushes a filter into `TableScan.full_filters`
/// *before* type coercion runs, so the expression the unparser sees is the one
/// the user wrote: `date_trunc('month', current_date())` passes a date where the
/// signature declares a timestamp, and no cast was ever inserted.
///
/// This is the shape the corpus actually produces. A `Filter` node above the
/// scan is coerced by then and does not reproduce it.
#[test]
fn test_bigquery_agrees_a_scan_filter_comparing_against_a_function() -> Result<()> {
    let schema = Schema::new(vec![Field::new(
        "instant",
        DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, Some("UTC".into())),
        true,
    )]);

    let predicate = col("instant").gt_eq(datafusion_functions::expr_fn::date_trunc(
        lit("month"),
        datafusion_functions::expr_fn::current_date(),
    ));
    let plan = table_scan_with_filters(Some("t"), &schema, None, vec![predicate])?
        .project(vec![col("instant")])?
        .build()?;
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();

    assert!(
        sql.contains("CAST("),
        "an instant and a civil truncation have no common supertype in BigQuery, \
         so the scan filter has to bring them together: {sql}"
    );
    Ok(())
}

/// `BigQuery` has no `FILTER (WHERE ...)`: it rejects the statement with
/// "Expected keyword AS but got keyword FILTER". The predicate moves inside the
/// aggregate instead — measured over `[1,2,3]` with `x > 1`, `COUNTIF(x > 1)`
/// and `COUNT(CASE WHEN x > 1 THEN 1 END)` both give 2, and
/// `SUM(CASE WHEN x > 1 THEN x END)` gives 5.
#[test]
fn test_bigquery_moves_an_aggregate_filter_inside_the_aggregate() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("g", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]);

    let rendered = |agg: Expr| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .aggregate(vec![col("t.g")], vec![agg])?
            .build()?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };
    let keeps_rows = col("t.v").gt(lit(1i64));

    // COUNT(*) counts rows, so the predicate is the whole aggregate. The SQL
    // planner rewrites `count(*)` into `count(1)` before the unparser sees it,
    // so that is the shape a federated statement actually carries.
    let counted = rendered(
        datafusion_functions_aggregate::expr_fn::count(lit(1i64))
            .filter(keeps_rows.clone())
            .build()?,
    )?;
    assert!(
        counted.contains("COUNTIF(") && !counted.contains("FILTER"),
        "a filtered row count is COUNTIF: {counted}"
    );

    // A plan assembled directly can still carry the wildcard, and it has to
    // reach `COUNTIF` too — the generic path would render it
    // `COUNT(CASE WHEN p THEN * END)`, which is not valid SQL anywhere.
    #[expect(deprecated, reason = "Expr::Wildcard is still constructible")]
    let wildcard = Expr::Wildcard {
        qualifier: None,
        options: Box::new(datafusion_expr::expr::WildcardOptions::default()),
    };
    let counted_wildcard = rendered(
        datafusion_functions_aggregate::expr_fn::count(wildcard)
            .filter(keeps_rows.clone())
            .build()?,
    )?;
    assert!(
        counted_wildcard.contains("COUNTIF(") && !counted_wildcard.contains("FILTER"),
        "a filtered wildcard row count is COUNTIF too: {counted_wildcard}"
    );

    // Any other aggregate on the allowlist guards its argument instead.
    let summed = rendered(
        datafusion_functions_aggregate::expr_fn::sum(col("t.v"))
            .filter(keeps_rows.clone())
            .build()?,
    )?;
    assert!(
        summed.contains("CASE WHEN") && !summed.contains("FILTER"),
        "a filtered sum guards its argument: {summed}"
    );

    // The bitwise three are on the list too: they skip nulls, are
    // order-independent, and BigQuery spells them under the same names, so they
    // federated before the allowlist and have to keep doing so.
    for (label, aggregate) in [
        (
            "bit_and",
            datafusion_functions_aggregate::bit_and_or_xor::bit_and(col("t.v")),
        ),
        (
            "bit_or",
            datafusion_functions_aggregate::bit_and_or_xor::bit_or(col("t.v")),
        ),
        (
            "bit_xor",
            datafusion_functions_aggregate::bit_and_or_xor::bit_xor(col("t.v")),
        ),
    ] {
        let bitwise = rendered(aggregate.filter(keeps_rows.clone()).build()?)?;
        assert!(
            bitwise.contains("CASE WHEN") && !bitwise.contains("FILTER"),
            "a filtered {label} guards its argument: {bitwise}"
        );
    }

    Ok(())
}

/// A filtered `array_agg` declines, because the rewriting does not survive it.
///
/// `array_agg` keeps null inputs where the rewriting assumes they are skipped,
/// so `CASE WHEN p THEN v END` yields an element for every *rejected* row — and
/// BigQuery refuses to build an array holding a null at all, measured:
/// `ARRAY_AGG(CASE WHEN x > 1 THEN x END)` over `[1,2,3]` is `Array cannot have
/// a null element`. So the rewriting fails for any filter that actually filters,
/// where DataFusion answers `[2, 3]`.
///
/// Declining is what makes that query work: the federation layer refuses the
/// same shape, so the aggregate evaluates locally and returns `[2, 3]` rather
/// than the statement failing at the remote.
///
/// The gate is an allowlist — see `filter_rewrite_is_exact` — so a user-defined
/// aggregate is declined too rather than rewritten on the assumption that it
/// skips nulls.
#[test]
fn test_bigquery_declines_a_filtered_array_agg() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("g", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(
            vec![col("t.g")],
            vec![
                datafusion_functions_aggregate::expr_fn::array_agg(col("t.v"))
                    .filter(col("t.v").gt(lit(1i64)))
                    .build()?,
            ],
        )?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        !sql.contains("CASE WHEN"),
        "a filtered array_agg must not be rewritten into an array of nulls: {sql}"
    );

    Ok(())
}

/// `COUNT(*)` counts rows and so does `COUNT(1)`, but `COUNT(NULL)` counts
/// nothing, so only a *non-null* literal stands in for `*`.
///
/// Measured on BigQuery over `[1,2,3]` with `x > 1`: `COUNT(NULL)` is 0 where
/// `COUNTIF(x > 1)` is 2. Treating every literal as row-counting therefore
/// returns a different number with no error at all.
#[test]
fn test_bigquery_does_not_count_rows_for_a_null_literal() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("g", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(
            vec![col("t.g")],
            vec![
                datafusion_functions_aggregate::expr_fn::count(lit(
                    datafusion_common::ScalarValue::Null,
                ))
                .filter(col("t.v").gt(lit(1i64)))
                .build()?,
            ],
        )?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    // It must not be COUNTIF, *and* it must still federate: `COUNT(CASE WHEN p
    // THEN NULL END)` is 0 exactly as `COUNT(NULL)` is, verified on BigQuery, so
    // declining here would only cost the pushdown. Asserting the absence of
    // COUNTIF alone would pass on a decline too.
    assert!(
        !sql.contains("COUNTIF("),
        "COUNT(NULL) counts no rows, so it is not COUNTIF: {sql}"
    );
    assert!(
        sql.contains("CASE WHEN") && !sql.contains("FILTER"),
        "it still federates, as COUNT over a CASE that is always NULL: {sql}"
    );

    Ok(())
}

/// An ordering does not stop an allowlisted aggregate from being rewritten,
/// because every aggregate on that list ignores input order.
///
/// The rewriting carries no ordering, so this would be a wrong answer for an
/// aggregate whose result depends on one — and that is exactly what the
/// allowlist excludes. Measured over `[3,1,2]`: `sum`, `avg`, `count`, `min` and
/// `max` return the same value ordered ascending, descending or not at all,
/// where `array_agg` returns `[1,2,3]` against `[3,2,1]`. So a separate ordering
/// check would only cost the pushdown.
#[test]
fn test_bigquery_rewrites_an_ordered_filtered_aggregate_that_ignores_order() -> Result<()>
{
    let schema = Schema::new(vec![
        Field::new("g", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]);
    let rendered = |aggregate: Expr| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .aggregate(vec![col("t.g")], vec![aggregate])?
            .build()?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };
    let keeps_rows = col("t.v").gt(lit(1i64));
    let ordering = vec![col("t.v").sort(true, false)];

    // On the allowlist: the ordering is irrelevant to the answer, so it still
    // federates rather than losing the pushdown for nothing.
    let ordered_sum = rendered(
        datafusion_functions_aggregate::expr_fn::sum(col("t.v"))
            .filter(keeps_rows.clone())
            .order_by(ordering.clone())
            .build()?,
    )?;
    assert!(
        ordered_sum.contains("CASE WHEN") && !ordered_sum.contains("FILTER"),
        "a sum ignores its ordering, so an ordered filtered sum still moves the \
         predicate inside: {ordered_sum}"
    );

    // Off the allowlist: declined whether ordered or not, because the `CASE`
    // itself is what it cannot survive.
    let ordered_array_agg = rendered(
        datafusion_functions_aggregate::expr_fn::array_agg(col("t.v"))
            .filter(keeps_rows)
            .order_by(ordering)
            .build()?,
    )?;
    assert!(
        !ordered_array_agg.contains("CASE WHEN"),
        "an array_agg is declined by the allowlist, ordered or not: \
         {ordered_array_agg}"
    );

    // A *descending* ordering is no different, and used to be: the descending
    // check sat above the `FILTER` branch, so this emitted a generic `FILTER`
    // clause. Measured against a real BigQuery project, that came back
    // `Syntax error: Expected ")" but got "("` — a failed query, not a lost
    // pushdown, because a federated statement has no local fallback.
    let descending_sum = rendered(
        datafusion_functions_aggregate::expr_fn::sum(col("t.v"))
            .filter(col("t.v").gt(lit(1i64)))
            .order_by(vec![col("t.v").sort(false, false)])
            .build()?,
    )?;
    assert!(
        descending_sum.contains("CASE WHEN") && !descending_sum.contains("FILTER"),
        "a sum ignores its ordering in either direction, so a descending \
         filtered sum moves the predicate inside too: {descending_sum}"
    );

    Ok(())
}

/// A recursive CTE behind a derived table is hoisted to the top of the statement.
///
/// `WITH RECURSIVE` is only legal at the top of a statement on BigQuery. A
/// generator joined *directly* was already rendered there; the shape that failed
/// puts it behind a derived table, where it is unparsed by building a whole
/// statement and embedding that in parentheses:
///
/// ```text
/// ... INNER JOIN (WITH RECURSIVE `g` AS (...) SELECT `g`.`n` FROM `g`) AS `gg`
///   -> WITH RECURSIVE is only allowed at the top level of the SELECT, CREATE TABLE ...
/// ```
///
/// The optimizer-generated projection/alias shape is exercised by
/// `bigquery_optimized_recursive_cte_roundtrip` in the core SQL integration suite.
#[test]
fn test_bigquery_hoists_a_recursive_cte_behind_a_derived_table() -> Result<()> {
    let plan_for = |query: &str| -> Result<String> {
        let statement = Parser::new(&GenericDialect {})
            .try_with_sql(query)?
            .parse_statement()?;
        let context = MockContextProvider {
            state: MockSessionState::default(),
        };
        let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };

    let generator = "WITH RECURSIVE g AS (\
                       SELECT 1 AS n UNION ALL SELECT n + 1 FROM g WHERE n < 5\
                     ) ";

    // The shape that failed: the generator behind a derived table.
    let behind_derived = plan_for(&format!(
        "{generator}SELECT person.id FROM person JOIN (SELECT n FROM g) gg ON person.id = gg.n"
    ))?;
    assert!(
        behind_derived.starts_with("WITH RECURSIVE"),
        "the CTE has to open the statement: {behind_derived}"
    );
    assert!(
        !behind_derived.contains("JOIN (WITH"),
        "a WITH inside a derived table is what BigQuery refuses: {behind_derived}"
    );
    assert_eq!(
        behind_derived.matches("WITH RECURSIVE").count(),
        1,
        "exactly one, at the top: {behind_derived}"
    );

    // The control: joined directly, which already worked and must keep working.
    let joined_directly = plan_for(&format!(
        "{generator}SELECT person.id FROM person JOIN g ON person.id = g.n"
    ))?;
    assert!(
        joined_directly.starts_with("WITH RECURSIVE"),
        "a directly joined generator still opens the statement: {joined_directly}"
    );

    Ok(())
}

/// Names holding a character BigQuery escapes in a backtick identifier, each with
/// the text it is written as there.
const BIGQUERY_ESCAPED_NAMES: [(&str, &str); 4] = [
    ("a\\b", "a\\\\b"),
    ("a`b", "a\\u0060b"),
    ("a\rb", "a\\rb"),
    ("a\nb", "a\\nb"),
];

fn plan_with_mock_context(query: &str) -> Result<LogicalPlan> {
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(query)?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    SqlToRel::new(&context).sql_statement_to_plan(statement)
}

fn bigquery_sql(plan: &LogicalPlan) -> Result<String> {
    Ok(Unparser::new(&BigQueryDialect {})
        .plan_to_sql(plan)?
        .to_string())
}

/// GoogleSQL reads a backslash in a backtick identifier as the start of an escape,
/// reads no doubled backtick there and refuses a raw line break, so BigQuery writes
/// each of those characters as an escape that reads back as the character: in a
/// table alias, a column qualifier and a CTE name.
#[test]
fn test_bigquery_escapes_relation_names() -> Result<()> {
    for (name, written) in BIGQUERY_ESCAPED_NAMES {
        let sql = bigquery_sql(&plan_with_mock_context(&format!(
            "SELECT \"{name}\".id FROM person AS \"{name}\""
        ))?)?;
        assert!(
            sql.contains(&format!("AS `{written}`")),
            "the table alias: {sql}"
        );
        assert!(
            sql.contains(&format!("`{written}`.`id`")),
            "the column qualifier: {sql}"
        );
        assert!(!sql.contains(name), "the name as it is: {sql}");

        let sql = bigquery_sql(&plan_with_mock_context(&format!(
            "WITH RECURSIVE \"{name}\" AS (\
               SELECT 1 AS n UNION ALL SELECT n + 1 FROM \"{name}\" WHERE n < 5\
             ) SELECT n FROM \"{name}\""
        ))?)?;
        assert!(
            sql.starts_with(&format!("WITH RECURSIVE `{written}` AS")),
            "the CTE name: {sql}"
        );
        assert!(!sql.contains(name), "the name as it is: {sql}");
    }
    Ok(())
}

/// A line break in a column name is written as its escape. A backslash or a
/// backtick in a column name is not escaped, because BigQuery's
/// `col_alias_overrides` renames such a column first.
#[test]
fn test_bigquery_escapes_a_line_break_in_a_column_name() -> Result<()> {
    for &(name, written) in &BIGQUERY_ESCAPED_NAMES[2..] {
        let sql = bigquery_sql(&plan_with_mock_context(&format!(
            "SELECT s.\"{name}\" FROM (SELECT id AS \"{name}\" FROM person) AS s"
        ))?)?;
        assert!(
            sql.contains(&format!("`{written}`")),
            "the column name: {sql}"
        );
        assert!(!sql.contains(name), "the name as it is: {sql}");
    }
    Ok(())
}

/// A dialect that lists no quoted-identifier escapes writes each name as it is.
#[test]
fn test_names_are_not_escaped_by_dialects_without_identifier_escapes() -> Result<()> {
    let dialects: [&dyn UnparserDialect; 4] = [
        &UnparserDefaultDialect {},
        &UnparserPostgreSqlDialect {},
        &UnparserMySqlDialect {},
        &SqliteDialect {},
    ];
    for (name, _) in BIGQUERY_ESCAPED_NAMES {
        let plan = plan_with_mock_context(&format!(
            "SELECT \"{name}\".id FROM person AS \"{name}\""
        ))?;
        for dialect in dialects {
            let quote = dialect
                .identifier_quote_style(name)
                .expect("a name holding this character is quoted");
            let quoted = Ident::with_quote(quote, name).to_string();
            let sql = Unparser::new(dialect).plan_to_sql(&plan)?.to_string();
            assert!(sql.contains(&format!("AS {quoted}")), "{sql}");
        }
    }
    Ok(())
}

/// The check that a hoisted recursive CTE does not rebind a relation of its name
/// compares the name the CTE stands for, not the escaped text BigQuery writes.
#[test]
fn test_bigquery_refuses_to_hoist_a_recursive_cte_over_a_relation_of_its_name()
-> Result<()> {
    for name in std::iter::once("g").chain(BIGQUERY_ESCAPED_NAMES.map(|(name, _)| name)) {
        let plan = plan_with_mock_context(&format!(
            "WITH RECURSIVE \"{name}\" AS (\
               SELECT 1 AS n UNION ALL SELECT n + 1 FROM \"{name}\" WHERE n < 5\
             ) SELECT \"{name}\".id FROM person AS \"{name}\" \
             JOIN (SELECT n FROM \"{name}\") gg ON \"{name}\".id = gg.n"
        ))?;
        let err = bigquery_sql(&plan).expect_err("hoisting would rebind the alias");
        assert_contains!(err.to_string(), "cannot be hoisted");
    }
    Ok(())
}

/// Requalifying a reference onto a new scope matches its qualifier by the name it
/// stands for, so a relation whose name BigQuery writes with an escape is
/// requalified as a plain one is.
#[test]
fn test_bigquery_requalifies_a_group_output_of_a_relation_with_an_escaped_name()
-> Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Utf8, true),
        Field::new(
            "ts",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
            true,
        ),
    ]);
    for (name, written) in std::iter::once(("t", "t")).chain(BIGQUERY_ESCAPED_NAMES) {
        let relation = || Some(TableReference::bare(name));
        let grouped = table_scan(relation(), &schema, None)?
            .aggregate(
                vec![
                    Expr::Column(Column::new(relation(), "a")),
                    datafusion_functions::expr_fn::date_trunc(
                        lit("week"),
                        Expr::Column(Column::new(relation(), "ts")),
                    ),
                ],
                vec![count(lit(1i64))],
            )?
            .build()?;
        let outputs = grouped.schema().columns();
        let plan = LogicalPlanBuilder::from(grouped)
            .project(vec![
                Expr::Column(outputs[0].clone()).alias("a"),
                cast(Expr::Column(outputs[1].clone()), DataType::Date32).alias("wk"),
            ])?
            .build()?;

        let sql = bigquery_sql(&plan)?;
        let outer_select = &sql[..sql
            .find("FROM")
            .unwrap_or_else(|| panic!("a FROM in: {sql}"))];
        assert!(
            !outer_select.contains(&format!("`{written}`.`a`")),
            "the outer select still names the enclosed relation: {sql}"
        );
    }
    Ok(())
}

/// A stacked aggregate becomes a derived table, and the SELECT above it reads the
/// enclosed relation's columns through the derived table's alias, matched by the
/// name the relation stands for.
#[test]
fn test_bigquery_stacked_aggregate_requalifies_a_relation_with_an_escaped_name()
-> Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::UInt32, false),
        Field::new("b", DataType::UInt32, false),
    ]);
    for (name, written) in std::iter::once(("test", "test")).chain(BIGQUERY_ESCAPED_NAMES)
    {
        let relation = || Some(TableReference::bare(name));
        let column = |column: &str| Expr::Column(Column::new(relation(), column));
        let plan = table_scan(relation(), &schema, None)?
            .aggregate(
                vec![column("a"), column("b").alias("alias1")],
                Vec::<Expr>::new(),
            )?
            .aggregate(vec![column("a")], vec![count_col("alias1")])?
            .build()?;

        let sql = bigquery_sql(&plan)?;
        assert!(
            sql.ends_with(
                ") AS `derived_aggregate_1` GROUP BY `derived_aggregate_1`.`a`"
            ),
            "the outer GROUP BY still names the enclosed relation {written}: {sql}"
        );
    }
    Ok(())
}

/// A WHERE re-pointed onto the derived table a sort scope builds drops the
/// relation the derived table hides, matched by the name the relation stands for.
#[test]
fn test_bigquery_clause_re_pointed_onto_a_scope_drops_a_relation_with_an_escaped_name()
-> Result<()> {
    use datafusion_functions::core::expr_ext::FieldAccessor;
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new(
            "payload",
            DataType::Struct(vec![Field::new("x", DataType::Int32, false)].into()),
            false,
        ),
    ]);
    for (name, written) in std::iter::once(("t", "t")).chain(BIGQUERY_ESCAPED_NAMES) {
        let relation = || Some(TableReference::bare(name));
        let column = |column: &str| Expr::Column(Column::new(relation(), column));
        let plan = table_scan(relation(), &schema, None)?
            .project(vec![column("a"), column("payload"), random().alias("r")])?
            .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
            .filter(column("payload").field("x").gt(lit(1)))?
            .build()?;

        let sql = bigquery_sql(&plan)?;
        let where_clause = &sql[sql
            .find("WHERE")
            .unwrap_or_else(|| panic!("a WHERE in: {sql}"))..];
        assert!(
            !where_clause.contains(&format!("`{written}`")),
            "the WHERE still names the hidden relation: {sql}"
        );
    }
    Ok(())
}

/// Only a `Date32` cast is parsed as a date; a `Date64` keeps its time of day.
///
/// `Date64` is rendered `DATETIME` by `ast_type_for_date64_in_cast`, so routing
/// it through a parser that yields `DATE` would truncate the time and change the
/// column's SQL type — with no error, which is the worst way to lose data.
#[test]
fn test_bigquery_parses_text_into_a_date_only_for_date32() -> Result<()> {
    let schema = Schema::new(vec![Field::new("note", DataType::Utf8, true)]);
    let rendered = |target: DataType| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .project(vec![cast(col("t.note"), target)])?
            .build()?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };

    let as_date = rendered(DataType::Date32)?;
    assert!(
        as_date.contains("TIMESTAMP(REGEXP_REPLACE(") && as_date.contains("AS DATE)"),
        "a Date32 cast is parsed and then narrowed: {as_date}"
    );

    let as_date64 = rendered(DataType::Date64)?;
    assert!(
        !as_date64.contains("AS DATE)"),
        "a Date64 must not be narrowed to a date, which would drop its time: \
         {as_date64}"
    );
    assert!(
        as_date64.contains("DATETIME") || as_date64.contains("TIMESTAMP"),
        "a Date64 keeps a type that carries a time of day: {as_date64}"
    );

    Ok(())
}

/// Hoisting a recursive CTE survives the shapes that repeat or nest it.
///
/// Each of these produced invalid SQL or contaminated a later statement, and
/// none is exotic — they are what a real query does with a generator.
#[test]
fn test_bigquery_hoisting_handles_repeats_and_nesting() -> Result<()> {
    let unparser = Unparser::new(&BigQueryDialect {});
    let plan_for = |query: &str| -> Result<LogicalPlan> {
        let statement = Parser::new(&GenericDialect {})
            .try_with_sql(query)?
            .parse_statement()?;
        let context = MockContextProvider {
            state: MockSessionState::default(),
        };
        SqlToRel::new(&context).sql_statement_to_plan(statement)
    };

    let generator = "WITH RECURSIVE g AS (\
                       SELECT 1 AS n UNION ALL SELECT n + 1 FROM g WHERE n < 5\
                     ) ";

    // Referenced twice: SQL planning clones the stored plan per reference, so
    // the definition is met twice and used to be emitted twice —
    // `WITH RECURSIVE g AS (…), g AS (…)`, which no engine accepts.
    let self_joined = unparser
        .plan_to_sql(&plan_for(&format!(
            "{generator}SELECT a.n FROM g a JOIN g b ON a.n = b.n"
        ))?)?
        .to_string();
    assert_eq!(
        self_joined.matches("WITH RECURSIVE").count(),
        1,
        "one WITH clause: {self_joined}"
    );
    assert_eq!(
        self_joined.matches("`g` AS (").count(),
        1,
        "the repeated reference must reuse one definition: {self_joined}"
    );

    // Inside an expression subquery. These render by building a whole statement
    // too, so a CTE met beneath one has to reach the *outer* statement — the
    // depth that decides it is only kept if every nested rendering goes through
    // the same path.
    let in_subquery = unparser
        .plan_to_sql(&plan_for(&format!(
            "{generator}SELECT person.id FROM person WHERE person.id IN (SELECT n FROM g)"
        ))?)?
        .to_string();
    assert!(
        in_subquery.starts_with("WITH RECURSIVE"),
        "a CTE under a subquery still opens the statement: {in_subquery}"
    );
    assert!(
        !in_subquery.contains("IN (WITH"),
        "and is not left inside the subquery: {in_subquery}"
    );

    // The same unparser, reused after a render that *fails part-way*. The CTE
    // below is met — and queued — before the outer projection is rendered, and
    // that projection casts to `TIME`, which `ast_data_type_to_sql` refuses. The
    // queue is therefore non-empty when the error unwinds, and without the reset
    // at the top of `plan_to_sql` the next statement inherits it.
    //
    // A *successful* render here would prove nothing: the drain at the end of a
    // finished statement empties the queue anyway, so the assertion would hold
    // with the reset deleted.
    let failed = unparser.plan_to_sql(&plan_for(&format!(
        "SELECT a.n FROM ({generator}SELECT n FROM g) a \
         JOIN (SELECT CAST(person.id AS TIME) AS n FROM person) b ON a.n = b.n"
    ))?);
    assert!(
        failed.is_err(),
        "this render has to fail for the reuse below to mean anything: {failed:?}"
    );

    let plain = unparser
        .plan_to_sql(&plan_for("SELECT person.id FROM person")?)?
        .to_string();
    assert!(
        !plain.contains("WITH RECURSIVE"),
        "an unrelated later statement must not inherit a CTE queued by a failed one: {plain}"
    );

    // A term carrying a clause of its own keeps it. `ORDER BY`/`LIMIT` land on
    // the term's builder rather than in its body, and taking the body alone
    // dropped them — the recursion then ran over different rows, with no error.
    let bounded_seed = unparser
        .plan_to_sql(&plan_for(
            "WITH RECURSIVE g AS (\
               (SELECT 1 AS n ORDER BY n LIMIT 1) \
               UNION ALL SELECT n + 1 FROM g WHERE n < 5\
             ) SELECT n FROM g",
        )?)?
        .to_string();
    assert!(
        bounded_seed.contains("LIMIT 1"),
        "the seed's LIMIT has to survive into the CTE: {bounded_seed}"
    );

    Ok(())
}

/// Hoisting a recursive CTE puts its name in the statement's top-level
/// namespace, where the statement may already bind it.
///
/// The planner accepts a CTE scoped to a derived table that shares a name with an
/// outer relation, and the two mean different things: the outer `person` is the
/// table, the inner one the CTE. Hoisting the definition to the top makes the
/// outer reference read the CTE — wrong rows, no error. Refuse instead, which
/// leaves the statement to whoever asked for it rather than answering it wrongly.
#[test]
fn test_bigquery_refuses_to_hoist_a_cte_over_a_relation_of_the_same_name() -> Result<()> {
    let plan_for = |query: &str| -> Result<LogicalPlan> {
        let statement = Parser::new(&GenericDialect {})
            .try_with_sql(query)?
            .parse_statement()?;
        let context = MockContextProvider {
            state: MockSessionState::default(),
        };
        SqlToRel::new(&context).sql_statement_to_plan(statement)
    };
    let unparser = Unparser::new(&BigQueryDialect {});
    let generator = |name: &str| {
        format!(
            "WITH RECURSIVE {name} AS (SELECT 1 AS id UNION ALL \
             SELECT id + 1 FROM {name} WHERE id < 3) SELECT id FROM {name}"
        )
    };

    let collides = unparser.plan_to_sql(&plan_for(&format!(
        "SELECT person.id FROM person JOIN ({}) x ON person.id = x.id",
        generator("person")
    ))?);
    assert!(
        collides.is_err(),
        "hoisting `person` over the table of that name must be refused, not \
         silently rebound: {collides:?}"
    );

    // The control that matters most: a CTE *referenced by another CTE*, which is
    // how every recursive generator in the corpus this came from is used. SQL
    // planning puts a `Projection` between the reference's alias and the
    // `RecursiveQuery`, and a first version of the guard looked only at the
    // alias's immediate child — so every such CTE collided with itself and the
    // whole shape stopped federating. Caught against a live engine, not here,
    // which is why it is here now.
    let via_another_cte = unparser
        .plan_to_sql(&plan_for(
            "WITH RECURSIVE gen AS (SELECT 1 AS id UNION ALL SELECT id + 1 FROM gen WHERE id < 3), \
             doubled AS (SELECT gen.id * 2 AS id FROM gen) \
             SELECT person.id FROM person JOIN doubled ON person.id = doubled.id",
        )?)?
        .to_string();
    assert!(
        via_another_cte.contains("WITH RECURSIVE `gen`"),
        "a CTE referenced through another CTE still hoists: {via_another_cte}"
    );

    // The plain control: a guard that refused every hoist would satisfy the
    // assertion above and destroy the feature.
    let clear = unparser
        .plan_to_sql(&plan_for(&format!(
            "SELECT person.id FROM person JOIN ({}) x ON person.id = x.id",
            generator("gen")
        ))?)?
        .to_string();
    assert!(
        clear.starts_with("WITH RECURSIVE `gen`"),
        "a CTE whose name binds nothing else still hoists: {clear}"
    );

    Ok(())
}

/// `BigQuery` names three `date_part` fields differently, and gets them verbatim
/// without this.
///
/// `date_part_to_sql`'s `Extract` arm renders only year/month/day/hour/minute/
/// second and answers `Ok(None)` otherwise, so the unparser emits the DataFusion
/// name and BigQuery answers `Function not found: date_part` — measured against a
/// real project. A customer statement worked around it by deriving a weekday from
/// the *text* of a timestamp difference, which is far more fragile.
///
/// Every mapping is measured on BigQuery, not assumed. `week` is the trap: the
/// bare `WEEK` is Sunday-based and answered 13 where DataFusion answered 14, so
/// this asserts `ISOWEEK` and asserts the bare form is *not* emitted. `dow` is
/// the field that is deliberately *not* rendered — see the arm that asserts the
/// decline.
#[test]
fn test_bigquery_extracts_the_date_fields_it_spells_differently() -> Result<()> {
    let schema = Schema::new(vec![Field::new("d", DataType::Date32, true)]);
    let rendered = |field: &str| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .project(vec![datafusion_functions::expr_fn::date_part(
                lit(field),
                col("t.d"),
            )])?
            .build()?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };

    for (field, expected) in [
        ("doy", "DAYOFYEAR"),
        ("week", "ISOWEEK"),
        ("quarter", "QUARTER"),
    ] {
        let sql = rendered(field)?;
        assert!(
            sql.contains(&format!("EXTRACT({expected} FROM")),
            "date_part('{field}') has to reach BigQuery as EXTRACT({expected}): {sql}"
        );
        assert!(
            !sql.contains("date_part"),
            "the DataFusion name must not survive into BigQuery SQL: {sql}"
        );
    }

    // `dow` is declined rather than rendered, and the decline is the point of
    // this arm. Two spellings of a weekday reach the unparser as the same call —
    // a `date_part` scalar function — carrying different implementations: a
    // runtime that registers `datafusion_spark`'s `date_part` over the built-in
    // has `date_part('dow', c)` count Sunday as 1 while `EXTRACT(DOW FROM c)` is
    // planned onto DataFusion's and counts Sunday as 0. Measured on a Wednesday:
    // 4 and 3. No single rendering is right for both, so neither is emitted and
    // the call evaluates locally, where each spelling keeps the value it has.
    let dow = rendered("dow")?;
    assert!(
        !dow.contains("DAYOFWEEK"),
        "dow must not be rendered: the two spellings that reach here disagree \
         by a day and one rendering cannot serve both: {dow}"
    );

    // Nothing that *is* rendered carries an offset: the three fields above were
    // measured to agree between the two spellings.
    for unshifted in ["doy", "week", "quarter"] {
        let sql = rendered(unshifted)?;
        assert!(
            !sql.contains(" - 1"),
            "{unshifted} agrees on both sides and must not be shifted: {sql}"
        );
    }

    // Every string literal type the planner may produce reaches the rewrite.
    // Matching only `Utf8` meant it silently never fired for a field the planner
    // spelled as `Utf8View`, and the call reached BigQuery as `date_part(…)`,
    // which it answers "Function not found".
    for literal in [
        datafusion_common::ScalarValue::Utf8(Some("quarter".into())),
        datafusion_common::ScalarValue::LargeUtf8(Some("quarter".into())),
        datafusion_common::ScalarValue::Utf8View(Some("quarter".into())),
    ] {
        let plan = table_scan(Some("t"), &schema, None)?
            .project(vec![datafusion_functions::expr_fn::date_part(
                Expr::Literal(literal.clone(), None),
                col("t.d"),
            )])?
            .build()?;
        let sql = Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string();
        assert!(
            sql.contains("EXTRACT(QUARTER FROM") && !sql.contains("date_part"),
            "a {literal:?} field must reach the rewrite too: {sql}"
        );
    }

    // The trap, asserted directly: `WEEK` is Sunday-based on BigQuery and
    // disagrees with DataFusion's ISO weeks by one at a year boundary.
    let week = rendered("week")?;
    assert!(
        !week.contains("EXTRACT(WEEK FROM"),
        "a bare WEEK is Sunday-based and returns a different week number: {week}"
    );

    // A field neither engine spells differently still goes through the shared
    // helper, so this stays a narrowing rather than a replacement.
    let month = rendered("month")?;
    assert!(
        month.contains("EXTRACT(MONTH FROM") && !month.contains("date_part"),
        "the shared Extract arm still handles the common fields: {month}"
    );

    Ok(())
}

/// The percentile rewrites are the ones a descending ordering really does
/// break, and the only ones that still decline for it.
///
/// `median`/`approx_percentile_cont` are rendered by ordering the group, so a
/// descending sort takes the value from the other end and the rendering would
/// answer over the wrong row. Declining leaves the `DataFusion` name in place,
/// which `BigQuery` rejects with `Function not found: median` — loud, where
/// computing the wrong percentile would be silent.
#[test]
fn test_bigquery_declines_only_a_descending_percentile() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("g", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]);
    let rendered = |aggregate: Expr| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .aggregate(vec![col("t.g")], vec![aggregate])?
            .build()?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };

    let descending_median = rendered(
        datafusion_functions_aggregate::expr_fn::median(col("t.v"))
            .order_by(vec![col("t.v").sort(false, false)])
            .build()?,
    )?;
    assert!(
        descending_median.contains("median("),
        "a descending median declines, leaving the DataFusion name for the \
         remote to reject: {descending_median}"
    );

    // The control: ascending still renders, so "decline every median" cannot
    // pass as a fix.
    let ascending_median = rendered(
        datafusion_functions_aggregate::expr_fn::median(col("t.v"))
            .order_by(vec![col("t.v").sort(true, false)])
            .build()?,
    )?;
    assert!(
        !ascending_median.contains("median("),
        "an ascending median is still rendered by ordering the group: \
         {ascending_median}"
    );

    Ok(())
}

/// An instant compared against a date has no common supertype in `BigQuery`,
/// but a *civil* timestamp against a date does. Measured: `TIMESTAMP >= DATE`
/// is rejected with "No matching signature for operator >=", while
/// `DATETIME >= DATE` is accepted, so only the zoned side needs bringing
/// together.
#[test]
fn test_bigquery_agrees_an_instant_with_a_date_but_leaves_a_civil_one() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("d", DataType::Date32, true),
        Field::new(
            "instant",
            DataType::Timestamp(
                arrow::datatypes::TimeUnit::Microsecond,
                Some("UTC".into()),
            ),
            true,
        ),
        Field::new(
            "civil",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
    ]);

    let rendered = |left: &str| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .filter(col(format!("t.{left}")).gt_eq(col("t.d")))?
            .project(vec![col("t.d")])?
            .build()?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };

    let instant = rendered("instant")?;
    assert!(
        instant.contains("CAST("),
        "an instant and a date have no common supertype, so one side has to move: {instant}"
    );

    // A civil timestamp already compares against a date, so nothing is added.
    let civil = rendered("civil")?;
    assert!(
        !civil.contains("CAST("),
        "BigQuery compares DATETIME with DATE directly; coercing it would be noise: {civil}"
    );

    Ok(())
}

/// Casting text to a timestamp is a *parse*, and `BigQuery`'s two casts disagree
/// about what text they take: `CAST(text AS DATETIME)` refuses every string
/// carrying a `Z` or a UTC offset that `CAST(text AS TIMESTAMP)` accepts, and
/// neither takes more than six sub-second digits.
///
/// Measured on `BigQuery`. `'2026-09-02T04:53:18.789421+00:00'`: `AS TIMESTAMP`
/// ok, `AS DATETIME` rejected. `'2026-08-21T22:09:04.390436170Z'`: both rejected.
/// The rendering below returns `2026-09-02 04:53:18.789421` and
/// `2026-08-21 22:09:04.390436` respectively, and turns `…04.390436170+02:00`
/// into `20:09:04.390436`, which is the UTC-naive value DataFusion also produces.
#[test]
fn test_bigquery_parses_text_into_a_timestamp_rather_than_casting() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("s", DataType::Utf8, true),
        Field::new(
            "ts",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
    ]);

    let rendered = |expr: Expr, dialect: &dyn UnparserDialect| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .project(vec![expr])?
            .build()?;
        Ok(Unparser::new(dialect).plan_to_sql(&plan)?.to_string())
    };

    let civil = |column: &str| {
        cast(
            col(format!("t.{column}")),
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
        )
    };

    let sql = rendered(civil("s"), &BigQueryDialect {})?;
    assert!(
        sql.contains("DATETIME(TIMESTAMP(") && sql.contains("REGEXP_REPLACE("),
        "text has to be parsed as an instant and narrowed to microseconds: {sql}"
    );
    assert!(
        !sql.contains("CAST(`t`.`s` AS DATETIME)"),
        "a plain DATETIME cast refuses every zone-bearing string: {sql}"
    );

    // An instant target parses the same way but keeps the instant.
    let instant = rendered(
        cast(
            col("t.s"),
            DataType::Timestamp(
                arrow::datatypes::TimeUnit::Microsecond,
                Some("UTC".into()),
            ),
        ),
        &BigQueryDialect {},
    )?;
    assert!(
        instant.contains("REGEXP_REPLACE(") && !instant.contains("DATETIME("),
        "an instant target stays an instant: {instant}"
    );

    // A timestamp operand is not text, so it keeps the plain cast that the
    // comparison work depends on.
    let from_timestamp = rendered(civil("ts"), &BigQueryDialect {})?;
    assert!(
        from_timestamp.contains("CAST(`t`.`ts` AS DATETIME)")
            && !from_timestamp.contains("REGEXP_REPLACE("),
        "only text is parsed; a timestamp operand is cast: {from_timestamp}"
    );

    // No other dialect changes.
    assert!(
        rendered(civil("s"), &UnparserDefaultDialect {})?.contains("CAST("),
        "only BigQuery needs the parse spelled out"
    );

    Ok(())
}

/// `array_element` is 1-based and yields NULL outside the array. `BigQuery`'s
/// bare subscript is 0-based, so the generic rendering reads the neighbouring
/// element, and its `ORDINAL` raises on a miss instead of yielding NULL.
/// `SAFE_ORDINAL` agrees with both rules.
///
/// Measured on both engines over `[10,20,30]`: `array_element` returns 10, 30,
/// NULL, NULL for indexes 1, 3, 0 and 4, and `[SAFE_ORDINAL(i)]` returns the
/// same four, where the bare `[1]` returns 20.
#[test]
fn test_bigquery_array_element_is_rendered_one_based() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new(
            "arr",
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
            true,
        ),
        Field::new("i", DataType::Int64, true),
    ]);

    let rendered = |index: Expr, dialect: &dyn UnparserDialect| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .project(vec![array_element(col("t.arr"), index)])?
            .build()?;
        Ok(Unparser::new(dialect).plan_to_sql(&plan)?.to_string())
    };

    let sql = rendered(lit(1i64), &BigQueryDialect {})?;
    assert!(
        sql.contains("`t`.`arr`[SAFE_ORDINAL(1)]"),
        "the first element is ordinal 1, not offset 1: {sql}"
    );

    // An index whose sign is not known cannot be rendered: BigQuery has no
    // end-relative subscript, and a bare subscript would silently read the
    // element beside the one asked for.
    assert!(
        rendered(col("t.i"), &BigQueryDialect {}).is_err(),
        "an unknown index must not be rendered as a bare subscript"
    );
    assert!(
        rendered(lit(-1i64), &BigQueryDialect {}).is_err(),
        "a negative index counts from the end, which BigQuery cannot express"
    );
    assert!(
        rendered(lit("1"), &BigQueryDialect {}).is_err(),
        "a textual index is not an ordinal BigQuery would accept"
    );

    // Every other dialect subscripts 1-based already.
    assert!(
        rendered(lit(1i64), &UnparserDefaultDialect {})?.contains("arr[1]"),
        "only BigQuery needs the ordinal spelling"
    );

    Ok(())
}

/// `BigQuery` has no aggregate percentile. `PERCENTILE_CONT` exists only as an
/// analytic function and says so — "percentile_cont aggregate function is not
/// supported" — and `APPROX_QUANTILES`, which is an aggregate, answers a
/// different question: over `[1,2,3,4]` it returns 2 where the median is 2.5.
///
/// Both `median` and `approx_percentile_cont` are therefore rendered by ordering
/// the group into an array and interpolating between the two values the
/// percentile falls between. Checked against BigQuery on the emitted statement:
/// the medians of `[1,2,3,4]` and `[10,20,31]` come back 2.5 and 20.0, and the
/// p95s 3.85 and 29.9 — matching `PERCENTILE_CONT` to floating-point noise, and
/// matching DataFusion's `median`, which averages the two middle values.
#[test]
fn test_bigquery_percentile_aggregates_are_rendered_by_ordering_the_group() -> Result<()>
{
    let schema = Schema::new(vec![
        Field::new("g", DataType::Int64, true),
        Field::new("v", DataType::Float64, true),
    ]);

    let rendered = |agg: Expr, dialect: &dyn UnparserDialect| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .aggregate(vec![col("t.g")], vec![agg])?
            .build()?;
        Ok(Unparser::new(dialect).plan_to_sql(&plan)?.to_string())
    };

    let median = || datafusion_functions_aggregate::median::median(col("t.v"));

    let sql = rendered(median(), &BigQueryDialect {})?;
    assert!(
        !sql.contains("median("),
        "BigQuery has no median to call: {sql}"
    );
    assert!(
        sql.contains("ARRAY_AGG(`t`.`v` IGNORE NULLS ORDER BY `t`.`v`)"),
        "the group has to be ordered, and a null must not take a position: {sql}"
    );
    assert!(
        sql.contains("FLOOR(") && sql.contains("CEIL("),
        "the two straddling values are what the result interpolates between: {sql}"
    );
    assert!(
        !sql.contains("APPROX_QUANTILES"),
        "an approximation would answer a different question: {sql}"
    );

    // A decimal median truncates to the input's own scale. DataFusion averages
    // the two middle values as scaled integers, so over `DECIMAL(10,0)` values
    // 1 and 2 it returns 1, and over `DECIMAL(10,2)` values 1.00 and 1.01 it
    // returns 1.00 — where BigQuery's `/` alone would give 1.5 and 1.005.
    let decimal_schema = |scale: i8| {
        Schema::new(vec![
            Field::new("g", DataType::Int64, true),
            Field::new("v", DataType::Decimal128(10, scale), true),
        ])
    };
    for scale in [0i8, 2] {
        let plan = table_scan(Some("t"), &decimal_schema(scale), None)?
            .aggregate(vec![col("t.g")], vec![median()])?
            .build()?;
        let sql = Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string();
        assert!(
            sql.contains("TRUNC(") && sql.contains(&format!(", {scale})")),
            "a decimal median truncates to its own scale {scale}: {sql}"
        );
    }
    // A float median has no scale to truncate to.
    assert!(
        !sql.contains("TRUNC("),
        "only a decimal input needs truncating: {sql}"
    );

    // Every other dialect keeps its own aggregate.
    assert!(
        rendered(median(), &UnparserDefaultDialect {})?.contains("median("),
        "only BigQuery lacks the aggregate"
    );

    Ok(())
}

/// An expression unparsed for one node may have been unprojected from a node
/// below it — a select item substituted back into the aggregate expression that
/// produced it — and it then references that node's input rather than this one's.
///
/// Those nodes flatten into the same `SELECT`, so their inputs are in scope for
/// the expressions that end up in it. Without that, a type-directed rendering
/// declines on the way back up: `to_unixtime` over a column of the aggregate's
/// input stayed untranslated and reached BigQuery as `Function not found:
/// to_unixtime`, even though the same expression translates when the column's own
/// schema is in hand.
#[test]
fn test_type_directed_rendering_survives_unprojection() -> Result<()> {
    use datafusion_functions::datetime::expr_fn as datetime_fn;

    let schema = Schema::new(vec![
        Field::new(
            "canceled_at",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
        Field::new(
            "first_rej_at",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
    ]);

    let days = cast(
        (datetime_fn::to_unixtime(vec![col("c.canceled_at")])
            - datetime_fn::to_unixtime(vec![col("c.first_rej_at")]))
            / lit(86400i64),
        DataType::Int64,
    );
    let grouped = table_scan(Some("c"), &schema, None)?
        .aggregate(vec![days.alias("days_to_cancel")], vec![count(lit(1i64))])?
        .build()?;
    let outputs = grouped.schema().columns();
    let plan = LogicalPlanBuilder::from(grouped)
        .project(vec![
            Expr::Column(outputs[0].clone()),
            Expr::Column(outputs[1].clone()),
        ])?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        !sql.contains("to_unixtime"),
        "the unprojected expression still has to be translated: {sql}"
    );
    assert!(
        sql.contains("UNIX_SECONDS(TIMESTAMP(`c`.`canceled_at`))"),
        "and translated by the operand's real type: {sql}"
    );

    Ok(())
}

/// A grouping key appears in both an aggregate's output and its input, so walking
/// down for the scope an unprojected expression resolves in meets the same name
/// twice. Treating that as an ambiguity and stopping loses the rest of the scope,
/// and a rendering that needs a type then declines: a tz-aware column compared
/// against a tz-naive expression stayed as it was and reached BigQuery as "No
/// matching signature for operator < for argument types: TIMESTAMP, DATETIME".
///
/// The repeat is the same column flowing through, so it is skipped. A repeat
/// carrying a different type under one name is a real ambiguity and still stops
/// the walk, since guessing which one a reference means is worse than declining.
#[test]
fn test_a_grouping_key_repeated_in_scope_does_not_hide_the_rest() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new(
            "deposit_ts",
            DataType::Timestamp(
                arrow::datatypes::TimeUnit::Microsecond,
                Some("UTC".into()),
            ),
            true,
        ),
        Field::new("cohort_start", DataType::Date32, true),
        Field::new("tok", DataType::Utf8, true),
    ]);

    let week = lit(datafusion_common::ScalarValue::IntervalMonthDayNano(Some(
        arrow::datatypes::IntervalMonthDayNano::new(0, 7, 0),
    )));
    let window_end = cast(
        col("c.cohort_start"),
        DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
    ) + week;

    // The reported shape: the comparison sits inside an aggregate, and the
    // grouping key is `cohort_start`, which the comparison also reads.
    let counted = datafusion_functions_aggregate::expr_fn::count_distinct(
        datafusion_expr::when(col("c.deposit_ts").lt(window_end), col("c.tok"))
            .otherwise(lit(datafusion_common::ScalarValue::Null))?,
    );
    let grouped = table_scan(Some("c"), &schema, None)?
        .aggregate(vec![col("c.cohort_start")], vec![counted])?
        .build()?;
    let outputs = grouped.schema().columns();
    let plan = LogicalPlanBuilder::from(grouped)
        .project(vec![
            Expr::Column(outputs[0].clone()),
            Expr::Column(outputs[1].clone()),
        ])?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        sql.contains("AS TIMESTAMP)"),
        "the civil side of the comparison has to be made an instant: {sql}"
    );

    Ok(())
}

/// The renderings have to reach every shape that means the same thing, or a
/// statement fails on the one that was missed.
///
/// `TRY_CAST(date AS INT64)` is the plain cast with a different keyword, and
/// BigQuery refuses `SAFE_CAST(DATE AS INT64)` exactly as it refuses `CAST`.
/// `BETWEEN` compares the way `<=` does, so a dialect that will not mix the
/// operand types refuses it for the same reason — confirmed against BigQuery,
/// where a `DATETIME BETWEEN TIMESTAMP AND TIMESTAMP` is rejected and the same
/// comparison with the civil side converted is accepted.
#[test]
fn test_bigquery_renderings_reach_try_cast_and_between() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("d", DataType::Date32, true),
        Field::new(
            "naive",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
        Field::new(
            "aware",
            DataType::Timestamp(
                arrow::datatypes::TimeUnit::Microsecond,
                Some("UTC".into()),
            ),
            true,
        ),
    ]);

    let rendered = |expr: Expr| -> Result<String> {
        let plan = table_scan(Some("t"), &schema, None)?
            .filter(expr)?
            .build()?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };

    // A try-cast of a date to an integer is the same day count.
    let day_number = Expr::TryCast(datafusion_expr::expr::TryCast::new(
        Box::new(col("t.d")),
        DataType::Int64,
    ));
    let sql = rendered(day_number.gt(lit(0i64)))?;
    assert!(
        sql.contains("UNIX_DATE("),
        "a try-cast is refused the same way, so it needs the same rendering: {sql}"
    );
    assert!(
        !sql.contains("AS BIGINT") && !sql.contains("AS INT64"),
        "no integer cast of a date may survive: {sql}"
    );

    // BETWEEN's operands have to agree, and only the civil one moves.
    let sql = rendered(Expr::Between(datafusion_expr::expr::Between::new(
        Box::new(col("t.naive")),
        false,
        Box::new(col("t.aware")),
        Box::new(col("t.aware")),
    )))?;
    assert!(
        sql.contains("CAST(`t`.`naive` AS TIMESTAMP)"),
        "the civil side has to become an instant: {sql}"
    );
    assert!(
        !sql.contains("CAST(`t`.`aware`"),
        "the instant sides already agree: {sql}"
    );

    Ok(())
}

/// DataFusion's `median` declares the decimal type it was given and coerces only
/// integers to float. A median needs no interpolation — at an integer index both
/// offsets address the same element — so it is rendered as the average of the two
/// straddling values, which keeps the input's type. Confirmed against BigQuery: a
/// `NUMERIC` column returns `NUMERIC` with its precision intact, and an `INT64`
/// column returns a float, as DataFusion does.
#[test]
fn test_bigquery_median_keeps_the_input_type() -> Result<()> {
    let schema = Schema::new(vec![Field::new("v", DataType::Decimal128(20, 4), true)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(
            Vec::<Expr>::new(),
            vec![datafusion_functions_aggregate::median::median(col("t.v"))],
        )?
        .build()?;
    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        !sql.contains("FLOAT64"),
        "a decimal median must not be pushed through a float: {sql}"
    );
    assert!(
        sql.contains(") / 2"),
        "the median is the average of the two straddling values: {sql}"
    );

    Ok(())
}

/// The optimizer pushes a join predicate that reads one input down into that
/// input, so by the time the plan is unparsed the subquery sits in a `Filter`
/// below the join rather than in its `ON`. Lifted back out of a null-extended
/// input it would land in `ON`, which some dialects refuse a subquery in, so it
/// stays in that input's own scope instead.
///
/// This is the shape a federated pushdown actually carries; a plan straight from
/// the SQL planner keeps the predicate in `ON` and does not exercise it.
#[test]
fn test_a_pushed_down_subquery_filter_stays_in_the_null_extended_input() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("token", DataType::Utf8, true),
    ]);
    let candidates = table_scan(Some("c"), &schema, None)?
        .project(vec![col("c.token")])?
        .build()?;
    // The optimizer's shape: the predicate already inside the join's right input.
    let right = table_scan(Some("w"), &schema, None)?
        .filter(in_subquery(col("w.token"), Arc::new(candidates)))?
        .build()?;
    let plan = table_scan(Some("e"), &schema, None)?
        .join_on(
            right,
            datafusion_expr::JoinType::Left,
            vec![col("e.id").eq(col("w.id"))],
        )?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    let (before_on, after_on) = sql
        .split_once(" ON ")
        .expect("the join has to keep an ON clause");
    assert!(
        !after_on.contains("IN (SELECT"),
        "a null-extended input's subquery must not be lifted into ON: {sql}"
    );
    assert!(
        before_on.contains("IN (SELECT"),
        "it has to stay in that input's own scope: {sql}"
    );
    Ok(())
}

/// An `IN` subquery inside a join predicate is refused outright by some dialects.
/// On an inner join `ON` and `WHERE` select the same rows, so the conjunct
/// carrying it moves; on an outer join they do not — `WHERE` would discard the
/// rows the join preserves — so it stays where it is.
#[test]
fn test_a_subquery_in_an_inner_join_predicate_moves_to_where() -> Result<()> {
    let plan_for = |join: &str| -> Result<String> {
        let query = format!(
            "SELECT j1.j1_id FROM j1 {join} j2 \
             ON j1.j1_id = j2.j2_id \
             AND j2.j2_string IN (SELECT j1.j1_string FROM j1)"
        );
        let statement = Parser::new(&GenericDialect {})
            .try_with_sql(&query)?
            .parse_statement()?;
        let context = MockContextProvider {
            state: MockSessionState::default(),
        };
        let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };

    let inner = plan_for("JOIN")?;
    let (on_clause, after_on) = inner
        .split_once(" ON ")
        .expect("the join has to keep an ON clause");
    let _ = on_clause;
    let Some((on_clause, where_clause)) = after_on.split_once(" WHERE ") else {
        panic!("the moved conjunct has to land in a WHERE: {inner}");
    };
    assert!(
        !on_clause.contains("IN (SELECT"),
        "an inner join must not carry a subquery in ON: {inner}"
    );
    assert!(
        where_clause.contains("IN (SELECT"),
        "the subquery has to survive in WHERE: {inner}"
    );

    // The preserved side of an outer join makes the two clauses different — WHERE
    // would discard the rows the join preserves — so the conjunct cannot move
    // there. It reads only the null-extended input, and applied to that input
    // before the join it selects the same rows, so that input's scope takes it.
    let left = plan_for("LEFT JOIN")?;
    let (before_on, after_on) = left
        .split_once(" ON ")
        .expect("the join has to keep an ON clause");
    assert!(
        !after_on.contains("IN (SELECT"),
        "an outer join must not carry a subquery in ON either: {left}"
    );
    assert!(
        before_on.contains("IN (SELECT"),
        "the null-extended input's own scope has to take it: {left}"
    );
    Ok(())
}

/// A subquery in an outer join's predicate may be correlated to the preserved
/// input. Applied in the null-extended input's own scope it would name a
/// relation that scope cannot see — a non-lateral derived table has no view of
/// the join's other side — so the conjunct has to stay in `ON`. Only a
/// correlation the null-extended input itself answers, or one a body inside the
/// subquery answers, may move with it. A reference two levels down is on no
/// `outer_ref_columns` list the outer subquery holds, so it is asked separately.
#[test]
fn test_a_subquery_correlated_to_the_preserved_input_stays_in_on() -> Result<()> {
    let plan_for = |predicate: &str| -> Result<String> {
        let query = format!(
            "SELECT j1.j1_id, j2.j2_id FROM j1 LEFT JOIN j2 \
             ON j1.j1_id = j2.j2_id AND {predicate}"
        );
        let statement = Parser::new(&GenericDialect {})
            .try_with_sql(&query)?
            .parse_statement()?;
        let context = MockContextProvider {
            state: MockSessionState::default(),
        };
        let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;
        Ok(Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)?
            .to_string())
    };
    let split = |sql: &str| -> (String, String) {
        let (before_on, after_on) = sql
            .split_once(" ON ")
            .expect("the join has to keep an ON clause");
        (before_on.to_string(), after_on.to_string())
    };

    // Correlated to the preserved input, directly or two levels down: the
    // derived table wrapping `j2` cannot see `j1`.
    for predicate in [
        "EXISTS (SELECT 1 FROM j3 WHERE j3.j3_id = j1.j1_id)",
        "EXISTS (SELECT 1 FROM j3 WHERE EXISTS \
            (SELECT 1 FROM j3 AS x WHERE x.j3_id = j1.j1_id))",
    ] {
        let sql = plan_for(predicate)?;
        let (before_on, after_on) = split(&sql);
        assert!(
            !before_on.contains("EXISTS (SELECT"),
            "a correlation to the preserved input must not move into the other \
             input's scope: {sql}"
        );
        assert!(
            after_on.contains("EXISTS (SELECT"),
            "the conjunct has to stay in ON, where the reference is in scope: {sql}"
        );
    }

    // Correlated to the null-extended input, directly or two levels down, or to
    // the body enclosing the nested subquery: every reference is answered at or
    // inside the scope the conjunct moves to.
    for predicate in [
        "EXISTS (SELECT 1 FROM j3 WHERE j3.j3_id = j2.j2_id)",
        "EXISTS (SELECT 1 FROM j3 WHERE EXISTS \
            (SELECT 1 FROM j3 AS x WHERE x.j3_id = j2.j2_id))",
        "EXISTS (SELECT 1 FROM j3 WHERE EXISTS \
            (SELECT 1 FROM j3 AS x WHERE x.j3_id = j3.j3_id))",
    ] {
        let sql = plan_for(predicate)?;
        let (before_on, after_on) = split(&sql);
        assert!(
            !after_on.contains("EXISTS (SELECT"),
            "an outer join must not carry a subquery in ON: {sql}"
        );
        assert!(
            before_on.contains("EXISTS (SELECT"),
            "the null-extended input's own scope has to take it: {sql}"
        );
    }
    Ok(())
}

/// A `BigQuery` cast target carries no precision or scale — a parameterized type
/// is refused in a `CAST` — so the type itself has to carry the width: `NUMERIC`
/// holds nine fractional digits and `BIGNUMERIC` thirty-eight, and a scale past
/// nine is refused rather than rounded. The wide scale arrives from arithmetic —
/// dividing two decimals widens it — so no declared column type reveals it.
#[test]
fn test_bigquery_spells_a_wide_decimal_bignumeric() -> Result<()> {
    let narrow = cast(col("a"), DataType::Decimal128(38, 9));
    let wide = cast(col("a"), DataType::Decimal128(38, 17));
    let unparser = Unparser::new(&BigQueryDialect {});
    let narrow_sql = unparser.expr_to_sql(&narrow)?.to_string();
    let wide_sql = unparser.expr_to_sql(&wide)?.to_string();
    assert!(
        narrow_sql.contains("AS NUMERIC)") && !narrow_sql.contains("BIGNUMERIC"),
        "nine fractional digits fit NUMERIC, unparameterized: {narrow_sql}"
    );
    assert!(
        wide_sql.contains("AS BIGNUMERIC)"),
        "a scale past nine needs BIGNUMERIC, unparameterized: {wide_sql}"
    );
    Ok(())
}

/// A recursive CTE renders as `WITH RECURSIVE`, for a dialect that says it can
/// run one.
///
/// The plan was previously unparseable at all — `LogicalPlan::RecursiveQuery`
/// reached `not_impl_err` — which kept it out of every pushdown. Measured on
/// BigQuery, `WITH RECURSIVE counted AS (SELECT 1 AS n UNION ALL SELECT n + 1
/// FROM counted WHERE n < 5)` returns `1..5`, so it can carry one.
///
/// A dialect that has not opted in still refuses, because a federated statement
/// has no local-execution fallback: emitting `WITH RECURSIVE` to an engine that
/// cannot run one would turn a query that evaluated locally into a failure.
#[test]
fn test_bigquery_renders_a_recursive_cte() -> Result<()> {
    let query = "WITH RECURSIVE counted AS (\
                   SELECT 1 AS n \
                   UNION ALL \
                   SELECT n + 1 FROM counted WHERE n < 5\
                 ) SELECT * FROM counted";
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(query)?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;

    let bigquery = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        bigquery.contains("WITH RECURSIVE"),
        "a recursive CTE has to keep its RECURSIVE keyword: {bigquery}"
    );
    assert!(
        bigquery.contains("UNION ALL"),
        "the plan is not distinct, so the terms are UNION ALL: {bigquery}"
    );
    assert!(
        bigquery.contains("`counted`"),
        "the recursive term's self-reference has to name the CTE: {bigquery}"
    );

    // A dialect that has not opted in keeps refusing, so nothing starts being
    // pushed down to an engine that cannot evaluate it.
    let generic = Unparser::new(&DefaultDialect {}).plan_to_sql(&plan);
    assert!(
        generic.is_err(),
        "a dialect that does not support recursive CTEs must still refuse: \
         {generic:?}"
    );

    Ok(())
}

#[test]
fn test_bigquery_standalone_recursive_expression_keeps_unparser_reusable() -> Result<()> {
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(
            "WITH RECURSIVE g AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM g WHERE n < 3) SELECT n FROM g",
        )?
        .parse_statement()?;
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;
    let unparser = Unparser::new(&BigQueryDialect {});
    assert!(
        unparser
            .expr_to_sql(&scalar_subquery(Arc::new(plan)))
            .is_err()
    );
    assert_eq!(unparser.expr_to_sql(&lit(1_i64))?.to_string(), "1");
    Ok(())
}

/// Text cast to a date is *parsed*, not cast, where the dialect says so.
///
/// BigQuery's `DATE` cast takes only a bare `YYYY-MM-DD`: measured, it refuses
/// `'2026-01-15 10:30:00'` and `'2026-01-15T10:30:00.123456789Z'` alike, so a
/// column holding an ISO instant as text cannot be narrowed to a date at all
/// through the plain cast. Parsing to an instant first and then narrowing
/// accepts every form, and agrees with DataFusion on each — including an offset,
/// where `'2026-01-15T02:30:00+05:00'` is `2026-01-14` on both sides because the
/// instant is resolved to UTC before the date is taken.
#[test]
fn test_bigquery_parses_text_into_a_date_rather_than_casting() -> Result<()> {
    let schema = Schema::new(vec![Field::new("note", DataType::Utf8, true)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![cast(col("t.note"), DataType::Date32)])?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        sql.contains("TIMESTAMP(REGEXP_REPLACE("),
        "the text has to be parsed, and its sub-second digits truncated to the \
         six a BigQuery timestamp holds: {sql}"
    );
    assert!(
        sql.contains("AS DATE)"),
        "the parsed instant still has to be narrowed to a date: {sql}"
    );
    assert!(
        !sql.contains("CAST(`t`.`note` AS DATE)"),
        "the plain cast is the rendering BigQuery refuses: {sql}"
    );

    Ok(())
}

/// Text compared against a temporal value has to be brought to that type, not
/// left for the engine to coerce.
///
/// DataFusion reads the text *as* the temporal type — `string_temporal_coercion`
/// picks the temporal side — and coerces at execution. BigQuery has no implicit
/// parse and refuses the pair: measured, `STRING < DATETIME` is "No matching
/// signature for operator <". This is the shape a federated aggregate reaches,
/// where `min(<a text column>)` is compared against a computed timestamp.
#[test]
fn test_bigquery_agrees_text_compared_against_a_timestamp() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("note", DataType::Utf8, true),
        Field::new(
            "naive",
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            true,
        ),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .filter(col("t.note").lt(col("t.naive")))?
        .project(vec![col("t.note")])?
        .build()?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        sql.contains("TIMESTAMP(REGEXP_REPLACE("),
        "the text side has to be parsed so both sides are one type: {sql}"
    );
    assert!(
        !sql.contains("`t`.`note` < `t`.`naive`"),
        "the bare pair is what BigQuery refuses: {sql}"
    );

    Ok(())
}

/// A decimal whose *integer* part does not fit `NUMERIC` needs `BIGNUMERIC`
/// too, not only one whose scale does not.
///
/// `NUMERIC` is precision 38 scale 9, so it holds 29 integer digits. Measured on
/// BigQuery: `CAST('123456789012345678901234567890' AS NUMERIC)` — thirty digits
/// — is refused with "Invalid NUMERIC value", where `BIGNUMERIC` returns it, and
/// 29 integer digits alongside 9 fractional ones is accepted. Selecting on scale
/// alone emits a type the value overflows, for a width that arrives from
/// arithmetic and appears in no declared column type.
#[test]
fn test_bigquery_widens_a_decimal_whose_integer_part_overflows_numeric() -> Result<()> {
    let unparser = Unparser::new(&BigQueryDialect {});
    let rendered = |data_type: DataType| -> Result<String> {
        Ok(unparser
            .expr_to_sql(&cast(col("a"), data_type))?
            .to_string())
    };

    // 38 integer digits and no fractional part: the scale fits NUMERIC, the
    // integer part does not.
    let integral = rendered(DataType::Decimal128(38, 0))?;
    assert!(
        integral.contains("AS BIGNUMERIC)"),
        "38 integer digits overflow NUMERIC's 29: {integral}"
    );

    // A 256-bit decimal reaches widths NUMERIC cannot express at any scale.
    let very_wide = rendered(DataType::Decimal256(76, 2))?;
    assert!(
        very_wide.contains("AS BIGNUMERIC)"),
        "74 integer digits overflow NUMERIC's 29: {very_wide}"
    );

    // The boundary NUMERIC does hold, so the wider type is not chosen blindly.
    let fits = rendered(DataType::Decimal128(38, 9))?;
    assert!(
        fits.contains("AS NUMERIC)") && !fits.contains("BIGNUMERIC"),
        "29 integer and 9 fractional digits fit NUMERIC exactly: {fits}"
    );

    // An integer width past BIGNUMERIC's own limit still renders BIGNUMERIC
    // rather than declining. Measured, BIGNUMERIC takes 39 integer digits and
    // refuses a fortieth *outright* — "Invalid BIGNUMERIC value" — so the widest
    // type computes correctly for every value that fits and fails loudly for one
    // that does not. Declining would fail the statement even where the data fits
    // comfortably, and DataFusion's arithmetic inflates a declared precision far
    // beyond the values it carries.
    let past_bignumeric = rendered(DataType::Decimal256(76, 2))?;
    assert!(
        past_bignumeric.contains("AS BIGNUMERIC)"),
        "the widest type is still worth emitting when overflow is loud: \
         {past_bignumeric}"
    );

    Ok(())
}

/// A scale wider than `BIGNUMERIC` holds still renders `BIGNUMERIC`, accepting
/// the rounding rather than failing the statement.
///
/// This is the opposite call to the integer half, and deliberately so. Measured:
/// `BIGNUMERIC` given thirty-nine fractional digits keeps thirty-eight with no
/// error, where a thirtieth *integer* digit is refused outright. So the scale
/// half is a silent imprecision and the integer half is a loud failure.
///
/// Declining the scale case would fail the query — a federated statement has no
/// local-execution fallback, and `DECIMAL(p, s)` is itself refused — and the
/// imprecision does not earn that. Reaching a scale past 38 takes a `BIGNUMERIC`
/// source column (`Decimal256(76, 38)`) *and* a division, which types as
/// `Decimal256(76, 42)`; measured on that shape the rounding is 4.4e-39
/// absolute, 1.3e-38 relative. Nothing a decimal column carries is meaningful at
/// the thirty-ninth decimal place.
#[test]
fn test_bigquery_accepts_the_rounding_for_a_scale_past_bignumeric() -> Result<()> {
    let unparser = Unparser::new(&BigQueryDialect {});
    let rendered = |data_type: DataType| -> Result<String> {
        Ok(unparser
            .expr_to_sql(&cast(col("a"), data_type))?
            .to_string())
    };

    // Exactly what BIGNUMERIC holds.
    let holds = rendered(DataType::Decimal256(76, 38))?;
    assert!(
        holds.contains("AS BIGNUMERIC)"),
        "38 fractional digits fit BIGNUMERIC exactly: {holds}"
    );

    // Past it: still BIGNUMERIC, not a declined cast that would fail the query.
    // `Decimal256(76, 42)` is what `<bignumeric column> / <numeric column>`
    // types as, so this is the shape that actually arises.
    let past = rendered(DataType::Decimal256(76, 42))?;
    assert!(
        past.contains("AS BIGNUMERIC)"),
        "a scale past 38 keeps the widest type rather than failing: {past}"
    );
    assert!(
        !past.contains("DECIMAL("),
        "the parameterized spelling is refused by BigQuery, so it must not be \
         emitted: {past}"
    );

    Ok(())
}

/// A sort above an aggregate that is given a scope of its own has to name that
/// scope's output, not the grouping expression inside it.
///
/// The plan is what `ORDER BY <a grouping expression not in the select list>`
/// produces: the key is projected alongside the aggregate's outputs, sorted, then
/// projected away. Unprojecting that key back into the grouping expression names
/// the relation the expression reads, and the scope encloses that relation, so the
/// remote binder reports the qualifier as unknown.
#[test]
fn test_a_sort_over_a_scoped_aggregate_names_the_scope_not_its_grouping_expr()
-> Result<()> {
    let query = "SELECT CAST(person.birth_date AS DATE) || '' AS d, \
                 sum(person.salary) AS total \
                 FROM person \
                 GROUP BY CAST(person.birth_date AS DATE) \
                 ORDER BY CAST(person.birth_date AS DATE)";
    let statement = Parser::new(&GenericDialect {})
        .try_with_sql(query)?
        .parse_statement()?;
    let state = MockSessionState::default()
        .with_aggregate_function(sum_udaf())
        .with_expr_planner(Arc::new(CoreFunctionPlanner::default()));
    let context = MockContextProvider { state };
    let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;

    let sql = Unparser::new(&BigQueryDialect {})
        .plan_to_sql(&plan)?
        .to_string();
    assert!(
        sql.contains("FROM (SELECT"),
        "the grouping expression is wrapped, so the aggregate takes a scope: {sql}"
    );
    let (_, order_by) = sql
        .rsplit_once("ORDER BY")
        .expect("the sort has to survive as an ORDER BY");
    assert!(
        !order_by.contains("`person`."),
        "the sort key must not name a relation the scope encloses: {sql}"
    );
    assert!(
        !order_by.contains("CAST("),
        "the grouping expression must not be inlined into the sort key: {sql}"
    );
    Ok(())
}

/// A pushed-down scan filter is unparsed with no schema in scope, so a comparison
/// there resolves its operand types from the expressions themselves. A call is
/// readable only through `return_field_from_args` when it reads a literal
/// argument — `date_trunc`'s granularity — and its `return_type` reports an
/// internal error instead, which left the call unreadable and the comparison
/// uncoerced.
///
/// `BigQuery` refuses the pair that leaves: `TIMESTAMP_TRUNC` of a date is a
/// `DATETIME`, and an instant compared against it is
/// `No matching signature for operator >=`.
#[test]
fn test_bigquery_agrees_a_schemaless_comparison_against_a_truncated_date() -> Result<()> {
    let instant = cast(
        col("disputed_at"),
        DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, Some("UTC".into())),
    );
    let filter = instant.gt_eq(datafusion_functions::expr_fn::date_trunc(
        lit("month"),
        datafusion_functions::expr_fn::current_date(),
    ));
    // No schema: this is how a scan's pushed filters reach the unparser.
    let sql = Unparser::new(&BigQueryDialect {})
        .expr_to_sql(&filter)?
        .to_string();
    assert!(
        sql.contains("AS TIMESTAMP)") && sql.matches("CAST(").count() >= 2,
        "both sides have to be brought to one type BigQuery accepts: {sql}"
    );
    Ok(())
}

/// A `Limit` that is a join input is derived unconditionally, under the scan's
/// own name: the enclosing query has no clause that bounds one input's
/// contribution to the join (its `LIMIT` bounds the join's output), and the
/// join's `ON` and the select list go on naming the input by the scan's name.
/// Neither a `WHERE` nor a projection above the join is what decides it
/// (spiceai/spiceai#14375).
#[test]
fn limit_join_input_is_derived_under_the_scans_name() -> Result<()> {
    use datafusion_expr::JoinType::{Full, Inner};
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let bare = |join_type| -> Result<LogicalPlan> {
        let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
        let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
        let limited_c = LogicalPlanBuilder::from(c).limit(0, Some(1))?.build()?;
        LogicalPlanBuilder::from(b)
            .join(limited_c, join_type, (vec!["b.id"], vec!["c.id"]), None)?
            .build()
    };

    // No projection and no filter above the join: the limit must still be the
    // input's, not the join's.
    assert_snapshot!(
        plan_to_sql(&bare(Full)?)?,
        @"SELECT b.id, c.id FROM b FULL JOIN (SELECT c.id FROM c LIMIT 1) AS c ON b.id = c.id"
    );
    assert_snapshot!(
        plan_to_sql(&bare(Inner)?)?,
        @"SELECT b.id, c.id FROM b INNER JOIN (SELECT c.id FROM c LIMIT 1) AS c ON b.id = c.id"
    );

    // With a projection above the join the derived table was already made,
    // but carried no alias the references above could bind to.
    let projected = LogicalPlanBuilder::from(bare(Full)?)
        .project(vec![col("b.id"), col("c.id")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&projected)?,
        @"SELECT b.id, c.id FROM b FULL JOIN (SELECT c.id FROM c LIMIT 1) AS c ON b.id = c.id"
    );

    // The limit on the left input.
    let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
    let limited_b = LogicalPlanBuilder::from(b).limit(0, Some(1))?.build()?;
    let plan = LogicalPlanBuilder::from(limited_b)
        .join(c, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT b.id, c.id FROM (SELECT b.id FROM b LIMIT 1) AS b INNER JOIN c ON b.id = c.id"
    );

    // A qualified scan on a dialect that spells columns in full is refused,
    // and the refusal names the row limit, not a filter the plan does not have.
    let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("s.c"), &schema, Some(vec![0]))?
        .limit(0, Some(1))?
        .build()?;
    let plan = LogicalPlanBuilder::from(b)
        .join(c, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .build()?;
    let dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .build();
    let error = Unparser::new(&dialect)
        .plan_to_sql(&plan)
        .expect_err("the alias cannot carry the full path");
    assert_contains!(
        error.to_string(),
        "Unparsing a row limit in a scope of its own is not supported for a qualified table name on a dialect that spells columns in full"
    );
    Ok(())
}

/// A `Limit` over something other than one scan, as a join input with a
/// projection above, takes a derived table. Unqualified outputs need no name
/// from it; qualified ones that all come from one relation are reached through
/// a derived table named after that relation; qualified ones from several
/// relations cannot all be reached through one name, so are refused.
#[test]
fn limit_join_input_over_qualified_outputs() -> Result<()> {
    use datafusion_expr::JoinType::Inner;
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let scan = |name| table_scan(Some(name), &schema, Some(vec![0]))?.build();
    let joined_on = |input: LogicalPlan, key: Expr| -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(scan("a")?)
            .join_on(input, Inner, vec![col("a.id").eq(key.clone())])?
            .project(vec![col("a.id"), key])?
            .build()
    };

    // Renamed outputs carry no qualifier, so the enclosing query binds them.
    let renamed = LogicalPlanBuilder::from(scan("b")?)
        .project(vec![col("b.id").alias("x")])?
        .limit(0, Some(1))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&joined_on(renamed, col("x"))?)?,
        @"SELECT a.id, x FROM a INNER JOIN (SELECT b.id AS x FROM b LIMIT 1) ON (a.id = x)"
    );

    // Grouped outputs all come from `b`, so the derived table takes its name.
    let grouped = LogicalPlanBuilder::from(scan("b")?)
        .aggregate(vec![col("b.id")], Vec::<Expr>::new())?
        .limit(0, Some(1))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&joined_on(grouped, col("b.id"))?)?,
        @"SELECT a.id, b.id FROM a INNER JOIN (SELECT b.id FROM b GROUP BY b.id LIMIT 1) AS b ON (a.id = b.id)"
    );

    // A join's outputs come from `b` and `c`; no one name reaches both.
    let joined = LogicalPlanBuilder::from(scan("b")?)
        .join(scan("c")?, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .limit(0, Some(1))?
        .build()?;
    let error = plan_to_sql(&joined_on(joined, col("b.id"))?)
        .expect_err("`b` and `c` are not both addressable through one derived table");
    assert_contains!(
        error.to_string(),
        "Unparsing a row limit on a join input whose columns are qualified is not supported unless they all come from one relation"
    );
    Ok(())
}

/// A `Limit` with neither `fetch` nor `skip` bounds nothing, so as a join
/// input it takes no scope of its own.
#[test]
fn no_op_limit_join_input_is_passed_through() -> Result<()> {
    use datafusion_expr::JoinType::Inner;
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?
        .limit(0, None)?
        .build()?;
    let plan = LogicalPlanBuilder::from(b)
        .join(c, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT b.id, c.id FROM b INNER JOIN c ON b.id = c.id"
    );
    Ok(())
}

/// A limited scan that projects no columns, as a join input under a count:
/// it keeps the dialect-alias derived table it had, `SELECT 1 FROM b LIMIT n`,
/// which preserves the cardinality the count needs and names nothing.
#[test]
fn limit_join_input_projecting_no_columns_keeps_its_count_scope() -> Result<()> {
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let a = table_scan(Some("a"), &schema, Some(vec![0]))?.build()?;
    let b = table_scan(Some("b"), &schema, Some(vec![]))?
        .limit(0, Some(3))?
        .build()?;
    let plan = LogicalPlanBuilder::from(a)
        .cross_join(b)?
        .aggregate(
            Vec::<Expr>::new(),
            vec![datafusion_functions_aggregate::count::count(lit(1))],
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT count(1) FROM a CROSS JOIN (SELECT 1 FROM b LIMIT 3)"
    );
    Ok(())
}

/// A `FULL JOIN` input whose filtered scan sits under a plain alias keeps its
/// filters in a derived table of its own, exactly as an unaliased scan does.
/// The alias is not a reason to refuse: the pushdown rewrite would put the
/// filters in a `Filter` over the aliased scan, where they have no clause.
#[test]
fn full_join_input_aliased_scan_keeps_its_filters_scoped() -> Result<()> {
    use datafusion_expr::JoinType::Full;
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
    let filtered_alias = || -> Result<LogicalPlanBuilder> {
        table_scan_with_filters(
            Some("a"),
            &schema,
            Some(vec![0]),
            vec![col("a.id").eq(lit("x"))],
        )?
        .alias("s")
    };

    // The alias reached directly, the join's own projection folding above it.
    let plan = LogicalPlanBuilder::from(filtered_alias()?.build()?)
        .join(c.clone(), Full, (vec!["s.id"], vec!["c.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT s.id, c.id FROM (SELECT s.id FROM a AS s WHERE (s.id = 'x')) AS s FULL JOIN c ON s.id = c.id"
    );

    // A projection between the alias and the join takes the select list first,
    // so the scan is reached with one already taken. The filters are rebased
    // onto the alias, which shadows the scan's own name inside the derived
    // table: `a.id` would not bind under `FROM a AS s`.
    let plan =
        LogicalPlanBuilder::from(filtered_alias()?.project(vec![col("s.id")])?.build()?)
            .join(c, Full, (vec!["s.id"], vec!["c.id"]), None)?
            .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT s.id, c.id FROM (SELECT s.id FROM a AS s WHERE (s.id = 'x')) AS s FULL JOIN c ON s.id = c.id"
    );

    Ok(())
}

/// A filter holding a subquery keeps the refusal even under an alias the
/// scoped-derived-table path would otherwise take. The alias rewriter does not
/// descend into the subquery's plan, so a reference it makes to the scan's own
/// table would be left behind by `FROM a AS s` and bind to nothing.
#[test]
fn full_join_input_aliased_scan_with_a_subquery_filter_is_refused() -> Result<()> {
    use datafusion_expr::JoinType::Full;
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let correlated = table_scan(Some("b"), &schema, Some(vec![0]))?
        .filter(col("b.id").eq(col("a.id")))?
        .build()?;
    let aliased = table_scan_with_filters(
        Some("a"),
        &schema,
        Some(vec![0]),
        vec![exists(Arc::new(correlated))],
    )?
    .alias("s")?
    .project(vec![col("s.id")])?
    .build()?;
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
    let plan = LogicalPlanBuilder::from(aliased)
        .join(c.clone(), Full, (vec!["s.id"], vec!["c.id"]), None)?
        .build()?;
    let error =
        plan_to_sql(&plan).expect_err("the subquery's reference would lose its binding");
    assert_contains!(
        error.to_string(),
        "aliased scan filtering on a subquery is not supported: the subquery's references cannot be rebased onto the alias"
    );

    // Without the projection, the join arm reaches the alias directly and
    // peels it to a scan before the `SubqueryAlias` arm could refuse it. The
    // same refusal has to hold there, for either side of the join.
    let bare_aliased = || -> Result<LogicalPlan> {
        let correlated = table_scan(Some("b"), &schema, Some(vec![0]))?
            .filter(col("b.id").eq(col("a.id")))?
            .build()?;
        table_scan_with_filters(
            Some("a"),
            &schema,
            Some(vec![0]),
            vec![exists(Arc::new(correlated))],
        )?
        .alias("s")?
        .build()
    };
    let as_left = LogicalPlanBuilder::from(bare_aliased()?)
        .join(c.clone(), Full, (vec!["s.id"], vec!["c.id"]), None)?
        .build()?;
    let error = plan_to_sql(&as_left)
        .expect_err("an aliased scan reached directly as the left input is refused too");
    assert_contains!(
        error.to_string(),
        "aliased scan filtering on a subquery is not supported: the subquery's references cannot be rebased onto the alias"
    );
    let as_right = LogicalPlanBuilder::from(c)
        .join(bare_aliased()?, Full, (vec!["c.id"], vec!["s.id"]), None)?
        .build()?;
    let error = plan_to_sql(&as_right)
        .expect_err("an aliased scan reached directly as the right input is refused too");
    assert_contains!(
        error.to_string(),
        "aliased scan filtering on a subquery is not supported: the subquery's references cannot be rebased onto the alias"
    );
    Ok(())
}

/// `Projection(t.a, (t.a + t.b) AS s)` over a two-column scan of `t`: a computed
/// output that can be repeated.
fn summed_projection() -> Result<LogicalPlanBuilder> {
    table_scan(Some("t"), &int32_schema(&["a", "b"]), Some(vec![0, 1]))?
        .project(vec![col("t.a"), col("t.a").add(col("t.b")).alias("s")])
}

#[test]
fn test_filter_below_an_unfetched_sort_on_a_volatile_output_is_scoped() -> Result<()> {
    // `Filter → Sort → Projection`: the sort folds into this SELECT as ORDER BY,
    // evaluated after the WHERE either way, so the stack is lowered beneath it and
    // meets the projection. Above the sort the predicate was emitted verbatim into
    // the same SELECT as the volatile expression — `WHERE r > 0.5` beside
    // `random() AS r` — the very shape the scope exists to prevent.
    let plan = volatile_projection("t")?
        .sort(vec![col("t.a").sort(true, true)])?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE (r > 0.5) ORDER BY a ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_filter_below_a_sort_keyed_on_the_volatile_output_is_scoped() -> Result<()> {
    // The sort key is the output itself: emitted above the scope, it reads the
    // derived table's `r` — the one value the SELECT list showed.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").sort(true, true)])?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE (r > 0.5) ORDER BY r ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_stacked_filters_below_an_unfetched_sort_are_lowered_together() -> Result<()> {
    // One filter reads a bare column, the other the volatile output: the whole
    // stack moves beneath the sort and into one WHERE above the scope.
    let plan = volatile_projection("t")?
        .sort(vec![col("t.a").sort(true, true)])?
        .filter(col("t.a").gt(lit(1)))?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE ((r > 0.5) AND (a > 1)) ORDER BY a ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_filter_below_an_unfetched_sort_on_a_repeatable_output_is_inlined() -> Result<()> {
    // The repeatable counterpart: lowered beneath the sort, the predicate meets the
    // projection and its expression is inlined, where before it was emitted as
    // `WHERE s > 1`, a SELECT-list name no WHERE can bind.
    let plan = summed_projection()?
        .sort(vec![col("t.a").sort(true, true)])?
        .filter(col("s").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.a, (t.a + t.b) AS s FROM t WHERE ((t.a + t.b) > 1) ORDER BY t.a ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_filter_below_an_unfetched_sort_on_bare_columns_is_left_in_place() -> Result<()> {
    // Nothing in the stack needs the projection: the sort stays where it is and the
    // emitted SQL is what it always was.
    let plan = volatile_projection("t")?
        .sort(vec![col("t.a").sort(true, true)])?
        .filter(col("t.a").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.a, random() AS r FROM t WHERE (t.a > 1) ORDER BY t.a ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_filter_below_an_unfetched_sort_under_a_taken_list_is_scoped_and_gated()
-> Result<()> {
    // With the enclosing list taken, the lowered sort becomes a derived table of
    // its own, and the scope — and its dialect gate — is built inside it. Before,
    // the sort alone was derived and the filter read `r` from it with the gate
    // never consulted.
    let plan = volatile_projection("t")?
        .sort(vec![col("t.a").sort(true, true)])?
        .filter(col("r").gt(lit(0.5)))?
        .project(vec![col("t.a")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.a FROM (SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE (r > 0.5) ORDER BY a ASC NULLS FIRST) AS t"
    );
    Ok(())
}

/// The refusal a dialect whose derived tables do not fix a volatile value must produce
/// for a sort key that would read one through a derived table, spelled once.
const VOLATILE_SORT_SCOPE_REFUSAL: &str = "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported for this dialect: its engine evaluates the expression again for the key instead of reading the value the SELECT list produced, and would order the rows by a value that list never showed";

#[test]
fn test_sort_key_reading_a_volatile_output_inside_an_expression_is_scoped() -> Result<()>
{
    // A key that is not the bare output name has the output's expression inlined,
    // so `ORDER BY (r + 1.0)` would read `ORDER BY (random() + 1.0)`: a second
    // draw, ordering the rows by a value the SELECT list never showed. The
    // projection becomes a derived table instead, and the key reads its `r` from
    // the SELECT above it, the one value that list holds.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_key_naming_an_unnamed_volatile_output_is_scoped() -> Result<()> {
    // Only an aliased output is emitted by name as a bare key; an unnamed one is
    // inlined like any other reference, so `ORDER BY random()` would draw again.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![random()])?
        .sort(vec![col("random()").sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "random()" FROM (SELECT random() AS "random()" FROM t) ORDER BY "random()" ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_keeps_its_fetch_above_the_scope() -> Result<()>
{
    // The fetch bounds the ordered rows, so it stays the LIMIT of the query above
    // the derived table rather than moving inside it.
    let plan = volatile_projection("t")?
        .sort_with_limit(vec![col("r").add(lit(1.0)).sort(true, true)], Some(3))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST LIMIT 3"
    );
    Ok(())
}

/// Pairs of output names that differ only after the bytes PostgreSQL keeps of a
/// name: past 63 ASCII bytes, and past a two-byte character that straddles byte 63,
/// which PostgreSQL drops whole, keeping 62.
fn names_postgresql_keeps_alike() -> [(String, String); 2] {
    let ascii = "o".repeat(63);
    let straddling = "o".repeat(62);
    [
        (format!("{ascii}_one"), format!("{ascii}_two")),
        (format!("{straddling}é_one"), format!("{straddling}è_two")),
    ]
}

#[test]
fn test_sort_scope_refuses_outputs_postgresql_reads_as_one_name() -> Result<()> {
    // PostgreSQL keeps the first 63 bytes of a name, so the derived table exposes
    // both outputs under one name, and the SELECT reading it fails with `column
    // reference ... is ambiguous`. Refused for PostgreSQL. A dialect that compares
    // names whole scopes the sort as before.
    for (one, two) in names_postgresql_keeps_alike() {
        let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
            .project(vec![
                col("t.a").alias(&one),
                col("t.a").add(lit(1)).alias(&two),
                random().alias("r"),
            ])?
            .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
            .build()?;

        match Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan) {
            Ok(sql) => panic!(
                "PostgreSQL reads {one} and {two} as one name, so the scope must be refused: {sql}"
            ),
            Err(e) => assert_eq!(
                e.strip_backtrace(),
                format!(
                    "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when two outputs the derived table exposes, {one} and {two}, become one name once the dialect shortens each to at most 63 bytes"
                )
            ),
        }
        assert!(
            plan_to_sql(&plan).is_ok(),
            "the default dialect compares names whole and scopes the sort"
        );
    }
    Ok(())
}

#[test]
fn test_projected_exists_input_refuses_outputs_postgresql_reads_as_one_name() -> Result<()>
{
    // The correlation reads the build side's outputs by name from its derived
    // table, so two that PostgreSQL shortens to one name make it ambiguous there.
    for (one, two) in names_postgresql_keeps_alike() {
        let probe =
            table_scan(Some("p"), &int32_schema(&["id"]), Some(vec![0]))?.build()?;
        let build = table_scan(Some("person"), &int32_schema(&["id"]), Some(vec![0]))?
            .project(vec![
                col("person.id").alias(&one),
                col("person.id").add(lit(1)).alias(&two),
            ])?
            .alias("b")?
            .build()?;
        let plan = LogicalPlanBuilder::from(probe)
            .join(
                build,
                datafusion_expr::JoinType::LeftSemi,
                (
                    vec![Column::new(Some("p"), "id")],
                    vec![Column::new(Some("b"), one.as_str())],
                ),
                None,
            )?
            .build()?;

        match Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan) {
            Ok(sql) => panic!(
                "PostgreSQL reads {one} and {two} as one name, so the EXISTS input must be refused: {sql}"
            ),
            Err(e) => assert_eq!(
                e.strip_backtrace(),
                "This feature is not implemented: A projected EXISTS input requires unique output names"
            ),
        }
        assert!(
            plan_to_sql(&plan).is_ok(),
            "the default dialect compares names whole and keeps the EXISTS input"
        );
    }
    Ok(())
}

#[test]
fn test_sort_key_over_distinct_reading_a_volatile_output_is_scoped() -> Result<()> {
    // The DISTINCT folds into the SELECT computing the projection, where the key is
    // not resolved through it: `ORDER BY (r + 1.0)` names an output alias inside an
    // expression, which PostgreSQL rejects (`column "r" does not exist`) and DuckDB
    // refuses for a volatile output, while SQLite evaluates `random()` again for it.
    // The DISTINCT becomes a derived table, and the key reads its `r` from the
    // SELECT above it.
    let plan = volatile_projection("t")?
        .distinct()?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT DISTINCT t.a, random() AS r FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    assert_eq!(
        Unparser::new(&UnparserPostgreSqlDialect {})
            .plan_to_sql(&plan)?
            .to_string(),
        r#"SELECT "a", "r" FROM (SELECT DISTINCT "t"."a", random() AS "r" FROM "t") AS "t" ORDER BY ("r" + 1.0) ASC NULLS FIRST"#
    );
    assert_eq!(
        Unparser::new(&SqliteDialect {})
            .plan_to_sql(&plan)
            .expect_err("SQLite cannot take the scope")
            .to_string(),
        VOLATILE_SORT_SCOPE_REFUSAL
    );

    // The fetch bounds the ordered rows, so it stays the LIMIT of the query above
    // the derived table.
    let fetched = volatile_projection("t")?
        .distinct()?
        .sort_with_limit(vec![col("r").add(lit(1.0)).sort(true, true)], Some(3))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&fetched)?,
        @"SELECT a, r FROM (SELECT DISTINCT t.a, random() AS r FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST LIMIT 3"
    );
    Ok(())
}

#[test]
fn test_sort_key_over_distinct_reads_an_output_by_its_declared_name() -> Result<()> {
    // A projection built with a declared schema names an output apart from its
    // expression, `random() AS z` declared as `r`. The SELECT above the DISTINCT
    // reads `r`, so the derived table has to show the output under that name, or
    // the key and the list bind to nothing.
    let input = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?.build()?;
    let declared = DFSchema::new_with_metadata(
        vec![
            (
                Some(TableReference::bare("t")),
                Arc::new(Field::new("a", DataType::Int32, false)),
            ),
            (None, Arc::new(Field::new("r", DataType::Float64, false))),
        ],
        std::collections::HashMap::new(),
    )?;
    let projection = LogicalPlan::Projection(Projection::try_new_with_schema(
        vec![col("t.a"), random().alias("z")],
        Arc::new(input),
        Arc::new(declared),
    )?);
    let plan = LogicalPlanBuilder::from(projection)
        .distinct()?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT DISTINCT t.a, random() AS r FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_key_over_distinct_is_left_out_of_an_unbounded_exists_body() -> Result<()> {
    // Under a list the body's own projection takes, the sort is derived with a
    // builder of its own, which no longer knows it is in an EXISTS body. Its order
    // reaches nothing there, so the sort is left out, as it is over a bare
    // projection, rather than scoped, or refused on a dialect that cannot take the
    // scope.
    let body = volatile_projection("u")?
        .distinct()?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .project(vec![lit(1)])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .filter(exists(Arc::new(body)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM (SELECT DISTINCT u.a, random() AS r FROM u) AS u)"
    );
    assert_eq!(
        Unparser::new(&SqliteDialect {})
            .plan_to_sql(&plan)?
            .to_string(),
        "SELECT `t`.`a` FROM `t` WHERE EXISTS (SELECT 1 FROM (SELECT DISTINCT `u`.`a`, random() AS `r` FROM `u`) AS `u`)"
    );
    Ok(())
}

#[test]
fn test_computed_sort_key_over_distinct_is_scoped() -> Result<()> {
    // The ORDER BY of a SELECT DISTINCT may only name what its list shows, so a
    // key over outputs that can be repeated is not inlined either: PostgreSQL
    // rejects `ORDER BY ((t.a + 1) + 1)` there ("for SELECT DISTINCT, ORDER BY
    // expressions must appear in select list"), and `ORDER BY (b + 1)` binds `b`
    // to nothing. Read from a SELECT above the DISTINCT, each key names outputs,
    // on every dialect, since repeating these outputs changes no value.
    let schema = int32_schema(&["a"]);
    let aliased = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a"), col("t.a").add(lit(1)).alias("b")])?
        .distinct()?
        .sort(vec![col("b").add(lit(1)).sort(true, true)])?
        .build()?;
    let direct = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a")])?
        .distinct()?
        .sort_with_limit(vec![col("t.a").add(lit(1)).sort(false, false)], Some(3))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&aliased)?,
        @"SELECT a, b FROM (SELECT DISTINCT t.a, (t.a + 1) AS b FROM t) AS t ORDER BY (b + 1) ASC NULLS FIRST"
    );
    assert_snapshot!(
        plan_to_sql(&direct)?,
        @"SELECT a FROM (SELECT DISTINCT t.a FROM t) AS t ORDER BY (a + 1) DESC NULLS LAST LIMIT 3"
    );
    assert_eq!(
        Unparser::new(&SqliteDialect {})
            .plan_to_sql(&aliased)?
            .to_string(),
        r#"SELECT `a`, `b` FROM (SELECT DISTINCT `t`.`a`, (`t`.`a` + 1) AS `b` FROM `t`) AS `t` ORDER BY (`b` + 1) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_computed_sort_key_over_distinct_under_a_filter_is_scoped() -> Result<()> {
    // A filter above the sort is lowered beneath it, so the sort no longer sits
    // directly on the DISTINCT. Its key is read from a SELECT above the DISTINCT
    // all the same, and so is the filter, which reads the same outputs by name.
    let schema = int32_schema(&["a"]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a"), col("t.a").add(lit(1)).alias("b")])?
        .distinct()?
        .sort(vec![col("b").add(lit(1)).sort(true, true)])?
        .filter(col("b").gt(lit(0)))?
        .build()?;
    let volatile = volatile_projection("t")?
        .distinct()?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, b FROM (SELECT DISTINCT t.a, (t.a + 1) AS b FROM t) AS t WHERE (b > 0) ORDER BY (b + 1) ASC NULLS FIRST"
    );
    assert_eq!(
        Unparser::new(&UnparserPostgreSqlDialect {})
            .plan_to_sql(&plan)?
            .to_string(),
        r#"SELECT "a", "b" FROM (SELECT DISTINCT "t"."a", ("t"."a" + 1) AS "b" FROM "t") AS "t" WHERE ("b" > 0) ORDER BY ("b" + 1) ASC NULLS FIRST"#
    );
    // The volatile output is computed once, in the DISTINCT's SELECT, and both
    // the filter and the key read that value.
    assert_snapshot!(
        plan_to_sql(&volatile)?,
        @"SELECT a, r FROM (SELECT DISTINCT t.a, random() AS r FROM t) AS t WHERE (r > 0.5) ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_filter_over_a_scoped_distinct_reads_its_outputs_unqualified() -> Result<()> {
    // The filters kept between the sort and the DISTINCT are emitted in the
    // SELECT above it, where the relation inside the derived table is hidden, so
    // a qualified reference loses its qualifier as the keys do.
    let schema = int32_schema(&["a"]);
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a"), col("t.a").add(lit(1)).alias("b")])?
        .distinct()?
        .sort(vec![col("b").add(lit(1)).sort(true, true)])?
        .filter(col("b").gt(lit(0)).and(col("t.a").gt(lit(0))))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, b FROM (SELECT DISTINCT t.a, (t.a + 1) AS b FROM t) AS t WHERE ((b > 0) AND (a > 0)) ORDER BY (b + 1) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_filter_over_a_scoped_distinct_refuses_a_captured_outer_reference() -> Result<()> {
    // A filter between a bounded sort and the DISTINCT that correlates against
    // the enclosing query would bind to the derived table instead, through its
    // alias or one of its outputs, and compare the row with itself.
    let mut refusals = Vec::new();
    for reference in ["derived_distinct.r", "r"] {
        let body = volatile_projection("u")?
            .distinct()?
            .filter(col("r").gt(out_ref_col(DataType::Float64, reference)))?
            .sort_with_limit(vec![col("r").add(lit(1.0)).sort(true, true)], Some(1))?
            .project(vec![col("r")])?
            .build()?;
        let plan = table_scan(
            Some("derived_distinct"),
            &Schema::new(vec![Field::new("r", DataType::Float64, false)]),
            None,
        )?
        .project(vec![scalar_subquery(Arc::new(body))])?
        .build()?;
        refusals.push(
            Unparser::new(&UnparserPostgreSqlDialect {})
                .plan_to_sql(&plan)
                .expect_err("a captured outer reference must be refused")
                .to_string(),
        );
    }
    assert_snapshot!(
        refusals.join("\n"),
        @r"
    This feature is not implemented: Unparsing a sort over a SELECT DISTINCT by a key that is not one of its outputs is not supported when the outer reference derived_distinct.r carries a name the unparser gives a derived table
    This feature is not implemented: Unparsing a sort over a SELECT DISTINCT by a key that is not one of its outputs is not supported when the outer reference r carries the name of an output the derived table exposes
    "
    );
    Ok(())
}

#[test]
fn test_bare_sort_keys_over_distinct_stay_in_its_select() -> Result<()> {
    // A key naming an output the list shows is emitted as that name, which every
    // dialect binds in the SELECT carrying the DISTINCT, so no scope is built.
    let plan = volatile_projection("t")?
        .distinct()?
        .sort(vec![
            col("r").sort(true, true),
            col("t.a").sort(false, false),
        ])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT DISTINCT t.a, random() AS r FROM t ORDER BY r ASC NULLS FIRST, t.a DESC NULLS LAST"#
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_is_unqualified_with_its_neighbours()
-> Result<()> {
    // Every reference in the key reads from the derived table, so one still
    // qualified by the relation inside it would bind to nothing: unqualified along
    // with the volatile one, as a scoped predicate's references are.
    let plan = volatile_projection("t")?
        .sort(vec![col("t.a").add(col("r")).sort(false, false)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t ORDER BY (a + r) DESC NULLS LAST"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_repeatable_output_is_still_inlined() -> Result<()> {
    // The repeatable counterpart keeps the inlining: the expression draws the same
    // value at either point of use, and PostgreSQL rejects a bare alias inside a
    // compound key.
    let plan = summed_projection()?
        .sort(vec![col("s").add(lit(1)).sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.a, (t.a + t.b) AS s FROM t ORDER BY ((t.a + t.b) + 1) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_filter_below_a_sort_keyed_on_an_expression_of_the_volatile_output_is_scoped()
-> Result<()> {
    // `Filter → Sort → Projection`, the stack reading a renamed column: lowered
    // beneath the sort, it meets the projection and would fold it in, since nothing
    // it reads needs a scope — and the sort's key, resolved against that fold, would
    // be inlined into a second draw. The key alone puts the projection in a scope,
    // built around the lowered stack, and the ORDER BY above reads its `r`.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("t.a").alias("a"), random().alias("r")])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("a").gt(lit(0)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT a, r FROM (SELECT t.a AS a, random() AS r FROM t) WHERE (a > 0) ORDER BY (r + 1.0) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_limit_above_a_filter_below_a_sort_keyed_on_the_volatile_output_bounds_the_scope()
-> Result<()> {
    // The shape that selects a different row: under a LIMIT, a second draw would
    // keep whichever row *it* ordered first and return the first draw's `r` beside it.
    // The stack reads a repeatable output, so the projection would have folded in.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("t.a").add(lit(1)).alias("s"), random().alias("r")])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("s").gt(lit(0)))?
        .limit(0, Some(1))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT s, r FROM (SELECT (t.a + 1) AS s, random() AS r FROM t) WHERE (s > 0) ORDER BY (r + 1.0) ASC NULLS FIRST LIMIT 1"#
    );
    Ok(())
}

#[test]
fn test_filter_on_bare_columns_above_a_sort_keyed_on_the_volatile_output_reads_the_scope()
-> Result<()> {
    // A stack reading only bare columns is left above the sort, and its WHERE was
    // emitted against `t` before the sort built the scope that hides it. The clause
    // is re-pointed onto the derived table's output, as a scoped filter re-points
    // the clauses above it.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("t.a").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE (a > 1) ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_the_list_above_keeps_is_scoped() -> Result<()>
{
    // `Projection → Sort → Projection` with the outer list reading every inner
    // output folds into one SELECT (`rewrite_plan_for_sort_on_non_projected_fields`),
    // and the sort then stands over the projection: the scope is built as for a
    // free list.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .project(vec![col("t.a"), col("r")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_the_list_above_drops_is_inlined_once()
-> Result<()> {
    // The same fold with the outer list dropping `r`: the rewrite inlines the
    // dropped output's expression into the key, and that is the one draw — no
    // SELECT list shows the value, so there is nothing for the key to disagree
    // with, and no scope is needed.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .project(vec![col("t.a")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.a FROM t ORDER BY (random() + 1.0) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_under_a_reordering_list_keeps_that_order()
-> Result<()> {
    // `Projection[r, a] → Sort → Projection[a, random() AS r]`: the fold puts the
    // outer list's expressions into the inner projection, in the outer list's order
    // and with the inner field of each, so the derived table's outputs come out in
    // the order asked for.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .project(vec![col("r"), col("t.a")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT r, a FROM (SELECT random() AS r, t.a FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_repeatable_output_under_a_reordering_list_is_still_inlined()
-> Result<()> {
    // The same fold with the key reading the repeatable output: resolved by
    // position against the inner projection's own order, `a` would land on
    // `random()` and the sort would be scoped, and reordered, for nothing. With the
    // fields moved along with the expressions the key reads `t.a` and stays inlined.
    let plan = volatile_projection("t")?
        .sort(vec![col("t.a").add(lit(1)).sort(true, true)])?
        .project(vec![col("r"), col("t.a")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT random() AS r, t.a FROM t ORDER BY (t.a + 1) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_repeatable_output_the_list_above_drops_is_still_inlined()
-> Result<()> {
    // The outer list keeps only `r`; the key reads `t.a`, which the fold inlines
    // and does not project. Resolved by position against the inner projection's
    // own order, `a` would land on `random()` and the scope would emit a derived
    // table exposing no `a`.
    let plan = volatile_projection("t")?
        .sort(vec![col("t.a").add(lit(1)).sort(true, true)])?
        .project(vec![col("r")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT random() AS r FROM t ORDER BY (t.a + 1) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_and_a_dropped_column_carries_the_column()
-> Result<()> {
    // `Projection[r] → Sort[(r + t.a)] → Projection[t.a, random() AS r]`: the fold
    // drops `t.a` from the projection, and the key still reads it. The derived
    // table carries `t.a` as a further output the ORDER BY reads, while the SELECT
    // list above shows only `r`.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(col("t.a")).sort(true, true)])?
        .project(vec![col("r")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT r FROM (SELECT random() AS r, t.a FROM t) AS t ORDER BY (r + a) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_keys_reading_a_volatile_output_and_a_dropped_column_apart_carry_the_column()
-> Result<()> {
    // The same dependency as its own key, beside the one reading `r`.
    let plan = volatile_projection("t")?
        .sort(vec![
            col("r").add(lit(1.0)).sort(true, true),
            col("t.a").sort(true, true),
        ])?
        .project(vec![col("r")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT r FROM (SELECT random() AS r, t.a FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST, a ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_and_a_dropped_expression_carries_its_columns()
-> Result<()> {
    // The dropped output is an expression, `(t.a + 1) AS s`: the fold inlines it
    // into the key, and the column it reads is what the derived table carries.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("t.a").add(lit(1)).alias("s"), random().alias("r")])?
        .sort(vec![col("r").add(col("s")).sort(true, true)])?
        .project(vec![col("r")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT r FROM (SELECT random() AS r, t.a FROM t) AS t ORDER BY (r + (a + 1)) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_dropped_column_from_another_relation_carries_it_qualified()
-> Result<()> {
    // Over a join, the dropped column comes from the other relation: it is carried
    // under its own qualifier, so the key reads `b` of `t2`, not a column of `t1`.
    let schema = int32_schema(&["a", "b"]);
    let plan = table_scan(Some("t1"), &schema, Some(vec![0]))?
        .cross_join(table_scan(Some("t2"), &schema, Some(vec![1]))?.build()?)?
        .project(vec![col("t1.a"), col("t2.b"), random().alias("r")])?
        .sort(vec![col("r").add(col("t2.b")).sort(true, true)])?
        .project(vec![col("t1.a"), col("r")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t1.a, random() AS r, t2.b FROM t1 CROSS JOIN t2) AS derived_projection ORDER BY (r + b) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_dropped_column_named_like_an_output_is_refused() -> Result<()>
{
    // `t2.a` dropped by the outer list is not the output `t1.a` the derived table
    // shows under the name `a`: looked up by name alone it would pass for it, and
    // the unqualified key would order by `t1.a`. Carried, the derived table has two
    // outputs named `a`, and that is refused.
    let schema = int32_schema(&["a"]);
    let plan = table_scan(Some("t1"), &schema, Some(vec![0]))?
        .cross_join(table_scan(Some("t2"), &schema, Some(vec![0]))?.build()?)?
        .project(vec![col("t1.a"), col("t2.a"), random().alias("r")])?
        .sort(vec![col("r").add(col("t2.a")).sort(true, true)])?
        .project(vec![col("t1.a"), col("r")])?
        .build()?;

    let err = plan_to_sql(&plan)
        .expect_err("a dropped column named like an output must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the projection has two outputs named a"
    );
    Ok(())
}

#[test]
fn test_sort_fold_is_declined_when_its_schema_would_collide() -> Result<()> {
    // The outer list `[c, a, c]`, declared `[d, c, a]`, repeats `c`. Its second
    // `c` takes the outer field `a`, so the folded fields would be `[c, a, a]`,
    // which no schema holds. Naming the substituted expressions by the outer
    // schema instead would put `c` at the position of `(t.a + 1)`, and the key
    // `c + 1` would order by `(t.a + 1) + 1`: under the fetch, another row. The
    // fold is declined, and the key keeps reading `(t.b * 2)`.
    let inner = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .project(vec![
            (col("t.b") * lit(2)).alias("c"),
            (col("t.a") + lit(1)).alias("a"),
        ])?
        .sort_with_limit(vec![(col("c") + lit(1)).sort(true, true)], Some(1))?
        .build()?;
    let declared = DFSchema::new_with_metadata(
        ["d", "c", "a"]
            .into_iter()
            .map(|name| (None, Arc::new(Field::new(name, DataType::Int32, false))))
            .collect(),
        std::collections::HashMap::new(),
    )?;
    let plan = LogicalPlan::Projection(Projection::try_new_with_schema(
        vec![col("c"), col("a"), col("c")],
        Arc::new(inner),
        Arc::new(declared),
    )?);

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_limit.c AS d, derived_limit.a AS c, derived_limit.c AS a FROM (SELECT (t.b * 2) AS c, (t.a + 1) AS a FROM t) AS derived_limit ORDER BY (derived_limit.c + 1) ASC NULLS FIRST LIMIT 1"
    );
    Ok(())
}

#[test]
fn test_unbounded_exists_build_with_volatile_projection_is_refused() -> Result<()> {
    let schema = int32_schema(&["a"]);
    let key = || col("r").add(lit(1.0)).sort(true, true);
    for join_type in [
        datafusion_expr::JoinType::LeftSemi,
        datafusion_expr::JoinType::LeftAnti,
    ] {
        let sorted = volatile_projection("u")?.sort(vec![key()])?.build()?;
        let filtered = table_scan(Some("u"), &schema, Some(vec![0]))?
            .project(vec![col("u.a").alias("a"), random().alias("r")])?
            .sort(vec![key()])?
            .filter(col("a").gt(lit(0)))?
            .build()?;
        let folded = volatile_projection("u")?
            .sort(vec![key()])?
            .project(vec![col("u.a"), col("r")])?
            .build()?;
        for build in [sorted, filtered, folded] {
            let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
                .join_on(build, join_type, vec![col("t.a").eq(col("u.a"))])?
                .build()?;
            assert_volatile_exists_build_refused(&plan, &DefaultDialect {});
        }
    }
    Ok(())
}

#[test]
fn test_unfolded_exists_build_with_volatile_projection_is_refused() -> Result<()> {
    let schema = int32_schema(&["a"]);
    for join_type in [
        datafusion_expr::JoinType::LeftSemi,
        datafusion_expr::JoinType::LeftAnti,
    ] {
        let build = table_scan(Some("u"), &schema, Some(vec![0]))?
            .project(vec![col("u.a").alias("k"), random().alias("r")])?
            .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
            .project(vec![col("k"), col("k").add(lit(1)).alias("b")])?
            .build()?;
        let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
            .join_on(build, join_type, vec![col("t.a").eq(col("k"))])?
            .build()?;
        for dialect in [
            &DefaultDialect {} as &dyn UnparserDialect,
            &SqliteDialect {},
            &UnparserMySqlDialect {},
            &UnparserPostgreSqlDialect {},
        ] {
            assert_volatile_exists_build_refused(&plan, dialect);
        }
    }
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_in_an_explicit_exists_subquery() -> Result<()>
{
    // An `EXISTS` written in a predicate, not one built for a semi or anti join:
    // its subquery is rendered through the expression path, and its SELECT is
    // marked as an EXISTS body all the same. Unbounded, the sort's order reaches
    // nothing and is left out on every dialect. Under a fetch the order picks the
    // row, and the key is scoped, or refused where the dialect cannot take the
    // scope, as before.
    let schema = int32_schema(&["a"]);
    let plan = |fetch: Option<usize>, negated: bool| -> Result<LogicalPlan> {
        let body = Arc::new(
            table_scan(Some("u"), &schema, None)?
                .filter(col("u.a").eq(out_ref_col(DataType::Int32, "t.a")))?
                .project(vec![col("u.a"), random().alias("r")])?
                .sort_with_limit(vec![(col("r") + lit(1.0)).sort(true, true)], fetch)?
                .build()?,
        );
        let predicate = if negated {
            datafusion_expr::not_exists(body)
        } else {
            exists(body)
        };
        table_scan(Some("t"), &schema, None)?
            .filter(predicate)?
            .build()
    };
    let dialects: [(&dyn UnparserDialect, &str); 4] = [
        (
            &DefaultDialect {},
            "SELECT * FROM t WHERE EXISTS_OR_NOT (SELECT u.a, random() AS r FROM u WHERE (u.a = t.a))",
        ),
        (
            &SqliteDialect {},
            "SELECT * FROM `t` WHERE EXISTS_OR_NOT (SELECT `u`.`a`, random() AS `r` FROM `u` WHERE (`u`.`a` = `t`.`a`))",
        ),
        (
            &UnparserMySqlDialect {},
            "SELECT * FROM `t` WHERE EXISTS_OR_NOT (SELECT `u`.`a`, rand() AS `r` FROM `u` WHERE (`u`.`a` = `t`.`a`))",
        ),
        (
            &UnparserPostgreSqlDialect {},
            r#"SELECT * FROM "t" WHERE EXISTS_OR_NOT (SELECT "u"."a", random() AS "r" FROM "u" WHERE ("u"."a" = "t"."a"))"#,
        ),
    ];
    for (negated, exists) in [(false, "EXISTS"), (true, "NOT EXISTS")] {
        let unbounded = plan(None, negated)?;
        for (dialect, expected) in dialects {
            assert_eq!(
                Unparser::new(dialect).plan_to_sql(&unbounded)?.to_string(),
                expected.replace("EXISTS_OR_NOT", exists),
            );
        }

        let bounded = plan(Some(1), negated)?;
        assert_eq!(
            plan_to_sql(&bounded)?.to_string(),
            format!(
                "SELECT * FROM t WHERE {exists} (SELECT a, r FROM (SELECT u.a, random() AS r FROM u WHERE (u.a = t.a)) AS u ORDER BY (r + 1.0) ASC NULLS FIRST LIMIT 1)"
            )
        );
        assert_eq!(
            Unparser::new(&SqliteDialect {})
                .plan_to_sql(&bounded)
                .expect_err("SQLite cannot take the scope")
                .to_string(),
            VOLATILE_SORT_SCOPE_REFUSAL
        );
    }
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_in_a_join_input_is_left_out() -> Result<()> {
    // A join leaves its output order unspecified, so the order of one of its inputs
    // reaches nothing: not the rows, not their order, and not which rows a LIMIT
    // above the join keeps. The sort is left out. Written onto the SELECT the join
    // shares, its ORDER BY would replace the one a sort above the join set, and the
    // LIMIT there would keep rows by a second draw instead of by `t.a`.
    let schema = int32_schema(&["a"]);
    let sorted = || -> Result<LogicalPlan> {
        volatile_projection("u")?
            .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
            .build()
    };
    let on = || vec![col("t.a").eq(col("u.a"))];

    let right = table_scan(Some("t"), &schema, Some(vec![0]))?
        .join_on(sorted()?, datafusion_expr::JoinType::Inner, on())?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&right)?,
        @r#"SELECT t.a, u.a, random() AS r FROM t INNER JOIN u ON (t.a = u.a)"#
    );

    let left = LogicalPlanBuilder::from(sorted()?)
        .join_on(
            table_scan(Some("t"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            on(),
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&left)?,
        @r#"SELECT u.a, random() AS r, t.a FROM u INNER JOIN t ON (t.a = u.a)"#
    );

    let limited = table_scan(Some("t"), &schema, Some(vec![0]))?
        .join_on(sorted()?, datafusion_expr::JoinType::Inner, on())?
        .limit(0, Some(3))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&limited)?,
        @r#"SELECT t.a, u.a, random() AS r FROM t INNER JOIN u ON (t.a = u.a) LIMIT 3"#
    );

    let sorted_above = table_scan(Some("t"), &schema, Some(vec![0]))?
        .join_on(sorted()?, datafusion_expr::JoinType::Inner, on())?
        .sort_with_limit(vec![col("t.a").sort(true, true)], Some(3))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&sorted_above)?,
        @r#"SELECT t.a, u.a, random() AS r FROM t INNER JOIN u ON (t.a = u.a) ORDER BY t.a ASC NULLS FIRST LIMIT 3"#
    );

    // The probe side of a semi join is read the same way.
    let probe_sorted = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a"), random().alias("r")])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .build()?;
    let semi = LogicalPlanBuilder::from(probe_sorted)
        .join_on(
            table_scan(Some("u"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::LeftSemi,
            on(),
        )?
        .sort_with_limit(vec![col("t.a").sort(true, true)], Some(3))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&semi)?,
        @r#"SELECT t.a, random() AS r FROM t WHERE EXISTS (SELECT 1 FROM u WHERE (t.a = u.a)) ORDER BY t.a ASC NULLS FIRST LIMIT 3"#
    );
    Ok(())
}

#[test]
fn test_volatile_sort_scope_is_allowed_for_projection_and_refused_for_exists_build()
-> Result<()> {
    // A volatile EXISTS build requires materialization independent of probe rows.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .limit(0, Some(1))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST LIMIT 1"
    );

    let build = volatile_projection("u")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .limit(0, Some(1))?
        .sort(vec![col("u.a").sort(true, true)])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .build()?;
    assert_volatile_exists_build_refused(&plan, &DefaultDialect {});
    Ok(())
}

#[test]
fn test_fetched_sort_key_reading_a_volatile_output_in_a_join_input_is_refused()
-> Result<()> {
    // A fetch makes the input's order decide which of its rows the join reads, but
    // a derived table in the SELECT the join shares would hide the relation its ON
    // clause names, so the scope cannot be built there and the shape is refused.
    let schema = int32_schema(&["a"]);
    let right = volatile_projection("u")?
        .sort_with_limit(vec![col("r").add(lit(1.0)).sort(true, true)], Some(2))?
        .build()?;
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .join_on(
            right,
            datafusion_expr::JoinType::Inner,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .build()?;

    let err = plan_to_sql(&plan)
        .expect_err("a fetched sort scope in a join input must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a row limit on a join input that is not a single table scan is not supported without a projection above the join"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_under_a_bounded_exists_build_side_is_refused()
-> Result<()> {
    // A volatile EXISTS build requires materialization independent of probe rows.
    let schema = int32_schema(&["a"]);
    let build = table_scan(Some("u"), &schema, Some(vec![0]))?
        .project(vec![col("u.a"), random().alias("r")])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .limit(0, Some(2))?
        .build()?;
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .build()?;

    assert_volatile_exists_build_refused(&plan, &DefaultDialect {});
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_under_a_fetched_sort_exists_build_side_is_refused()
-> Result<()> {
    // A volatile EXISTS build requires materialization independent of probe rows.
    let schema = int32_schema(&["a"]);
    for join_type in [
        datafusion_expr::JoinType::LeftSemi,
        datafusion_expr::JoinType::LeftAnti,
    ] {
        let build = volatile_projection("u")?
            .sort_with_limit(vec![col("r").add(lit(1.0)).sort(true, true)], Some(2))?
            .build()?;
        let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
            .join_on(build, join_type, vec![col("t.a").eq(col("u.a"))])?
            .build()?;

        assert_volatile_exists_build_refused(&plan, &DefaultDialect {});
    }
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_below_a_fetched_sort_exists_build_side_is_refused()
-> Result<()> {
    // A volatile EXISTS build requires materialization independent of probe rows.
    let schema = int32_schema(&["a"]);
    let build = volatile_projection("u")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .sort_with_limit(vec![col("a").sort(true, true)], Some(2))?
        .build()?;
    let plan = table_scan(Some("t"), &schema, Some(vec![0]))?
        .join_on(
            build,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .build()?;

    assert_volatile_exists_build_refused(&plan, &DefaultDialect {});
    Ok(())
}

#[test]
fn test_struct_field_filter_above_a_sort_keyed_on_the_volatile_output_reads_the_scope()
-> Result<()> {
    // The WHERE above the sort reads a field of a struct column, `t.payload.x`: the
    // relation is the leading part only, and re-pointing it onto the derived table
    // keeps the column and its field path.
    use datafusion_functions::core::expr_ext::FieldAccessor;
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new(
            "payload",
            DataType::Struct(vec![Field::new("x", DataType::Int32, false)].into()),
            false,
        ),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.a"), col("t.payload"), random().alias("r")])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("t.payload").field("x").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, payload, r FROM (SELECT t.a, t.payload, random() AS r FROM t) AS t WHERE (payload.x > 1) ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_filter_re_pointed_onto_a_sort_scope_is_a_plain_identifier() -> Result<()> {
    // The re-pointed reference is the node a one-part name is planned as, not a
    // compound identifier of one part, which prints the same and plans differently.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("t.a").gt(lit(1)))?
        .build()?;

    let ast = format!("{:?}", plan_to_sql(&plan)?);
    assert!(
        ast.contains(r#"Identifier(Ident { value: "a""#),
        "the re-pointed `a` must be an Identifier: {ast}"
    );
    assert!(
        !ast.contains(r#"CompoundIdentifier([Ident { value: "a""#),
        "the re-pointed `a` must not be a one-part CompoundIdentifier: {ast}"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_named_by_a_declared_schema_is_scoped()
-> Result<()> {
    // A projection built with a declared schema names its output `x` while the
    // expression is a bare `random()`. The key's `x` is resolved through that
    // schema, as the inliner resolves it, so it is recognised as a second draw and
    // scoped, and the derived table aliases the expression to the declared name the
    // SELECT above reads.
    let scan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?.build()?;
    let declared = DFSchema::from_unqualified_fields(
        vec![Field::new("x", DataType::Float64, false)].into(),
        std::collections::HashMap::new(),
    )?;
    let projection = Projection::try_new_with_schema(
        vec![random()],
        Arc::new(scan),
        Arc::new(declared),
    )?;
    let plan = LogicalPlanBuilder::from(LogicalPlan::Projection(projection))
        .sort(vec![col("x").add(lit(1.0)).sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT x FROM (SELECT random() AS x FROM t) ORDER BY (x + 1.0) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_sort_fold_that_reorders_its_list_keeps_a_key_on_its_own_output() -> Result<()> {
    // `Projection[c, a] → Sort[(a + 1)] → Projection[t.a AS a, (t.b * 2) AS c]`: the
    // fold gives the projection below the sort the outer list's expressions, in the
    // outer list's order and with the inner field of each, so the key's `a` resolves
    // to the output that is `a`, not to the expression at `a`'s index in the inner list:
    // `ORDER BY ((t.b * 2) + 1)` would order the rows by another column. With and
    // without a volatile output beside it.
    let schema = int32_schema(&["a", "b"]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![
            col("t.a").alias("a"),
            (col("t.b") * lit(2)).alias("c"),
        ])?
        .sort(vec![col("a").add(lit(1)).sort(true, true)])?
        .project(vec![col("c"), col("a")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT (t.b * 2) AS c, t.a AS a FROM t ORDER BY (a + 1) ASC NULLS FIRST"#
    );

    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.a").alias("a"), random().alias("r")])?
        .sort(vec![col("a").add(lit(1)).sort(true, true)])?
        .project(vec![col("r"), col("a")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT random() AS r, t.a AS a FROM t ORDER BY (a + 1) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_sort_fold_keeps_the_names_a_declared_schema_gives() -> Result<()> {
    // `Projection[x] → Sort → Projection{[expr], declared schema [x]}`: the fold
    // keeps the inner field of each output it lists, so the output keeps the name
    // `x` the sort key reads. Renamed after its expression, `x` would bind to the
    // table's own column `x` instead, and the rows would be ordered by another
    // column.
    let declared = |data_type| {
        DFSchema::from_unqualified_fields(
            vec![Field::new("x", data_type, false)].into(),
            std::collections::HashMap::new(),
        )
    };
    let scan = || table_scan(Some("t"), &int32_schema(&["a", "x"]), None)?.build();

    let inner = Projection::try_new_with_schema(
        vec![col("t.a") + lit(1)],
        Arc::new(scan()?),
        Arc::new(declared(DataType::Int32)?),
    )?;
    let plan = LogicalPlanBuilder::from(LogicalPlan::Projection(inner))
        .sort(vec![col("x").sort(false, true)])?
        .project(vec![col("x")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT (t.a + 1) FROM t ORDER BY (t.a + 1) DESC NULLS FIRST"#
    );

    // A volatile output under that name is recognised through it and scoped.
    let inner = Projection::try_new_with_schema(
        vec![random()],
        Arc::new(scan()?),
        Arc::new(declared(DataType::Float64)?),
    )?;
    let plan = LogicalPlanBuilder::from(LogicalPlan::Projection(inner))
        .sort(vec![col("x").add(lit(1.0)).sort(true, true)])?
        .project(vec![col("x")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT x FROM (SELECT random() AS x FROM t) ORDER BY (x + 1.0) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_sort_fold_under_a_renaming_list_keeps_the_name_the_key_reads() -> Result<()> {
    // `Projection{[u.a, r], declared [u.a, z]} → Sort[(r + 1.0)] → Projection[u.a,
    // random() AS r]`: the outer list renames `r` through its schema. The fold keeps
    // the inner field the key reads by, `r`, so the volatile output is recognised,
    // scoped, and refused where a derived table does not fix it.
    let sorted = volatile_projection("u")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .build()?;
    let renamed = DFSchema::new_with_metadata(
        vec![
            (
                Some(TableReference::bare("u")),
                Arc::new(Field::new("a", DataType::Int32, false)),
            ),
            (None, Arc::new(Field::new("z", DataType::Float64, false))),
        ],
        std::collections::HashMap::new(),
    )?;
    let plan = LogicalPlan::Projection(Projection::try_new_with_schema(
        vec![col("u.a"), col("r")],
        Arc::new(sorted),
        Arc::new(renamed),
    )?);

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT u.a, random() AS r FROM u) AS u ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    let err = Unparser::new(&SqliteDialect {})
        .plan_to_sql(&plan)
        .expect_err("the SQLite dialect must refuse the scope");
    assert_eq!(err.to_string(), VOLATILE_SORT_SCOPE_REFUSAL);
    Ok(())
}

#[test]
fn test_sort_fold_matches_each_listed_expression_to_its_own_output() -> Result<()> {
    // The fold matches the outer list's expressions to the inner outputs by the
    // spelling it compares them by, so an unaliased expression output keeps its own
    // field when the outer list renames it through a declared schema, and the key
    // naming that field resolves to the expression and inlines it. An output the
    // outer list repeats keeps the fold, under the outer field the second time.
    let t = || table_scan(Some("t"), &int32_schema(&["a", "b"]), None);

    let inner = t()?
        .project(vec![col("t.b") * lit(2), col("t.a"), col("t.b")])?
        .build()?;
    let key = Expr::Column(Column::new_unqualified("t.b * Int32(2)")).add(lit(1));
    let sorted = LogicalPlanBuilder::from(inner)
        .sort(vec![key.sort(true, true)])?
        .build()?;
    let renamed = DFSchema::new_with_metadata(
        vec![
            (None, Arc::new(Field::new("dbl", DataType::Int32, false))),
            (
                Some(TableReference::bare("t")),
                Arc::new(Field::new("a", DataType::Int32, false)),
            ),
            (
                Some(TableReference::bare("t")),
                Arc::new(Field::new("b", DataType::Int32, false)),
            ),
        ],
        std::collections::HashMap::new(),
    )?;
    let plan = LogicalPlan::Projection(Projection::try_new_with_schema(
        vec![col("t.b") * lit(2), col("t.a"), col("t.b")],
        Arc::new(sorted),
        Arc::new(renamed),
    )?);
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT (t.b * 2), t.a, t.b FROM t ORDER BY ((t.b * 2) + 1) ASC NULLS FIRST"#
    );

    let sorted = t()?
        .project(vec![col("t.a"), col("t.b")])?
        .sort(vec![col("t.b").sort(true, true)])?
        .build()?;
    let repeated = DFSchema::new_with_metadata(
        vec![
            (None, Arc::new(Field::new("a1", DataType::Int32, false))),
            (None, Arc::new(Field::new("a2", DataType::Int32, false))),
        ],
        std::collections::HashMap::new(),
    )?;
    let plan = LogicalPlan::Projection(Projection::try_new_with_schema(
        vec![col("t.a"), col("t.a")],
        Arc::new(sorted),
        Arc::new(repeated),
    )?);
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.a, t.a FROM t ORDER BY t.b ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_beside_a_wildcard_is_refused() -> Result<()> {
    // A projection built with a declared schema can hold a wildcard, which stands
    // for any number of the input's columns, so its expressions do not line up with
    // its fields by position, and neither the scope nor the inliner can tell which
    // expression the key's `r` names. Beside an output that cannot be repeated the
    // shape is refused, before the wildcard or after it. A bare key naming the alias
    // is emitted as that name and never inlined, so it keeps the plain form.
    let scan = || table_scan(Some("t"), &int32_schema(&["a", "b"]), None);
    for wildcard_first in [true, false] {
        #[expect(deprecated)]
        let wildcard = Expr::Wildcard {
            qualifier: None,
            options: Box::default(),
        };
        let (exprs, listed) = if wildcard_first {
            (
                vec![wildcard, random().alias("r")],
                vec![col("t.a"), col("t.b"), random().alias("r")],
            )
        } else {
            (
                vec![random().alias("r"), wildcard],
                vec![random().alias("r"), col("t.a"), col("t.b")],
            )
        };
        let declared = scan()?.project(listed)?.build()?;
        let projection = Projection::try_new_with_schema(
            exprs,
            Arc::new(scan()?.build()?),
            Arc::clone(declared.schema()),
        )?;
        let plan = LogicalPlanBuilder::from(LogicalPlan::Projection(projection))
            .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
            .build()?;

        let err = plan_to_sql(&plan)
            .expect_err("a wildcard beside the volatile output must be refused");
        assert_eq!(
            err.to_string(),
            "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the projection also holds a wildcard",
            "wildcard_first={wildcard_first}"
        );

        let LogicalPlan::Sort(sort) = plan else {
            unreachable!("the plan was built with a sort on top");
        };
        let bare = LogicalPlan::Sort(datafusion_expr::Sort {
            expr: vec![col("r").sort(true, true)],
            input: sort.input,
            fetch: None,
        });
        let select = if wildcard_first {
            "*, random() AS r"
        } else {
            "random() AS r, *"
        };
        assert_eq!(
            plan_to_sql(&bare)?.to_string(),
            format!("SELECT {select} FROM t ORDER BY r ASC NULLS FIRST"),
            "wildcard_first={wildcard_first}"
        );
    }
    Ok(())
}

#[test]
fn test_bare_sort_key_naming_a_declared_output_its_alias_does_not_name_is_scoped()
-> Result<()> {
    // A declared schema can name an output `x` while its expression keeps an alias
    // of its own, `random() AS z`. The bare key `x` is not emitted as an output's
    // name, since the SELECT list shows `z`, so `ORDER BY x` would bind the table's
    // own column `x`. It is scoped instead, and the derived table names the output
    // `x`.
    let scan = table_scan(Some("t"), &int32_schema(&["a", "x"]), None)?.build()?;
    let declared = DFSchema::from_unqualified_fields(
        vec![Field::new("x", DataType::Float64, false)].into(),
        std::collections::HashMap::new(),
    )?;
    let projection = Projection::try_new_with_schema(
        vec![random().alias("z")],
        Arc::new(scan),
        Arc::new(declared),
    )?;
    let plan = LogicalPlanBuilder::from(LogicalPlan::Projection(projection))
        .sort(vec![col("x").sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT x FROM (SELECT random() AS x FROM t) ORDER BY x ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_bare_sort_key_naming_a_listed_alias_beside_a_wildcard_keeps_the_plain_form()
-> Result<()> {
    // Beside a wildcard the projection's expressions do not line up with its fields
    // by position: the key `s` is the third field, where the third expression is
    // `random() AS r`. The key names the listed alias `s`, so it is emitted as that
    // name, with or without a fetch, and the plan is unparsed in the plain form.
    let scan = || table_scan(Some("t"), &int32_schema(&["a", "b"]), None);
    let declared = scan()?
        .project(vec![
            col("t.a"),
            col("t.b"),
            (col("t.a") + lit(1)).alias("s"),
            random().alias("r"),
        ])?
        .build()?;
    #[expect(deprecated)]
    let wildcard = Expr::Wildcard {
        qualifier: None,
        options: Box::default(),
    };
    let projection = Projection::try_new_with_schema(
        vec![
            wildcard,
            (col("t.a") + lit(1)).alias("s"),
            random().alias("r"),
        ],
        Arc::new(scan()?.build()?),
        Arc::clone(declared.schema()),
    )?;
    for fetch in [None, Some(3)] {
        let plan = LogicalPlan::Sort(datafusion_expr::Sort {
            expr: vec![col("s").sort(true, true)],
            input: Arc::new(LogicalPlan::Projection(projection.clone())),
            fetch,
        });
        let limit = fetch.map_or_else(String::new, |n| format!(" LIMIT {n}"));
        assert_eq!(
            plan_to_sql(&plan)?.to_string(),
            format!(
                "SELECT *, (t.a + 1) AS s, random() AS r FROM t ORDER BY s ASC NULLS FIRST{limit}"
            ),
            "fetch={fetch:?}"
        );
    }
    Ok(())
}

#[test]
fn test_sort_key_naming_a_declared_output_above_a_lowered_filter_reads_the_scope()
-> Result<()> {
    // The filter above the sort is lowered beneath it, and the key alone puts the
    // projection in a scope built around the filter. The derived table names the
    // output `x`, the name its declared schema gives `random() AS z`, which the
    // `ORDER BY` above reads.
    let scan = table_scan(Some("t"), &int32_schema(&["a", "x"]), None)?.build()?;
    let declared = DFSchema::from_unqualified_fields(
        vec![
            Field::new("x", DataType::Float64, false),
            Field::new("y", DataType::Int32, false),
        ]
        .into(),
        std::collections::HashMap::new(),
    )?;
    let projection = Projection::try_new_with_schema(
        vec![random().alias("z"), (col("t.a") + lit(1)).alias("y")],
        Arc::new(scan),
        Arc::new(declared),
    )?;
    let plan = LogicalPlanBuilder::from(LogicalPlan::Projection(projection))
        .sort(vec![col("x").sort(true, true)])?
        .filter(col("y").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT x, y FROM (SELECT random() AS x, (t.a + 1) AS y FROM t) WHERE (y > 1) ORDER BY x ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_filter_reading_a_declared_output_its_alias_does_not_name_reads_the_scope()
-> Result<()> {
    // The derived table a filter scope builds names each output as the projection's
    // schema does, so a declared name the alias does not carry is the one the
    // `WHERE` above reads.
    let scan = table_scan(Some("t"), &int32_schema(&["a", "x"]), None)?.build()?;
    let declared = DFSchema::from_unqualified_fields(
        vec![Field::new("x", DataType::Float64, false)].into(),
        std::collections::HashMap::new(),
    )?;
    let projection = Projection::try_new_with_schema(
        vec![random().alias("z")],
        Arc::new(scan),
        Arc::new(declared),
    )?;
    let plan = LogicalPlanBuilder::from(LogicalPlan::Projection(projection))
        .filter(col("x").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT x FROM (SELECT random() AS x FROM t) WHERE (x > 0.5)"#
    );
    Ok(())
}

#[test]
fn test_scope_names_a_declared_column_output_as_declared() -> Result<()> {
    // A declared schema can rename a column output too: `t.a` declared as `b`. The
    // scope a filter builds, alone or around a sort key lowered beneath it, shows
    // the column as `b`, the name the `SELECT` above reads.
    let scan = table_scan(Some("t"), &int32_schema(&["a", "c"]), None)?.build()?;
    let declared = DFSchema::from_unqualified_fields(
        vec![
            Field::new("r", DataType::Float64, false),
            Field::new("b", DataType::Int32, false),
        ]
        .into(),
        std::collections::HashMap::new(),
    )?;
    let projection = LogicalPlan::Projection(Projection::try_new_with_schema(
        vec![random().alias("r"), col("t.a")],
        Arc::new(scan),
        Arc::new(declared),
    )?);

    let filtered = LogicalPlanBuilder::from(projection.clone())
        .filter(col("r").gt(lit(0.5)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&filtered)?,
        @r#"SELECT r, b FROM (SELECT random() AS r, t.a AS b FROM t) WHERE (r > 0.5)"#
    );

    let sorted = LogicalPlanBuilder::from(projection)
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("b").gt(lit(0)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&sorted)?,
        @r#"SELECT r, b FROM (SELECT random() AS r, t.a AS b FROM t) WHERE (b > 0) ORDER BY (r + 1.0) ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_filter_scope_names_a_declared_output_through_a_distinct_or_an_alias() -> Result<()>
{
    // The filter scope reaches its projection through a `DISTINCT` or a
    // `SubqueryAlias`, and shows each output there under its declared name too.
    let scan = || table_scan(Some("t"), &int32_schema(&["a", "x"]), None);
    let declared = || {
        DFSchema::from_unqualified_fields(
            vec![Field::new("x", DataType::Float64, false)].into(),
            std::collections::HashMap::new(),
        )
    };
    let projection = |expr: Expr| -> Result<LogicalPlan> {
        Ok(LogicalPlan::Projection(Projection::try_new_with_schema(
            vec![expr],
            Arc::new(scan()?.build()?),
            Arc::new(declared()?),
        )?))
    };

    let distinct = LogicalPlanBuilder::from(projection(random().alias("z"))?)
        .distinct()?
        .filter(col("x").gt(lit(0.5)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&distinct)?,
        @r#"SELECT x FROM (SELECT DISTINCT random() AS x FROM t) WHERE (x > 0.5)"#
    );

    let aliased = LogicalPlanBuilder::from(projection(random().alias("z"))?)
        .alias("sq")?
        .filter(col("sq.x").gt(lit(0.5)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&aliased)?,
        @r#"SELECT x FROM (SELECT random() AS x FROM t) AS sq WHERE (x > 0.5)"#
    );

    let repeatable = LogicalPlanBuilder::from(projection(
        cast(col("t.a"), DataType::Float64).alias("z"),
    )?)
    .alias("sq")?
    .filter(col("sq.x").gt(lit(0.5)))?
    .build()?;
    assert_snapshot!(
        plan_to_sql(&repeatable)?,
        @r#"SELECT x FROM (SELECT CAST(t.a AS DOUBLE) AS x FROM t) AS sq WHERE (x > 0.5)"#
    );
    Ok(())
}

#[test]
fn test_scope_over_two_declared_outputs_of_one_name_is_refused() -> Result<()> {
    // Two declared outputs of one name cannot be told apart once the scope's
    // references are unqualified, so either scope refuses the projection before
    // renaming its outputs, rather than failing to build the renamed one.
    let scan = table_scan(Some("t"), &int32_schema(&["a"]), None)?.build()?;
    let declared = DFSchema::new_with_metadata(
        vec![
            (
                Some(TableReference::bare("q1")),
                Arc::new(Field::new("x", DataType::Float64, false)),
            ),
            (
                Some(TableReference::bare("q2")),
                Arc::new(Field::new("x", DataType::Int32, false)),
            ),
        ],
        std::collections::HashMap::new(),
    )?;
    let projection = LogicalPlan::Projection(Projection::try_new_with_schema(
        vec![random().alias("z"), col("t.a")],
        Arc::new(scan),
        Arc::new(declared),
    )?);

    let filtered = LogicalPlanBuilder::from(projection.clone())
        .filter(col("q1.x").gt(lit(0.5)))?
        .build()?;
    let err = plan_to_sql(&filtered).expect_err("the filter scope must refuse");
    assert_eq!(
        err.to_string(),
        "This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the projection has two outputs named x"
    );

    let sorted = LogicalPlanBuilder::from(projection)
        .sort(vec![col("q1.x").add(lit(1.0)).sort(true, true)])?
        .build()?;
    let err = plan_to_sql(&sorted).expect_err("the sort scope must refuse");
    assert_eq!(
        err.to_string(),
        "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the projection has two outputs named x"
    );
    Ok(())
}

#[test]
fn test_derived_aggregate_keeps_a_sibling_relation_whose_name_extends_an_enclosed_one()
-> Result<()> {
    // A derived aggregate over `t` re-points the clauses its SELECT already carries.
    // With fully qualified columns the GROUP BY of the aggregate above the join reads
    // `t.s.a`: column `a` of the relation `t.s` the join reads beside the derived
    // table. On names alone that is also a field path through a column `s` of the
    // enclosed `t`, which `t` does or does not have here, so beside the join's other
    // input only the full qualifier is matched, and the reference keeps it.
    let ts = || TableReference::partial("t", "s");
    for grouped_s in [false, true] {
        let (columns, groups): (&[&str], _) = if grouped_s {
            (&["a", "s", "b"], vec![col("t.a"), col("t.s")])
        } else {
            (&["a", "b"], vec![col("t.a")])
        };
        let inner = table_scan(Some("t"), &int32_schema(columns), None)?
            .aggregate(
                groups,
                vec![datafusion_functions_aggregate::count::count(col("t.b")).alias("n")],
            )?
            .build()?;
        let plan = LogicalPlanBuilder::from(inner)
            .join(
                table_scan(Some(ts()), &int32_schema(&["a", "c"]), None)?.build()?,
                datafusion_common::JoinType::Inner,
                (
                    vec![Column::from_qualified_name("t.a")],
                    vec![Column::new(Some(ts()), "a")],
                ),
                None,
            )?
            .aggregate(
                vec![Expr::Column(Column::new(Some(ts()), "a"))],
                vec![datafusion_functions_aggregate::count::count(lit(1)).alias("m")],
            )?
            .build()?;

        let dialect = CustomDialectBuilder::default()
            .with_full_qualified_col(true)
            .build();
        let sql = Unparser::new(&dialect).plan_to_sql(&plan)?.to_string();
        assert!(
            sql.starts_with("SELECT t.s.a, count(1) AS m FROM "),
            "grouped_s={grouped_s}: {sql}"
        );
        assert!(
            sql.ends_with(" GROUP BY t.s.a"),
            "grouped_s={grouped_s}: {sql}"
        );
        assert!(
            !sql.contains("derived_aggregate_1.s"),
            "grouped_s={grouped_s}: {sql}"
        );
    }
    Ok(())
}

#[test]
fn test_scope_refuses_an_outer_reference_its_alias_would_capture() -> Result<()> {
    // Inside a correlated scalar subquery the scope's derived table takes the alias
    // `derived_projection` on a dialect that names every derived table, and the
    // outer reference `derived_projection.r`, to the enclosing query's relation of
    // that name, would bind to it: `r * r`. That scope is refused, for a sort key
    // and for a filter, while a dialect that leaves the table unnamed keeps it:
    // the default dialect names a derived table only when a relation's name
    // qualifies its outputs, so it keeps the first two, and refuses the third,
    // whose outputs `t` qualifies.
    let outer_r = || out_ref_col(DataType::Float64, "derived_projection.r");
    let pick = |inner: LogicalPlan| -> Result<LogicalPlan> {
        table_scan(
            Some("derived_projection"),
            &Schema::new(vec![Field::new("r", DataType::Float64, false)]),
            None,
        )?
        .project(vec![
            col("derived_projection.r"),
            Expr::ScalarSubquery(datafusion_expr::Subquery {
                subquery: Arc::new(inner),
                outer_ref_columns: vec![outer_r()],
                spans: datafusion_common::Spans::new(),
            })
            .alias("pick"),
        ])?
        .build()
    };
    let draws = || {
        table_scan(Some("t"), &int32_schema(&["a"]), None)?
            .project(vec![random().alias("r")])
    };

    let sorted = pick(
        draws()?
            .sort_with_limit(vec![(col("r") * outer_r()).sort(false, false)], Some(1))?
            .project(vec![col("r")])?
            .build()?,
    )?;
    let filtered = pick(
        draws()?
            .filter(col("r").gt(outer_r()))?
            .limit(0, Some(1))?
            .build()?,
    )?;

    let postgres = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_eq!(
        postgres
            .plan_to_sql(&sorted)
            .expect_err("the sort scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the outer reference derived_projection.r carries a name the unparser gives a derived table"
    );
    assert_eq!(
        postgres
            .plan_to_sql(&filtered)
            .expect_err("the filter scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the outer reference derived_projection.r carries a name the unparser gives a derived table"
    );

    assert_snapshot!(
        plan_to_sql(&sorted)?,
        @r#"SELECT derived_projection.r, (SELECT r FROM (SELECT random() AS r FROM t) ORDER BY (r * derived_projection.r) DESC NULLS LAST LIMIT 1) AS pick FROM derived_projection"#
    );
    assert_snapshot!(
        plan_to_sql(&filtered)?,
        @r#"SELECT derived_projection.r, (SELECT r FROM (SELECT random() AS r FROM t) WHERE (r > derived_projection.r) LIMIT 1) AS pick FROM derived_projection"#
    );

    // The same reference in a clause above the scope, an ORDER BY the filter scope
    // re-points, is refused the same way.
    let reordered = pick(
        table_scan(Some("t"), &int32_schema(&["a"]), None)?
            .project(vec![random().alias("r"), col("t.a")])?
            .filter(col("r").gt(lit(0.5)))?
            .sort(vec![(col("a") * outer_r()).sort(false, false)])?
            .project(vec![col("r")])?
            .limit(0, Some(1))?
            .build()?,
    )?;
    assert_eq!(
        postgres
            .plan_to_sql(&reordered)
            .expect_err("the re-pointed ORDER BY must be refused")
            .to_string(),
        "This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the outer reference derived_projection.r carries a name the unparser gives a derived table"
    );
    assert_eq!(
        plan_to_sql(&reordered)
            .expect_err(
                "the re-pointed ORDER BY must be refused on the default dialect too"
            )
            .to_string(),
        "This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the outer reference derived_projection.r carries a name the unparser gives a derived table"
    );
    Ok(())
}

#[test]
fn test_scope_refuses_a_set_comparison_subquery() -> Result<()> {
    // A set comparison (`= ANY`) holds a subquery whose body may correlate against
    // the relation the scope would hide, here `t.b`, so a key or a predicate
    // holding one is refused like any other subquery.
    let any = || -> Result<Expr> {
        let body = table_scan(Some("v"), &int32_schema(&["a", "b"]), None)?
            .filter(col("v.b").eq(out_ref_col(DataType::Int32, "t.b")))?
            .project(vec![col("v.a")])?
            .build()?;
        Ok(Expr::SetComparison(
            datafusion_expr::expr::SetComparison::new(
                Box::new(col("t.a")),
                datafusion_expr::Subquery {
                    subquery: Arc::new(body),
                    outer_ref_columns: vec![out_ref_col(DataType::Int32, "t.b")],
                    spans: datafusion_common::Spans::new(),
                },
                datafusion_expr::Operator::Eq,
                datafusion_expr::expr::SetQuantifier::Any,
            ),
        ))
    };
    let projection = || {
        table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?.project(vec![
            col("t.a"),
            col("t.b"),
            random().alias("r"),
        ])
    };

    let sorted = projection()?
        .sort(vec![
            (col("r") + lit(1.0)).sort(true, true),
            any()?.sort(true, true),
        ])?
        .build()?;
    assert_eq!(
        plan_to_sql(&sorted)
            .expect_err("the sort scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the key holds a subquery"
    );

    let filtered = projection()?
        .filter(col("r").gt(lit(0.5)).and(any()?))?
        .build()?;
    assert_eq!(
        plan_to_sql(&filtered)
            .expect_err("the filter scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the predicate holds a subquery"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_an_output_holding_a_set_comparison_is_scoped() -> Result<()> {
    // An output holding a set comparison (`< ANY`) holds a subquery, which a key
    // inlining it would evaluate again: here a second draw of `random()`. It is
    // scoped like an output holding any other subquery.
    let body = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .project(vec![random().alias("d")])?
        .build()?;
    let any = Expr::SetComparison(datafusion_expr::expr::SetComparison::new(
        Box::new(lit(0.5)),
        datafusion_expr::Subquery {
            subquery: Arc::new(body),
            outer_ref_columns: vec![],
            spans: datafusion_common::Spans::new(),
        },
        datafusion_expr::Operator::Lt,
        datafusion_expr::expr::SetQuantifier::Any,
    ));
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .project(vec![col("t.a"), any.alias("r")])?
        .sort(vec![datafusion_expr::not(col("r")).sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, 0.5 < ANY(SELECT random() AS d FROM v) AS r FROM t) AS t ORDER BY NOT (r) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_repointed_outer_reference_is_not_read_as_a_field_path_the_types_lack()
-> Result<()> {
    // With fully qualified columns the ORDER BY above a filter scope reads `t.s.a`:
    // column `a` of the enclosing query's relation `t.s`. The scope encloses a `t`
    // with a struct column `s`. Named `t`, the derived tables would let an engine
    // read `t.s.a` as field `a` of their column `s`: an error where the struct has
    // no field `a`, and the wrong value where it has one. The reference keeps its
    // qualifier and the derived tables take names the statement does not use.
    let ts = || TableReference::partial("t", "s");
    let outer_a = || out_ref_col(DataType::Int32, Column::new(Some(ts()), "a"));
    let dialect = CustomDialectBuilder::default()
        .with_full_qualified_col(true)
        .build();
    for field in ["q", "a"] {
        let struct_type =
            DataType::Struct(vec![Field::new(field, DataType::Int32, false)].into());
        let inner_t = Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("s", struct_type, false),
        ]);
        let inner = table_scan(Some("t"), &inner_t, None)?
            .project(vec![random().alias("r"), col("t.k"), col("t.s")])?
            .filter(col("r").gt(lit(0.5)))?
            .sort(vec![(col("k") * outer_a()).sort(false, false)])?
            .project(vec![col("r")])?
            .limit(0, Some(1))?
            .build()?;
        let plan = table_scan(Some(ts()), &int32_schema(&["a"]), None)?
            .project(vec![
                Expr::Column(Column::new(Some(ts()), "a")),
                Expr::ScalarSubquery(datafusion_expr::Subquery {
                    subquery: Arc::new(inner),
                    outer_ref_columns: vec![outer_a()],
                    spans: datafusion_common::Spans::new(),
                })
                .alias("pick"),
            ])?
            .build()?;
        let sql = Unparser::new(&dialect).plan_to_sql(&plan)?.to_string();
        if field == "q" {
            assert_eq!(
                sql,
                "SELECT t.s.a, (SELECT r FROM (SELECT r, k, s FROM (SELECT random() AS r, t.k, t.s FROM t) AS derived_projection WHERE (r > 0.5) ORDER BY (k * t.s.a) DESC NULLS LAST) AS derived_sort LIMIT 1) AS pick FROM t.s",
            );
        } else {
            // Where `s` has a field `a`, re-pointing the ORDER BY reads `t.s.a`
            // as that field path, as `requalify_column_onto_derived_table`
            // documents: the text reads either way. What this test holds is
            // only that neither derived table takes the name `t`.
            assert!(
                sql.contains(") AS derived_projection WHERE")
                    && sql.contains(") AS derived_sort LIMIT")
                    && !sql.contains(") AS t "),
                "struct field {field}: {sql}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_scope_refuses_an_unqualified_outer_reference_named_like_its_output() -> Result<()>
{
    // In a correlated subquery the key `r + x` reads `x` from the enclosing query:
    // a compound key does not see the SELECT list's alias `x`. The scope's derived
    // table exposes its own `x`, which the unqualified reference would bind to
    // instead, on any dialect, so the scope is refused.
    let outer_x = || out_ref_col(DataType::Int64, "x");
    let inner = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .project(vec![
            (col("u.a") + lit(1i64)).alias("x"),
            random().alias("r"),
        ])?
        .sort_with_limit(vec![(col("r") + outer_x()).sort(true, true)], Some(1))?
        .project(vec![col("r")])?
        .build()?;
    let plan = table_scan(Some("o"), &int32_schema(&["a"]), None)?
        .project(vec![(col("o.a") + lit(1i64)).alias("x")])?
        .project(vec![
            col("x"),
            Expr::ScalarSubquery(datafusion_expr::Subquery {
                subquery: Arc::new(inner),
                outer_ref_columns: vec![outer_x()],
                spans: datafusion_common::Spans::new(),
            })
            .alias("pick"),
        ])?
        .build()?;

    assert_eq!(
        plan_to_sql(&plan)
            .expect_err("the scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the outer reference x carries the name of an output the derived table exposes"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_holding_a_subquery_is_refused() -> Result<()> {
    // A subquery in the key may correlate against the relation the derived table
    // would hide, and its outer references cannot be told from ones that reach
    // further out, so the shape is refused rather than rebound blindly.
    let schema = int32_schema(&["a"]);
    let subquery = Arc::new(
        table_scan(Some("u"), &schema, Some(vec![0]))?
            .aggregate(Vec::<Expr>::new(), vec![count(col("u.a"))])?
            .build()?,
    );
    let plan = volatile_projection("t")?
        .sort(vec![
            col("r").add(scalar_subquery(subquery)).sort(true, true),
        ])?
        .build()?;

    let err = plan_to_sql(&plan).expect_err("a key holding a subquery must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the key holds a subquery"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_refuses_two_outputs_of_one_name() -> Result<()>
{
    // Two outputs that differ only by qualifier cannot be told apart once the
    // derived table has replaced the qualifiers.
    let schema = int32_schema(&["a"]);
    let plan = table_scan(Some("t1"), &schema, Some(vec![0]))?
        .join_on(
            table_scan(Some("t2"), &schema, Some(vec![0]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("t1.a").eq(col("t2.a"))],
        )?
        .project(vec![col("t1.a"), col("t2.a"), random().alias("r")])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .build()?;

    let err = plan_to_sql(&plan).expect_err("two outputs named a must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the projection has two outputs named a"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_is_refused_where_a_derived_table_does_not_fix_it()
-> Result<()> {
    // The same engines that evaluate a derived table's volatile output again for a
    // predicate do so for a key: every route to the sort's scope is refused there.
    for dialect in [
        &SqliteDialect {} as &dyn UnparserDialect,
        &UnparserMySqlDialect {},
    ] {
        let unparser = Unparser::new(dialect);

        let sort_arm = volatile_projection("t")?
            .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
            .build()?;
        let err = unparser
            .plan_to_sql(&sort_arm)
            .expect_err("a key that would build the scope must be refused");
        assert_eq!(err.to_string(), VOLATILE_SORT_SCOPE_REFUSAL);

        // The stack lowered beneath the sort folds the projection in on its own; the
        // key builds the scope around it, and is gated there too.
        let below_a_filter = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
            .project(vec![col("t.a").alias("a"), random().alias("r")])?
            .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
            .filter(col("a").gt(lit(0)))?
            .build()?;
        let err = unparser
            .plan_to_sql(&below_a_filter)
            .expect_err("a key below a lowered stack must be refused");
        assert_eq!(err.to_string(), VOLATILE_SORT_SCOPE_REFUSAL);
    }
    Ok(())
}

#[test]
fn test_having_below_a_sort_keyed_on_the_volatile_output_stays_inside_the_scope()
-> Result<()> {
    // `Sort → Projection → Filter → Aggregate`: the HAVING belongs to the aggregate
    // the derived table encloses, so it is emitted inside it, under the SELECT
    // that computes the aggregate, and the ORDER BY above reads `r` by name.
    let schema = int32_schema(&["a", "b"]);
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(vec![col("t.a")], vec![sum(col("t.b"))])?
        .filter(col("sum(t.b)").gt(lit(0)))?
        .project(vec![
            col("t.a"),
            col("sum(t.b)").alias("s"),
            random().alias("r"),
        ])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, s, r FROM (SELECT t.a, sum(t.b) AS s, random() AS r FROM t GROUP BY t.a HAVING (sum(t.b) > 0)) AS t ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_having_above_a_sort_keyed_on_the_volatile_output_is_refused() -> Result<()> {
    // `Filter → Sort → Projection → Aggregate`, the filter reading the aggregate:
    // it is emitted as a HAVING before the sort is reached, against the aggregate
    // the scope would enclose. A HAVING cannot be lifted over a derived table —
    // the aggregate it reads is nameable only in the SELECT computing it — and
    // re-pointing it would leave `HAVING (sum(b) > 0)` outside a derived table
    // that exposes no `b`. Refused rather than emitted unbindable.
    let schema = int32_schema(&["a", "b"]);
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(vec![col("t.a")], vec![sum(col("t.b"))])?
        .project(vec![col("t.a"), col("sum(t.b)"), random().alias("r")])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("sum(t.b)").gt(lit(0)))?
        .build()?;

    let err = plan_to_sql(&plan).expect_err("a HAVING above the scope must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when a HAVING or QUALIFY above it reads an aggregate or window the derived table would hide"
    );
    Ok(())
}

#[test]
fn test_qualify_above_a_sort_keyed_on_the_volatile_output_is_refused() -> Result<()> {
    // The window counterpart: a filter on a window output above the sort is
    // emitted as a QUALIFY, which reads the window the derived table would hide.
    let schema = int32_schema(&["a"]);
    let row_number = Expr::from(WindowFunction::new(
        WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        vec![],
    ));
    let plan = table_scan(Some("t"), &schema, None)?
        .window(vec![row_number.alias("rn")])?
        .project(vec![col("t.a"), col("rn"), random().alias("r")])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("rn").gt(lit(1)))?
        .build()?;

    let err = plan_to_sql(&plan).expect_err("a QUALIFY above the scope must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when a HAVING or QUALIFY above it reads an aggregate or window the derived table would hide"
    );
    Ok(())
}

#[test]
fn test_filter_above_a_subquery_alias_on_a_volatile_output_under_a_free_list_is_scoped()
-> Result<()> {
    // `Filter → SubqueryAlias → Projection` with no enclosing projection. The alias
    // arm would fold the projection into this SELECT and push `sq` onto the scan,
    // leaving `WHERE sq.r` to name a column no relation has. Taking the list here
    // makes the alias the derived table the reference needs.
    let plan = volatile_projection("t")?
        .alias("sq")?
        .filter(col("sq.r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT a, r FROM (SELECT sq.a, random() AS r FROM t AS sq) AS sq WHERE (r > 0.5)"#
    );
    Ok(())
}

#[test]
fn test_filter_above_a_subquery_alias_on_a_repeatable_output_under_a_free_list_is_scoped()
-> Result<()> {
    // The same fold loses a repeatable output's name just the same, and its
    // expression cannot be inlined either: the columns it names are the scan's,
    // which the alias rewrite is about to rename. The scope serves both.
    let plan = summed_projection()?
        .alias("sq")?
        .filter(col("sq.s").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT a, s FROM (SELECT sq.a, (sq.a + sq.b) AS s FROM t AS sq) AS sq WHERE (s > 1)"#
    );
    Ok(())
}

#[test]
fn test_filter_above_a_subquery_alias_on_a_renamed_column_under_a_free_list_is_scoped()
-> Result<()> {
    // A renamed column is computed for this purpose: the scan knows it by its old
    // name only.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("t.a").alias("x")])?
        .alias("sq")?
        .filter(col("sq.x").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT x FROM (SELECT sq.a AS x FROM t AS sq) AS sq WHERE (x > 1)"#
    );
    Ok(())
}

#[test]
fn test_filter_above_a_subquery_alias_on_a_bare_column_under_a_free_list_is_left_alone()
-> Result<()> {
    // A bare column survives the fold under its own name, so the alias pushdown is
    // left to run as before.
    let plan = volatile_projection("t")?
        .alias("sq")?
        .filter(col("sq.a").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT sq.a, random() AS r FROM (SELECT sq.a FROM t AS sq) AS sq WHERE (sq.a > 1)"#
    );
    Ok(())
}

#[test]
fn test_filter_below_a_sort_above_a_subquery_alias_on_a_volatile_output_is_scoped()
-> Result<()> {
    // Both repairs at once: the stack is lowered beneath the sort, then scoped
    // through the alias. The sort key keeps its `sq` qualifier, which now names the
    // derived table.
    let plan = volatile_projection("t")?
        .alias("sq")?
        .sort(vec![col("sq.a").sort(true, true)])?
        .filter(col("sq.r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT a, r FROM (SELECT sq.a, random() AS r FROM t AS sq) AS sq WHERE (r > 0.5) ORDER BY sq.a ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_filter_above_a_subquery_alias_inside_a_join_input_under_a_free_list_is_refused()
-> Result<()> {
    // A join at the root has no list of its own to take, so the alias would fold
    // onto the scan inside the join and `sq.r` would bind to nothing; refused.
    let right = volatile_projection("u")?
        .alias("sq")?
        .filter(col("sq.r").gt(lit(0.5)))?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .join(
            right,
            datafusion_expr::JoinType::Inner,
            (vec!["t.a"], vec!["sq.a"]),
            None,
        )?
        .build()?;

    let err = plan_to_sql(&plan)
        .expect_err("an aliased volatile output inside a bare join must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the projection is an input of a join"
    );

    let right = summed_projection()?
        .alias("sq")?
        .filter(col("sq.s").gt(lit(1)))?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .join(
            right,
            datafusion_expr::JoinType::Inner,
            (vec!["t.a"], vec!["sq.a"]),
            None,
        )?
        .build()?;

    let err = plan_to_sql(&plan)
        .expect_err("an aliased computed output inside a bare join must be refused");
    assert_snapshot!(
        err,
        @"This feature is not implemented: Unparsing a filter on a computed output of an aliased projection is not supported when the projection is an input of a join"
    );
    Ok(())
}

#[test]
fn test_filter_above_a_distinct_on_a_volatile_output_is_scoped() -> Result<()> {
    // `Filter → Distinct → Projection`: the DISTINCT folds into the SELECT that
    // computes the projection and keeps its output names, so the predicate reads
    // the projection through it. Before, it was emitted as `SELECT DISTINCT …
    // random() AS r … WHERE r > 0.5`, the same SELECT as the volatile expression.
    let plan = volatile_projection("t")?
        .distinct()?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT DISTINCT t.a, random() AS r FROM t) AS t WHERE (r > 0.5)"
    );
    Ok(())
}

#[test]
fn test_filter_above_a_distinct_on_a_repeatable_output_is_inlined() -> Result<()> {
    let plan = summed_projection()?
        .distinct()?
        .filter(col("s").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT DISTINCT t.a, (t.a + t.b) AS s FROM t WHERE ((t.a + t.b) > 1)"#
    );
    Ok(())
}

#[test]
fn test_filter_above_a_distinct_under_a_taken_list_is_gated() -> Result<()> {
    // The enclosing projection already makes the DISTINCT a derived table exposing
    // `r`, so the shape binds — but only the dialect gate says whether the engine
    // reads the value the list produced, and the walk through the DISTINCT is what
    // lets the gate see the volatile output.
    let plan = volatile_projection("t")?
        .distinct()?
        .filter(col("r").gt(lit(0.5)))?
        .project(vec![col("t.a")])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.a FROM (SELECT DISTINCT t.a, random() AS r FROM t) AS t WHERE (r > 0.5)"
    );
    let err = Unparser::new(&SqliteDialect {})
        .plan_to_sql(&plan)
        .expect_err("the gate must see the volatile output through the DISTINCT");
    assert_eq!(err.to_string(), VOLATILE_SCOPE_REFUSAL);
    Ok(())
}

#[test]
fn test_a_hoisted_sort_keeps_its_alias_resolution() -> Result<()> {
    // Lowering the stack beneath the sort leaves the sort's input a `Filter`, and a
    // sort key that names a projection output is resolved against the projection —
    // so the key must be unprojected before the lowering, not after it. Inside the
    // compound key `b + 1`, `b` is the SELECT-list alias for `0 - t.b`; left
    // unresolved it binds the scan's `b` instead, which is a different order and,
    // under the `LIMIT`, a different row.
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), Some(vec![0, 1]))?
        .project(vec![
            col("t.a").alias("a"),
            (lit(0) - col("t.b")).alias("b"),
        ])?
        .sort(vec![col("b").add(lit(1)).sort(true, true)])?
        .filter(col("a").gt(lit(0)))?
        .limit(0, Some(1))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.a AS a, (0 - t.b) AS b FROM t WHERE (t.a > 0) ORDER BY ((0 - t.b) + 1) ASC NULLS FIRST LIMIT 1"#
    );
    Ok(())
}

#[test]
fn test_a_hoisted_sort_keeps_a_bare_alias_key_as_the_alias() -> Result<()> {
    // The companion to the case above: a key that is the alias alone stays the
    // alias, which every dialect reads as the output column. Unprojecting it into
    // the expression would be the same needless inlining the un-hoisted path
    // already avoids.
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), Some(vec![0, 1]))?
        .project(vec![
            col("t.a").alias("a"),
            (lit(0) - col("t.b")).alias("b"),
        ])?
        .sort(vec![col("b").sort(true, true)])?
        .filter(col("a").gt(lit(0)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.a AS a, (0 - t.b) AS b FROM t WHERE (t.a > 0) ORDER BY b ASC NULLS FIRST"#
    );
    Ok(())
}

#[test]
fn test_a_volatile_predicate_over_a_distinct_is_scoped_above_it() -> Result<()> {
    // The plan applies the predicate above the `Distinct`, so its `random()` is
    // drawn once per surviving distinct row. Folded into the same SELECT as the
    // `DISTINCT` it would be drawn once per input row instead — a different
    // probability, silently. The `DISTINCT` becomes a derived table so the draw
    // stays above the dedup.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("t.a").add(lit(1)).alias("s")])?
        .distinct()?
        .filter(col("s").gt(lit(0)).and(random().lt(lit(0.5))))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT s FROM (SELECT DISTINCT (t.a + 1) AS s FROM t) WHERE ((s > 0) AND (random() < 0.5))"#
    );
    Ok(())
}

#[test]
fn test_a_hoisted_sort_over_a_scope_keeps_its_key_on_the_output() -> Result<()> {
    // The companion constraint to resolving a hoisted key: when the lowered stack
    // scopes the projection, the derived table shows `r` and the ORDER BY above it
    // must keep naming it. Resolving the key here would inline `random()` outside
    // that scope, drawing a second value and ordering by something the SELECT list
    // never showed — under the `LIMIT`, a different row.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("r").gt(lit(0.5)))?
        .limit(0, Some(1))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE (r > 0.5) ORDER BY (r + 1.0) ASC NULLS FIRST LIMIT 1"
    );
    Ok(())
}

#[test]
fn test_a_volatile_predicate_over_a_distinct_in_a_join_input_is_refused() -> Result<()> {
    // A join input has no SELECT list of its own to take, so the DISTINCT cannot
    // become the derived table the predicate needs to sit above. Refused by name
    // rather than emitted into the DISTINCT's own WHERE, where the draw would move
    // below the dedup.
    let right = table_scan(Some("u"), &int32_schema(&["k"]), Some(vec![0]))?.build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("t.a").add(lit(1)).alias("s")])?
        .distinct()?
        .filter(col("s").gt(lit(0)).and(random().lt(lit(0.5))))?
        .join_on(
            right,
            datafusion_expr::JoinType::Inner,
            [col("s").eq(col("u.k"))],
        )?
        .build()?;

    let err =
        plan_to_sql(&plan).expect_err("a join input has no list to take for the scope");
    assert_eq!(
        err.to_string(),
        "This feature is not implemented: Unparsing a filter that cannot be repeated over a DISTINCT is not supported when the DISTINCT is an input of a join"
    );
    Ok(())
}

#[test]
fn test_a_hoisted_sort_under_an_outer_projection_keeps_its_key_on_the_output()
-> Result<()> {
    // The enclosing projection has taken this SELECT's list, so the hoisted sort
    // opens one of its own — and inside that SELECT the stack is free to scope the
    // projection. The key must be read against the scope the sort ends up in, not
    // the one it was hoisted from, or `r + 1` is inlined to `random() + 1` above a
    // derived table that already holds the single draw.
    let plan = volatile_projection("t")?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(col("r").gt(lit(0.5)))?
        .project(vec![col("t.a")])?
        .build()?;

    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT t.a FROM (SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t WHERE (r > 0.5) ORDER BY (r + 1.0) ASC NULLS FIRST) AS t");
    Ok(())
}

#[test]
fn test_a_hoisted_sort_reads_its_aggregate_from_the_sort_down() -> Result<()> {
    // The aggregate lookup counts the projections it passes, so it has to start at
    // the sort rather than at the sort's input: starting a projection lower walks
    // past the boundary the derived table draws and unprojects the key against an
    // aggregate that table hides. `s0` is what the derived table shows, and what
    // both the WHERE and the ORDER BY above it read.
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), Some(vec![0, 1]))?
        .aggregate(vec![col("t.a")], vec![sum(col("t.b"))])?
        .project(vec![col("t.a"), col("sum(t.b)").alias("s0")])?
        .project(vec![col("t.a"), (col("s0") + lit(1)).alias("s")])?
        .sort(vec![(col("s") + lit(1)).sort(true, true)])?
        .filter(col("s").gt(lit(0)))?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, (s0 + 1) AS s FROM (SELECT t.a, sum(t.b) AS s0 FROM t GROUP BY t.a) AS t WHERE ((s0 + 1) > 0) ORDER BY ((s0 + 1) + 1) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_a_distinct_scope_repoints_a_clause_naming_its_alias() -> Result<()> {
    // The derived table is built around whatever the filters stand on, so the
    // `SubqueryAlias` under the DISTINCT is enclosed with it and the name it gave
    // the outputs goes out of scope. The ORDER BY above, emitted before the scope
    // existed, still spelled `sq.a` — a column the enclosing SELECT has no relation
    // for. It reads the derived table's `a` now, like the predicates the scope
    // rewrites itself.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("t.a")])?
        .alias("sq")?
        .distinct()?
        .filter(random().lt(lit(0.5)))?
        .sort(vec![(col("sq.a") + lit(1)).sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a FROM (SELECT DISTINCT sq.a FROM (SELECT sq.a FROM t AS sq) AS sq) AS sq WHERE (random() < 0.5) ORDER BY (a + 1) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_sort_key_reading_a_volatile_output_named_only_by_a_preserved_schema_is_scoped()
-> Result<()> {
    // An optimizer that rewrites a projection's expressions through
    // `Projection::try_new_with_schema` keeps the outputs' declared names while the
    // expression under one of them loses the alias that produced its name. The
    // declared name is still the one a sort key reads, so the output has to be found
    // under it: resolving the key against the expressions alone would miss `r`,
    // leaving `ORDER BY (random() + 1.0)` to draw a second time. The expression is
    // aliased back to its declared name, and the key reads that one value.
    let scan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?.build()?;
    let named = Projection::try_new(
        vec![col("t.a"), random().alias("r")],
        Arc::new(scan.clone()),
    )?;
    let rewritten = Projection::try_new_with_schema(
        vec![col("t.a"), random()],
        Arc::new(scan),
        Arc::clone(&named.schema),
    )?;
    let plan = LogicalPlanBuilder::from(LogicalPlan::Projection(rewritten))
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a, r FROM (SELECT t.a, random() AS r FROM t) AS t ORDER BY (r + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_scope_refuses_an_outer_reference_named_like_the_emitted_spelling_of_its_output()
-> Result<()> {
    // BigQuery emits the output `x*` as `x_42`, since `*` is not legal in its column
    // names. An unqualified outer reference already named `x_42` would bind to the
    // derived table's output once the scope is built, so the scope compares the
    // names the statement contains rather than the plan's.
    let outer_x = || out_ref_col(DataType::Int64, "x_42");
    let inner = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .project(vec![
            (col("u.a") + lit(1i64)).alias("x*"),
            random().alias("r"),
        ])?
        .sort_with_limit(vec![(col("r") + outer_x()).sort(true, true)], Some(1))?
        .project(vec![col("r")])?
        .build()?;
    let plan = table_scan(Some("o"), &int32_schema(&["a"]), None)?
        .project(vec![(col("o.a") + lit(1i64)).alias("x_42")])?
        .project(vec![
            col("x_42"),
            Expr::ScalarSubquery(datafusion_expr::Subquery {
                subquery: Arc::new(inner),
                outer_ref_columns: vec![outer_x()],
                spans: datafusion_common::Spans::new(),
            })
            .alias("pick"),
        ])?
        .build()?;

    assert_eq!(
        Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)
            .expect_err("the scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the outer reference x_42 carries the name of an output the derived table exposes"
    );
    Ok(())
}

#[test]
fn test_scope_refuses_an_outer_reference_named_like_a_column_it_carries() -> Result<()> {
    // The fold drops `u.y` from the projection while the key `r + u.y + y` still
    // reads it, so the derived table carries `u.y` as a further output. The outer
    // reference `y` would bind to that carried column, as it would to a listed
    // output, so the scope is refused.
    let outer_y = || out_ref_col(DataType::Int64, "y");
    let inner = table_scan(Some("u"), &int32_schema(&["a", "y"]), None)?
        .project(vec![col("u.a"), random().alias("r")])?
        .sort_with_limit(
            vec![(col("r") + col("u.y") + outer_y()).sort(true, true)],
            Some(1),
        )?
        .project(vec![col("r")])?
        .build()?;
    let plan = table_scan(Some("o"), &int32_schema(&["a"]), None)?
        .project(vec![(col("o.a") + lit(1i64)).alias("y")])?
        .project(vec![
            col("y"),
            Expr::ScalarSubquery(datafusion_expr::Subquery {
                subquery: Arc::new(inner),
                outer_ref_columns: vec![outer_y()],
                spans: datafusion_common::Spans::new(),
            })
            .alias("pick"),
        ])?
        .build()?;

    assert_eq!(
        plan_to_sql(&plan)
            .expect_err("the scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the outer reference y carries the name of an output the derived table exposes"
    );
    Ok(())
}

#[test]
fn test_scope_refuses_an_outer_reference_a_where_above_it_reads() -> Result<()> {
    // The filter above the sort reads only the outer reference `r`, so it is not
    // lowered into the scope: it is emitted first, as `WHERE (r > 0)`, and the
    // clauses above the scope are re-pointed onto the derived table. That table
    // exposes the projection's `r`, and the bare `r` in the WHERE would bind to it
    // rather than to the enclosing query's `r`: on DuckDB the subquery then returns
    // a row where the plan says it returns none. Refused, as the same reference in
    // a sort key is. The second plan reaches the filter scope instead, below a
    // fetched sort whose `ORDER BY (u.a + r)` reads the outer `r` and is re-pointed
    // the same way.
    let outer_r = || out_ref_col(DataType::Int64, "r");
    let correlated = |inner: LogicalPlan| -> Result<LogicalPlan> {
        table_scan(Some("o"), &int32_schema(&["a"]), None)?
            .project(vec![(col("o.a") - lit(5i64)).alias("r")])?
            .project(vec![
                col("r"),
                Expr::ScalarSubquery(datafusion_expr::Subquery {
                    subquery: Arc::new(inner),
                    outer_ref_columns: vec![outer_r()],
                    spans: datafusion_common::Spans::new(),
                })
                .alias("pick"),
            ])?
            .build()
    };
    let sort_scope = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .project(vec![col("u.a"), random().alias("r")])?
        .sort(vec![(col("r") + lit(1.0)).sort(true, true)])?
        .filter(outer_r().gt(lit(0i64)))?
        .limit(0, Some(1))?
        .project(vec![col("r")])?
        .build()?;
    assert_eq!(
        plan_to_sql(&correlated(sort_scope)?)
            .expect_err("the sort scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when the outer reference r carries the name of an output the derived table exposes"
    );

    let filter_scope = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .project(vec![col("u.a"), random().alias("r")])?
        .filter(col("r").gt(lit(0.5)))?
        .sort_with_limit(vec![(col("u.a") + outer_r()).sort(true, true)], Some(1))?
        .project(vec![col("r")])?
        .build()?;
    assert_eq!(
        plan_to_sql(&correlated(filter_scope)?)
            .expect_err("the filter scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when the outer reference r carries the name of an output the derived table exposes"
    );
    Ok(())
}

#[test]
fn test_struct_field_filter_re_pointed_onto_a_scope_reads_the_emitted_column_name()
-> Result<()> {
    // BigQuery emits the struct column `payload*` as `payload_42`. The WHERE above
    // the sort reads `t.payload_42.x`, and the field path is recognised through the
    // emitted spelling, so the relation the derived table hides is dropped from it.
    use datafusion_functions::core::expr_ext::FieldAccessor;
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new(
            "payload*",
            DataType::Struct(vec![Field::new("x", DataType::Int32, false)].into()),
            false,
        ),
    ]);
    let payload = || Expr::Column(Column::new(Some("t"), "payload*"));
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.a"), payload(), random().alias("r")])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .filter(payload().field("x").gt(lit(1)))?
        .build()?;

    assert_snapshot!(
        Unparser::new(&BigQueryDialect {}).plan_to_sql(&plan)?,
        @"SELECT `a`, `payload_42`, `r` FROM (SELECT `t`.`a`, `t`.`payload_42`, rand() AS `r` FROM `t`) AS `t` WHERE (`payload_42`.`x` > 1) ORDER BY (`r` + 1.0) ASC NULLS FIRST"
    );
    Ok(())
}

#[test]
fn test_scope_refuses_two_outputs_the_dialect_emits_under_one_name() -> Result<()> {
    // BigQuery emits the output `x*` as `x_42`, the name of the projection's other
    // output. The derived table a sort key reading `r` needs would expose two
    // columns named `x_42`, which the SELECT reading it cannot tell apart, so the
    // scope is refused rather than built.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .project(vec![
            (col("t.a") + lit(1i64)).alias("x*"),
            (col("t.a") + lit(2i64)).alias("x_42"),
            random().alias("r"),
        ])?
        .sort(vec![col("r").add(lit(1.0)).sort(true, true)])?
        .build()?;

    assert_eq!(
        Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)
            .expect_err("the scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a sort key reading a projection output that cannot be repeated is not supported when two outputs the derived table exposes are both emitted as x_42"
    );
    Ok(())
}

#[test]
fn test_filter_scope_refuses_two_outputs_the_dialect_emits_under_one_name() -> Result<()>
{
    // The filter counterpart: a predicate reading the volatile output `r` needs the
    // projection as a derived table, which on BigQuery would expose `x*` and `x_42`
    // both as `x_42`.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .project(vec![
            (col("t.a") + lit(1i64)).alias("x*"),
            (col("t.a") + lit(2i64)).alias("x_42"),
            random().alias("r"),
        ])?
        .filter(col("r").gt(lit(0.5)))?
        .build()?;

    assert_eq!(
        Unparser::new(&BigQueryDialect {})
            .plan_to_sql(&plan)
            .expect_err("the scope must refuse")
            .to_string(),
        "This feature is not implemented: Unparsing a filter on a projection output that cannot be repeated is not supported when two outputs the derived table exposes are both emitted as x_42"
    );
    Ok(())
}

/// `p` and `c` both expose a column `name`, so a projection over their join
/// that passes both through has two outputs no name tells apart.
fn same_named_join_columns() -> Result<LogicalPlanBuilder> {
    let products = Schema::new(vec![
        Field::new("category_id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, false),
        Field::new("price", DataType::Int32, false),
    ]);
    let categories = Schema::new(vec![
        Field::new("category_id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, false),
    ]);
    let p = table_scan(Some("products"), &products, None)?
        .alias("p")?
        .build()?;
    let c = table_scan(Some("categories"), &categories, None)?
        .alias("c")?
        .build()?;
    LogicalPlanBuilder::from(p).join(
        c,
        datafusion_expr::JoinType::Left,
        (vec!["p.category_id"], vec!["c.category_id"]),
        None,
    )
}

// regression test for apache/datafusion#22961: common subexpression
// elimination leaves a projection over another projection that passes two
// same-named columns through. The inner projection is a derived table, so the
// outer one's `p.name`/`c.name` would name relations out of its scope, and no
// bare name addresses either column; the projections are merged instead.
#[test]
fn test_projection_over_projection_merges_same_named_columns() -> Result<()> {
    let plan = same_named_join_columns()?
        .project(vec![
            (col("p.price") + lit(1)).alias("__common_expr_1"),
            col("p.name"),
            col("c.name"),
        ])?
        .project(vec![
            col("p.name").alias("product_name"),
            col("c.name").alias("category_name"),
            (col("__common_expr_1") * lit(2)).alias("doubled"),
            col("__common_expr_1"),
        ])?
        .build()?;

    let sql = plan_to_sql(&plan)?.to_string();
    assert_eq!(
        sql,
        r#"SELECT p."name" AS product_name, c."name" AS category_name, ((p.price + 1) * 2) AS doubled, (p.price + 1) AS __common_expr_1 FROM products AS p LEFT OUTER JOIN categories AS c ON p.category_id = c.category_id"#
    );
    Ok(())
}

// A projection over another projection whose outputs are unique reads them by
// name: the inner projection's qualifier is out of scope in the outer SELECT,
// including under an alias, which the outer SELECT used to keep qualified.
#[test]
fn test_projection_over_projection_reads_unique_columns_by_name() -> Result<()> {
    let plan = same_named_join_columns()?
        .project(vec![
            (col("p.price") + lit(1)).alias("__common_expr_1"),
            col("p.name"),
        ])?
        .project(vec![
            col("p.name").alias("product_name"),
            col("__common_expr_1"),
        ])?
        .build()?;

    let sql = plan_to_sql(&plan)?.to_string();
    assert_eq!(
        sql,
        r#"SELECT "name" AS product_name, __common_expr_1 FROM (SELECT (p.price + 1) AS __common_expr_1, p."name" FROM products AS p LEFT OUTER JOIN categories AS c ON p.category_id = c.category_id) AS p"#
    );
    Ok(())
}

// Merging would evaluate a volatile inner output once per use rather than once
// per row, so a same-named pair over one is refused rather than emitted with a
// reference that binds to nothing, or to the wrong column.
#[test]
fn test_projection_over_projection_same_named_columns_over_volatile_is_refused()
-> Result<()> {
    let plan = same_named_join_columns()?
        .project(vec![random().alias("r"), col("p.name"), col("c.name")])?
        .project(vec![
            col("p.name").alias("product_name"),
            col("c.name").alias("category_name"),
            col("r"),
        ])?
        .build()?;

    let err = plan_to_sql(&plan).expect_err("a volatile merge must be refused");
    assert!(
        matches!(err, DataFusionError::NotImplemented(_)),
        "expected NotImplemented, got {err:?}"
    );
    Ok(())
}

/// A join that is the right input of another join keeps its own shape: it is
/// a parenthesised joined table on the right of the outer join, with its own
/// `ON`, and `b` is in scope where the outer `ON` names it. Linearising it
/// into the outer `FROM` put the nested join's right side before the relation
/// it joins to (`FROM a INNER JOIN c ON b.id = c.id FULL JOIN b …`), which
/// `PostgreSQL` and `DuckDB` reject as an unbound `b` (spiceai/spiceai#14373).
#[test]
fn right_nested_join_keeps_its_shape_on_the_right() -> Result<()> {
    use datafusion_expr::JoinType::{Full, Inner};
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let nested = |join_type| -> Result<LogicalPlan> {
        let a = table_scan(Some("a"), &schema, Some(vec![0]))?.build()?;
        let b = table_scan_with_filters(
            Some("b"),
            &schema,
            Some(vec![0]),
            vec![col("b.id").eq(lit("x"))],
        )?
        .build()?;
        let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
        let inner = LogicalPlanBuilder::from(b)
            .join(c, Inner, (vec!["b.id"], vec!["c.id"]), None)?
            .build()?;
        LogicalPlanBuilder::from(a)
            .join(inner, join_type, (vec!["a.id"], vec!["b.id"]), None)?
            .build()
    };

    assert_snapshot!(
        plan_to_sql(&nested(Inner)?)?,
        @"SELECT a.id, b.id, c.id FROM a INNER JOIN (b INNER JOIN c ON b.id = c.id) ON a.id = b.id WHERE (b.id = 'x')"
    );

    // The same right-nested shape under a FULL JOIN, without a scan filter (a
    // FULL JOIN input's filters have their own scoping, out of scope here).
    let a = table_scan(Some("a"), &schema, Some(vec![0]))?.build()?;
    let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
    let inner = LogicalPlanBuilder::from(b)
        .join(c, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .build()?;
    let plan = LogicalPlanBuilder::from(a)
        .join(inner, Full, (vec!["a.id"], vec!["b.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id, c.id FROM a FULL JOIN (b INNER JOIN c ON b.id = c.id) ON a.id = b.id"
    );

    // A nested join's scan filter must not reach the shared `WHERE` when the
    // outer join null-extends that input: under a LEFT JOIN it folds into the
    // outer `ON`; under a RIGHT JOIN the right input is preserved and `WHERE`
    // is right; under a FULL JOIN neither clause serves, so the filtered scan
    // keeps its filter in a derived table of its own.
    use datafusion_expr::JoinType::{Left, Right};
    assert_snapshot!(
        plan_to_sql(&nested(Left)?)?,
        @"SELECT a.id, b.id, c.id FROM a LEFT OUTER JOIN (b INNER JOIN c ON b.id = c.id) ON a.id = b.id AND (b.id = 'x')"
    );
    assert_snapshot!(
        plan_to_sql(&nested(Right)?)?,
        @"SELECT a.id, b.id, c.id FROM a RIGHT OUTER JOIN (b INNER JOIN c ON b.id = c.id) ON a.id = b.id WHERE (b.id = 'x')"
    );
    assert_snapshot!(
        plan_to_sql(&nested(Full)?)?,
        @"SELECT a.id, b.id, c.id FROM a FULL JOIN ((SELECT b.id FROM b WHERE (b.id = 'x')) AS b INNER JOIN c ON b.id = c.id) ON a.id = b.id"
    );
    // The same on the FULL JOIN's left, at the top and nested on a LEFT JOIN's
    // right: neither lets the filter escape to the enclosing `WHERE` or `ON`.
    let filtered_join_on_the_left = |outer: Option<LogicalPlan>| -> Result<LogicalPlan> {
        let b = table_scan_with_filters(
            Some("b"),
            &schema,
            Some(vec![0]),
            vec![col("b.id").eq(lit("x"))],
        )?
        .build()?;
        let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
        let d = table_scan(Some("d"), &schema, Some(vec![0]))?.build()?;
        let inner = LogicalPlanBuilder::from(b)
            .join(c, Inner, (vec!["b.id"], vec!["c.id"]), None)?
            .build()?;
        let full = LogicalPlanBuilder::from(inner)
            .join(d, Full, (vec!["b.id"], vec!["d.id"]), None)?
            .build()?;
        match outer {
            None => Ok(full),
            Some(a) => LogicalPlanBuilder::from(a)
                .join(full, Left, (vec!["a.id"], vec!["d.id"]), None)?
                .build(),
        }
    };
    assert_snapshot!(
        plan_to_sql(&filtered_join_on_the_left(None)?)?,
        @"SELECT b.id, c.id, d.id FROM (SELECT b.id FROM b WHERE (b.id = 'x')) AS b INNER JOIN c ON b.id = c.id FULL JOIN d ON b.id = d.id"
    );
    assert_snapshot!(
        plan_to_sql(&filtered_join_on_the_left(Some(
            table_scan(Some("a"), &schema, Some(vec![0]))?.build()?
        ))?)?,
        @"SELECT a.id, b.id, c.id, d.id FROM a LEFT OUTER JOIN (((SELECT b.id FROM b WHERE (b.id = 'x')) AS b INNER JOIN c ON b.id = c.id) FULL JOIN d ON b.id = d.id) ON a.id = d.id"
    );

    // A nested join whose scan filter holds a subquery contributes a conjunct
    // that some dialects refuse in `ON`, and `WHERE` is not this join's to
    // use for its right input: refused.
    let a = table_scan(Some("a"), &schema, Some(vec![0]))?.build()?;
    let allowed = table_scan(Some("allowed"), &schema, Some(vec![0]))?
        .filter(col("allowed.id").eq(col("b.id")))?
        .build()?;
    let b = table_scan_with_filters(
        Some("b"),
        &schema,
        Some(vec![0]),
        vec![exists(Arc::new(allowed))],
    )?
    .build()?;
    let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
    let inner = LogicalPlanBuilder::from(b)
        .join(c, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .build()?;
    let plan = LogicalPlanBuilder::from(a)
        .join(inner, Left, (vec!["a.id"], vec!["b.id"]), None)?
        .build()?;
    let error = plan_to_sql(&plan).expect_err(
        "a subquery conjunct from a nested right input has no clause under a LEFT JOIN",
    );
    assert_contains!(
        error.to_string(),
        "LEFT JOIN input that is a join with a subquery predicate on its own inputs is not supported"
    );
    // The mirror image: a semi join on a RIGHT JOIN's null-extended left
    // contributes its `EXISTS`, which the left hoist would fold into `ON`.
    use datafusion_expr::JoinType::LeftSemi;
    let semi =
        LogicalPlanBuilder::from(table_scan(Some("b"), &schema, Some(vec![0]))?.build()?)
            .join(
                table_scan(Some("c"), &schema, Some(vec![0]))?.build()?,
                LeftSemi,
                (vec!["b.id"], vec!["c.id"]),
                None,
            )?
            .build()?;
    let plan = LogicalPlanBuilder::from(semi)
        .join(
            table_scan(Some("a"), &schema, Some(vec![0]))?.build()?,
            Right,
            (vec!["b.id"], vec!["a.id"]),
            None,
        )?
        .build()?;
    let error = plan_to_sql(&plan).expect_err(
        "a subquery conjunct from a nested left input has no clause under a RIGHT JOIN",
    );
    assert_contains!(
        error.to_string(),
        "RIGHT JOIN input that is a join with a subquery predicate on its own inputs is not supported"
    );

    // A mark join on an input an outer join null-extends is refused: the
    // `EXISTS` that replaces its mark is never NULL, but the mark is on a row
    // the outer join adds, so `NOT c.mark` or `c.mark IS NULL` above would
    // answer differently from the plan. On a preserved input the mark join
    // rewrites the mark in place, which the walk keeps possible.
    use datafusion_expr::JoinType::LeftMark;
    let marked = || -> Result<LogicalPlan> {
        let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
        let c = table_scan(Some("c"), &schema, Some(vec![0]))?.build()?;
        LogicalPlanBuilder::from(b)
            .join(c, LeftMark, (vec!["b.id"], vec!["c.id"]), None)?
            .build()
    };
    let scan = |name| table_scan(Some(name), &schema, Some(vec![0]))?.build();
    // A FULL JOIN input is refused by the FULL JOIN's own rule, which also
    // covers semi and anti joins there.
    let refused: Vec<(&str, &str, LogicalPlan)> = vec![
        (
            "a LEFT JOIN (b MARK c)",
            "mark join as an input an outer join null-extends is not supported",
            LogicalPlanBuilder::from(scan("a")?)
                .join(marked()?, Left, (vec!["a.id"], vec!["b.id"]), None)?
                .build()?,
        ),
        (
            "a FULL JOIN (b MARK c)",
            "semi, anti or mark join as a FULL JOIN input is not supported",
            LogicalPlanBuilder::from(scan("a")?)
                .join(marked()?, Full, (vec!["a.id"], vec!["b.id"]), None)?
                .build()?,
        ),
        (
            "(b MARK c) RIGHT JOIN a",
            "mark join as an input an outer join null-extends is not supported",
            LogicalPlanBuilder::from(marked()?)
                .join(scan("a")?, Right, (vec!["b.id"], vec!["a.id"]), None)?
                .build()?,
        ),
        (
            "a LEFT JOIN ((b MARK c) RIGHT JOIN d)",
            "mark join as an input an outer join null-extends is not supported",
            LogicalPlanBuilder::from(scan("a")?)
                .join(
                    LogicalPlanBuilder::from(marked()?)
                        .join(scan("d")?, Right, (vec!["b.id"], vec!["d.id"]), None)?
                        .build()?,
                    Left,
                    (vec!["a.id"], vec!["b.id"]),
                    None,
                )?
                .build()?,
        ),
    ];
    for (shape, expected, joined) in refused {
        let plan = LogicalPlanBuilder::from(joined)
            .filter(!col("c.mark"))?
            .project(vec![col("a.id")])?
            .build()?;
        let error = plan_to_sql(&plan).expect_err(shape);
        assert_contains!(error.to_string(), expected);
    }
    // A mark the input's projection passes up is read in the enclosing query,
    // which neither a nested joined table nor a derived one can rewrite — the
    // mark join would be dropped and `c.mark` left unbound — so it is refused
    // whichever input the outer join preserves.
    let projected_mark = |columns: Vec<Expr>| -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(marked()?)
            .project(columns)?
            .build()
    };
    for join_type in [Left, Inner, Right] {
        let plan = LogicalPlanBuilder::from(scan("a")?)
            .join(
                projected_mark(vec![col("b.id"), col("c.mark")])?,
                join_type,
                (vec!["a.id"], vec!["b.id"]),
                None,
            )?
            .filter(!col("c.mark"))?
            .project(vec![col("a.id")])?
            .build()?;
        let error =
            plan_to_sql(&plan).expect_err(&format!("a {join_type} JOIN (b MARK c)"));
        assert_contains!(
            error.to_string(),
            "mark join whose mark is read through a projection over a join is not supported"
        );
    }
    // A projection that leaves the mark behind needs no rewrite: the mark join
    // keeps every row of its left input, which is what the nested join reads.
    let plan = LogicalPlanBuilder::from(scan("a")?)
        .join(
            projected_mark(vec![col("b.id")])?,
            Left,
            (vec!["a.id"], vec!["b.id"]),
            None,
        )?
        .project(vec![col("a.id"), col("b.id")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, b.id FROM a LEFT OUTER JOIN (b) ON a.id = b.id"
    );
    let preserved: Vec<(&str, LogicalPlan)> = vec![
        (
            "(b MARK c) LEFT JOIN a",
            LogicalPlanBuilder::from(marked()?)
                .join(scan("a")?, Left, (vec!["b.id"], vec!["a.id"]), None)?
                .build()?,
        ),
        (
            "a RIGHT JOIN (b MARK c)",
            LogicalPlanBuilder::from(scan("a")?)
                .join(marked()?, Right, (vec!["a.id"], vec!["b.id"]), None)?
                .build()?,
        ),
    ];
    for (shape, joined) in preserved {
        let plan = LogicalPlanBuilder::from(joined)
            .filter(col("c.mark"))?
            .project(vec![col("a.id")])?
            .build()?;
        let sql = plan_to_sql(&plan)?.to_string();
        assert!(
            sql.contains("WHERE EXISTS (SELECT 1 FROM c WHERE (b.id = c.id))")
                && !sql.contains("mark"),
            "the mark read above {shape} must be replaced in place: {sql}"
        );
    }

    // An aliased join as the right input is a scope of its own, so its scan
    // filter stays inside the derived table the alias names, and the outer
    // join addresses the alias.
    let c_schema = Schema::new(vec![Field::new("cid", DataType::Utf8, false)]);
    let b = table_scan_with_filters(
        Some("b"),
        &schema,
        Some(vec![0]),
        vec![col("b.id").eq(lit("x"))],
    )?
    .build()?;
    let c = table_scan(Some("c"), &c_schema, Some(vec![0]))?.build()?;
    let aliased = LogicalPlanBuilder::from(b)
        .join(c, Inner, (vec!["b.id"], vec!["c.cid"]), None)?
        .alias("j")?
        .build()?;
    let plan = LogicalPlanBuilder::from(scan("a")?)
        .join(aliased, Left, (vec!["a.id"], vec!["j.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, j.id, j.cid FROM a LEFT OUTER JOIN (SELECT b.id, c.cid FROM b INNER JOIN c ON b.id = c.cid WHERE (b.id = 'x')) AS j ON a.id = j.id"
    );

    // An aliased join under a filter is a joined input still: derived under
    // the alias, with the filter inside.
    let b = table_scan(Some("b"), &schema, Some(vec![0]))?.build()?;
    let c = table_scan(Some("c"), &c_schema, Some(vec![0]))?.build()?;
    let aliased = LogicalPlanBuilder::from(b)
        .join(c, Inner, (vec!["b.id"], vec!["c.cid"]), None)?
        .filter(col("b.id").eq(lit("x")))?
        .alias("j")?
        .build()?;
    let plan = LogicalPlanBuilder::from(scan("a")?)
        .join(aliased, Left, (vec!["a.id"], vec!["j.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id, j.id, j.cid FROM a LEFT OUTER JOIN (SELECT b.id, c.cid FROM b INNER JOIN c ON b.id = c.cid WHERE (b.id = 'x')) AS j ON a.id = j.id"
    );

    // A subquery conjunct the outer join's `ON` would scope onto a joined right
    // input has no single name for the derived table it needs: refused.
    let allowed = table_scan(Some("allowed"), &schema, Some(vec![0]))?
        .filter(col("allowed.id").eq(col("b.id")))?
        .build()?;
    let inner = LogicalPlanBuilder::from(scan("b")?)
        .join(scan("c")?, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .build()?;
    let plan = LogicalPlanBuilder::from(scan("a")?)
        .join(
            inner,
            Left,
            (vec!["a.id"], vec!["b.id"]),
            Some(exists(Arc::new(allowed))),
        )?
        .build()?;
    let error = plan_to_sql(&plan).expect_err(
        "a scoped subquery conjunct on a joined input has no name to bind to",
    );
    assert_contains!(
        error.to_string(),
        "outer join's subquery predicate scoped onto a joined input is not supported"
    );
    // The same joined input under a projection that only picks its columns.
    let allowed = table_scan(Some("allowed"), &schema, Some(vec![0]))?
        .filter(col("allowed.id").eq(col("b.id")))?
        .build()?;
    let projected = LogicalPlanBuilder::from(scan("b")?)
        .join(scan("c")?, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .project(vec![col("b.id"), col("c.id")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(scan("a")?)
        .join(
            projected,
            Left,
            (vec!["a.id"], vec!["b.id"]),
            Some(exists(Arc::new(allowed))),
        )?
        .build()?;
    let error =
        plan_to_sql(&plan).expect_err("a projected joined input is a joined input still");
    assert_contains!(
        error.to_string(),
        "outer join's subquery predicate scoped onto a joined input is not supported"
    );
    // The mirror image: a RIGHT JOIN scopes the conjunct onto its left input.
    let allowed = table_scan(Some("allowed"), &schema, Some(vec![0]))?
        .filter(col("allowed.id").eq(col("b.id")))?
        .build()?;
    let inner = LogicalPlanBuilder::from(scan("b")?)
        .join(scan("c")?, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .build()?;
    let plan = LogicalPlanBuilder::from(inner)
        .join(
            scan("a")?,
            Right,
            (vec!["b.id"], vec!["a.id"]),
            Some(exists(Arc::new(allowed))),
        )?
        .build()?;
    let error = plan_to_sql(&plan).expect_err(
        "a scoped subquery conjunct on a joined left input has no name to bind to",
    );
    assert_contains!(
        error.to_string(),
        "outer join's subquery predicate scoped onto a joined input is not supported"
    );

    // An aliased join behind a filter and a second alias is a joined input
    // still: the outer alias derives all of it, so the inner alias's filter
    // stays inside rather than naming `i` where only `o` is in scope.
    let nested_aliases = LogicalPlanBuilder::from(scan("b")?)
        .join(scan("c")?, Inner, (vec!["b.id"], vec!["c.id"]), None)?
        .alias("i")?
        .filter(col("i.id").eq(lit("x")))?
        .alias("o")?
        .build()?;
    let plan = LogicalPlanBuilder::from(scan("a")?)
        .join(nested_aliases, Left, (vec!["a.id"], vec!["o.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT a.id, o.id, o."id:1" FROM a LEFT OUTER JOIN (SELECT * FROM (SELECT b.id, c.id AS "id:1" FROM b INNER JOIN c ON b.id = c.id) AS i WHERE (i.id = 'x')) AS o ON a.id = o.id"#
    );

    // An aliased join on the right of a join inside an EXISTS build side is
    // derived there too, so the correlation on its primary output binds
    // inside the subquery. A key on another of its outputs is still refused by
    // the correlation check, which models the alias as renaming only its
    // primary relation.
    use datafusion_expr::JoinType::LeftSemi as Semi;
    let build_side = || -> Result<LogicalPlan> {
        let j = LogicalPlanBuilder::from(scan("b")?)
            .join(
                table_scan(Some("c"), &c_schema, Some(vec![0]))?.build()?,
                Inner,
                (vec!["b.id"], vec!["c.cid"]),
                None,
            )?
            .alias("j")?
            .build()?;
        LogicalPlanBuilder::from(scan("d")?)
            .join(j, Inner, (vec!["d.id"], vec!["j.id"]), None)?
            .build()
    };
    let plan = LogicalPlanBuilder::from(scan("a")?)
        .join(build_side()?, Semi, (vec!["a.id"], vec!["j.id"]), None)?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM d INNER JOIN (SELECT b.id, c.cid FROM b INNER JOIN c ON b.id = c.cid) AS j ON d.id = j.id WHERE (a.id = j.id))"
    );
    let plan = LogicalPlanBuilder::from(scan("a")?)
        .join(build_side()?, Semi, (vec!["a.id"], vec!["j.cid"]), None)?
        .build()?;
    let error = plan_to_sql(&plan).expect_err("the correlation check refuses it");
    assert_contains!(
        error.to_string(),
        "a build-side join key names an output only the build side's projection binds"
    );

    // An aliased joined input that renames its columns takes the dialect's
    // column-alias fallback: a dialect that refuses `AS j (x, y)` gets the
    // names inside the derived table instead.
    let renamed = || -> Result<LogicalPlan> {
        let joined = LogicalPlanBuilder::from(scan("b")?)
            .join(scan("c")?, Inner, (vec!["b.id"], vec!["c.id"]), None)?
            .project(vec![col("b.id"), col("c.id")])?
            .build()?;
        let renamed = LogicalPlanBuilder::from(joined)
            .project(vec![col("b.id").alias("x"), col("c.id").alias("y")])?
            .alias("j")?
            .build()?;
        LogicalPlanBuilder::from(scan("a")?)
            .join(renamed, Left, (vec!["a.id"], vec!["j.x"]), None)?
            .build()
    };
    assert_snapshot!(
        plan_to_sql(&renamed()?)?,
        @"SELECT a.id, j.x, j.y FROM a LEFT OUTER JOIN (SELECT b.id, c.id FROM b INNER JOIN c ON b.id = c.id) AS j (x, y) ON a.id = j.x"
    );
    assert_snapshot!(
        Unparser::new(&SqliteDialect {}).plan_to_sql(&renamed()?)?,
        @"SELECT `a`.`id`, `j`.`x`, `j`.`y` FROM `a` LEFT OUTER JOIN (SELECT `b`.`id` AS `x`, `c`.`id` AS `y` FROM `b` INNER JOIN `c` ON `b`.`id` = `c`.`id`) AS `j` ON `a`.`id` = `j`.`x`"
    );
    Ok(())
}

/// MySQL's bare `DATETIME` has a fractional-seconds precision of 0, so
/// `CAST('1994-06-15 12:30:00.5' AS DATETIME)` is `1994-06-15 12:30:00` (MySQL 8,
/// MariaDB 11): an equality on a `TIMESTAMP(6)` column pushed down that way selects
/// no row, and a range bound lands up to a second away from the one the query
/// wrote. The cast must name `DATETIME(6)`, the widest precision MySQL holds, and
/// a literal carrying more than six sub-second digits is truncated to six before
/// it is sent, because the server would otherwise round it.
#[test]
fn test_mysql_timestamp_cast_keeps_fractional_seconds() -> Result<()> {
    let unparser = Unparser::new(&UnparserMySqlDialect {});

    // 1994-06-15 12:30:00.500 UTC, as the planner types a `TIMESTAMP '...'` literal.
    let half_second = lit(datafusion_common::ScalarValue::TimestampNanosecond(
        Some(771_683_400_500_000_000),
        None,
    ));
    assert_eq!(
        unparser.expr_to_sql(&half_second)?.to_string(),
        "CAST('1994-06-15 12:30:00.500' AS DATETIME(6))"
    );

    // Nine sub-second digits: cut to the six MySQL stores, never rounded up.
    let nanos = lit(datafusion_common::ScalarValue::TimestampNanosecond(
        Some(771_683_400_123_456_789),
        None,
    ));
    assert_eq!(
        unparser.expr_to_sql(&nanos)?.to_string(),
        "CAST('1994-06-15 12:30:00.123456' AS DATETIME(6))"
    );

    // The precision follows the unit: a second-precision value takes none, a
    // millisecond one three, so a cast into a coarser unit still drops the
    // digits DataFusion would drop.
    let whole = lit(datafusion_common::ScalarValue::TimestampSecond(
        Some(771_683_400),
        None,
    ));
    assert_eq!(
        unparser.expr_to_sql(&whole)?.to_string(),
        "CAST('1994-06-15 12:30:00' AS DATETIME)"
    );
    let millis = lit(datafusion_common::ScalarValue::TimestampMillisecond(
        Some(771_683_400_500),
        None,
    ));
    assert_eq!(
        unparser.expr_to_sql(&millis)?.to_string(),
        "CAST('1994-06-15 12:30:00.500' AS DATETIME(3))"
    );

    // A cast of a column keeps its fractional seconds too.
    let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .filter(
            cast(
                col("t.s"),
                DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
            )
            .gt(half_second),
        )?
        .build()?;
    let sql = unparser.plan_to_sql(&plan)?.to_string();
    assert_eq!(
        sql,
        "SELECT * FROM `t` WHERE (CAST(`t`.`s` AS DATETIME(6)) > CAST('1994-06-15 12:30:00.500' AS DATETIME(6)))"
    );

    // A cast into `Timestamp(Second)` drops fractional seconds in DataFusion, so
    // its rendering must not keep them: `DATETIME`, which is `DATETIME(0)`.
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![cast(
            col("t.s"),
            DataType::Timestamp(arrow::datatypes::TimeUnit::Second, None),
        )])?
        .build()?;
    assert_eq!(
        unparser.plan_to_sql(&plan)?.to_string(),
        "SELECT CAST(`t`.`s` AS DATETIME) FROM `t`"
    );

    Ok(())
}

/// A union input's own `ORDER BY` and row bound select that input's rows, so
/// they must stay inside it. Written on the union's query they bound the whole
/// `UNION ALL` instead: `u UNION ALL <the top row of v>` returned only that one
/// row (spiceai/spiceai#14737).
#[test]
fn test_union_input_keeps_its_own_sort_and_fetch() -> Result<()> {
    let v_top = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .sort_with_limit(vec![col("v.a").sort(false, true)], Some(1))?
        .build()?;
    let plan = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .union(v_top)?
        .build()?;

    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM u UNION ALL SELECT * FROM (SELECT * FROM v ORDER BY v.a DESC NULLS FIRST LIMIT 1)"
    );
    Ok(())
}

/// Each bounded input keeps its own bound, and a dialect that requires a
/// derived-table alias gets one, so the statement is accepted where an
/// unaliased subquery is refused.
#[test]
fn test_union_inputs_each_keep_their_own_bound() -> Result<()> {
    let u_first = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .sort_with_limit(vec![col("u.a").sort(true, true)], Some(2))?
        .build()?;
    let v_page = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .limit(1, Some(2))?
        .build()?;
    let plan = LogicalPlanBuilder::from(u_first).union(v_page)?.build()?;

    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM (SELECT * FROM u ORDER BY u.a ASC NULLS FIRST LIMIT 2) \
         UNION ALL SELECT * FROM (SELECT * FROM v LIMIT 2 OFFSET 1)"
    );

    let unparser = Unparser::new(&UnparserPostgreSqlDialect {});
    assert_eq!(
        unparser.plan_to_sql(&plan)?.to_string(),
        r#"SELECT * FROM (SELECT * FROM "u" ORDER BY "u"."a" ASC NULLS FIRST LIMIT 2) AS "derived_union_input" UNION ALL SELECT * FROM (SELECT * FROM "v" LIMIT 2 OFFSET 1) AS "derived_union_input""#
    );
    Ok(())
}

/// A sort above the union orders and bounds the union as a whole, so it stays
/// on the union's own query: only an input's clauses move into that input.
#[test]
fn test_sort_above_union_still_bounds_the_union() -> Result<()> {
    let plan = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .union(table_scan(Some("v"), &int32_schema(&["a"]), None)?.build()?)?
        .sort_with_limit(vec![col("a").sort(true, true)], Some(3))?
        .build()?;

    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM u UNION ALL SELECT * FROM v ORDER BY a ASC NULLS FIRST LIMIT 3"
    );
    Ok(())
}

/// A union nested in a bounded input takes its quantifier from its own plan,
/// not from the `DISTINCT` union around it: the bound picks from
/// `a UNION ALL b`, duplicates included, and only then is the outer union
/// deduplicated.
#[test]
fn test_bounded_union_input_keeps_its_own_quantifier() -> Result<()> {
    let s = int32_schema(&["x"]);
    let inner = table_scan(Some("a"), &s, None)?
        .union(table_scan(Some("b"), &s, None)?.build()?)?
        .sort_with_limit(vec![col("x").sort(true, true)], Some(2))?
        .build()?;
    let plan = LogicalPlanBuilder::from(inner)
        .union_distinct(table_scan(Some("c"), &s, None)?.build()?)?
        .build()?;

    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM (SELECT * FROM a UNION ALL SELECT * FROM b ORDER BY x ASC NULLS FIRST LIMIT 2) \
         UNION SELECT * FROM c"
    );
    Ok(())
}

/// A `DISTINCT` union nested in an input deduplicates that input only. It must
/// not turn the enclosing `UNION ALL` into a `UNION`, and it is scoped so that
/// SQL's left-to-right grouping of set operations cannot regroup it either.
#[test]
fn test_distinct_union_input_does_not_dedupe_its_siblings() -> Result<()> {
    let s = int32_schema(&["x"]);
    let distinct = table_scan(Some("b"), &s, None)?
        .union_distinct(table_scan(Some("c"), &s, None)?.build()?)?
        .build()?;
    let plan = table_scan(Some("a"), &s, None)?
        .union(distinct.clone())?
        .build()?;
    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM a UNION ALL SELECT * FROM (SELECT * FROM b UNION SELECT * FROM c)"
    );

    let bounded = LogicalPlanBuilder::from(distinct)
        .sort_with_limit(vec![col("x").sort(true, true)], Some(5))?
        .build()?;
    let plan = table_scan(Some("a"), &s, None)?.union(bounded)?.build()?;
    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM a UNION ALL SELECT * FROM (SELECT * FROM b UNION SELECT * FROM c \
         ORDER BY x ASC NULLS FIRST LIMIT 5)"
    );
    Ok(())
}

/// Under `DISTINCT ON` the `ORDER BY` picks which row of each group survives,
/// so a union input's ordering is kept in that input's scope even with no
/// bound: emitted on the union it would no longer decide between `(1, 10)` and
/// `(1, 20)`.
#[test]
fn test_distinct_on_union_input_keeps_its_order_by() -> Result<()> {
    let s = int32_schema(&["k", "v"]);
    let latest = table_scan(Some("t"), &s, None)?
        .distinct_on(
            vec![col("t.k")],
            vec![col("t.k"), col("t.v")],
            Some(vec![
                col("t.k").sort(true, true),
                col("t.v").sort(false, true),
            ]),
        )?
        .build()?;
    let plan = table_scan(Some("u"), &s, None)?.union(latest)?.build()?;

    assert_eq!(
        Unparser::new(&UnparserPostgreSqlDialect {})
            .plan_to_sql(&plan)?
            .to_string(),
        r#"SELECT * FROM "u" UNION ALL SELECT * FROM (SELECT DISTINCT ON ("t"."k") "t"."k", "t"."v" FROM "t" ORDER BY "t"."k" ASC NULLS FIRST, "t"."v" DESC NULLS FIRST) AS "derived_union_input""#
    );
    Ok(())
}

/// An input sorted with no bound keeps its `ORDER BY` in its own scope, like
/// any other clause it leaves on its query.
#[test]
fn test_unbounded_sort_on_union_input_stays_in_its_scope() -> Result<()> {
    let v_sorted = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .sort(vec![col("v.a").sort(true, true)])?
        .build()?;
    let plan = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .union(v_sorted)?
        .build()?;

    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM u UNION ALL SELECT * FROM (SELECT * FROM v ORDER BY v.a ASC NULLS FIRST)"
    );
    Ok(())
}

/// An extension unparser that defines a CTE on the query it is handed and
/// reads it as its relation.
struct MockCteWritingUnparser {}

impl UserDefinedLogicalNodeUnparser for MockCteWritingUnparser {
    fn unparse(
        &self,
        node: &dyn UserDefinedLogicalNode,
        _unparser: &Unparser,
        query: &mut Option<&mut QueryBuilder>,
        _select: &mut Option<&mut SelectBuilder>,
        relation: &mut Option<&mut RelationBuilder>,
    ) -> Result<UnparseWithinStatementResult> {
        if node
            .as_any()
            .downcast_ref::<MockUserDefinedLogicalPlan>()
            .is_none()
        {
            return Ok(UnparseWithinStatementResult::Unmodified);
        }
        let Statement::Query(defining) = Parser::new(&GenericDialect {})
            .try_with_sql("WITH c AS (SELECT 1 AS j1_id, 'x' AS j1_string) SELECT 1")?
            .parse_statement()?
        else {
            return internal_err!("expected a query");
        };
        let Some(with) = defining.with else {
            return internal_err!("expected a WITH clause");
        };
        if let Some(query) = query {
            for cte in with.cte_tables {
                query.push_cte(cte, false);
            }
        }
        if let Some(rel) = relation {
            let mut table = TableRelationBuilder::default();
            table.name(ObjectName::from(vec![Ident::new("c")]));
            rel.table(table);
        }
        Ok(UnparseWithinStatementResult::Modified)
    }
}

/// A CTE an extension puts on a union input's query stays defined: the input
/// keeps it in a scope of its own instead of losing it with its builder.
#[test]
fn test_union_input_keeps_a_cte_its_extension_defines() -> Result<()> {
    let state = MockSessionState::default();
    let context = MockContextProvider { state };
    let sql_to_rel = SqlToRel::new(&context);
    let j1 = sql_to_rel.sql_statement_to_plan(
        Parser::new(&GenericDialect {})
            .try_with_sql("SELECT * FROM j1")?
            .parse_statement()?,
    )?;
    let extension = LogicalPlan::Extension(Extension {
        node: Arc::new(MockUserDefinedLogicalPlan { input: j1.clone() }),
    });
    let plan = LogicalPlanBuilder::from(j1).union(extension)?.build()?;

    let unparser = Unparser::default()
        .with_extension_unparsers(vec![Arc::new(MockCteWritingUnparser {})]);
    assert_eq!(
        unparser.plan_to_sql(&plan)?.to_string(),
        "SELECT j1.j1_id, j1.j1_string FROM j1 UNION ALL \
         SELECT * FROM (WITH c AS (SELECT 1 AS j1_id, 'x' AS j1_string) SELECT * FROM c)"
    );
    Ok(())
}

/// A nested union whose grouping the flat form already states stays flat: one
/// that comes first groups left to right anyway, and one with the enclosing
/// union's own quantifier is associative with it. Scoping either would add a
/// derived table whose duplicate column names some engines refuse.
#[test]
fn test_nested_union_that_groups_alike_stays_flat() -> Result<()> {
    let s = int32_schema(&["x"]);
    let scan = |name: &str| table_scan(Some(name), &s, None)?.build();
    let first = LogicalPlanBuilder::from(scan("a")?)
        .union_distinct(scan("b")?)?
        .build()?;
    let plan = LogicalPlanBuilder::from(first).union(scan("c")?)?.build()?;
    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM a UNION SELECT * FROM b UNION ALL SELECT * FROM c"
    );

    let same = LogicalPlanBuilder::from(scan("b")?)
        .union(scan("c")?)?
        .build()?;
    let plan = LogicalPlan::Union(Union::try_new_with_loose_types(vec![
        Arc::new(scan("a")?),
        Arc::new(same),
    ])?);
    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM a UNION ALL SELECT * FROM b UNION ALL SELECT * FROM c"
    );
    Ok(())
}

/// A quantifier that differs anywhere in a nested union's exposed chain, not
/// only at its top, scopes the input: flat, `a UNION ALL b UNION c UNION ALL d`
/// would deduplicate `a` too.
#[test]
fn test_union_input_with_a_mixed_quantifier_below_its_top_is_scoped() -> Result<()> {
    let s = int32_schema(&["x"]);
    let scan = |name: &str| table_scan(Some(name), &s, None)?.build();
    let b_or_c = LogicalPlanBuilder::from(scan("b")?)
        .union_distinct(scan("c")?)?
        .build()?;
    let nested = LogicalPlanBuilder::from(b_or_c)
        .union(scan("d")?)?
        .build()?;
    let plan = LogicalPlan::Union(Union::try_new_with_loose_types(vec![
        Arc::new(scan("a")?),
        Arc::new(nested),
    ])?);
    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT * FROM a UNION ALL SELECT * FROM (SELECT * FROM b UNION SELECT * FROM c UNION ALL SELECT * FROM d)"
    );
    Ok(())
}

/// A sort above a union orders the union's output, whose columns carry no
/// relation: a key the plan qualifies with an input's table is written bare,
/// since `ORDER BY "u"."a"` after a `UNION` names a table out of scope.
#[test]
fn test_sort_above_union_names_the_output_column() -> Result<()> {
    let s = int32_schema(&["a"]);
    for union_distinct in [false, true] {
        let left = table_scan(Some("u"), &s, None)?;
        let right = table_scan(Some("v"), &s, None)?.build()?;
        let union = if union_distinct {
            left.union_distinct(right)?
        } else {
            left.union(right)?
        };
        let plan = union
            .sort_with_limit(vec![col("u.a").sort(true, true)], Some(2))?
            .build()?;
        let quantifier = if union_distinct { "UNION" } else { "UNION ALL" };
        assert_eq!(
            Unparser::new(&UnparserPostgreSqlDialect {})
                .plan_to_sql(&plan)?
                .to_string(),
            format!(
                r#"SELECT "a" FROM (SELECT * FROM "u" {quantifier} SELECT * FROM "v" ORDER BY "a" ASC NULLS FIRST LIMIT 2) AS "derived_sort""#
            )
        );
    }
    Ok(())
}

/// Unqualifying a sort key above a union drops only the relation: a struct
/// field read through the column keeps its path, or `s.f + 1` would sort by the
/// top-level column `f` instead. That holds when the struct column shares its
/// name with an input table (`s`), so the struct name is never mistaken for a
/// relation.
#[test]
fn test_sort_above_union_keeps_a_struct_field_path() -> Result<()> {
    let s = Schema::new(vec![
        Field::new("f", DataType::Int32, false),
        Field::new(
            "s",
            DataType::Struct(vec![Field::new("f", DataType::Int32, false)].into()),
            false,
        ),
    ]);
    let key = datafusion_functions::core::expr_fn::get_field(col("t.s"), "f") + lit(1);
    for (union_distinct, right_table) in
        [(false, "w"), (true, "w"), (false, "s"), (true, "s")]
    {
        let left = table_scan(Some("t"), &s, None)?;
        let right = table_scan(Some(right_table), &s, None)?.build()?;
        let union = if union_distinct {
            left.union_distinct(right)?
        } else {
            left.union(right)?
        };
        let sql = plan_to_sql(
            &union
                .sort_with_limit(vec![key.clone().sort(true, true)], Some(1))?
                .build()?,
        )?
        .to_string();
        let quantifier = if union_distinct { "UNION" } else { "UNION ALL" };
        assert_eq!(
            sql,
            format!(
                "SELECT f, s FROM (SELECT * FROM t {quantifier} SELECT * FROM {right_table} \
                 ORDER BY (s.f + 1) ASC NULLS FIRST LIMIT 1)"
            )
        );
    }
    Ok(())
}

/// A sort key above a `UNION` names the union's output column alone, even when
/// its relation is schema-qualified: `"u"."a"` would name a table that is out of
/// scope there, which `PostgreSQL` rejects.
#[test]
fn test_sort_above_union_drops_a_schema_qualified_relation() -> Result<()> {
    let s = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    // `distinct_twice` stacks a second `Distinct` over the union's own, which
    // the unparser folds into the same `UNION`.
    for (union_distinct, distinct_twice) in [(false, false), (true, false), (true, true)]
    {
        let left = table_scan(Some("public.u"), &s, None)?;
        let right = table_scan(Some("public.v"), &s, None)?.build()?;
        let union = if union_distinct {
            left.union_distinct(right)?
        } else {
            left.union(right)?
        };
        let union = if distinct_twice {
            union.distinct()?
        } else {
            union
        };
        let plan = union
            .sort_with_limit(vec![col("public.u.a").sort(true, true)], Some(1))?
            .build()?;
        let sql = Unparser::new(&UnparserPostgreSqlDialect {})
            .plan_to_sql(&plan)?
            .to_string();
        let quantifier = if union_distinct { "UNION" } else { "UNION ALL" };
        assert_eq!(
            sql,
            format!(
                "SELECT \"a\" FROM (SELECT * FROM \"public\".\"u\" {quantifier} \
                 SELECT * FROM \"public\".\"v\" ORDER BY \"a\" ASC NULLS FIRST LIMIT 1) \
                 AS \"derived_sort\""
            )
        );
    }
    Ok(())
}

#[test]
fn test_a_bare_scan_on_the_probe_side_of_a_semi_join_reads_as_a_bare_wildcard()
-> Result<()> {
    // The probe side sets no SELECT items of its own and is the only relation
    // of the FROM, so it reads as `*`, the way a scan unparsed on its own does,
    // rather than as an empty list a dialect such as DuckDB rejects.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(
            table_scan(Some("u"), &int32_schema(&["a"]), None)?.build()?,
            datafusion_expr::JoinType::LeftSemi,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT * FROM t WHERE EXISTS (SELECT 1 FROM u WHERE (t.a = u.a))"
    );
    Ok(())
}

#[test]
fn test_a_bare_scan_beside_a_projected_join_input_lists_its_columns() -> Result<()> {
    // The right input's projection is folded into the shared SELECT; the left
    // scan's columns go in front of it, where the plan's schema has them, and
    // a bare `*` could not stand for them beside the other relation.
    let right = table_scan(Some("u"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("u.a"), (col("u.a") * lit(2)).alias("d")])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(
            right,
            datafusion_expr::JoinType::Inner,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, u.a, (u.a * 2) AS d FROM t INNER JOIN u ON (t.a = u.a)"
    );
    Ok(())
}

#[test]
fn test_two_bare_scans_in_a_join_read_each_relation_whole() -> Result<()> {
    // Neither input lists anything, so each contributes its relation whole.
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .join_on(
            table_scan(Some("u"), &int32_schema(&["a"]), None)?.build()?,
            datafusion_expr::JoinType::Full,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, u.* FROM t FULL JOIN u ON (t.a = u.a)"
    );
    Ok(())
}

#[test]
fn test_a_bare_scan_under_a_filter_in_a_join_lists_its_columns() -> Result<()> {
    // The filter sets a predicate, not a SELECT list; the scan under it still
    // contributes its columns.
    let right = table_scan(Some("u"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("u.a"), (col("u.a") * lit(2)).alias("d")])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .filter(col("t.b").gt(lit(1)))?
        .join_on(
            right,
            datafusion_expr::JoinType::Inner,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, u.a, (u.a * 2) AS d FROM t INNER JOIN u ON (t.a = u.a) WHERE (t.b > 1)"
    );
    Ok(())
}

#[test]
fn test_two_aliased_bare_scans_in_a_join_read_each_alias_whole() -> Result<()> {
    // Each alias claims every column with a bare `*`; side by side each would
    // read both relations, so each is narrowed to its own alias.
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .alias("x")?
        .join_on(
            table_scan(Some("u"), &int32_schema(&["a"]), None)?
                .alias("y")?
                .build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("x.a").eq(col("y.a"))],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT x.*, y.* FROM t AS x INNER JOIN u AS y ON (x.a = y.a)"
    );
    Ok(())
}

#[test]
fn test_a_nested_join_of_bare_scans_reads_each_relation_whole() -> Result<()> {
    // The nested join contributes one `t.*` per relation it holds, in the
    // plan's order, ahead of the projected input's items.
    let right = table_scan(Some("w"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("w.a"), (col("w.a") * lit(2)).alias("d")])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(
            table_scan(Some("u"), &int32_schema(&["a"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .join_on(
            right,
            datafusion_expr::JoinType::Inner,
            vec![col("t.a").eq(col("w.a"))],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, u.*, w.a, (w.a * 2) AS d FROM t INNER JOIN u ON (t.a = u.a) INNER JOIN w ON (t.a = w.a)"
    );
    Ok(())
}

#[test]
fn test_a_bare_scan_on_the_right_of_an_outer_join_lists_its_columns() -> Result<()> {
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), Some(vec![0, 1]))?
        .project(vec![col("t.a"), (col("t.b") + lit(1)).alias("c")])?
        .join_on(
            table_scan(Some("u"), &int32_schema(&["a"]), None)?.build()?,
            datafusion_expr::JoinType::Right,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.a, (t.b + 1) AS c, u.* FROM t RIGHT OUTER JOIN u ON (t.a = u.a)"
    );
    Ok(())
}

#[test]
fn test_an_aggregate_with_no_projection_lists_group_keys_before_aggregates() -> Result<()>
{
    // The plan's schema has the group keys first; a consumer reading by position,
    // and a `g.*` over this SELECT as a derived table, depend on that order.
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .aggregate(vec![col("t.a")], vec![sum(col("t.b"))])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.a, sum(t.b) FROM t GROUP BY t.a"
    );

    // Aliased and joined to a bare scan, the derived table's columns are read
    // whole through its alias, in the order the plan's schema has them.
    let grouped = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .aggregate(vec![col("t.a")], vec![sum(col("t.b"))])?
        .alias("g")?
        .build()?;
    let plan = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .join_on(
            grouped,
            datafusion_expr::JoinType::Inner,
            vec![col("u.a").eq(col("g.a"))],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT u.*, g.* FROM u INNER JOIN (SELECT t.a, sum(t.b) AS "sum(t.b)" FROM t GROUP BY t.a) AS g ON (u.a = g.a)"#
    );
    Ok(())
}

/// A column named like its own table is no reason to keep a dangling qualifier: the
/// derived table encloses `t`, whatever its columns are called.
#[test]
fn test_dangling_qualifier_is_stripped_when_a_column_shares_the_table_name() -> Result<()>
{
    let schema = Schema::new(vec![
        Field::new("t", DataType::Int32, false),
        Field::new("id", DataType::Int32, false),
    ]);
    let plan = LogicalPlanBuilder::from(
        table_scan(Some("t"), &schema, Some(vec![0, 1]))?.build()?,
    )
    .project(vec![col("t"), col("id")])?
    .project(vec![col("id")])?
    .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT id FROM (SELECT t.t, t.id FROM t) AS t"
    );
    Ok(())
}

#[test]
fn test_a_join_input_with_no_columns_contributes_nothing_beside_another() -> Result<()> {
    // A scan projected to no columns gets the `SELECT 1` placeholder on its own;
    // beside a relation with columns that placeholder would be a column the plan
    // does not have.
    let plan = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .join_on(
            table_scan(Some("t"), &int32_schema(&["a", "b"]), Some(vec![]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;

    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT u.* FROM u INNER JOIN t ON true");

    // Two inputs with no columns keep the placeholder, as a projection of
    // nothing does.
    let plan = table_scan(Some("u"), &int32_schema(&["a"]), Some(vec![]))?
        .join_on(
            table_scan(Some("t"), &int32_schema(&["a", "b"]), Some(vec![]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;

    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT 1 FROM u INNER JOIN t ON true");
    Ok(())
}

#[test]
fn test_a_nested_join_holding_a_column_less_input_keeps_qualified_wildcards() -> Result<()>
{
    // The nested join's FROM holds `t`, projected to no columns; a bare `*` for
    // the outer list would read `t`'s columns too, so each relation with columns
    // is read through its own `t.*`.
    let plan = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .join_on(
            table_scan(Some("t"), &int32_schema(&["a", "b"]), Some(vec![]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .join_on(
            table_scan(Some("w"), &int32_schema(&["a"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![col("u.a").eq(col("w.a"))],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT u.*, w.* FROM u INNER JOIN t ON true INNER JOIN w ON (u.a = w.a)"
    );
    Ok(())
}

/// An aliased projection item is swept like an unnamed one.
#[test]
fn test_dangling_qualifier_is_stripped_under_a_column_alias() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("age", DataType::Int32, false),
    ]);
    let plan = LogicalPlanBuilder::from(
        table_scan(Some("t1"), &schema, Some(vec![0, 1]))?.build()?,
    )
    .project(vec![col("id"), col("age")])?
    .project(vec![col("id").alias("x")])?
    .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT id AS x FROM (SELECT t1.id, t1.age FROM t1) AS t1"
    );
    Ok(())
}

#[test]
fn test_bare_scans_joined_with_using_keep_both_key_columns() -> Result<()> {
    // `USING` merges the key column under a bare `*`, while the plan keeps `t.a`
    // and `u.a` apart; each relation read whole keeps its own.
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .join_using(
            table_scan(Some("u"), &int32_schema(&["a"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![Column::from("a")],
        )?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, u.* FROM t INNER JOIN u USING(a)"
    );
    Ok(())
}

#[test]
fn test_a_window_over_a_bare_scan_as_a_join_input_narrows_its_wildcard() -> Result<()> {
    // The window arm lists `*` and then the window expression; beside another
    // relation that `*` would read it too, so it is narrowed to the scan's own
    // relation while the window item is kept.
    let row_number = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("u.a").sort(true, true)],
            window_frame: WindowFrame::new(Some(false)),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
    .alias("rn");
    let windowed = table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
        .window(vec![row_number])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(windowed, datafusion_expr::JoinType::Inner, vec![lit(true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, u.*, row_number() OVER (ORDER BY u.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN u ON true"
    );
    Ok(())
}

#[test]
fn test_a_window_over_a_derived_input_as_a_join_input_reads_the_derived_alias()
-> Result<()> {
    // The window arm derives a projection or a limit under it as
    // `derived_window_input`; the input's `*` beside another relation is
    // narrowed to that alias, since the plan's own relation is hidden inside.
    fn row_number_over_a() -> Expr {
        Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
            params: WindowFunctionParams {
                args: vec![],
                partition_by: vec![],
                order_by: vec![col("u.a").sort(true, true)],
                window_frame: WindowFrame::new(Some(false)),
                null_treatment: None,
                distinct: false,
                filter: None,
            },
        }))
        .alias("rn")
    }
    let windowed = table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
        .project(vec![col("u.a")])?
        .window(vec![row_number_over_a()])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(windowed, datafusion_expr::JoinType::Inner, vec![lit(true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, derived_window_input.*, row_number() OVER (ORDER BY derived_window_input.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN (SELECT u.a FROM u) AS derived_window_input ON true"
    );

    let windowed = table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
        .limit(0, Some(10))?
        .window(vec![row_number_over_a()])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(windowed, datafusion_expr::JoinType::Inner, vec![lit(true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, derived_window_input.*, row_number() OVER (ORDER BY derived_window_input.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN (SELECT * FROM u LIMIT 10) AS derived_window_input ON true"
    );
    Ok(())
}

fn row_number_over_u_a() -> Expr {
    Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("u.a").sort(true, true)],
            window_frame: WindowFrame::new(Some(false)),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }))
}

#[test]
fn test_a_filtered_window_over_a_derived_input_as_a_join_input_reads_the_derived_alias()
-> Result<()> {
    // A filter above the window leaves the window arm deriving its input as
    // `derived_window_input`; the input's `*` is narrowed to that alias, not to
    // the relation hidden inside it.
    let windowed = table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
        .project(vec![col("u.a")])?
        .window(vec![row_number_over_u_a().alias("rn")])?
        .filter(lit(true))?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(windowed, datafusion_expr::JoinType::Inner, vec![lit(true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, derived_window_input.*, row_number() OVER (ORDER BY derived_window_input.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN (SELECT u.a FROM u) AS derived_window_input ON true QUALIFY true"
    );
    Ok(())
}

#[test]
fn test_a_window_with_a_qualified_alias_as_a_join_input_reads_only_its_input_relations()
-> Result<()> {
    // The window's output qualified as `x.rn` is named by its own item; `x` is
    // not a relation of the FROM, so the input's `*` reads only the window's
    // input relations.
    let windowed = table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
        .window(vec![row_number_over_u_a().alias_qualified(Some("x"), "rn")])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(windowed, datafusion_expr::JoinType::Inner, vec![lit(true)])?
        .build()?;

    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, u.*, row_number() OVER (ORDER BY u.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN u ON true"
    );
    Ok(())
}

#[test]
fn test_a_sorted_or_distinct_window_as_a_join_input_reads_only_its_input_relations()
-> Result<()> {
    // A sort or a `DISTINCT` above the window folds into the same SELECT as the
    // window, so the input's `*` is still narrowed to what lies below the
    // window: the alias of a derived input, and never the qualifier of the
    // window's own output.
    let derived = || -> Result<LogicalPlanBuilder> {
        table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
            .project(vec![col("u.a")])?
            .window(vec![row_number_over_u_a().alias("rn")])
    };
    let qualified = || -> Result<LogicalPlanBuilder> {
        table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
            .window(vec![row_number_over_u_a().alias_qualified(Some("x"), "rn")])
    };
    let joined_to_t = |windowed: LogicalPlan| -> Result<String> {
        let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
            .join_on(windowed, datafusion_expr::JoinType::Inner, vec![lit(true)])?
            .build()?;
        Ok(plan_to_sql(&plan)?.to_string())
    };

    assert_snapshot!(
        joined_to_t(derived()?.sort(vec![col("rn").sort(true, true)])?.build()?)?,
        @"SELECT t.*, derived_window_input.*, row_number() OVER (ORDER BY derived_window_input.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN (SELECT u.a FROM u) AS derived_window_input ON true"
    );
    assert_snapshot!(
        joined_to_t(derived()?.distinct()?.build()?)?,
        @"SELECT DISTINCT t.*, derived_window_input.*, row_number() OVER (ORDER BY derived_window_input.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN (SELECT u.a FROM u) AS derived_window_input ON true"
    );
    assert_snapshot!(
        joined_to_t(qualified()?.sort(vec![col("u.a").sort(true, true)])?.build()?)?,
        @"SELECT t.*, u.*, row_number() OVER (ORDER BY u.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN u ON true"
    );
    assert_snapshot!(
        joined_to_t(qualified()?.distinct()?.build()?)?,
        @"SELECT DISTINCT t.*, u.*, row_number() OVER (ORDER BY u.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN u ON true"
    );
    Ok(())
}

/// A struct field path over an un-aliased derived table keeps its path and loses only
/// the qualifier the derived table encloses. Dropping the qualifier changes the name
/// the engine would give the output, so it is aliased back to the plan's own name.
#[test]
fn test_dangling_qualifier_leaves_a_field_path_in_place() -> Result<()> {
    let schema = Schema::new(vec![Field::new(
        "metadata",
        DataType::Struct(arrow::datatypes::Fields::from(vec![Field::new(
            "product",
            DataType::Utf8,
            true,
        )])),
        true,
    )]);
    let plan =
        LogicalPlanBuilder::from(table_scan(Some("t"), &schema, Some(vec![0]))?.build()?)
            .project(vec![col("metadata")])?
            .project(vec![datafusion_functions::core::expr_fn::get_field(
                col("metadata"),
                "product",
            )])?
            .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT "metadata".product AS "t.metadata[product]" FROM (SELECT t."metadata" FROM t) AS t"#
    );
    Ok(())
}

#[test]
fn test_a_window_under_a_semi_or_anti_join_as_a_join_input_reads_only_its_input_relations()
-> Result<()> {
    // A semi or anti join forwards its probe's list, `*` and the window item
    // included, so the `*` is narrowed to what lies below the probe's window:
    // the alias of a derived input, and never the qualifier of the window's own
    // output. The probe is the right input of a RIGHT SEMI or RIGHT ANTI join.
    let derived = || -> Result<LogicalPlan> {
        table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
            .project(vec![col("u.a")])?
            .window(vec![row_number_over_u_a().alias("rn")])?
            .build()
    };
    let qualified = || -> Result<LogicalPlan> {
        table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
            .window(vec![row_number_over_u_a().alias_qualified(Some("x"), "rn")])?
            .build()
    };
    let v = || -> Result<LogicalPlan> {
        table_scan(Some("v"), &int32_schema(&["c"]), None)?.build()
    };
    let joined_to_t = |input: LogicalPlan| -> Result<String> {
        let plan = LogicalPlanBuilder::from(input)
            .join_on(
                table_scan(Some("t"), &int32_schema(&["d"]), None)?.build()?,
                datafusion_expr::JoinType::Inner,
                vec![lit(true)],
            )?
            .build()?;
        Ok(plan_to_sql(&plan)?.to_string())
    };
    let semi = |probe: LogicalPlan, join_type| -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(probe)
            .join_on(v()?, join_type, vec![lit(true)])?
            .build()
    };
    let right_semi = |probe: LogicalPlan, join_type| -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(v()?)
            .join_on(probe, join_type, vec![lit(true)])?
            .build()
    };

    assert_snapshot!(
        joined_to_t(semi(derived()?, datafusion_expr::JoinType::LeftSemi)?)?,
        @"SELECT derived_window_input.*, row_number() OVER (ORDER BY derived_window_input.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn, t.* FROM (SELECT u.a FROM u) AS derived_window_input INNER JOIN t ON true WHERE EXISTS (SELECT 1 FROM v WHERE true)"
    );
    assert_snapshot!(
        joined_to_t(semi(qualified()?, datafusion_expr::JoinType::LeftAnti)?)?,
        @"SELECT u.*, row_number() OVER (ORDER BY u.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn, t.* FROM u INNER JOIN t ON true WHERE NOT EXISTS (SELECT 1 FROM v WHERE true)"
    );
    assert_snapshot!(
        joined_to_t(right_semi(derived()?, datafusion_expr::JoinType::RightAnti)?)?,
        @"SELECT derived_window_input.*, row_number() OVER (ORDER BY derived_window_input.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn, t.* FROM (SELECT u.a FROM u) AS derived_window_input INNER JOIN t ON true WHERE NOT EXISTS (SELECT 1 FROM v WHERE true)"
    );
    assert_snapshot!(
        joined_to_t(right_semi(qualified()?, datafusion_expr::JoinType::RightSemi)?)?,
        @"SELECT u.*, row_number() OVER (ORDER BY u.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn, t.* FROM u INNER JOIN t ON true WHERE EXISTS (SELECT 1 FROM v WHERE true)"
    );
    Ok(())
}

/// A correlated reference in an aliased projection item binds in the enclosing
/// query, so its qualifier is not dangling in the subquery's own `FROM`.
#[test]
fn test_correlated_reference_keeps_its_qualifier_under_an_alias()
-> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT (SELECT j1.j1_id AS x FROM j2 LIMIT 1) FROM j1",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT (SELECT j1.j1_id AS x FROM j2 LIMIT 1) FROM j1",
    );
    Ok(())
}

#[test]
fn test_a_derived_window_input_under_a_no_op_limit_or_an_empty_window_reads_the_derived_alias()
-> Result<()> {
    // A limit that bounds nothing folds into the window's SELECT, and a window
    // with no expressions lists a lone `*`; either way that `*` reads the table
    // the window arm derives, not the relation hidden inside it.
    let joined_to_t = |windowed: LogicalPlan| -> Result<String> {
        let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
            .join_on(windowed, datafusion_expr::JoinType::Inner, vec![lit(true)])?
            .build()?;
        Ok(plan_to_sql(&plan)?.to_string())
    };

    assert_snapshot!(
        joined_to_t(
            table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
                .project(vec![col("u.a")])?
                .window(vec![row_number_over_u_a().alias("rn")])?
                .limit(0, None)?
                .build()?
        )?,
        @"SELECT t.*, derived_window_input.*, row_number() OVER (ORDER BY derived_window_input.a ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rn FROM t INNER JOIN (SELECT u.a FROM u) AS derived_window_input ON true"
    );
    assert_snapshot!(
        joined_to_t(
            table_scan(Some("u"), &int32_schema(&["a", "b"]), None)?
                .project(vec![col("u.b")])?
                .window(Vec::<Expr>::new())?
                .build()?
        )?,
        @"SELECT t.*, derived_window_input.* FROM t INNER JOIN (SELECT u.b FROM u) AS derived_window_input ON true"
    );
    Ok(())
}

/// A local column read through an un-aliased derived table loses the qualifier the
/// derived table encloses, even when a correlated reference in the same `SELECT`
/// spells its qualifier the same way: `t.j2_id` is the derived table's, `t.j1_string`
/// is the enclosing query's, and only the latter keeps `t`.
#[test]
fn test_local_and_correlated_references_sharing_a_qualifier_are_told_apart()
-> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT (SELECT t.j2_id FROM (SELECT t.j2_id FROM j2 AS t) WHERE t.j1_string = 'x') FROM j1 AS t",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT (SELECT j2_id FROM (SELECT t.j2_id FROM j2 AS t) AS derived_projection WHERE (t.j1_string = 'x')) FROM j1 AS t",
    );
    Ok(())
}

/// `main.l` aliased as `t`, which a dialect qualifying by table name alone
/// addresses by the same `t` as an unaliased `other.t`.
fn main_l_aliased_as_t(columns: &[&str]) -> Result<LogicalPlan> {
    table_scan(Some("main.l"), &int32_schema(columns), None)?
        .alias("t")?
        .build()
}

#[test]
fn test_join_inputs_answering_to_one_qualifier_read_through_a_bare_wildcard() -> Result<()>
{
    // `main.l AS t` and `other.t` both answer to `t`, so `t.*, t.*` would read
    // both relations twice (SQLite) or be refused as ambiguous (DuckDB). Each
    // input reads its relations whole and no join merges a column, so a bare
    // `*` reads exactly the plan's columns, in its order.
    let plan = LogicalPlanBuilder::from(main_l_aliased_as_t(&["a"])?)
        .join_on(
            table_scan(Some("other.t"), &int32_schema(&["b"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT * FROM "main".l AS t INNER JOIN "other".t ON true"#
    );
    assert_snapshot!(
        Unparser::new(&SqliteDialect {}).plan_to_sql(&plan)?,
        @"SELECT * FROM `main`.`l` AS `t` INNER JOIN `other`.`t` ON true"
    );

    // Unaliased relations of two schemas collide the same way.
    let plan = table_scan(Some("s1.t"), &int32_schema(&["a"]), None)?
        .join_on(
            table_scan(Some("s2.t"), &int32_schema(&["b"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT * FROM s1.t INNER JOIN s2.t ON true"
    );

    // With a third relation between them, and with the colliding relation
    // inside a nested join on the right, the join that lists all of them sees
    // the collision.
    let plan = LogicalPlanBuilder::from(main_l_aliased_as_t(&["a"])?)
        .join_on(
            table_scan(Some("u"), &int32_schema(&["c"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .join_on(
            table_scan(Some("other.t"), &int32_schema(&["b"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT * FROM "main".l AS t INNER JOIN u ON true INNER JOIN "other".t ON true"#
    );
    let plan = LogicalPlanBuilder::from(main_l_aliased_as_t(&["a"])?)
        .join_on(
            table_scan(Some("other.t"), &int32_schema(&["b"]), None)?
                .join_on(
                    table_scan(Some("u"), &int32_schema(&["c"]), None)?.build()?,
                    datafusion_expr::JoinType::Inner,
                    vec![lit(true)],
                )?
                .build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT * FROM "main".l AS t INNER JOIN ("other".t INNER JOIN u ON true) ON true"#
    );
    Ok(())
}

/// A correlated reference read through an array subscript binds in the enclosing
/// query, so it keeps its qualifier in the subquery's projection and `ORDER BY`:
/// `array_col[1]` alone would read the subquery's own row.
#[test]
fn test_correlated_array_subscript_keeps_its_qualifier() -> Result<(), DataFusionError> {
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT (SELECT o.array_col[1] FROM unnest_table AS i LIMIT 1) FROM unnest_table AS o",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT (SELECT o.array_col[1] FROM unnest_table AS i LIMIT 1) FROM unnest_table AS o",
    );
    roundtrip_statement_with_dialect_helper!(
        sql: "SELECT (SELECT i.array_col FROM unnest_table AS i ORDER BY o.array_col[1] LIMIT 1) FROM unnest_table AS o",
        parser_dialect: GenericDialect {},
        unparser_dialect: UnparserDefaultDialect {},
        expected: @"SELECT (SELECT i.array_col FROM unnest_table AS i ORDER BY o.array_col[1] ASC NULLS LAST LIMIT 1) FROM unnest_table AS o",
    );
    Ok(())
}

#[test]
fn test_join_inputs_answering_to_one_qualifier_are_refused_where_a_bare_wildcard_misreads()
-> Result<()> {
    let refused = |plan: &LogicalPlan| -> String {
        match plan_to_sql(plan) {
            Ok(sql) => panic!("expected a refusal, got: {sql}"),
            Err(e) => e.to_string(),
        }
    };
    let collision =
        "reads t.* is not supported when more than one relation of its FROM answers to t";

    // `USING` merges the key a bare `*` reads once, where the plan keeps both.
    let plan = LogicalPlanBuilder::from(main_l_aliased_as_t(&["k", "a"])?)
        .join_using(
            table_scan(Some("other.t"), &int32_schema(&["k", "b"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![Column::from("k")],
        )?
        .build()?;
    assert_contains!(refused(&plan), collision);

    // A column-less input: a bare `*` would read its hidden columns.
    let plan = LogicalPlanBuilder::from(main_l_aliased_as_t(&["a"])?)
        .join_on(
            table_scan(Some("other.t"), &int32_schema(&["b"]), Some(vec![]))?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    assert_contains!(refused(&plan), collision);

    // An input listing its own columns: a bare `*` would read the columns it
    // leaves out, and `t.*` beside `t.b` reads both relations.
    let plan = LogicalPlanBuilder::from(main_l_aliased_as_t(&["a"])?)
        .join_on(
            table_scan(Some("other.t"), &int32_schema(&["b", "c"]), None)?
                .project(vec![col("other.t.b")])?
                .build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    assert_contains!(refused(&plan), collision);
    Ok(())
}

#[test]
fn test_an_unqualified_wildcard_expr_in_a_join_input_reads_only_that_input() -> Result<()>
{
    // A projection built directly can list `Expr::Wildcard`, which is rendered as
    // an expression item rather than a `SelectItem::Wildcard`; beside another
    // relation it is narrowed to the projection's own relation all the same,
    // alone or among the projection's other items, on either side.
    #[expect(deprecated, reason = "Expr::Wildcard is still constructible")]
    let wildcard = Expr::Wildcard {
        qualifier: None,
        options: Box::new(datafusion_expr::expr::WildcardOptions::default()),
    };
    let u = table_scan(Some("u"), &int32_schema(&["b"]), None)?.build()?;
    let projected = LogicalPlan::Projection(Projection::try_new_with_schema(
        vec![wildcard.clone()],
        Arc::new(u.clone()),
        Arc::clone(u.schema()),
    )?);

    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(
            projected.clone(),
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, u.* FROM t INNER JOIN u ON true"
    );

    let plan = LogicalPlanBuilder::from(projected)
        .join_on(
            table_scan(Some("t"), &int32_schema(&["a"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT u.*, t.* FROM u INNER JOIN t ON true"
    );

    let mixed_schema = DFSchema::new_with_metadata(
        vec![
            (
                Some(TableReference::bare("u")),
                Arc::new(Field::new("b", DataType::Int32, false)),
            ),
            (None, Arc::new(Field::new("c", DataType::Int32, false))),
        ],
        arrow::datatypes::Metadata::default(),
    )?;
    let mixed = LogicalPlan::Projection(Projection::try_new_with_schema(
        vec![wildcard, (col("u.b") + lit(1)).alias("c")],
        Arc::new(u),
        Arc::new(mixed_schema),
    )?);
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(mixed, datafusion_expr::JoinType::Inner, vec![lit(true)])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT t.*, u.*, (u.b + 1) AS c FROM t INNER JOIN u ON true"
    );
    Ok(())
}

#[test]
fn test_an_alias_over_a_join_as_a_join_input_reads_every_relation_it_holds() -> Result<()>
{
    // The alias renames only the first relation of the join it is put on, so the
    // input's relations are read under the names the FROM gives them: `j` for
    // `t`, and `u` as it was scanned.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(
            table_scan(Some("u"), &int32_schema(&["b"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .alias("j")?
        .join_on(
            table_scan(Some("w"), &int32_schema(&["c"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT j.*, u.*, w.* FROM t AS j INNER JOIN u ON true INNER JOIN w ON true"
    );
    Ok(())
}

#[test]
fn test_a_mark_join_read_through_a_wildcard_as_a_join_input_is_refused() -> Result<()> {
    // A mark join lists its probe's columns but not the mark it adds
    // (spiceai/spiceai#15220), so its relations read whole would lack the mark
    // the plan's schema has.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .join_on(
            table_scan(Some("u"), &int32_schema(&["b"]), None)?.build()?,
            datafusion_expr::JoinType::LeftMark,
            vec![lit(true)],
        )?
        .join_on(
            table_scan(Some("w"), &int32_schema(&["c"]), None)?.build()?,
            datafusion_expr::JoinType::Inner,
            vec![lit(true)],
        )?
        .build()?;
    let err = match plan_to_sql(&plan) {
        Ok(sql) => panic!("expected a refusal, got: {sql}"),
        Err(e) => e.to_string(),
    };
    assert_contains!(err, "the mark it adds is not among them");
    Ok(())
}

/// A struct field path over a derived table that no rescoping reaches (a `LIMIT`
/// input) loses only the qualifier the derived table encloses, and keeps its path.
/// One whose qualifier the `FROM` does name keeps it.
#[test]
fn test_field_path_over_a_limit_input_is_judged_by_its_column() -> Result<()> {
    let schema = Schema::new(vec![Field::new(
        "metadata",
        DataType::Struct(arrow::datatypes::Fields::from(vec![Field::new(
            "product",
            DataType::Utf8,
            true,
        )])),
        true,
    )]);
    let plan = LogicalPlanBuilder::from(table_scan(Some("t"), &schema, None)?.build()?)
        .limit(0, Some(1))?
        .project(vec![datafusion_functions::core::expr_fn::get_field(
            col("metadata"),
            "product",
        )])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_limit."metadata".product AS "t.metadata[product]" FROM t AS derived_limit LIMIT 1"#
    );

    let statement = generate_round_trip_statement(
        GenericDialect {},
        "SELECT u.struct_col.field1 FROM (SELECT * FROM unnest_table LIMIT 1) AS u",
    );
    assert_snapshot!(
        statement,
        @"SELECT u.struct_col.field1 FROM (SELECT unnest_table.array_col, unnest_table.struct_col FROM unnest_table LIMIT 1) AS u"
    );
    Ok(())
}

/// A projection that renames the outputs of an ordered, limited aggregate sits
/// above the `Limit`, as a Substrait plan's root names do. The aggregate's
/// projection becomes a derived table, `derived_limit`, that names every output
/// (the unaliased `sum(t.v)` too, which an engine would otherwise name itself),
/// and the `ORDER BY` and `LIMIT` go on the `SELECT` over it, keyed by the
/// derived table's qualified columns.
#[test]
fn test_projection_over_limit_over_sorted_projection_reads_a_named_derived_table()
-> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(vec![col("t.k")], vec![sum(col("t.v"))])?
        .project(vec![col("t.k"), col("sum(t.v)")])?
        .sort(vec![col("sum(t.v)").sort(false, true)])?
        .limit(0, Some(10))?
        .project(vec![col("t.k").alias("K"), col("sum(t.v)").alias("S")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_limit.k AS "K", derived_limit."sum(t.v)" AS "S" FROM (SELECT t.k, sum(t.v) AS "sum(t.v)" FROM t GROUP BY t.k) AS derived_limit ORDER BY derived_limit."sum(t.v)" DESC NULLS FIRST LIMIT 10"#
    );
    Ok(())
}

/// The same without a limit: a projection renaming the outputs of a sorted
/// projection over a join reads that projection as a named derived table, with
/// the `ORDER BY` on the outer `SELECT`, since a derived table's order does not
/// reach the query selecting from it.
#[test]
fn test_renaming_projection_over_sorted_projection_reads_a_named_derived_table()
-> Result<()> {
    let t1 = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Utf8, false),
    ]);
    let t2 = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("c", DataType::Utf8, false),
    ]);
    let plan = table_scan(Some("t1"), &t1, None)?
        .join(
            table_scan(Some("t2"), &t2, None)?.build()?,
            datafusion_expr::JoinType::Inner,
            (vec!["t1.a"], vec!["t2.a"]),
            None,
        )?
        .project(vec![col("t1.b"), col("t2.c")])?
        .sort(vec![col("t1.b").sort(true, false)])?
        .project(vec![col("t1.b").alias("B"), col("t2.c").alias("C")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_sort.b AS "B", derived_sort.c AS "C" FROM (SELECT t1.b, t2.c FROM t1 INNER JOIN t2 ON t1.a = t2.a) AS derived_sort ORDER BY derived_sort.b ASC NULLS LAST"#
    );
    Ok(())
}

/// A rename that takes the name of a different column a sort key reads cannot
/// capture the key: the key is written qualified by the derived table
/// (`derived_sort.k`), which no engine resolves to an output alias, even one that
/// resolves a bare `ORDER BY` name to the alias first (DuckDB, PostgreSQL).
#[test]
fn test_rename_capturing_a_sort_key_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.k"), col("t.v")])?
        .sort(vec![col("t.k").sort(true, false)])?
        .project(vec![col("t.v").alias("K")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_sort.v AS "K" FROM (SELECT t.k, t.v FROM t) AS derived_sort ORDER BY derived_sort.k ASC NULLS LAST"#
    );
    Ok(())
}

/// A filter above the projection reads the limited rows, and a `WHERE` in the
/// `SELECT` the limit lands in would run before it. The limit is not moved
/// under the projection there, and the plan is unparsed as it was before.
#[test]
fn test_filter_over_projection_over_limit_keeps_the_limit_scoped() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.k"), col("t.v")])?
        .sort(vec![col("t.v").sort(true, false)])?
        .limit(0, Some(3))?
        .project(vec![col("t.k").alias("K")])?
        .filter(col("K").gt(lit(1)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT t.k AS "K" FROM (SELECT t.k, t.v FROM t ORDER BY t.v ASC NULLS LAST LIMIT 3) AS t WHERE (t.k > 1)"#
    );
    Ok(())
}

/// A sort above the projection orders the limited rows. Putting the limit on the
/// query that sort's `ORDER BY` is on would pick the rows by the outer order
/// instead, so the projection and its limit stay in a derived table of their
/// own, where the limit's own `ORDER BY` picks the rows.
#[test]
fn test_sort_over_projection_over_limit_keeps_the_limit_scoped() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.k"), col("t.v")])?
        .sort(vec![col("t.v").sort(true, false)])?
        .limit(0, Some(3))?
        .project(vec![col("t.k").alias("K")])?
        .sort(vec![col("K").sort(false, false)])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_sort."K" FROM (SELECT derived_limit.k AS "K", derived_limit.k FROM (SELECT t.k, t.v FROM t) AS derived_limit ORDER BY derived_limit.v ASC NULLS LAST LIMIT 3) AS derived_sort ORDER BY derived_sort.k DESC NULLS LAST"#
    );
    Ok(())
}

/// The capture is judged by the names the dialect writes. BigQuery writes the
/// alias `x*` as `x_42`, the name of the column the sort key reads, yet the
/// alias cannot capture the key there although the two plan names differ: the
/// sorted rows are read from a named derived table, with the key qualified by
/// it, in that dialect as in the default one, which writes the names apart.
#[test]
fn test_rename_capturing_a_sort_key_is_judged_by_emitted_names() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("x_42", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.x_42"), col("t.v")])?
        .sort(vec![col("t.x_42").sort(true, false)])?
        .project(vec![col("t.v").alias("x*")])?
        .build()?;
    assert_snapshot!(
        Unparser::new(&BigQueryDialect {}).plan_to_sql(&plan)?,
        @"SELECT `derived_sort`.`v` AS `x_42` FROM (SELECT `t`.`x_42`, `t`.`v` FROM `t`) AS `derived_sort` ORDER BY `derived_sort`.`x_42` ASC NULLS LAST"
    );
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_sort.v AS "x*" FROM (SELECT t.x_42, t.v FROM t) AS derived_sort ORDER BY derived_sort.x_42 ASC NULLS LAST"#
    );
    Ok(())
}

/// A `DISTINCT` above the projection deduplicates the limited rows. Folding the
/// limit into the `SELECT DISTINCT` would deduplicate first and limit after, so
/// over `[1, 1, 2]` with `LIMIT 2` the statement would return two rows where the
/// plan returns one. The limit stays in its derived table.
#[test]
fn test_distinct_over_projection_over_limit_keeps_the_limit_scoped() -> Result<()> {
    let schema = Schema::new(vec![Field::new("k", DataType::Int32, false)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.k")])?
        .sort(vec![col("t.k").sort(true, false)])?
        .limit(0, Some(2))?
        .project(vec![col("t.k").alias("s")])?
        .distinct()?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT DISTINCT t.k AS s FROM (SELECT t.k FROM t ORDER BY t.k ASC NULLS LAST LIMIT 2) AS t"
    );
    Ok(())
}

/// A sort key reading a volatile output (`r + 1` over `random() AS r`) reads it
/// from the derived table that computes it once per row, so the rows are ordered
/// by the value they show, not by a second draw.
#[test]
fn test_rename_over_a_volatile_sort_key_output_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![Field::new("k", DataType::Int32, false)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![random().alias("r")])?
        .sort(vec![(col("r") + lit(1)).sort(true, false)])?
        .limit(0, Some(10))?
        .project(vec![col("r").alias("s")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_limit.r AS s FROM (SELECT random() AS r FROM t) AS derived_limit ORDER BY (derived_limit.r + 1) ASC NULLS LAST LIMIT 10"
    );
    Ok(())
}

/// A computed inner output with no alias of its own is named by its display
/// name, which a sort key reads it by. The derived table names it so
/// (`AS "t.k + Int32(1)"`), and the key and the rename both read that column.
#[test]
fn test_rename_of_an_unaliased_computed_output_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![Field::new("k", DataType::Int32, false)]);
    let sorted = || -> Result<LogicalPlanBuilder> {
        table_scan(Some("t"), &schema, None)?
            .project(vec![col("t.k") + lit(1)])?
            .sort(vec![col("t.k + Int32(1)").sort(true, false)])
    };
    let plan = sorted()?
        .project(vec![col("t.k + Int32(1)").alias("s")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_sort."t.k + Int32(1)" AS s FROM (SELECT (t.k + 1) AS "t.k + Int32(1)" FROM t) AS derived_sort ORDER BY derived_sort."t.k + Int32(1)" ASC NULLS LAST"#
    );
    let plan = sorted()?
        .limit(0, Some(10))?
        .project(vec![col("t.k + Int32(1)").alias("s")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_limit."t.k + Int32(1)" AS s FROM (SELECT (t.k + 1) AS "t.k + Int32(1)" FROM t) AS derived_limit ORDER BY derived_limit."t.k + Int32(1)" ASC NULLS LAST LIMIT 10"#
    );
    Ok(())
}

/// A rename next to the output it renames reads both from the derived table,
/// which evaluates `random() AS r` once per row, so `r` and `s` are one value
/// under two names, as the plan shows.
#[test]
fn test_rename_beside_a_volatile_output_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![Field::new("k", DataType::Int32, false)]);
    let sorted = || -> Result<LogicalPlanBuilder> {
        table_scan(Some("t"), &schema, None)?
            .project(vec![random().alias("r")])?
            .sort(vec![col("r").sort(true, false)])
    };
    let plan = sorted()?
        .project(vec![col("r"), col("r").alias("s")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_sort.r, derived_sort.r AS s FROM (SELECT random() AS r FROM t) AS derived_sort ORDER BY derived_sort.r ASC NULLS LAST"
    );
    let plan = sorted()?
        .limit(0, Some(10))?
        .project(vec![col("r"), col("r").alias("s")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_limit.r, derived_limit.r AS s FROM (SELECT random() AS r FROM t) AS derived_limit ORDER BY derived_limit.r ASC NULLS LAST LIMIT 10"
    );
    Ok(())
}

/// A projection that reads the volatile output of [`volatile_projection`] twice, and
/// the plain column beside it, over the row bounds `bound` puts on that projection.
fn volatile_output_read_twice(
    bound: impl FnOnce(LogicalPlanBuilder) -> Result<LogicalPlanBuilder>,
) -> Result<LogicalPlan> {
    bound(volatile_projection("t")?)?
        .project(vec![
            col("t.a").alias("k"),
            col("r").alias("s"),
            col("r").alias("u"),
        ])?
        .build()
}

/// MySQL and SQLite flatten a derived table into the query selecting from it and
/// evaluate a volatile output once per reference, so `s` and `u` below would differ.
/// Neither flattens it while the row limit is beside the volatile call and on the
/// query above, so the bounds stay inside and the `ORDER BY` and `LIMIT` are restated.
#[test]
fn test_row_limit_stays_beside_a_volatile_output_where_the_engine_flattens() -> Result<()>
{
    let plan = volatile_output_read_twice(|rows| {
        rows.sort(vec![col("t.a").sort(true, false)])?
            .limit(0, Some(10))
    })?;
    assert_snapshot!(
        Unparser::new(&UnparserMySqlDialect {}).plan_to_sql(&plan)?,
        @"SELECT `derived_limit`.`a` AS `k`, `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, rand() AS `r` FROM `t` ORDER BY `t`.`a` ASC LIMIT 10) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 10"
    );
    assert_snapshot!(
        Unparser::new(&SqliteDialect {}).plan_to_sql(&plan)?,
        @"SELECT `derived_limit`.`a` AS `k`, `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, random() AS `r` FROM `t` ORDER BY `t`.`a` ASC NULLS LAST LIMIT 10) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC NULLS LAST LIMIT 10"
    );
    // A dialect opts in by answering for its engine, not by its name.
    let flattening = CustomDialectBuilder::new()
        .with_derived_table_evaluates_volatile_outputs_once(false)
        .build();
    assert_snapshot!(
        Unparser::new(&flattening).plan_to_sql(&plan)?,
        @"SELECT derived_limit.a AS k, derived_limit.r AS s, derived_limit.r AS u FROM (SELECT t.a, random() AS r FROM t ORDER BY t.a ASC NULLS LAST LIMIT 10) AS derived_limit ORDER BY derived_limit.a ASC NULLS LAST LIMIT 10"
    );
    // An engine that computes each output once needs no second set of bounds.
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT "derived_limit"."a" AS "k", "derived_limit"."r" AS "s", "derived_limit"."r" AS "u" FROM (SELECT "derived_limit"."a", random() AS "r" FROM "t" AS "derived_limit") AS "derived_limit" ORDER BY "derived_limit"."a" ASC NULLS LAST LIMIT 10"#
    );
    Ok(())
}

/// The derived table has already skipped the `OFFSET` rows, so the query above it
/// restates the order and the row count and skips nothing.
#[test]
fn test_row_limit_beside_a_volatile_output_skips_rows_once() -> Result<()> {
    let plan = volatile_output_read_twice(|rows| {
        rows.sort(vec![col("t.a").sort(false, true)])?
            .limit(2, Some(10))
    })?;
    assert_snapshot!(
        Unparser::new(&UnparserMySqlDialect {}).plan_to_sql(&plan)?,
        @"SELECT `derived_limit`.`a` AS `k`, `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, rand() AS `r` FROM `t` ORDER BY `t`.`a` DESC LIMIT 10 OFFSET 2) AS `derived_limit` ORDER BY `derived_limit`.`a` DESC LIMIT 10"
    );
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT "derived_limit"."a" AS "k", "derived_limit"."r" AS "s", "derived_limit"."r" AS "u" FROM (SELECT "derived_limit"."a", random() AS "r" FROM "t" AS "derived_limit") AS "derived_limit" ORDER BY "derived_limit"."a" DESC NULLS FIRST LIMIT 10 OFFSET 2"#
    );
    Ok(())
}

/// Each way the plan states a row limit: a `Limit` with no sort, a `Sort` with a
/// fetch, and a `Limit` over such a sort, whose bounds are combined.
#[test]
fn test_every_row_limit_stays_beside_a_volatile_output() -> Result<()> {
    let by_a = || vec![col("t.a").sort(true, true)];
    let mysql =
        |plan: &LogicalPlan| Unparser::new(&UnparserMySqlDialect {}).plan_to_sql(plan);

    let plan = volatile_output_read_twice(|rows| rows.limit(0, Some(10)))?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`a` AS `k`, `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, rand() AS `r` FROM `t` LIMIT 10) AS `derived_limit` LIMIT 10"
    );
    let plan = volatile_output_read_twice(|rows| rows.sort_with_limit(by_a(), Some(10)))?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`a` AS `k`, `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, rand() AS `r` FROM `t` ORDER BY `t`.`a` ASC LIMIT 10) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 10"
    );
    // Rows 4 to 10 of the ten the sort keeps.
    let plan = volatile_output_read_twice(|rows| {
        rows.sort_with_limit(by_a(), Some(10))?.limit(3, Some(20))
    })?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`a` AS `k`, `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, rand() AS `r` FROM `t` ORDER BY `t`.`a` ASC LIMIT 7 OFFSET 3) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 7"
    );
    // The derived table fetches a count only it draws.
    let plan = volatile_output_read_twice(|rows| {
        rows.limit_by_expr(None, Some(cast(random() * lit(10), DataType::Int64)))
    })?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`a` AS `k`, `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, rand() AS `r` FROM `t` LIMIT CAST((rand() * 10) AS SIGNED)) AS `derived_limit` LIMIT 9223372036854775807"
    );
    // A sort with no row limit has no bounds to keep.
    let plan = volatile_output_read_twice(|rows| rows.sort(by_a()))?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_sort`.`a` AS `k`, `derived_sort`.`r` AS `s`, `derived_sort`.`r` AS `u` FROM (SELECT `derived_sort`.`a`, rand() AS `r` FROM `t` AS `derived_sort`) AS `derived_sort` ORDER BY `derived_sort`.`a` ASC"
    );
    Ok(())
}

/// The volatile call can be below the projection that becomes the derived table,
/// which an engine flattens level by level, or inside a subquery, which
/// `Expr::is_volatile` does not look into.
#[test]
fn test_row_limit_stays_over_a_nested_volatile_output() -> Result<()> {
    let mysql =
        |plan: &LogicalPlan| Unparser::new(&UnparserMySqlDialect {}).plan_to_sql(plan);
    let read_twice = |rows: LogicalPlanBuilder| {
        rows.sort(vec![col("a").sort(true, true)])?
            .limit(0, Some(10))?
            .project(vec![col("r").alias("s"), col("r").alias("u")])?
            .build()
    };

    let plan = read_twice(volatile_projection("t")?.project(vec![col("a"), col("r")])?)?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `a`, `r` AS `r` FROM (SELECT `t`.`a`, rand() AS `r` FROM `t`) AS `t` ORDER BY `t`.`a` ASC LIMIT 10) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 10"
    );
    let plan = read_twice(
        volatile_projection("t")?
            .project(vec![col("a"), (col("r") + lit(1)).alias("r")])?
            .alias("q")?
            .project(vec![col("q.a"), (col("q.r") * lit(2)).alias("r")])?,
    )?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `q`.`a`, (`q`.`r` * 2) AS `r` FROM (SELECT `a`, (`r` + 1) AS `r` FROM (SELECT `q`.`a`, rand() AS `r` FROM `t` AS `q`) AS `q`) AS `q` ORDER BY `q`.`a` ASC LIMIT 10) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 10"
    );
    let drawn = scalar_subquery(Arc::new(
        LogicalPlanBuilder::empty(true)
            .project(vec![random()])?
            .build()?,
    ));
    let plan = read_twice(
        table_scan(Some("t"), &int32_schema(&["a"]), None)?
            .project(vec![col("t.a"), drawn.alias("r")])?,
    )?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, (SELECT rand()) AS `r` FROM `t` ORDER BY `t`.`a` ASC LIMIT 10) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 10"
    );
    // The limit of 20 fixes the values, so only it stays beside the volatile call.
    let plan = read_twice(
        volatile_projection("t")?
            .limit(0, Some(20))?
            .project(vec![col("a"), col("r")])?,
    )?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `derived_limit`.`a`, `derived_limit`.`r` AS `r` FROM (SELECT `t`.`a`, rand() AS `r` FROM `t` LIMIT 20) AS `derived_limit` LIMIT 20) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 10"
    );
    Ok(())
}

/// The projection names its outputs before the bounds go back over it, so the query
/// above can read an aggregate's output, which MySQL would name `sum(`t`.`b`)`.
#[test]
fn test_row_limit_stays_beside_a_volatile_output_over_an_aggregate() -> Result<()> {
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .aggregate(vec![col("t.a")], vec![sum(col("t.b"))])?
        .project(vec![col("t.a"), col("sum(t.b)"), random().alias("r")])?
        .sort(vec![col("sum(t.b)").sort(true, true)])?
        .limit(0, Some(10))?
        .project(vec![
            col("sum(t.b)").alias("k"),
            col("r").alias("s"),
            col("r").alias("u"),
        ])?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserMySqlDialect {}).plan_to_sql(&plan)?,
        @"SELECT `derived_limit`.`sum(t.b)` AS `k`, `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, sum(`t`.`b`) AS `sum(t.b)`, rand() AS `r` FROM `t` GROUP BY `t`.`a` ORDER BY `sum(t.b)` ASC LIMIT 10) AS `derived_limit` ORDER BY `derived_limit`.`sum(t.b)` ASC LIMIT 10"
    );
    Ok(())
}

/// The bounds move to the query above as before where no reference can draw a value
/// again: every output is repeatable, or the volatile call is below an aggregate or a
/// `DISTINCT`, neither of which these engines flatten.
#[test]
fn test_row_limit_over_a_fixed_output_is_stated_once() -> Result<()> {
    let mysql =
        |plan: &LogicalPlan| Unparser::new(&UnparserMySqlDialect {}).plan_to_sql(plan);
    let read_twice = |rows: LogicalPlanBuilder| {
        rows.sort(vec![col("a").sort(true, true)])?
            .limit(0, Some(10))?
            .project(vec![col("r").alias("s"), col("r").alias("u")])?
            .build()
    };
    let scan = || table_scan(Some("t"), &int32_schema(&["a"]), None);

    let plan =
        read_twice(scan()?.project(vec![col("t.a"), (col("t.a") + lit(1)).alias("r")])?)?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, (`t`.`a` + 1) AS `r` FROM `t`) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 10"
    );
    let plan = read_twice(
        scan()?
            .aggregate(vec![col("t.a")], vec![sum(random())])?
            .project(vec![col("t.a"), col("sum(random())").alias("r")])?,
    )?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, sum(rand()) AS `r` FROM `t` GROUP BY `t`.`a`) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 10"
    );
    let plan = read_twice(
        volatile_projection("t")?
            .distinct()?
            .project(vec![col("a"), col("r")])?,
    )?;
    assert_snapshot!(
        mysql(&plan)?,
        @"SELECT `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, `r` AS `r` FROM (SELECT DISTINCT `t`.`a`, rand() AS `r` FROM `t`) AS `t`) AS `derived_limit` ORDER BY `derived_limit`.`a` ASC LIMIT 10"
    );
    Ok(())
}

/// A sort key that is the volatile output orders by the value the `SELECT` list
/// shows. A key computed from it would draw another, so the plan is refused, as it is
/// wherever such a key is written beside the volatile call.
#[test]
fn test_row_limit_ordered_by_a_volatile_output_where_the_engine_flattens() -> Result<()> {
    let plan = volatile_output_read_twice(|rows| {
        rows.sort(vec![col("r").sort(true, true)])?
            .limit(0, Some(10))
    })?;
    assert_snapshot!(
        Unparser::new(&UnparserMySqlDialect {}).plan_to_sql(&plan)?,
        @"SELECT `derived_limit`.`a` AS `k`, `derived_limit`.`r` AS `s`, `derived_limit`.`r` AS `u` FROM (SELECT `t`.`a`, rand() AS `r` FROM `t` ORDER BY `r` ASC LIMIT 10) AS `derived_limit` ORDER BY `derived_limit`.`r` ASC LIMIT 10"
    );
    let plan = volatile_output_read_twice(|rows| {
        rows.sort(vec![(col("r") + lit(1)).sort(true, true)])?
            .limit(0, Some(10))
    })?;
    for dialect in [
        &UnparserMySqlDialect {} as &dyn UnparserDialect,
        &SqliteDialect {},
    ] {
        let error = Unparser::new(dialect)
            .plan_to_sql(&plan)
            .expect_err("a key computed from a volatile output draws it again");
        assert_contains!(
            error.to_string(),
            "a sort key reading a projection output that cannot be repeated"
        );
    }
    Ok(())
}

/// A filter above a renaming projection reads the renamed output, and the
/// `WHERE` it puts on the query reads the inner name the rename removes once
/// folded. Over a table that has a column of that name the predicate would bind
/// to the column: rows `(a, x) = (0, 20), (20, 0)` would return `s = 1` instead
/// of `s = 21`. Renames are only folded where the projection opens its own
/// query, so the plan is unparsed as it was before.
#[test]
fn test_filter_over_a_renaming_projection_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("x", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![(col("t.a") + lit(1)).alias("x")])?
        .sort(vec![col("x").sort(true, false)])?
        .project(vec![col("x").alias("s")])?
        .filter(col("s").gt(lit(10)))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT x AS s FROM (SELECT (t.a + 1) AS x FROM t ORDER BY x ASC NULLS LAST) WHERE (x > 10)"
    );
    Ok(())
}

/// A sort key reading an alias the fold drops takes the aliased expression. An
/// alias that reads the input column it shadows (`(x + 1) AS x`) is substituted
/// once: the column inside the replacement belongs to the input, not to the
/// alias. Before, the substitution descended into its own replacement until the
/// stack overflowed, on `spiceai-55` too, for an alias the outer list does not
/// read. A rename of that alias, with and without a limit, is not folded: the
/// sorted projection becomes a named derived table, and the key reads its `x`.
#[test]
fn test_a_self_referencing_dropped_alias_is_substituted_once() -> Result<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    let shadowed = || -> Result<LogicalPlanBuilder> {
        table_scan(Some("t"), &schema, None)?
            .project(vec![col("t.a").alias("x"), col("t.a").alias("y")])?
            .project(vec![(col("x") + lit(1)).alias("x"), col("y")])?
            .sort(vec![col("x").sort(true, false)])
    };
    let plan = shadowed()?.project(vec![col("y")])?.build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT y FROM (SELECT t.a AS x, t.a AS y FROM t) ORDER BY (x + 1) ASC NULLS LAST"
    );
    let plan = shadowed()?
        .project(vec![col("x").alias("s"), col("y")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_sort.x AS s, derived_sort.y FROM (SELECT (x + 1) AS x, y AS y FROM (SELECT t.a AS x, t.a AS y FROM t)) AS derived_sort ORDER BY derived_sort.x ASC NULLS LAST"
    );
    let plan = shadowed()?
        .limit(0, Some(10))?
        .project(vec![col("x").alias("s"), col("y")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_limit.x AS s, derived_limit.y FROM (SELECT (x + 1) AS x, y AS y FROM (SELECT t.a AS x, t.a AS y FROM t)) AS derived_limit ORDER BY derived_limit.x ASC NULLS LAST LIMIT 10"
    );
    Ok(())
}

/// A constant inner output (`2 AS x`) stays a named column of the derived table,
/// so a sort key reading it is written `derived_limit.x`, not a bare number that
/// `ORDER BY` would read as an output ordinal.
#[test]
fn test_rename_dropping_a_constant_alias_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![lit(2).alias("x"), col("t.a")])?
        .sort(vec![
            col("x").sort(true, false),
            col("t.a").sort(false, false),
        ])?
        .limit(0, Some(1))?
        .project(vec![col("x").alias("s"), col("t.a")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_limit.x AS s, derived_limit.a FROM (SELECT 2 AS x, t.a FROM t) AS derived_limit ORDER BY derived_limit.x ASC NULLS LAST, derived_limit.a DESC NULLS LAST LIMIT 1"
    );
    Ok(())
}

/// A correlated reference in a sort key names a value of the enclosing query,
/// and the unparser writes it as a plain column. On the `SELECT` over a derived
/// table, `ORDER BY s` could read the new output `s` or a column of the derived
/// table instead of the enclosing query's `s`, so the sort is not moved there,
/// and the plan is unparsed as it was before.
#[test]
fn test_rename_capturing_a_correlated_sort_key_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let plan = table_scan(Some("u"), &schema, None)?
        .project(vec![col("u.a"), col("u.b")])?
        .sort(vec![
            out_ref_col(DataType::Int32, "s").sort(true, false),
            col("u.b").sort(true, false),
        ])?
        .limit(0, Some(1))?
        .project(vec![col("u.a").alias("s")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT u.a AS s FROM (SELECT u.a, u.b FROM u ORDER BY s ASC NULLS LAST, u.b ASC NULLS LAST LIMIT 1) AS derived_limit"
    );
    Ok(())
}

/// A sort key reading a constant inner output (`1 AS x`) under a limit reads the
/// derived table's column `derived_limit.x`, not the bare constant, which
/// `ORDER BY` would read as the first output's ordinal, keeping another row.
#[test]
fn test_limit_fold_dropping_a_constant_alias_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![lit(1).alias("x"), col("t.a")])?
        .sort(vec![
            col("x").sort(true, false),
            col("t.a").sort(false, false),
        ])?
        .limit(0, Some(1))?
        .project(vec![col("t.a")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_limit.a FROM (SELECT 1 AS x, t.a FROM t) AS derived_limit ORDER BY derived_limit.x ASC NULLS LAST, derived_limit.a DESC NULLS LAST LIMIT 1"
    );
    Ok(())
}

/// A volatile aggregate behind a plain column: `r` reads `sum(random())`, which
/// the derived table computes once, so `r`, `s` and the sort key read one value
/// where a single `SELECT` would unproject each into its own `sum(random())`.
#[test]
fn test_rename_beside_a_volatile_aggregate_output_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![Field::new("k", DataType::Int32, false)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(vec![] as Vec<Expr>, vec![sum(random()).alias("r")])?
        .project(vec![col("r")])?
        .sort(vec![col("r").sort(true, false)])?
        .project(vec![col("r"), col("r").alias("s")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_sort.r, derived_sort.r AS s FROM (SELECT sum(random()) AS r FROM t) AS derived_sort ORDER BY derived_sort.r ASC NULLS LAST"
    );
    Ok(())
}

/// A window output renamed: the sort key reads it by its own name, which the
/// derived table defines, so the key reads `derived_sort.w`.
#[test]
fn test_rename_of_a_window_output_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![Field::new("k", DataType::Int32, false)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .window(vec![
            Expr::from(WindowFunction::new(
                WindowFunctionDefinition::WindowUDF(row_number_udwf()),
                vec![],
            ))
            .alias("w"),
        ])?
        .project(vec![col("w")])?
        .sort(vec![col("w").sort(false, false)])?
        .project(vec![col("w").alias("s")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @"SELECT derived_sort.w AS s FROM (SELECT row_number() OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS w FROM t) AS derived_sort ORDER BY derived_sort.w DESC NULLS LAST"
    );
    Ok(())
}

/// A sort key reading `t.k + 1` by its display name under a limit reads the
/// derived table's column of that name, which the derived table defines.
#[test]
fn test_limit_fold_dropping_a_computed_output_is_not_folded() -> Result<()> {
    let schema = Schema::new(vec![Field::new("k", DataType::Int32, false)]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.k"), col("t.k") + lit(1)])?
        .sort(vec![col("t.k + Int32(1)").sort(true, false)])?
        .limit(0, Some(1))?
        .project(vec![col("t.k")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&plan)?,
        @r#"SELECT derived_limit.k FROM (SELECT t.k, (t.k + 1) AS "t.k + Int32(1)" FROM t) AS derived_limit ORDER BY derived_limit."t.k + Int32(1)" ASC NULLS LAST LIMIT 1"#
    );
    Ok(())
}

/// The items column of a `source` table, unnested.
fn unnest_source_items() -> Result<LogicalPlanBuilder> {
    let schema = Schema::new(vec![Field::new(
        "items",
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )]);
    table_scan(Some("source"), &schema, None)?
        .project(vec![col("items").alias("__unnest_placeholder(items)")])?
        .unnest_column("__unnest_placeholder(items)")
}

/// Snowflake joins an unnest in as `LATERAL FLATTEN`. Under an empty projection
/// the FLATTEN stays inside the derived table, next to the table it reads,
/// instead of joining into the outer SELECT where the table is out of scope.
#[test]
fn test_snowflake_unnest_under_an_empty_projection_keeps_its_scope() -> Result<()> {
    let plan = LogicalPlan::Projection(Projection::try_new(
        vec![],
        Arc::new(unnest_source_items()?.build()?),
    )?);
    let snowflake = SnowflakeDialect::new();
    assert_snapshot!(
        Unparser::new(&snowflake).plan_to_sql(&plan)?,
        @r#"SELECT 1 FROM (SELECT "_unnest_1"."VALUE" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1") AS "__unnest_rows""#
    );
    Ok(())
}

/// A Limit between the empty projection and the Unnest does not hide the
/// Unnest: on Snowflake the derived table still unnests, and still applies the
/// LIMIT to the unnested rows. The generic dialect refuses the shape.
#[test]
fn test_unnest_under_a_limit_under_an_empty_projection_keeps_its_rows() -> Result<()> {
    let plan = LogicalPlan::Projection(Projection::try_new(
        vec![],
        Arc::new(unnest_source_items()?.limit(0, Some(5))?.build()?),
    )?);
    // A dialect that spells UNNEST in the select list has no place for a limit
    // between it and the projection: as a derived table over the UNNEST's
    // input, the limit would bound the source rows rather than the elements.
    let generic = plan_to_sql(&plan).unwrap_err().to_string();
    assert_contains!(
        generic,
        "Unparsing a row limit or sort between a projection and the UNNEST it reads is not supported"
    );
    let snowflake = SnowflakeDialect::new();
    assert_snapshot!(
        Unparser::new(&snowflake).plan_to_sql(&plan)?,
        @r#"SELECT 1 FROM (SELECT "_unnest_1"."VALUE" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1" LIMIT 5) AS "__unnest_rows""#
    );
    Ok(())
}

/// Unnesting a zero-field struct leaves no columns for the derived table to
/// project. Unparsing an empty projection over it must terminate, with the
/// unparser's existing error for struct columns in UNNEST.
#[test]
fn test_empty_projection_over_unnest_with_no_columns_terminates() -> Result<()> {
    let schema = Schema::new(vec![Field::new(
        "s",
        DataType::Struct(arrow::datatypes::Fields::empty()),
        true,
    )]);
    let unnest = table_scan(Some("source"), &schema, None)?
        .project(vec![col("s").alias("__unnest_placeholder(s)")])?
        .unnest_column("__unnest_placeholder(s)")?
        .build()?;
    assert!(unnest.schema().fields().is_empty());
    let plan = LogicalPlan::Projection(Projection::try_new(vec![], Arc::new(unnest))?);
    let err = plan_to_sql(&plan).unwrap_err().to_string();
    assert!(
        err.contains("Struct type columns are not currently supported in UNNEST"),
        "{err}"
    );
    Ok(())
}

#[test]
fn test_projected_exists_probe_set_comparison_repeatability_guard() -> Result<()> {
    for quantifier in [
        datafusion_expr::expr::SetQuantifier::Any,
        datafusion_expr::expr::SetQuantifier::All,
    ] {
        let body = table_scan(Some("v"), &int32_schema(&["a"]), None)?
            .project(vec![random().alias("d")])?
            .build()?;
        let comparison = Expr::SetComparison(datafusion_expr::expr::SetComparison::new(
            Box::new(lit(0.5)),
            datafusion_expr::Subquery {
                subquery: Arc::new(body),
                outer_ref_columns: vec![],
                spans: datafusion_common::Spans::new(),
            },
            datafusion_expr::Operator::Gt,
            quantifier,
        ));
        let projected = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
            .project(vec![comparison.alias("c")])?
            .alias("q")?
            .build()?;
        let plain = table_scan(
            Some("p"),
            &Schema::new(vec![Field::new("c", DataType::Boolean, false)]),
            Some(vec![0]),
        )?
        .build()?;
        let (probe, build, probe_key, build_key) = (projected, plain, "q.c", "p.c");
        let plan = LogicalPlanBuilder::from(probe)
            .join(
                build,
                datafusion_expr::JoinType::LeftSemi,
                (vec![probe_key], vec![build_key]),
                None,
            )?
            .build()?;
        let error = Unparser::new(&UnparserMySqlDialect {})
            .plan_to_sql(&plan)
            .expect_err(
                "MySQL cannot promise one evaluation of derived subquery outputs",
            );
        assert_contains!(error.to_string(), "evaluates the expression again");
    }
    Ok(())
}

#[test]
fn test_sort_key_over_distinct_matching_an_output_that_reuses_its_input_name_is_scoped()
-> Result<()> {
    // Over an input `a`, the key `-a` reads the output `-a AS a` and so is `a`
    // again, while the output computes `-a`. They look alike but read different
    // values, so the key is not one the list shows. Left in the SELECT carrying the
    // DISTINCT, `ORDER BY -"a"` reads the input there: PostgreSQL 17 returns -3 for
    // the values 1, 2 and 3, where the plan's first row is -1. Each expected
    // statement was run on PostgreSQL 17 and returned -1.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![col("t.a").alias("a")])?
        .project(vec![(-col("a")).alias("a")])?
        .distinct()?
        .sort_with_limit(vec![(-col("a")).sort(true, true)], Some(1))?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT "a" FROM (SELECT DISTINCT -"a" AS "a" FROM (SELECT "t"."a" AS "a" FROM "t") AS "derived_projection") AS "derived_distinct" ORDER BY -"a" ASC NULLS FIRST LIMIT 1"#
    );

    // The SQL that plans to the same shape: a derived table with no alias, whose
    // computed output takes the name the SELECT above reuses.
    assert_snapshot!(
        unparse_with_dialect(
            "SELECT DISTINCT -a AS a FROM (SELECT j1_id + 0 AS a FROM j1) ORDER BY -a LIMIT 1",
            &UnparserPostgreSqlDialect {},
        )?,
        @r#"SELECT "a" FROM (SELECT DISTINCT -"a" AS "a" FROM (SELECT ("j1"."j1_id" + 0) AS "a" FROM "j1") AS "derived_projection") AS "derived_distinct" ORDER BY -"a" ASC NULLS LAST LIMIT 1"#
    );
    Ok(())
}

#[test]
fn test_sort_key_over_distinct_matching_an_output_over_a_passed_through_column_stays_listed()
-> Result<()> {
    // `a AS a` passes the input `a` through under its own name, so the key `-a`
    // reads the same value as the output `-a AS b` computes: the list shows it, and
    // it stays in the SELECT carrying the DISTINCT, as without the alias. PostgreSQL
    // 17 returns 3 for the values 1, 2 and 3, which is the plan's first row.
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), Some(vec![0]))?
        .project(vec![(col("t.a") + lit(0)).alias("a")])?
        .project(vec![col("a").alias("a"), (-col("a")).alias("b")])?
        .distinct()?
        .sort_with_limit(vec![(-col("a")).sort(true, true)], Some(1))?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT DISTINCT "a" AS "a", -"a" AS "b" FROM (SELECT ("t"."a" + 0) AS "a" FROM "t") AS "derived_projection" ORDER BY -"a" ASC NULLS FIRST LIMIT 1"#
    );
    Ok(())
}

#[test]
fn test_sql_sort_keys_over_distinct_unparse_to_sql_postgres_accepts() -> Result<()> {
    // The shapes `SELECT DISTINCT … ORDER BY <computed key>` plans to, as Spice's
    // federation unparses them, each checked by running the expected statement on
    // PostgreSQL 17: before, every one was refused there, with `column "b" does
    // not exist` or "for SELECT DISTINCT, ORDER BY expressions must appear in
    // select list". A DISTINCT subquery bounding a join input keeps its scope
    // inside the subquery, and a WHERE stays below the DISTINCT it filters.
    let cases = [
        (
            "select distinct j1_id, j1_id + 1 as b from j1 order by b + 1 limit 3",
            r#"SELECT "j1_id", "b" FROM (SELECT DISTINCT "j1"."j1_id", ("j1"."j1_id" + 1) AS "b" FROM "j1") AS "j1" ORDER BY ("b" + 1) ASC NULLS LAST LIMIT 3"#,
        ),
        (
            "select distinct j1_id, j1_id + 1 as b from j1 order by -b limit 3",
            r#"SELECT "j1_id", "b" FROM (SELECT DISTINCT "j1"."j1_id", ("j1"."j1_id" + 1) AS "b" FROM "j1") AS "j1" ORDER BY -"b" ASC NULLS LAST LIMIT 3"#,
        ),
        (
            "select distinct j1_id from j1 where j1_id > 1 order by j1_id + 1 desc limit 3",
            r#"SELECT "j1_id" FROM (SELECT DISTINCT "j1"."j1_id" FROM "j1" WHERE ("j1"."j1_id" > 1)) AS "j1" ORDER BY ("j1_id" + 1) DESC NULLS FIRST LIMIT 3"#,
        ),
        // A key the list already shows, as an output's expression, is left where it
        // is: PostgreSQL matches it to that output, and the scope would have two
        // outputs named `j1_id` to tell apart.
        (
            "select distinct a.j1_id, b.j1_id, a.j1_id + b.j1_id as k from j1 a cross join j1 b order by a.j1_id + b.j1_id limit 3",
            r#"SELECT DISTINCT "a"."j1_id", "b"."j1_id", ("a"."j1_id" + "b"."j1_id") AS "k" FROM "j1" AS "a" CROSS JOIN "j1" AS "b" ORDER BY ("a"."j1_id" + "b"."j1_id") ASC NULLS LAST LIMIT 3"#,
        ),
        (
            "select distinct j1_id, j1_id + 1 as b from j1 order by j1_id + 1 limit 3",
            r#"SELECT DISTINCT "j1"."j1_id", ("j1"."j1_id" + 1) AS "b" FROM "j1" ORDER BY ("j1"."j1_id" + 1) ASC NULLS LAST LIMIT 3"#,
        ),
        (
            "select x.j1_id from (select distinct j1_id from j1 order by j1_id + 1 limit 3) x join j2 on x.j1_id = j2.j2_id",
            r#"SELECT "x"."j1_id" FROM (SELECT "j1_id" FROM (SELECT DISTINCT "j1"."j1_id" FROM "j1") AS "j1" ORDER BY ("j1_id" + 1) ASC NULLS LAST LIMIT 3) AS "x" INNER JOIN "j2" ON ("x"."j1_id" = "j2"."j2_id")"#,
        ),
    ];
    for (sql, expected) in cases {
        assert_eq!(
            unparse_with_dialect(sql, &UnparserPostgreSqlDialect {})?,
            expected,
            "{sql}"
        );
    }
    Ok(())
}

#[test]
fn test_sql_sort_key_over_distinct_names_aggregate_and_window_outputs() -> Result<()> {
    // An unaliased aggregate or window output is a column the unparser renders as
    // the call itself, so the derived table would leave it for the engine to name
    // (`sum` on PostgreSQL) while the SELECT above reads `sum(j1.j1_id)`. Each is
    // aliased to the name its schema reports. Every expected statement was run on
    // PostgreSQL 17 and on SQLite (with backtick quoting).
    let cases = [
        (
            "select distinct j1_id, sum(j1_id) from j1 group by j1_id order by j1_id + 1 limit 3",
            r#"SELECT "j1_id", "sum(j1.j1_id)" FROM (SELECT DISTINCT "j1"."j1_id", sum("j1"."j1_id") AS "sum(j1.j1_id)" FROM "j1" GROUP BY "j1"."j1_id") AS "j1" ORDER BY ("j1_id" + 1) ASC NULLS LAST LIMIT 3"#,
        ),
        (
            "select distinct j1_id, sum(j1_id) from j1 group by j1_id order by sum(j1_id) + 1 limit 3",
            r#"SELECT "j1_id", "sum(j1.j1_id)" FROM (SELECT DISTINCT "j1"."j1_id", sum("j1"."j1_id") AS "sum(j1.j1_id)" FROM "j1" GROUP BY "j1"."j1_id") AS "j1" ORDER BY ("sum(j1.j1_id)" + 1) ASC NULLS LAST LIMIT 3"#,
        ),
        (
            "select distinct j1_id, row_number() over (order by j1_id) from j1 order by j1_id + 1 limit 3",
            r#"SELECT "j1_id", "row_number() ORDER BY [j1.j1_id ASC NULLS LAST] RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW" FROM (SELECT DISTINCT "j1"."j1_id", row_number() OVER (ORDER BY "j1"."j1_id" ASC NULLS LAST RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS "row_number() ORDER BY [j1.j1_id ASC NULLS LAST] RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW" FROM "j1") AS "j1" ORDER BY ("j1_id" + 1) ASC NULLS LAST LIMIT 3"#,
        ),
    ];
    for (sql, expected) in cases {
        let statement = Parser::new(&GenericDialect {})
            .try_with_sql(sql)?
            .parse_statement()?;
        let context = MockContextProvider {
            state: MockSessionState::default()
                .with_aggregate_function(sum_udaf())
                .with_window_function(row_number_udwf()),
        };
        let plan = SqlToRel::new(&context).sql_statement_to_plan(statement)?;
        assert_eq!(
            Unparser::new(&UnparserPostgreSqlDialect {})
                .plan_to_sql(&plan)?
                .to_string(),
            expected,
            "{sql}"
        );
    }
    Ok(())
}

/// A join input that is a sort with a fetch selects that input's top rows. Its
/// `ORDER BY` and `LIMIT` stay in a derived table under the scan's name: on the
/// enclosing query they would order and bound the join's output instead, and
/// a derived table under another name would leave `c.id` unbound. A join input
/// sorted without a fetch orders nothing the join keeps, so no `ORDER BY` is
/// written for it.
#[test]
fn test_unparse_sort_with_fetch_in_join_input_stays_on_that_input() -> Result<()> {
    use datafusion_expr::JoinType::{Full, Inner, Left};
    let schema = Schema::new(vec![Field::new("id", DataType::Utf8, false)]);
    let scan = |name: &str| -> Result<LogicalPlan> {
        table_scan(Some(name), &schema, Some(vec![0]))?.build()
    };
    let top = |name: &str| -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(scan(name)?)
            .sort_with_limit(vec![col(format!("{name}.id")).sort(false, false)], Some(1))?
            .build()
    };
    let join =
        |left: LogicalPlan, right: LogicalPlan, join_type| -> Result<LogicalPlan> {
            LogicalPlanBuilder::from(left)
                .join(right, join_type, (vec!["b.id"], vec!["c.id"]), None)?
                .build()
        };

    assert_snapshot!(
        plan_to_sql(&join(scan("b")?, top("c")?, Full)?)?,
        @"SELECT b.id, c.id FROM b FULL JOIN (SELECT c.id FROM c ORDER BY c.id DESC NULLS LAST LIMIT 1) AS c ON b.id = c.id"
    );
    assert_snapshot!(
        plan_to_sql(&join(scan("b")?, top("c")?, Left)?)?,
        @"SELECT b.id, c.id FROM b LEFT OUTER JOIN (SELECT c.id FROM c ORDER BY c.id DESC NULLS LAST LIMIT 1) AS c ON b.id = c.id"
    );
    assert_snapshot!(
        plan_to_sql(&join(top("b")?, scan("c")?, Inner)?)?,
        @"SELECT b.id, c.id FROM (SELECT b.id FROM b ORDER BY b.id DESC NULLS LAST LIMIT 1) AS b INNER JOIN c ON b.id = c.id"
    );
    let projected = LogicalPlanBuilder::from(join(scan("b")?, top("c")?, Inner)?)
        .project(vec![col("b.id"), col("c.id")])?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&projected)?,
        @"SELECT b.id, c.id FROM b INNER JOIN (SELECT c.id FROM c ORDER BY c.id DESC NULLS LAST LIMIT 1) AS c ON b.id = c.id"
    );

    let sorted = LogicalPlanBuilder::from(scan("c")?)
        .sort(vec![col("c.id").sort(false, false)])?
        .build()?;
    let limited = LogicalPlanBuilder::from(join(scan("b")?, sorted, Full)?)
        .limit(0, Some(1))?
        .build()?;
    assert_snapshot!(
        plan_to_sql(&limited)?,
        @"SELECT b.id, c.id FROM b FULL JOIN c ON b.id = c.id LIMIT 1"
    );
    Ok(())
}

/// The clauses between a projection and the UNNEST it reads are written once.
/// Where a dialect's own UNNEST rendering does not take the shape, the clauses
/// are not left on the query for the fallback to write a second time; and a
/// limit the fallback could only place over the UNNEST's input, bounding the
/// source rows rather than the unnested ones, is refused.
#[test]
fn test_unparse_unnest_modifiers_are_written_once() -> Result<()> {
    let over_filter = unnest_source_items()?
        .filter(col("__unnest_placeholder(items)").is_not_null())?
        .limit(1, Some(2))?
        .project(vec![col("__unnest_placeholder(items)").alias("item")])?
        .build()?;
    for (name, dialect) in [
        (
            "snowflake",
            &SnowflakeDialect::new() as &dyn UnparserDialect,
        ),
        ("bigquery", &BigQueryDialect::new()),
    ] {
        let sql = Unparser::new(dialect)
            .plan_to_sql(&over_filter)?
            .to_string();
        assert_eq!(sql.matches("LIMIT 2 OFFSET 1").count(), 1, "{name}: {sql}");
    }

    let direct = unnest_source_items()?
        .limit(1, Some(2))?
        .project(vec![col("__unnest_placeholder(items)")])?
        .build()?;
    for (name, dialect) in [
        ("default", &DefaultDialect {} as &dyn UnparserDialect),
        ("bigquery", &BigQueryDialect::new()),
    ] {
        let err = Unparser::new(dialect)
            .plan_to_sql(&direct)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("Unparsing a row limit or sort between a projection and the UNNEST it reads is not supported"),
            "{name}: {err}"
        );
    }
    assert_snapshot!(
        Unparser::new(&SnowflakeDialect::new()).plan_to_sql(&direct)?,
        @r#"SELECT "_unnest_1"."VALUE" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_1" LIMIT 2 OFFSET 1"#
    );
    Ok(())
}

/// A window column read through a derived table is named by the plan's name
/// for it, whichever clause made the derived table: a limit, a sort (with or
/// without a fetch) or a `DISTINCT` between the two projections derives it as
/// well as a projection does.
#[test]
fn test_unparse_window_column_named_through_any_derived_scope() -> Result<()> {
    let context = MockContextProvider {
        state: MockSessionState::default(),
    };
    let j1_schema = context
        .get_table_source(TableReference::bare("j1"))?
        .schema();
    let row_number = Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        params: WindowFunctionParams {
            args: vec![],
            partition_by: vec![],
            order_by: vec![col("j1.j1_id").sort(true, false)],
            window_frame: WindowFrame::new(Some(false)),
            null_treatment: None,
            distinct: false,
            filter: None,
        },
    }));
    let name = row_number.schema_name().to_string();
    let inner = || -> Result<LogicalPlanBuilder> {
        table_scan(Some("j1"), &j1_schema, Some(vec![0]))?
            .window(vec![row_number.clone()])?
            .project(vec![
                col("j1.j1_id"),
                Expr::Column(Column::new_unqualified(&name)),
            ])
    };
    let read = |builder: LogicalPlanBuilder| -> Result<LogicalPlan> {
        builder
            .project(vec![
                col("j1.j1_id"),
                (Expr::Column(Column::new_unqualified(&name)) + lit(1i64)).alias("x"),
            ])?
            .build()
    };
    let by_id = || vec![col("j1.j1_id").sort(true, false)];
    for (shape, plan) in [
        ("limit", read(inner()?.limit(0, Some(5))?)?),
        ("sort", read(inner()?.sort(by_id())?)?),
        (
            "sort with fetch",
            read(inner()?.sort_with_limit(by_id(), Some(3))?)?,
        ),
        ("distinct", read(inner()?.distinct()?)?),
    ] {
        let sql = Unparser::new(&UnparserPostgreSqlDialect {})
            .plan_to_sql(&plan)?
            .to_string();
        assert!(
            sql.contains(&format!(
                "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS \"{name}\""
            )),
            "{shape}: the derived table leaves its window column unnamed: {sql}"
        );
    }
    Ok(())
}

/// A join input's pass-through projection is unparsed as its scan only under a
/// select list that names its columns. Under `SELECT *` the projection is what
/// drops and orders that input's columns, so unwrapping it would return the
/// columns it pruned.
#[test]
fn test_unparse_join_input_projection_is_kept_under_a_wildcard() -> Result<()> {
    let a = table_scan(
        Some("a"),
        &Schema::new(vec![Field::new("id", DataType::Int32, false)]),
        None,
    )?
    .build()?;
    let b = table_scan(
        Some("b"),
        &Schema::new(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, false),
            Field::new("z", DataType::Int32, false),
        ]),
        None,
    )?
    .project(vec![col("b.y"), col("b.x")])?
    .build()?;
    let plan = LogicalPlanBuilder::from(a)
        .cross_join(b)?
        .alias("q")?
        .build()?;
    let sql = plan_to_sql(&plan)?.to_string();
    assert!(sql.contains("(SELECT b.y, b.x FROM b)"), "{sql}");
    Ok(())
}

/// A volatile filter on a join input draws once per row of that input: a row
/// is kept or dropped for every row it joins with. Written in the join's `ON`
/// or `WHERE`, it draws once per joined row instead, so a `j2` row could join
/// some `j1` rows and not others, so the input is refused.
#[test]
fn test_unparse_volatile_filter_on_a_join_input_is_refused() -> Result<()> {
    let schema = int32_schema(&["id"]);
    let filtered = |projected: bool| -> Result<LogicalPlan> {
        let scan =
            table_scan(Some("j2"), &schema, None)?.filter(random().lt(lit(0.5)))?;
        if projected {
            scan.project(vec![col("j2.id")])?.build()
        } else {
            scan.build()
        }
    };
    for projected in [true, false] {
        for join_type in [
            datafusion_expr::JoinType::Inner,
            datafusion_expr::JoinType::Left,
        ] {
            let plan = table_scan(Some("j1"), &schema, None)?
                .join(
                    filtered(projected)?,
                    join_type,
                    (vec!["j1.id"], vec!["j2.id"]),
                    None,
                )?
                .project(vec![col("j1.id"), col("j2.id")])?
                .build()?;
            let err = plan_to_sql(&plan).map(|sql| sql.to_string()).expect_err(&format!(
                "projected={projected} {join_type}: a volatile filter on a join input must be refused"
            ));
            assert_eq!(
                err.strip_backtrace(),
                "This feature is not implemented: Unparsing a volatile filter on a join input is not supported",
                "projected={projected} {join_type}"
            );
        }
    }
    Ok(())
}

/// A sort, with or without a fetch, over a row limit or another fetched sort
/// (spiceai/spiceai#14733): the inner bound runs first, which one `SELECT`
/// cannot state. The limited rows become a derived table under the scan's own
/// name, and the outer `ORDER BY` and `LIMIT`, already written against that
/// name, read it.
#[test]
fn test_sort_over_a_row_limit_reads_the_limited_rows_as_a_derived_table() -> Result<()> {
    let u = || table_scan(Some("u"), &int32_schema(&["a", "b"]), None);
    let plan = u()?
        .limit(0, Some(2))?
        .sort_with_limit(vec![col("u.a").sort(true, true)], Some(1))?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT u.a, u.b FROM (SELECT * FROM u LIMIT 2) AS u ORDER BY u.a ASC NULLS FIRST LIMIT 1");
    let plan = u()?
        .sort_with_limit(vec![col("u.b").sort(true, true)], Some(3))?
        .sort_with_limit(vec![col("u.a").sort(true, true)], Some(2))?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT u.a, u.b FROM (SELECT * FROM u ORDER BY u.b ASC NULLS FIRST LIMIT 3) AS u ORDER BY u.a ASC NULLS FIRST LIMIT 2");
    Ok(())
}

/// Under a row limit with no `ORDER BY` above it, a derived table would lose the
/// order an inner sort gives the rows that outer limit keeps, so an ordered inner
/// bound is still refused. An inner bound with no order to lose is derived.
#[test]
fn test_ordered_row_limit_under_an_unordered_row_limit_is_refused() -> Result<()> {
    let u = || table_scan(Some("u"), &int32_schema(&["a", "b"]), None);
    let outer = || {
        Some(Expr::Placeholder(
            datafusion_expr::expr::Placeholder::new_with_field("$1".to_string(), None),
        ))
    };
    let plan = u()?
        .sort_with_limit(vec![col("u.a").sort(true, true)], Some(5))?
        .limit_by_expr(None, outer())?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan).unwrap_err(), @"This feature is not implemented: Unparsing a sort's fetch below another row limit in the same query is not supported");
    let plan = u()?
        .sort(vec![col("u.a").sort(true, true)])?
        .limit(0, Some(5))?
        .limit_by_expr(None, outer())?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan).unwrap_err(), @"This feature is not implemented: Unparsing an ordered row limit below another row limit in the same query is not supported");
    let plan = u()?
        .limit(0, Some(5))?
        .limit_by_expr(None, outer())?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT u.a, u.b FROM (SELECT * FROM u LIMIT 5) AS u LIMIT $1");
    Ok(())
}

/// A projection over a limit over a scan reads the scan under the derived
/// table's alias, so its references are in scope; before, they named a relation
/// inside an unnamed derived table.
#[test]
fn test_projection_over_a_limited_scan_reads_the_scan_under_an_alias() -> Result<()> {
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .limit(0, Some(1))?
        .project(vec![col("t.b")])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT derived_limit.b FROM t AS derived_limit LIMIT 1");
    Ok(())
}

/// A literal sort key orders nothing, and is dropped rather than written where
/// `ORDER BY` would read it as an output ordinal: with the outputs reordered by
/// the rename, `ORDER BY 1` would sort by `B`.
#[test]
fn test_literal_sort_key_under_a_rename_is_not_an_ordinal() -> Result<()> {
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .project(vec![col("t.a"), col("t.b")])?
        .sort(vec![lit(1).sort(true, true), col("t.a").sort(false, false)])?
        .limit(0, Some(1))?
        .project(vec![col("t.b").alias("B"), col("t.a").alias("A")])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @r#"SELECT derived_limit.b AS "B", derived_limit.a AS "A" FROM (SELECT t.a, t.b FROM t) AS derived_limit ORDER BY derived_limit.a DESC NULLS LAST LIMIT 1"#);
    Ok(())
}

/// A rename taking the name of a grouping output cannot capture a key reading
/// another grouping output: over `(k, v) = (1, 20), (2, 10)` the plan keeps
/// `v = 20` (the row with the smallest `g`), and a key resolved to a bare `k`
/// would read the renamed `v` and keep `10`.
#[test]
fn test_rename_to_a_grouping_output_name_does_not_capture_the_key() -> Result<()> {
    let plan = table_scan(Some("t"), &int32_schema(&["k", "v"]), None)?
        .aggregate(vec![col("t.k"), col("t.v")], Vec::<Expr>::new())?
        .project(vec![col("t.k").alias("g"), col("t.v").alias("h")])?
        .sort(vec![col("g").sort(true, true)])?
        .limit(0, Some(1))?
        .project(vec![col("h").alias("k")])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT derived_limit.h AS k FROM (SELECT t.k AS g, t.v AS h FROM t GROUP BY t.k, t.v) AS derived_limit ORDER BY derived_limit.g ASC NULLS FIRST LIMIT 1");
    Ok(())
}

/// PostgreSQL truncates identifiers to 63 bytes, so an output alias `n` plus a
/// suffix becomes `n`. The key is qualified by the derived table, which reads its
/// column whatever the outputs are called.
#[test]
fn test_truncated_alias_does_not_capture_a_qualified_key() -> Result<()> {
    let n = "n".repeat(63);
    let plan = table_scan(Some("t"), &int32_schema(&[n.as_str(), "v"]), None)?
        .project(vec![col(format!("t.{n}")), col("t.v")])?
        .sort(vec![col(format!("t.{n}")).sort(true, true)])?
        .limit(0, Some(1))?
        .project(vec![col("t.v").alias(format!("{n}x"))])?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT "derived_limit"."v" AS "nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnx" FROM (SELECT "t"."nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn", "t"."v" FROM "t") AS "derived_limit" ORDER BY "derived_limit"."nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn" ASC NULLS FIRST LIMIT 1"#
    );
    Ok(())
}

/// A `HAVING` with a correlated reference stays inside the derived table, out of
/// reach of the rename above: `HAVING s > 10` reads the enclosing query's `s`,
/// not the `sum(u.a)` the rename calls `s`.
#[test]
fn test_rename_does_not_capture_a_correlated_having() -> Result<()> {
    let outer_s = || out_ref_col(DataType::Int64, "s");
    let inner = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .aggregate(Vec::<Expr>::new(), vec![sum(col("u.a")).alias("r")])?
        .filter(outer_s().gt(lit(10i64)))?
        .project(vec![col("r")])?
        .sort(vec![col("r").sort(true, true)])?
        .project(vec![col("r").alias("s")])?
        .build()?;
    let plan = table_scan(Some("o"), &int32_schema(&["s"]), None)?
        .project(vec![
            col("o.s"),
            Expr::ScalarSubquery(datafusion_expr::Subquery {
                subquery: Arc::new(inner),
                outer_ref_columns: vec![outer_s()],
                spans: datafusion_common::Spans::new(),
            })
            .alias("pick"),
        ])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT o.s, (SELECT derived_sort.r AS s FROM (SELECT sum(u.a) AS r FROM u HAVING (s > 10)) AS derived_sort ORDER BY derived_sort.r ASC NULLS FIRST) AS pick FROM o");
    Ok(())
}

/// The review's exact shapes for a key that a rename could capture once
/// aggregate resolution strips its qualifier: grouping aliases over a derived
/// input, an unqualified 63-byte name from a derived input under PostgreSQL, and
/// a constant grouping output. Each key reads the derived table by its qualified
/// name, so no output alias can stand in for it.
#[test]
fn test_keys_resolved_through_an_aggregate_are_read_from_the_derived_table() -> Result<()>
{
    let plan = table_scan(Some("t"), &int32_schema(&["k", "v"]), None)?
        .project(vec![col("t.k"), col("t.v")])?
        .aggregate(
            vec![col("t.k").alias("g"), col("t.v").alias("h")],
            Vec::<Expr>::new(),
        )?
        .project(vec![col("g"), col("h")])?
        .sort(vec![col("g").sort(true, true)])?
        .limit(0, Some(1))?
        .project(vec![col("h").alias("k")])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT derived_limit.h AS k FROM (SELECT k AS g, v AS h FROM (SELECT t.k, t.v FROM t) AS t GROUP BY k, v) AS derived_limit ORDER BY derived_limit.g ASC NULLS FIRST LIMIT 1");

    let n = "n".repeat(63);
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .project(vec![col("t.a").alias(n.as_str()), col("t.b").alias("v")])?
        .sort(vec![col(n.as_str()).sort(true, true)])?
        .limit(0, Some(1))?
        .project(vec![col("v").alias(format!("{n}x"))])?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT "derived_limit"."v" AS "nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnx" FROM (SELECT "t"."a" AS "nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn", "t"."b" AS "v" FROM "t") AS "derived_limit" ORDER BY "derived_limit"."nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn" ASC NULLS FIRST LIMIT 1"#
    );

    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .aggregate(vec![lit(1).alias("c")], vec![sum(col("t.a")).alias("s")])?
        .project(vec![col("c"), col("s")])?
        .sort(vec![col("c").sort(true, true), col("s").sort(false, false)])?
        .limit(0, Some(1))?
        .project(vec![col("s")])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT derived_limit.s FROM (SELECT 1 AS c, sum(t.a) AS s FROM t GROUP BY CAST(1 AS INTEGER)) AS derived_limit ORDER BY derived_limit.c ASC NULLS FIRST, derived_limit.s DESC NULLS LAST LIMIT 1");
    Ok(())
}

/// The correlated `HAVING` stays inside the derived table under a row limit
/// too, where the rename above cannot capture `s`.
#[test]
fn test_rename_does_not_capture_a_correlated_having_under_a_limit() -> Result<()> {
    let outer_s = || out_ref_col(DataType::Int64, "s");
    let inner = table_scan(Some("u"), &int32_schema(&["a"]), None)?
        .aggregate(Vec::<Expr>::new(), vec![sum(col("u.a")).alias("r")])?
        .filter(outer_s().gt(lit(10i64)))?
        .project(vec![col("r")])?
        .sort(vec![col("r").sort(true, true)])?
        .limit(0, Some(1))?
        .project(vec![col("r").alias("s")])?
        .build()?;
    let plan = table_scan(Some("o"), &int32_schema(&["s"]), None)?
        .project(vec![
            col("o.s"),
            Expr::ScalarSubquery(datafusion_expr::Subquery {
                subquery: Arc::new(inner),
                outer_ref_columns: vec![outer_s()],
                spans: datafusion_common::Spans::new(),
            })
            .alias("pick"),
        ])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT o.s, (SELECT derived_limit.r AS s FROM (SELECT sum(u.a) AS r FROM u HAVING (s > 10)) AS derived_limit ORDER BY derived_limit.r ASC NULLS FIRST LIMIT 1) AS pick FROM o");
    Ok(())
}

/// A constant grouping key that the projection above drops: written bare, both
/// `GROUP BY 1` and `ORDER BY 1` read as an ordinal of `sum(t.a)`, which
/// engines refuse in `GROUP BY` and sort by in `ORDER BY`. The aliased constant
/// is cast in `GROUP BY` like a bare one, and the key that resolves to it is
/// dropped, since it orders nothing.
#[test]
fn test_dropped_constant_grouping_key_is_not_an_ordinal() -> Result<()> {
    let plan = table_scan(Some("t"), &int32_schema(&["a", "b"]), None)?
        .aggregate(vec![lit(1).alias("c")], vec![sum(col("t.a")).alias("s")])?
        .sort(vec![col("c").sort(true, true), col("s").sort(false, false)])?
        .limit(0, Some(1))?
        .project(vec![col("s")])?
        .build()?;
    assert_snapshot!(plan_to_sql(&plan)?, @"SELECT sum(t.a) AS s FROM t GROUP BY CAST(1 AS INTEGER) ORDER BY sum(t.a) DESC NULLS LAST LIMIT 1");
    Ok(())
}

/// A derived table the unparser has to name inside a subquery correlated on a
/// relation of the same name keeps an invented name. Named after `t`, it would
/// capture the correlated `t.a`: `a <> t.a` would compare each inner row with
/// itself, and the `EXISTS` would hold for no row of the outer `t`.
#[test]
fn derived_table_in_a_subquery_correlated_on_its_relation_keeps_an_invented_name()
-> Result<()> {
    let schema = int32_schema(&["a"]);
    // The volatile output makes the projection a derived table of its own, so
    // the predicate reads `r` by name rather than drawing a second value.
    let correlated = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.a"), random().alias("r")])?
        .filter(
            col("t.a")
                .not_eq(out_ref_col(DataType::Int32, "t.a"))
                .and(col("r").gt_eq(lit(0.0))),
        )?
        .build()?;
    let plan = table_scan(Some("t"), &schema, None)?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT * FROM "t" WHERE EXISTS (SELECT "a", "r" FROM (SELECT "t"."a", random() AS "r" FROM "t") AS "derived_projection" WHERE (("a" <> "t"."a") AND ("r" >= 0.0)))"#
    );
    Ok(())
}

/// A derived table over `t` joined with another scan of `t` cannot take the name
/// `t`: the `FROM` would name two relations `t`, which PostgreSQL rejects.
#[test]
fn derived_table_beside_a_relation_of_the_same_name_keeps_an_invented_name() -> Result<()>
{
    use datafusion_expr::JoinType::Inner;
    let schema = int32_schema(&["a", "c"]);
    let computed = table_scan(Some("t"), &schema, Some(vec![0]))?
        .project(vec![col("t.a"), (col("t.a") + lit(1)).alias("k")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(computed)
        .join_on(
            table_scan(Some("t"), &schema, Some(vec![1]))?.build()?,
            Inner,
            vec![col("k").eq(col("t.c"))],
        )?
        .project(vec![col("t.c")])?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT "t"."c" FROM (SELECT "t"."a", ("t"."a" + 1) AS "k" FROM "t") AS "derived_projection" INNER JOIN "t" ON ("k" = "t"."c")"#
    );
    Ok(())
}

/// PostgreSQL keeps only the first 63 bytes of an identifier, so a derived table
/// named after a long relation name captures a correlated reference to another
/// relation whose name shares those bytes.
#[test]
fn derived_table_named_like_a_correlated_relation_after_truncation_keeps_an_invented_name()
-> Result<()> {
    let prefix = "a".repeat(63);
    let (inner, outer) = (format!("{prefix}i"), format!("{prefix}o"));
    let schema = int32_schema(&["a"]);
    let correlated = table_scan(Some("t"), &schema, None)?
        .alias(inner.as_str())?
        .project(vec![col(format!("{inner}.a")), random().alias("r")])?
        .filter(
            col(format!("{inner}.a"))
                .not_eq(out_ref_col(DataType::Int32, format!("{outer}.a").as_str()))
                .and(col("r").gt_eq(lit(0.0))),
        )?
        .build()?;
    let plan = table_scan(Some("u"), &schema, None)?
        .alias(outer.as_str())?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT * FROM "u" AS "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaao" WHERE EXISTS (SELECT "a", "r" FROM (SELECT "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaai"."a", random() AS "r" FROM "t" AS "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaai") AS "derived_projection" WHERE (("a" <> "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaao"."a") AND ("r" >= 0.0)))"#
    );
    Ok(())
}

/// An aggregate join input inside a subquery correlated on a relation that
/// carries the name the unparser would invent for it is not given that name.
#[test]
fn invented_derived_table_name_never_captures_a_correlated_reference() -> Result<()> {
    let count_t = table_scan(Some("t"), &int32_schema(&["x"]), None)?
        .aggregate(Vec::<Expr>::new(), vec![count(lit(1)).alias("a")])?
        .build()?;
    let correlated = LogicalPlanBuilder::from(count_t)
        .cross_join(table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?)?
        .filter(out_ref_col(DataType::Int32, "derived_aggregate.a").eq(lit(7)))?
        .project(vec![col("u.id")])?
        .build()?;
    let plan = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .alias("derived_aggregate")?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @r#"SELECT * FROM "v" AS "derived_aggregate" WHERE EXISTS (SELECT "u"."id" FROM (SELECT COUNT(1) AS "a" FROM "t") AS "derived_aggregate_1" CROSS JOIN "u" WHERE ("derived_aggregate"."a" = 7))"#
    );
    Ok(())
}

/// A correlated reference that names no relation, spelled like an output of an
/// aggregate join input's derived table, would bind to that output instead of the
/// enclosing relation: refused.
#[test]
fn aggregate_join_input_refuses_a_correlation_it_would_capture() -> Result<()> {
    let count_t = table_scan(Some("t"), &int32_schema(&["x"]), None)?
        .aggregate(Vec::<Expr>::new(), vec![count(lit(1)).alias("a")])?
        .build()?;
    let correlated = LogicalPlanBuilder::from(count_t)
        .cross_join(table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?)?
        .filter(
            Expr::OuterReferenceColumn(
                Arc::new(Field::new("a", DataType::Int32, false)),
                Column::from_name("a"),
            )
            .eq(lit(7)),
        )?
        .project(vec![col("u.id")])?
        .build()?;
    let plan = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    let error = Unparser::new(&UnparserPostgreSqlDialect {})
        .plan_to_sql(&plan)
        .expect_err("the aggregate's derived table would capture the correlation");
    assert_contains!(
        error.strip_backtrace(),
        "Unparsing an aggregate as a derived table of its own is not supported"
    );
    Ok(())
}

/// A relation named like an alias the unparser numbers keeps a derived table
/// over it from taking that name, which a derived table of the unparser's own
/// can take too.
#[test]
fn derived_table_over_a_relation_named_like_an_invented_alias_keeps_an_invented_name()
-> Result<()> {
    let left = table_scan(Some("derived_aggregate_1"), &int32_schema(&["a"]), None)?
        .project(vec![
            col("derived_aggregate_1.a"),
            (col("derived_aggregate_1.a") + lit(1)).alias("k"),
        ])?
        .build()?;
    let right = table_scan(Some("u"), &int32_schema(&["x"]), None)?
        .aggregate(Vec::<Expr>::new(), vec![count(lit(1)).alias("n")])?
        .build()?;
    let plan = LogicalPlanBuilder::from(left)
        .cross_join(right)?
        .project(vec![col("k")])?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT "k" FROM (SELECT "derived_aggregate_1"."a", ("derived_aggregate_1"."a" + 1) AS "k" FROM "derived_aggregate_1") AS "derived_projection" CROSS JOIN (SELECT COUNT(1) AS "n" FROM "u") AS "derived_aggregate_2""#
    );
    Ok(())
}

/// A correlated reference in the join condition beside an aggregate join input
/// is spelled with the name the unparser numbers for derived tables. The
/// aggregate's derived table takes another number, so the condition still reads
/// the enclosing relation.
#[test]
fn aggregate_join_input_beside_a_join_condition_correlation_takes_another_name()
-> Result<()> {
    use datafusion_expr::JoinType::Inner;
    let grouped = table_scan(Some("t"), &int32_schema(&["x"]), None)?
        .aggregate(vec![(col("t.x") + lit(0)).alias("a")], Vec::<Expr>::new())?
        .build()?;
    let correlated = LogicalPlanBuilder::from(grouped)
        .join_on(
            table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?,
            Inner,
            vec![out_ref_col(DataType::Int32, "derived_aggregate_1.a").eq(lit(7))],
        )?
        .project(vec![col("u.id")])?
        .build()?;
    let plan = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .alias("derived_aggregate_1")?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT * FROM "v" AS "derived_aggregate_1" WHERE EXISTS (SELECT "u"."id" FROM (SELECT ("t"."x" + 0) AS "a" FROM "t" GROUP BY ("t"."x" + 0)) AS "derived_aggregate_2" INNER JOIN "u" ON ("derived_aggregate_1"."a" = 7))"#
    );
    Ok(())
}

/// A filter over an aggregate join input is that aggregate's `HAVING`, inside
/// its derived table: applied to the joined rows, it would count them instead.
#[test]
fn filter_over_an_aggregate_join_input_stays_in_its_derived_table() -> Result<()> {
    let counted = table_scan(Some("t"), &int32_schema(&["x"]), None)?
        .aggregate(Vec::<Expr>::new(), vec![count(lit(1)).alias("n")])?
        .filter(col("n").gt(lit(2)))?
        .build()?;
    let plan = LogicalPlanBuilder::from(counted)
        .cross_join(table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?)?
        .project(vec![lit(1).alias("z")])?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT 1 AS "z" FROM (SELECT COUNT(1) AS "n" FROM "t" HAVING (COUNT(1) > 2)) AS "derived_aggregate_1" CROSS JOIN "u""#
    );
    Ok(())
}

/// A correlated reference that names no relation could bind to an output of the
/// aggregate's derived table, here once PostgreSQL shortens both names to 63
/// bytes: refused.
#[test]
fn aggregate_join_input_refuses_an_unqualified_correlation_its_output_could_capture()
-> Result<()> {
    let prefix = "a".repeat(63);
    let (inner, outer) = (format!("{prefix}i"), format!("{prefix}o"));
    let grouped = table_scan(Some("t"), &int32_schema(&["x"]), None)?
        .aggregate(
            vec![(col("t.x") + lit(0)).alias(inner.as_str())],
            Vec::<Expr>::new(),
        )?
        .build()?;
    let correlated = LogicalPlanBuilder::from(grouped)
        .cross_join(table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?)?
        .filter(
            Expr::OuterReferenceColumn(
                Arc::new(Field::new(outer.as_str(), DataType::Int32, false)),
                Column::from_name(outer.as_str()),
            )
            .eq(lit(7)),
        )?
        .project(vec![col("u.id")])?
        .build()?;
    let plan = table_scan(Some("v"), &int32_schema(&[outer.as_str()]), None)?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @"This feature is not implemented: Unparsing an aggregate as a derived table of its own is not supported when a correlated reference that names no relation is spelled like its output aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaai"
    );
    Ok(())
}

/// An aggregate join input whose outputs all come from `t` takes that name, which
/// nothing else in the statement uses, even though a correlated reference uses a
/// name the unparser numbers for derived tables.
#[test]
fn aggregate_join_input_takes_its_relation_name_beside_a_numbered_correlation()
-> Result<()> {
    let grouped = table_scan(Some("t"), &int32_schema(&["x"]), None)?
        .aggregate(vec![col("t.x")], Vec::<Expr>::new())?
        .build()?;
    let correlated = LogicalPlanBuilder::from(grouped)
        .cross_join(table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?)?
        .filter(out_ref_col(DataType::Int32, "derived_aggregate_2.a").eq(lit(7)))?
        .project(vec![col("u.id")])?
        .build()?;
    let plan = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .alias("derived_aggregate_2")?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    assert_snapshot!(
        Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan)?,
        @r#"SELECT * FROM "v" AS "derived_aggregate_2" WHERE EXISTS (SELECT "u"."id" FROM (SELECT "t"."x" FROM "t" GROUP BY "t"."x") AS "t" CROSS JOIN "u" WHERE ("derived_aggregate_2"."a" = 7))"#
    );
    Ok(())
}

/// Every derived aggregate in a statement takes its number past the names its
/// relations and correlated references use: here the join-input aggregate
/// skips `derived_aggregate_1` (a relation), and the stacked aggregate beside it
/// must then skip `derived_aggregate_3`, which the join condition correlates on.
#[test]
fn derived_aggregates_beside_each_other_take_numbers_no_correlation_uses() -> Result<()> {
    use datafusion_expr::JoinType::Inner;
    let left = table_scan(Some("derived_aggregate_1"), &int32_schema(&["x"]), None)?
        .aggregate(
            vec![(col("derived_aggregate_1.x") + lit(0)).alias("a")],
            Vec::<Expr>::new(),
        )?
        .filter(col("a").gt(lit(0)))?
        .build()?;
    let right = table_scan(Some("r"), &int32_schema(&["x"]), None)?
        .aggregate(vec![(col("r.x") + lit(0)).alias("b")], Vec::<Expr>::new())?
        .build()?;
    let correlated = LogicalPlanBuilder::from(left)
        .join_on(
            right,
            Inner,
            vec![out_ref_col(DataType::Int32, "derived_aggregate_3.b").eq(lit(7))],
        )?
        .aggregate(Vec::<Expr>::new(), vec![count(lit(1)).alias("n")])?
        .filter(col("n").gt(lit(0)))?
        .project(vec![col("n")])?
        .build()?;
    let plan = table_scan(Some("v"), &int32_schema(&["b"]), None)?
        .alias("derived_aggregate_3")?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @r#"SELECT * FROM "v" AS "derived_aggregate_3" WHERE EXISTS (SELECT COUNT(1) AS "n" FROM (SELECT ("derived_aggregate_1"."x" + 0) AS "a" FROM "derived_aggregate_1" GROUP BY ("derived_aggregate_1"."x" + 0) HAVING (("derived_aggregate_1"."x" + 0) > 0)) AS "derived_aggregate_2" INNER JOIN (SELECT ("r"."x" + 0) AS "b" FROM "r" GROUP BY ("r"."x" + 0)) AS "derived_aggregate_4" ON ("derived_aggregate_3"."b" = 7) HAVING (COUNT(1) > 0))"#
    );
    Ok(())
}

/// A correlated reference that names no relation and is spelled like none of
/// the aggregate's outputs binds to the enclosing relation either way.
#[test]
fn aggregate_join_input_beside_an_unqualified_correlation_on_another_name() -> Result<()>
{
    let count_t = table_scan(Some("t"), &int32_schema(&["x"]), None)?
        .aggregate(Vec::<Expr>::new(), vec![count(lit(1)).alias("a")])?
        .build()?;
    let correlated = LogicalPlanBuilder::from(count_t)
        .cross_join(table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?)?
        .filter(
            Expr::OuterReferenceColumn(
                Arc::new(Field::new("b", DataType::Int32, false)),
                Column::from_name("b"),
            )
            .eq(lit(7)),
        )?
        .project(vec![col("u.id")])?
        .build()?;
    let plan = table_scan(Some("v"), &int32_schema(&["b"]), None)?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @r#"SELECT * FROM "v" WHERE EXISTS (SELECT "u"."id" FROM (SELECT COUNT(1) AS "a" FROM "t") AS "derived_aggregate_1" CROSS JOIN "u" WHERE ("b" = 7))"#
    );
    Ok(())
}

/// A derived table the unparser gives a fixed name, here the `DISTINCT` inside a
/// row-limited join input, would capture a correlated reference that names a
/// relation of that name. The statement already has a relation of the name, so
/// the derived table takes the next free numbered one, and the correlated
/// `derived_distinct.a` still reads the enclosing relation.
#[test]
fn invented_derived_table_name_a_correlation_uses_is_renumbered() -> Result<()> {
    let limited = table_scan(Some("t"), &int32_schema(&["x"]), None)?
        .project(vec![col("t.x").alias("a")])?
        .distinct()?
        .filter(col("a").not_eq(out_ref_col(DataType::Int32, "derived_distinct.a")))?
        .project(vec![col("a")])?
        .sort(vec![col("a").sort(true, false)])?
        .alias("s")?
        .limit(0, Some(1))?
        .build()?;
    let correlated = LogicalPlanBuilder::from(limited)
        .cross_join(table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?)?
        .project(vec![col("u.id")])?
        .build()?;
    let plan = table_scan(Some("v"), &int32_schema(&["a"]), None)?
        .alias("derived_distinct")?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @r#"SELECT * FROM "v" AS "derived_distinct" WHERE EXISTS (SELECT "u"."id" FROM (SELECT * FROM (SELECT "a" FROM (SELECT DISTINCT "t"."x" AS "a" FROM "t") AS "derived_distinct_1" WHERE ("a" <> "derived_distinct"."a") ORDER BY "a" ASC NULLS LAST) AS "s" LIMIT 1) AS "s" CROSS JOIN "u")"#
    );
    Ok(())
}

/// A row-limited join input over `LATERAL FLATTEN`, inside a subquery correlated
/// on a relation named like the alias the unparser numbers FLATTENs with: the
/// FLATTEN takes the next number, so the correlated `_unnest_1."VALUE"` still
/// reads the enclosing relation.
#[test]
fn snowflake_flatten_beside_a_correlation_on_its_numbered_name_takes_another()
-> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new_list_field(DataType::Int32, true))),
            true,
        ),
    ]);
    let limited = table_scan(Some("source"), &schema, None)?
        .project(vec![
            col("source.items").alias("__unnest_placeholder(items)"),
            col("source.id"),
        ])?
        .unnest_column("__unnest_placeholder(items)")?
        .project(vec![
            col("source.id"),
            col("__unnest_placeholder(items)").alias("item"),
            Expr::OuterReferenceColumn(
                Arc::new(Field::new("VALUE", DataType::Int32, false)),
                Column::new(Some("_unnest_1"), "VALUE"),
            )
            .alias("val"),
        ])?
        .limit(0, Some(1))?
        .build()?;
    let correlated = LogicalPlanBuilder::from(limited)
        .cross_join(table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?)?
        .filter(col("val").eq(lit(7)))?
        .project(vec![col("u.id")])?
        .build()?;
    let plan = table_scan(Some("v"), &int32_schema(&["VALUE"]), None)?
        .alias("_unnest_1")?
        .filter(exists(Arc::new(correlated)))?
        .build()?;
    let snowflake = SnowflakeDialect::new();
    let unparsed = Unparser::new(&snowflake).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @r#"SELECT * FROM "v" AS "_unnest_1" WHERE EXISTS (SELECT "u"."id" FROM (SELECT "source"."id", "_unnest_2"."VALUE" AS "item", "_unnest_1"."VALUE" AS "val" FROM "source" CROSS JOIN LATERAL FLATTEN(INPUT => "source"."items", OUTER => true) AS "_unnest_2" LIMIT 1) AS "source" CROSS JOIN "u" WHERE ("val" = 7))"#
    );
    Ok(())
}

/// A correlated reference inside a derived table's own body cannot see the name
/// the unparser gives that derived table, so sharing it is no capture.
#[test]
fn invented_derived_table_name_a_correlation_inside_it_uses_is_kept() -> Result<()> {
    let correlated = table_scan(Some("u"), &int32_schema(&["x"]), None)?
        .filter(col("u.x").eq(out_ref_col(DataType::Int32, "derived_projection.x")))?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["x"]), None)?
        .alias("derived_projection")?
        .filter(exists(Arc::new(correlated)))?
        .project(vec![col("derived_projection.x").alias("a")])?
        .project(vec![col("a")])?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @r#"SELECT "a" FROM (SELECT "derived_projection"."x" AS "a" FROM "t" AS "derived_projection" WHERE EXISTS (SELECT * FROM "u" WHERE ("u"."x" = "derived_projection"."x"))) AS "derived_projection""#
    );
    Ok(())
}

/// A filter over an aggregate stacked below the one a SELECT carries is derived
/// with it, and the SELECT's references to the relation it encloses are
/// requalified onto the derived table's name: left as `t.a`, the count would
/// read the outer query's `t`.
#[test]
fn filter_over_a_stacked_aggregate_join_input_requalifies_its_references() -> Result<()> {
    let grouped = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .aggregate(vec![col("t.a")], Vec::<Expr>::new())?
        .filter(lit(true))?
        .build()?;
    let counted = LogicalPlanBuilder::from(grouped)
        .cross_join(table_scan(Some("v"), &int32_schema(&["z"]), None)?.build()?)?
        .aggregate(
            Vec::<Expr>::new(),
            vec![count(col("t.a") + col("v.z")).alias("c")],
        )?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .project(vec![
            col("t.a"),
            Expr::ScalarSubquery(datafusion_expr::Subquery {
                subquery: Arc::new(counted),
                outer_ref_columns: vec![],
                spans: datafusion_common::Spans::new(),
            })
            .alias("n"),
        ])?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @r#"SELECT "t"."a", (SELECT COUNT(("derived_aggregate_1"."a" + "v"."z")) AS "c" FROM (SELECT "t"."a" FROM "t" GROUP BY "t"."a" HAVING true) AS "derived_aggregate_1" CROSS JOIN "v") AS "n" FROM "t""#
    );
    Ok(())
}

/// An aggregate join input whose qualified outputs the SELECT reads by `t`,
/// beside another relation named `t`, cannot take that name, and under any other
/// the references would bind to the other `t`: refused.
#[test]
fn aggregate_join_input_beside_a_relation_of_its_name_is_refused() -> Result<()> {
    use datafusion_expr::JoinType::Inner;
    let schema = int32_schema(&["g", "c"]);
    let grouped = table_scan(Some("t"), &schema, Some(vec![0]))?
        .aggregate(vec![col("t.g")], Vec::<Expr>::new())?
        .build()?;
    let plan = LogicalPlanBuilder::from(grouped)
        .join_on(
            table_scan(Some("t"), &schema, Some(vec![1]))?.build()?,
            Inner,
            vec![col("t.g").eq(col("t.c"))],
        )?
        .project(vec![col("t.g"), col("t.c")])?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @"This feature is not implemented: Unparsing an aggregate as a derived table of its own is not supported when its output t.g is read by a relation's name the derived table cannot take"
    );
    Ok(())
}

/// A filter over an aggregate stacked below the SELECT's own, as a FULL JOIN
/// input: its derived table's name would have to replace `t` in the join
/// condition too, which is built after the input is walked. Refused, as the
/// FULL JOIN input's predicate is.
#[test]
fn filter_over_a_stacked_aggregate_full_join_input_is_refused() -> Result<()> {
    use datafusion_expr::JoinType::Full;
    let grouped = table_scan(Some("t"), &int32_schema(&["g"]), None)?
        .aggregate(vec![col("t.g")], Vec::<Expr>::new())?
        .filter(lit(true))?
        .build()?;
    let counted = LogicalPlanBuilder::from(grouped)
        .join_on(
            table_scan(Some("u"), &int32_schema(&["g"]), None)?.build()?,
            Full,
            vec![col("t.g").eq(col("u.g"))],
        )?
        .aggregate(Vec::<Expr>::new(), vec![count(lit(1)).alias("n")])?
        .build()?;
    let plan = table_scan(Some("t"), &int32_schema(&["g"]), None)?
        .project(vec![
            col("t.g"),
            Expr::ScalarSubquery(datafusion_expr::Subquery {
                subquery: Arc::new(counted),
                outer_ref_columns: vec![],
                spans: datafusion_common::Spans::new(),
            })
            .alias("n"),
        ])?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @"This feature is not implemented: Unparsing a predicate on a FULL JOIN input that is not applied by one of its table scans is not supported"
    );
    Ok(())
}

/// A ROLLUP aggregate as a join input would need a derived table listing its
/// grouping columns without the internal grouping id, which the aggregate's
/// own SELECT list cannot do: refused rather than inlined, which drops the
/// grouping, or emitted with the grouping set in the SELECT list.
#[test]
fn rollup_aggregate_join_input_is_refused() -> Result<()> {
    use datafusion_expr::JoinType::Inner;
    let rolled = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .aggregate(
            vec![Expr::GroupingSet(datafusion_expr::GroupingSet::Rollup(
                vec![col("t.a")],
            ))],
            vec![count(lit(1)).alias("n")],
        )?
        .build()?;
    let plan = LogicalPlanBuilder::from(rolled)
        .join_on(
            table_scan(Some("u"), &int32_schema(&["a"]), None)?.build()?,
            Inner,
            vec![col("t.a").eq(col("u.a"))],
        )?
        .project(vec![col("t.a"), col("n"), col("u.a")])?
        .build()?;
    let unparsed = Unparser::new(&UnparserPostgreSqlDialect {}).plan_to_sql(&plan);
    assert_snapshot!(
        unparsed.map(|sql| sql.to_string()).unwrap_or_else(|e| e.strip_backtrace()),
        @"This feature is not implemented: Unparsing an aggregate as a derived table of its own is not supported when it groups by grouping sets"
    );
    Ok(())
}

/// A derived table whose outputs a relation `t` qualifies is refused when a
/// field access above it reads a field of a column `t`, a struct or a map. The
/// references above read the derived table's outputs as `t.a`, and the field
/// access is written `t.a` too: named `t`, the derived table answers the field
/// path with its column `a`; named anything else, the qualified references
/// bind to the field. Without such a field access, it takes the name `t`.
#[test]
fn test_derived_table_over_a_relation_named_like_a_field_column_is_refused() -> Result<()>
{
    let struct_type = DataType::Struct(arrow::datatypes::Fields::from(vec![Field::new(
        "a",
        DataType::Int32,
        false,
    )]));
    let map_type = DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(arrow::datatypes::Fields::from(vec![
                Field::new("keys", DataType::Utf8, false),
                Field::new("values", DataType::Int32, true),
            ])),
            false,
        )),
        false,
    );
    for column_type in [struct_type, map_type] {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("t", column_type.clone(), false),
        ]);
        // The field path `t.t['a']` above a pass-through projection.
        let field_path = table_scan(Some("t"), &schema, None)?
            .project(vec![col("t.a"), col("t.t")])?
            .project(vec![datafusion_functions::core::expr_fn::get_field(
                col("t.t"),
                "a",
            )])?
            .build()?;
        // The column `t.a` above a derived join input, and no field access.
        let qualified = table_scan(Some("t"), &schema, None)?
            .project(vec![
                col("t.a"),
                col("t.t"),
                (col("t.a") + lit(1)).alias("k"),
            ])?
            .cross_join(table_scan(Some("u"), &int32_schema(&["id"]), None)?.build()?)?
            .project(vec![(col("t.a") + lit(0)).alias("result")])?
            .build()?;
        for (dialect, expected) in [
            (
                &DefaultDialect {} as &dyn UnparserDialect,
                r#"SELECT (t.a + 0) AS "result" FROM (SELECT t.a, t.t, (t.a + 1) AS k FROM t) AS t CROSS JOIN u"#,
            ),
            (
                &SqliteDialect {},
                "SELECT (`t`.`a` + 0) AS `result` FROM (SELECT `t`.`a`, `t`.`t`, (`t`.`a` + 1) AS `k` FROM `t`) AS `t` CROSS JOIN `u`",
            ),
            (
                &UnparserPostgreSqlDialect {},
                r#"SELECT ("t"."a" + 0) AS "result" FROM (SELECT "t"."a", "t"."t", ("t"."a" + 1) AS "k" FROM "t") AS "t" CROSS JOIN "u""#,
            ),
        ] {
            assert_eq!(
                Unparser::new(dialect)
                    .plan_to_sql(&field_path)
                    .expect_err("no name keeps both spellings bound")
                    .strip_backtrace(),
                "This feature is not implemented: Unparsing a derived table is not supported when its outputs come from a relation t and a field access above it reads a column of that name",
                "{column_type}"
            );
            assert_eq!(
                Unparser::new(dialect).plan_to_sql(&qualified)?.to_string(),
                expected,
                "{column_type}"
            );
        }
    }
    Ok(())
}

/// A derived table the unparser names itself does not take a name a relation
/// beside it already has: two relations of one name in a `FROM` are an error.
#[test]
fn test_invented_derived_table_name_skips_a_relation_of_that_name() -> Result<()> {
    let plan = table_scan(Some("t"), &int32_schema(&["a"]), None)?
        .cross_join(table_scan(Some("u"), &int32_schema(&["b"]), None)?.build()?)?
        .project(vec![
            col("t.a"),
            col("u.b"),
            (col("t.a") + lit(1)).alias("c"),
        ])?
        .join_on(
            table_scan(Some("derived_projection"), &int32_schema(&["a"]), None)?
                .build()?,
            datafusion_common::JoinType::Inner,
            vec![lit(true)],
        )?
        .project(vec![col("derived_projection.a")])?
        .build()?;
    for (dialect, expected) in [
        (
            &DefaultDialect {} as &dyn UnparserDialect,
            "SELECT derived_projection.a FROM (SELECT t.a, u.b, (t.a + 1) AS c FROM t CROSS JOIN u) AS derived_projection_1 INNER JOIN derived_projection ON true",
        ),
        (
            &UnparserPostgreSqlDialect {},
            r#"SELECT "derived_projection"."a" FROM (SELECT "t"."a", "u"."b", ("t"."a" + 1) AS "c" FROM "t" CROSS JOIN "u") AS "derived_projection_1" INNER JOIN "derived_projection" ON true"#,
        ),
    ] {
        assert_eq!(
            Unparser::new(dialect).plan_to_sql(&plan)?.to_string(),
            expected
        );
    }
    // Where the dialect keeps too few bytes of an identifier for any numbered
    // name to differ from the one taken, it is refused rather than looped on.
    let short = CustomDialectBuilder::default()
        .with_identifier_max_length(Some("derived_projection".len()))
        .build();
    assert_eq!(
        Unparser::new(&short)
            .plan_to_sql(&plan)
            .expect_err("every numbered name truncates to the taken one")
            .strip_backtrace(),
        "This feature is not implemented: Unparsing a derived table is not supported when the statement already uses the name derived_projection and the dialect's identifier length leaves no room for a numbered one"
    );
    Ok(())
}

/// [`without_identity_aliases`] does not map a `derived_*` name a scan also
/// carries, or one two subquery aliases carry: the references spelled with it
/// could bind to either, and mapping them would equate plans that differ.
#[test]
fn test_identity_alias_normalization_keeps_an_ambiguous_derived_name() -> Result<()> {
    let exists_over = |name: &str| -> Result<LogicalPlan> {
        let inner = table_scan(Some("t"), &int32_schema(&["a"]), None)?
            .alias(name)?
            .project(vec![lit(1)])?
            .build()?;
        table_scan(Some("t"), &int32_schema(&["a"]), None)?
            .cross_join(
                table_scan(Some("derived_projection"), &int32_schema(&["a"]), None)?
                    .build()?,
            )?
            .filter(exists(Arc::new(inner)))?
            .build()
    };
    let reads = |column: &str| -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(exists_over("derived_projection")?)
            .project(vec![col(column)])?
            .build()
    };
    let none = std::collections::HashSet::new();
    assert_ne!(
        without_identity_aliases(reads("derived_projection.a")?, &none)?,
        without_identity_aliases(reads("t.a")?, &none)?
    );
    Ok(())
}

/// A numbered alias skips a struct column's name: `derived_aggregate_1.a` reads
/// field `a` of the group key named `derived_aggregate_1`, which a derived table
/// of that name would answer with its column `a`.
#[test]
fn test_numbered_alias_skips_a_struct_column_name() -> Result<()> {
    let struct_type = DataType::Struct(arrow::datatypes::Fields::from(vec![Field::new(
        "a",
        DataType::Int32,
        false,
    )]));
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("s", struct_type, false),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .aggregate(
            vec![
                col("t.a").alias("a"),
                col("t.s").alias("derived_aggregate_1"),
            ],
            Vec::<Expr>::new(),
        )?
        .aggregate(
            Vec::<Expr>::new(),
            vec![
                sum(datafusion_functions::core::expr_fn::get_field(
                    col("derived_aggregate_1"),
                    "a",
                ))
                .alias("n"),
            ],
        )?
        .build()?;
    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        "SELECT sum(derived_aggregate_1.a) AS n FROM (SELECT t.a AS a, t.s AS derived_aggregate_1 FROM t GROUP BY t.a, t.s) AS derived_aggregate_2"
    );
    Ok(())
}

/// Where the dialect keeps too few bytes of an identifier for any numbered
/// aggregate alias to differ from a relation the statement already has, a
/// derived table that has to be named is refused rather than looped on, and one
/// the dialect leaves unnamed is not asked for a name at all.
#[test]
fn test_numbered_alias_truncated_to_a_taken_name_is_refused() -> Result<()> {
    let plan = table_scan(Some("derived_aggregate"), &int32_schema(&["a"]), None)?
        .aggregate(
            vec![col("derived_aggregate.a").alias("g")],
            Vec::<Expr>::new(),
        )?
        .filter(lit(true))?
        .aggregate(Vec::<Expr>::new(), vec![sum(col("g")).alias("n")])?
        .project(vec![col("n")])?
        .build()?;
    let short = || {
        CustomDialectBuilder::default()
            .with_identifier_max_length(Some("derived_aggregate".len()))
    };
    assert_eq!(
        Unparser::new(&short().build())
            .plan_to_sql(&plan)?
            .to_string(),
        "SELECT sum(g) AS n FROM (SELECT derived_aggregate.a AS g FROM derived_aggregate GROUP BY derived_aggregate.a HAVING true)"
    );
    assert_eq!(
        Unparser::new(&short().with_requires_derived_table_alias(true).build())
            .plan_to_sql(&plan)
            .expect_err("every numbered name truncates to the taken one")
            .strip_backtrace(),
        "This feature is not implemented: Unparsing a derived table is not supported when the dialect's identifier length leaves no room for a numbered name the statement does not already use"
    );
    Ok(())
}

/// A struct column pruned below a derived table cannot meet a reference above
/// it, so it does not keep the derived table from its relation's name.
#[test]
fn test_struct_column_pruned_below_a_derived_table_leaves_its_name() -> Result<()> {
    let struct_type = DataType::Struct(arrow::datatypes::Fields::from(vec![Field::new(
        "a",
        DataType::Int32,
        false,
    )]));
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("t", struct_type, false),
    ]);
    let plan = table_scan(Some("t"), &schema, None)?
        .project(vec![col("t.a")])?
        .project(vec![(col("t.a") + lit(0)).alias("result")])?
        .build()?;
    assert_eq!(
        plan_to_sql(&plan)?.to_string(),
        r#"SELECT (a + 0) AS "result" FROM (SELECT t.a FROM t) AS t"#
    );
    Ok(())
}

#[test]
fn test_table_scan_with_skip() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("age", DataType::Utf8, false),
    ]);
    let scan = |skip, fetch| -> Result<String> {
        let scan = TableScanBuilder::new("t1", table_source(&schema))
            .with_skip(skip)
            .with_fetch(fetch)
            .build()?;
        let plan = LogicalPlanBuilder::table_scan(scan)?.build()?;
        Ok(plan_to_sql(&plan)?.to_string())
    };

    assert_snapshot!(scan(Some(5), Some(10))?, @"SELECT * FROM t1 LIMIT 10 OFFSET 5");
    assert_snapshot!(scan(Some(5), None)?, @"SELECT * FROM t1 OFFSET 5");
    assert_snapshot!(scan(None, Some(10))?, @"SELECT * FROM t1 LIMIT 10");
    Ok(())
}
