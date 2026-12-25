<!---
  Licensed to the Apache Software Foundation (ASF) under one
  or more contributor license agreements.  See the NOTICE file
  distributed with this work for additional information
  regarding copyright ownership.  The ASF licenses this file
  to you under the Apache License, Version 2.0 (the
  "License"); you may not use this file except in compliance
  with the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing,
  software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  KIND, either express or implied.  See the License for the
  specific language governing permissions and limitations
  under the License.
-->

# Spice patches on DataFusion 56.0.0

What happened to each patch of the `spiceai-55` line on this one. One row per
pull request, or per commit where a pull request bundled several. The last rows are
fixes from upstream `branch-56` that are newer than the 56.0.0 tag.

- **present** (232): the change is on this branch.
- **upstreamed** (49): 56.0.0 has it; the note names the upstream change.
- **dropped** (11): not on this branch, for the reason given.

A change that adds, drops or upstreams a patch updates its row here.

## The rule for volatile functions

**A query without a volatile function gets the plan of unmodified 56.0.0, plus the patches
below that are about such queries. A query with a volatile function that this plan gets
wrong is rejected with an error.** It never gets a plan, an evaluation order or a
simplification of its own: each time that was tried, other queries got wrong rows. A patch
that changes the plan of a query without a volatile function to fix one with it is wrong.

The patches for volatile functions, checked against the rule:

| commits | what is left of them | without a volatile function |
| --- | --- | --- |
| b56f30d8e, 1d289deb0, bf76b70b5 | `ANY`, `ALL` and `IN` are rejected in `rewrite_set_comparison.rs` and `sql/src/expr/mod.rs` | not touched. A table function that does not declare a volatility counts as volatile |
| 0141eaab0, 89b242eec | nothing for volatile functions. The special plan for one constant row is removed, because it also changed other queries | as 56.0.0, so `count(3 = ANY (SELECT 3))` has no plan |
| 5308cfecd | the alias of a subquery is rejected in `HAVING`, `QUALIFY` and `GROUP BY`, and a list of one subquery in `expr_simplifier.rs`. The new evaluation order and the list that stayed a list are removed | as 56.0.0 |
| d85faea48 | a volatile filter stays above an aggregate, where the query has it | not touched |
| 1de7b0282, 38d44eb6a | a function or a table function is marked volatile | not touched |

## Fixes made on this line, on top of both sides

| change | why |
| --- | --- |
| A predicate with `TRY_CAST` never marks a Parquet row group or page as fully matched | 56.0.0 skips the row filter there and returns rows whose `TRY_CAST` is NULL |
| A correlated scalar subquery with a filter above its `HAVING` is rejected | 56.0.0 drops the `HAVING` and returns a value |
| A null-aware join is unparsed as `NOT IN`, or as `NOT EXISTS` with the NULL cases written out; Substrait gets the NULL cases in the join expression. A null-aware mark join that has no such form is rejected | 56.0.0 plans `NOT IN` as a null-aware join, and both converters dropped the flag and returned rows that `NOT IN` excludes |
| One precedence rule (`unparser/precedence.rs`) puts an operand in parentheses unless it binds tighter than the operator beside it on every engine. Comparisons and predicates never go bare inside one another, and `\|\|`, `->` and bitwise operators never go bare at all. Pretty SQL regroups nothing but chains of `AND` and chains of `OR` | `(NOT a) IN (...)` became `NOT a IN (...)`, and pretty SQL turned `a = (b < c)` into `a = b < c` and `a + (b + c)` into `a + b + c`, which can have other results; `-(-a)` became a comment |
| The DuckDB dialect writes `^` as `xor(a, b)` and `~`, `~*`, `!~`, `!~*` as `regexp_matches`, through the new hook `Dialect::binary_operator_to_sql`. A dialect that wraps another one has to forward it. A pattern is passed on as it is: `\w`, `\d`, `\s` and `\b`, and their negations, know only ASCII in DuckDB and Unicode in DataFusion, so they can still differ for other text | DuckDB reads `^` as a power and its `~` matches the whole string, so the SQL returned other rows |
| Eager aggregation keeps the null-aware keys of the join it rebuilds | 56.0.0 joins can have them; the rule failed to plan the query |
| A comparison through `TRY_CAST`, or a physical cast with `safe`, is not rewritten when the cast can overflow to NULL | the rewrite returned rows whose `TRY_CAST` is NULL |
| A named-argument call with a gap is rejected unless the function resolves names itself (`TypeSignature::UserDefined`). An async one gets a NULL for each parameter that is skipped, and checks it in `coerce_types`, which `AsyncScalarUDF` forwards | the next argument was used at the wrong position |
| A nested loop join reads its build batches with the declared schema, like `concat_batches` in the other joins. A column of another type, a NULL in a column declared without one, also in its dictionary, or a column with the name of another declared one is still an error | 56.0.0 rejects batches whose nullability, metadata or column names differ from the declared schema, which remote sources send |
| `ResolveGroupingFunction` keeps the internal grouping id when the projection above the aggregate reads it | an unoptimized plan with `grouping()` over grouping sets failed to plan after a Substrait round trip, because 56.0.0 decodes it with such a projection |
| A correlated scalar, `IN`, `EXISTS` or `LATERAL` subquery over an aggregate is rejected when its value for an unmatched row, or whether a `HAVING` keeps that row, cannot be computed | the query returned a wrong value for unmatched rows, or lost them |
| `LATERAL` drops an outer row when the `HAVING` rejects the aggregate's row over no input | the join returned the outer row with NULLs |
| A correlated aggregate is grouped by a correlation column under a cast only when the cast is known to keep different keys different: integers to wider integers or text, text to text, and the numeric and date widenings in `keeps_values_distinct`. With any other cast, for example text to integer, the subquery is rejected | one outer row matched several groups |
| A correlated aggregate without `GROUP BY` below a join in its subquery is rejected | it failed with an unrelated schema error |
| A filter that reads no column stays above an aggregate without `GROUP BY` or with grouping sets, `ROLLUP` or `CUBE`, and a volatile filter stays above every aggregate | the aggregate returned a row over no input that the filter rejects, or groups with some of their rows missing |
| `ANY`/`ALL` over a correlated aggregate with a `HAVING` keeps the aggregate's row over no input. It is rejected when the `HAVING` or the `SELECT` list holds a correlated, `EXISTS` or `IN` subquery, outside of a `WHERE` clause or a `SELECT` list, and when a filter above the `HAVING` holds an expression that is not known to be free of errors (`may_fail`: a division, a narrowing cast, decimal arithmetic, most functions). The check does not look inside an uncorrelated scalar subquery: the engine runs that before the query that holds it and reports its error whether or not a row needs the value, so the rewrite adds no error | the comparison was wrong for outer rows with no match |
| `ANY`/`ALL` over a subquery or an array is rejected when either side calls a volatile function at any depth, also where one plan would evaluate it once. One walk decides this everywhere, `is_volatile_over` in `datafusion/expr/src/utils.rs`: it looks into subqueries, table functions, and the aggregates, windows and groupings that compute a side. Accepted are values computed before the comparison: a column of a derived table, as in `x = ANY (...)` over `(SELECT random() AS x ...)`, and a subquery that reads a `MATERIALIZED` CTE defined outside the comparison (one defined inside it is rejected). In `HAVING` and `QUALIFY` the alias of a volatile function is such a column, as in 56.0.0. Not seen, so such a query can return a wrong result: a volatile function under `UNNEST` in the left side, equal volatile scalar subqueries in different columns of a derived table, a view that a table provider hands to the planner as a plan, what a user-defined logical node does beyond the expressions it lists, and a function written in Rust that is not declared volatile but expands to a volatile call | the plans evaluate a side several times or share one evaluation between two comparisons, so the results matched no evaluation |
| `IN` and `NOT IN` over a subquery are rejected by the same rule, also when the subquery is not correlated, as in `k IN (SELECT k FROM t ORDER BY random() LIMIT 10)`. Allowing the uncorrelated ones was tried and is not safe: two of them that are equal become one join, so `v IN (SELECT f()) AND v IN (SELECT f())` calls `f` once, and equal scalar subqueries inside one are merged, so `0 IN (SELECT (SELECT f()) - (SELECT f()))` is always true. A list is accepted, except for a list of one scalar subquery, which 56.0.0 plans as `IN (subquery)`: it is rejected when either side holds a volatile function. Other equal volatile scalar subqueries share one evaluation, on both sides of a list too, so `(SELECT f()) IN (0, (SELECT f()))` and `ARRAY[(SELECT f())] IN (ARRAY[(SELECT f())])` are always true, which is wrong | they are `= ANY` and `<> ALL`; DuckDB evaluates each part on its own |
| `TableFunctionImpl::volatility` says whether a table function returns the same rows for each call. The default is volatile, so `ANY`, `ALL` and `IN` reject a subquery over a function that does not say. `range`, `generate_series` and the CLI's functions declare theirs. `list_files_cache`, `metadata_cache` and `statistics_cache` are volatile, because other queries change `hits` and `expires_in` is computed at each call. A function that reads files or the catalog, like `read_csv` and `table_list` in the examples, is stable: a query assumes that its files and tables do not change while it runs, as it does for a listing table. A volatile function anywhere in the arguments, also in a subquery, makes the call volatile; this is decided before the arguments are simplified. A function from another library (FFI) counts as volatile. Four limits: outside of `ANY`, `ALL` and `IN` a scan still gets the simplified arguments, so `range((f() = 2 OR NOT f() = 2)::bigint)` runs without a call of `f`, as on `spiceai-55` and in 56.0.0; a function that evaluates an argument while it is planned cannot read a `MATERIALIZED` CTE there, a function whose provider is a view is planned as that view and loses its volatility, and two calls whose arguments differ only inside a subquery get the same scan name, so they can be taken for one | the plan showed a table function as an ordinary table, and two calls were merged into one |
| `CREATE FUNCTION` makes a function volatile when its body or a default calls a volatile function, whatever it declares. Without a declared behavior and without such a call, the function factory gets no volatility and has to choose; one that chooses immutable for a body it cannot see through is wrong | a call is replaced by the body with the defaults after the checks for volatile functions |
| `GROUP BY` an expression that reads the alias of a volatile function is rejected; the bare alias works | the expression got its own copy of the function, so it grouped by another value than the alias has |
| `HAVING`, `QUALIFY` and a `GROUP BY` expression that read the alias of a subquery with a volatile function are rejected | the clause gets a copy of the subquery. A correlated one runs again, so the query returned rows that its own `HAVING` rejects |
| `x = ANY (array)` is NULL, and not false, when `x` is not found and the array has a NULL. It is a function of its own, `array_eq_any`, that wraps `array_has`; the planner calls it in place of `array_has`. `x <> ALL (array)` is `CASE WHEN array IS NULL THEN NULL WHEN array_length(array) = 0 THEN true ELSE NOT array_eq_any(array, x) END`: as the `CASE` of 56.0.0, it does not evaluate `x` for an empty or NULL array. So plans with these have other text and can share other common subexpressions. `= ANY` over a constant empty array is false at once, and not `IN ()`, which the simplifier would merge with another `IN` list of `x` to NULL for a NULL `x`. It covers every array, also a column and each type of list, and a dictionary with a NULL value. `-0.0` and `0.0` are equal. `NULL = ANY` over an empty array is false. `x <> ALL (ARRAY[ARRAY[]])` compares with the empty element. The name in plans, in serialized plans and of a column without an alias is `array_eq_any`, where 56.0.0 has `array_has`; with one name for both, a query with the two of them returned one in place of the other, or failed. An operation by name sees two columns too: a `NATURAL JOIN` of `SELECT 2 = ANY(a)` and `SELECT array_has(a, 2)` has no common column, and `UNION BY NAME` has two. The same alias on both sides restores one. The unparser writes `x = ANY(array)`, but not for DuckDB, which plans that as a subquery: it fails there in the condition of an outer, semi or anti join, and is false for a NULL array. DuckDB gets `array_length(a) <> 0 AND (array_has(a, x) OR CASE WHEN array_position(a, NULL) IS NOT NULL THEN NULL ELSE false END)`, and a volatile array is refused because this reads it more than once. `array_has` itself is unchanged: it stays false beside a NULL. So the two are different expressions now, and a query that uses one in `GROUP BY` or `DISTINCT ON` and the other in `SELECT`, `HAVING` or `ORDER BY` is rejected where 56.0.0 took them for the same. SQL for another engine is refused when the array is made with a function that is not known to return the same array there, by `Dialect::array_function_is_equivalent` (`unparser/array_origin.rs`). The functions are looked for in the plan that is written: in the array, in the columns it reads, and in each filter, sort, grouping and join condition below it, because these decide which row an array comes from. Comparisons of arrays with `<` and sorts by an array count too, because a NULL element sorts elsewhere. `array_agg` with an `ORDER BY` is accepted for integers, decimals, times and booleans only: engines order `-0.0` and `0.0`, and texts of a collation, differently. **The limit of this guard:** it covers a comparison that is still `ANY` or `ALL` when the SQL is written. The optimizer simplifies `x = ANY (ARRAY[f(a)])` to `x = f(a)`, and an array function in such a plain expression, or in a condition beside the comparison, is written as in any other query, also in 56.0.0 and on `spiceai-55`. Whoever pushes queries down has to keep its own list of the functions that differ in the engine. The same holds for the order of floats and texts: with `-0.0` and `0.0` in `f`, `ORDER BY f, id LIMIT 1` and `DISTINCT ON ... ORDER BY f` pick another row in DuckDB, with or without `ANY`, so an array of that row is only as consistent as the order of floats is in the two engines. Refusing it would refuse each sort by a float. The lists for DuckDB and PostgreSQL are measured: every element, the length and NULL, over numbers, text, booleans and nested arrays, with NULL elements, `-0.0`, NaN, and empty and NULL arrays. They were measured on DuckDB 1.5.2 and 2.0.1 and on PostgreSQL 16; measure them again before pushing down to another version. A function with one other result, or with SQL that fails there, on any of these versions is not in the list. The versions do differ: `array_has` with a NULL over an empty array is NULL in 1.5.2 and here, and false in 2.0.1. For DuckDB that leaves out `array_distinct`, `array_sort`, `array_intersect`, `array_concat`, `array_has` and its variants, `array_position`, `flatten`, `string_to_array`, `greatest`, `nullif`, the map functions, `first_value` and the other window functions, a slice with a negative stride, a resize to a size that can be NULL, and a `range` with an interval. The trait has an empty list, so a dialect that does not implement the method refuses every `= ANY` and `<> ALL` over an array: MySQL, SQLite, BigQuery, Snowflake and a `CustomDialect` do, and MySQL 8.4, SQLite and ClickHouse 24.8 reject that SQL. A dialect that has the comparison lists `array_eq_any` as well as the functions, and one that wraps another dialect has to forward `array_function_is_equivalent` and `supports_any_over_nested_arrays`. `DefaultDialect` writes SQL for DataFusion itself, says so with `Dialect::is_datafusion`, and no function is refused for it. That SQL is planned again (`unparser/replan.rs`), with the tables and the functions of the plan, and refused when DataFusion cannot plan it, as with the name `__common_expr_1` that the optimizer gives and reserves, or when a subquery would take a column from another query than in the plan. A part of a subquery that reads a column of the query around it is not planned again, because its SQL has a meaning only there. An `INTERSECT`, `EXCEPT` or `IN` whose key is computed in the `SELECT` list is refused there too: it is written as an `EXISTS`, which cannot read the key and would take a column with that name. Statements without such a comparison, and other dialects, are written as before. An array that is a scalar subquery is refused by every dialect but `DefaultDialect` and DuckDB. A cast that makes the array of a comparison is refused as a function is. **The text of the refusal is a contract:** each one has `= ANY or <> ALL over an array`, which only `array_refusal` adds, and `datafusion-table-providers` looks for that text to evaluate the plan in DataFusion instead. With another text those queries fail, so change both repositories together; what follows the text can change. A node or a cast that has no SQL keeps its own error, without the text, also beside a comparison: federation asks about each node of a plan, and an `Unnest` or a subquery has no SQL on its own but has it in the plan above, where a refusal would end the pushdown. When a part of that plan is refused, its error is the refusal, whichever part is written first. For `DefaultDialect` a refused inner node can still be below a plan that has SQL, because only the whole plan shows whether DataFusion can plan it; the rows are right, and less is pushed down. **What can be refused, for a caller that asks only about some plans:** a plan with `array_eq_any`, for any reason above, and for PostgreSQL also `generate_series`, an empty array (`make_array` without an argument, or a literal of a list), and `array_length` or `array_has` with a volatile argument. Change this list with each new call of `array_refusal`. PostgreSQL has no array of arrays, so `ANY` and `ALL` over one are refused (`Dialect::supports_any_over_nested_arrays`), and so is an empty array anywhere, because `ARRAY[]` has no type there. A dialect that says nothing about arrays writes `[]` in a query without a comparison. `array_length(a)` is written as `coalesce(array_length(a, 1), cardinality(a))` for it. `generate_series` as an array is refused for PostgreSQL in every query, with or without `ANY`: it makes rows there, so in `SELECT 2 = ANY(array_agg(id)), count(u) FROM (SELECT id, generate_series(x, 1, 1) AS u FROM t)` the array has an `id` once for each element of the column beside it. This and the refusals of an empty array and of a volatile `array_length` or `array_has` have the text of a refusal in every query, so the caller evaluates it. For PostgreSQL, `array_has(a, x)` is written with `array_positions`, because `x = ANY(a)` is NULL where `array_has` is false. It reads `x` twice, so a volatile `x` is refused, and it finds `0.0` for `-0.0`, as `= ANY` did. Tests: `array/array_has.slt`, `array_eq_any.rs`, the round trips of a serialized plan, and `eq_any_with_a_null_runs_in_duckdb`, which needs the `duckdb` command and so is ignored by default, `any_over_an_array_that_duckdb_makes_differently_is_refused`, `any_over_an_array_is_refused_unless_the_engine_is_known_to_have_it`, `a_refusal_is_found_beside_a_part_without_sql`, `refusals_of_array_comparisons_have_the_text_that_callers_look_for` and `any_over_an_array_that_would_not_replan_is_refused_for_datafusion`. Drop this when upstream plans `= ANY` with SQL's rule for NULL | since `apache/datafusion#24258`, `array_has` over a constructor is false there and no longer becomes `IN`, so `WHERE NOT (x = ANY (ARRAY[NULL, 2]))` returned rows. DuckDB returns none. `spiceai-55` returns none for a constructor, and wrong rows for most of the other arrays. `-0.0 = ANY (ARRAY[0.0])` was false on both |
| The error for a selected column that is not in `GROUP BY` no longer says "While expanding wildcard" | it said so for every query, also without a wildcard |
| `array_position` finds a NULL among structs, lists and maps | it failed for structs and maps, and found nothing among lists, so `ARRAY[2] <> ALL (ARRAY[ARRAY[1], NULL])` was true and not NULL |
| The unparser writes a NULL list, struct or map as `NULL`, and as `[]` in an `UNNEST`, which does not accept a NULL without a type. A few functions do not accept one either, so SQL with `array_position(NULL::bigint[], x)` or `array_to_string` of a NULL array fails in DataFusion | a NULL list became `[]`, another value, and the others failed |
| `DISTINCT ON` is rejected when the same call of a volatile function is in two of its keys, its sort and its selected values, as in `SELECT DISTINCT ON (b) random() < 0.5 AS b`. Two selected values can have the same call. It is also rejected when its `ORDER BY` calls a volatile function, as in `SELECT DISTINCT ON (k) k, i ... ORDER BY k, random()`. The first rule of the optimizer checks this, also for a subquery inside the sort, because `f() AND NOT f()` is simplified to false later. So a function that is never called is rejected too, as in `CASE WHEN false THEN random() ELSE v END` | they are separate expressions of an aggregate, so the query returned the same key twice, or a row with values of several rows, or not the first row. 56.0.0 and `spiceai-55` do too |
| `EXECUTE` rejects a parameter that calls a volatile function | it is simplified before it is bound, and `random() < 0.5 OR NOT random() < 0.5` became true without a call |
| The object version pin, and each file's ETag and version, are encoded in plans (protobuf tags from 1000) | a decoded scan read the current object instead of the listed one |
| Every option of a Vortex scan is encoded, and an option that is not set keeps the reader's default | decoding ignored the options |
| A Vortex, Avro or Parquet scan node without its feature is an error | decoding it panicked |
| Sort spill compaction subtracts view data buffers | arrow 60 counts them in `get_slice_memory_size` |

## Kept on purpose, check again on the next upgrade

- Memory-limited nested loop join is off (`ENABLE_MEMORY_LIMITED_EXECUTION`,
  spiceai/datafusion#324). 56.0.0 has fixes for it (apache/datafusion#24675,
  apache/datafusion#24677, apache/datafusion#24746), so it may be droppable.
- The vortex variant of `ListingTableScanNode` has protobuf tag 1000, because
  upstream uses 17 for `fetch`. Other fork-only fields also start at 1000.
- `vortex-datafusion` is pinned to the head of spiceai/vortex#123. Repin it to
  the merged commit.

## Patches

| PR / commit | subject | status | note |
| --- | --- | --- | --- |
| spiceai/datafusion#128 f000e3335 | fix: Ensure only tables or aliases that exist are projected fix: More dangling references | present |  |
| spiceai/datafusion#128 c703d72e1 | Do not double alias Exprs | present |  |
| spiceai/datafusion#128 c221d0c54 | Infer placeholder types for CASE expressions | present |  |
| spiceai/datafusion#128 5007f010b | Expand `infer_placeholder_types` to infer all possible placeholder types based on their express | present |  |
| spiceai/datafusion#128 9b2ffe159 | Fix `Expr::infer_placeholder_types` inference to not fail | present |  |
| spiceai/datafusion#128 cc4b31c6a | Support ExprNamed arguments to Scalar UDFs | present |  |
| spiceai/datafusion#128 65880c7c2 | feat: Improve column statistics handling with safe access and defaults | present |  |
| spiceai/datafusion#128 adea254e2 | Port metadata.rs (MetadataColumn) from spiceai-50 | present |  |
| spiceai/datafusion#128 38b6c042c | refactor: Make CollectLeftAccumulator a trait for custom left-side accumulators | present | reshaped onto upstream's probe completion; `visited_indices_bitmap` is upstream's |
| spiceai/datafusion#128 f32727fbb | feat: Add ObjectVersionType support to FileScanConfig and ParquetFileReaderFactory | present | tests or build only |
| spiceai/datafusion#128 633900a07 | feat: Port with_metadata_cols and with_object_versioning_type from spiceai-50 | present | tests or build only |
| spiceai/datafusion#128 c0da56a1f | fix: Allow named arguments to skip optional parameter positions | present |  |
| spiceai/datafusion#157 4ff4b84d9 | Cherry-pick improvements for `extract_dml_filters` | upstreamed | apache/datafusion#19633 (e82dc21d1) |
| spiceai/datafusion#128 2f3ca2cdb | Proto for de/serializing VortexOptions in logical/physical plans | present |  |
| spiceai/datafusion#128 5459c5280 | feature flag vortex | present |  |
| spiceai/datafusion#128 3af75aa45 | fix: Use iterative BinaryExpr evaluation for large nested chains | present |  |
| spiceai/datafusion#128 966e25be8 | fix: deduplicate imports in pruning_predicate.rs | dropped | import cleanup; the imports have changed since and need no fix |
| spiceai/datafusion#128 f5c18292d | fix: resolve remaining cherry-pick conflict artifacts | present |  |
| spiceai/datafusion#132 e10081577 | Restore Sort unparser guard for correct ORDER BY placement | upstreamed | apache/datafusion#20658 (8fdac0f43) |
| spiceai/datafusion#133 2cf498548 | Handle alias edge case | present |  |
| spiceai/datafusion#138 bfd27b87f | feat: Rename metadata columns to use underscore prefix (`_location`, `_last_modified`, `_size`) | present |  |
| spiceai/datafusion#140 12f2f2f09 | Merge upstream DataFusion branch-52 post-52.3.0 fixes | upstreamed | apache/datafusion#20279 (a544b8fc0) |
| spiceai/datafusion#142 f404e6acb | Revert "Support `table_partition_cols` in `CreateMemoryTable` and associated SQL parsing" | dropped | net-removed on spiceai-55: reverts 6930f5200 of the same line; the pair leaves no code |
| spiceai/datafusion#144 497da28ec | fix: Fix BigQuery timestamp literal format in SQL unparsing | upstreamed | apache/datafusion#21103 (a910b039d) |
| spiceai/datafusion#146 33a231531 | fix(unparser): Add `date_field_extract_style` and `interval_style` overrides for `BigQueryDiale | upstreamed | apache/datafusion#21296 (7e1a7104b) |
| spiceai/datafusion#147 f7d88aa82 | fix(unparser): Use FLOAT64 instead of DOUBLE in BigQueryDialect | present |  |
| spiceai/datafusion#148 b229c3cbb | fix(unparser): Disable column alias in table alias for BigQueryDialect | present | tests or build only |
| spiceai/datafusion#149 cdccd2533 | fix(unparser): fix column alias rewriting for Filter nodes preserved by Inexact filter pushdown | present |  |
| spiceai/datafusion#151 f9e35b561 | Add `supports_subquery_in_join_predicate` dialect flag to avoid subqueries in JOIN ON | dropped | net-removed on spiceai-55: its re-port was reverted by 632975d2f, so neither spiceai-55 nor this branch has the dialect hook |
| spiceai/datafusion#155 7fbc52975 | Implement `ExecutionPlan::fetch` and `ExecutionPlan::with_fetch` for `ProjectionExec` | present |  |
| spiceai/datafusion#161 289b74a64 | Carry Spice patches forward to DataFusion 53.1.0 | present |  |
| spiceai/datafusion#161 06e9d850f | fix: tolerate UDTF table-name args under DF53 strict arg coercion | present |  |
| spiceai/datafusion#162 1094616ca | Address Copilot review on restore-patches PR | present |  |
| spiceai/datafusion#162 63f54bf4a | Restore object versioning (ObjectVersionType) in parquet reader path | present |  |
| spiceai/datafusion#162 6f725f40f | Restore object-version cache invalidation (is_same_file_version) | present | tests or build only |
| spiceai/datafusion#161 7f7dd9ff6 | feat(unparser): faithfully unparse AT TIME ZONE instead of dropping the timezone | present |  |
| spiceai/datafusion#162 d599c7272 | Restore metadata columns on the DF53 projection model | present |  |
| spiceai/datafusion#166 506dabefd | feat(hash-join): re-port pluggable left-join accumulator seam onto DF53.1 | present |  |
| spiceai/datafusion#166 148ae5b75 | fix: bounds-guard project_statistics for metadata/partition columns beyond input stats | present |  |
| spiceai/datafusion#235 3919f28aa | fix: Disable join dynamic filters for null-equal joins | upstreamed | apache/datafusion#22965 (baa497d18) |
| spiceai/datafusion#167 200710b47 56c5de6de | fix: tests build and restore LIMIT placeholder typing | present | LIMIT operands are typed by upstream apache/datafusion#25364; the test build fixes and CAST typing stay |
| 7cbaf7d58 | Merge tag '54.0.0' into spiceai | dropped | merge commit; its resolutions are covered by the rows it touched |
| b8ad9dc6f | feat(hash-join): re-add HashJoin accumulator display | present |  |
| d37a426ed | fix: preserve field name/metadata in placeholder type inference | present |  |
| 632975d2f | Revert "Restore supports_subquery_in_join_predicate dialect flag (re-port #151)" | dropped | net-removed on spiceai-55: reverts the re-port of f9e35b561; the pair leaves no code |
| bf2b63c37 | Restore safe column-statistics access (re-port #121) | present |  |
| ebcc99f13 | fix(physical-optimizer): keep ORDER BY under ScalarSubqueryExec root | upstreamed | apache/datafusion#23677 (9eae6da6f) |
| spiceai/datafusion#168 994caa9af | feat(physical-plan): improve join cardinality estimation for computed keys (+ overflow guard) | present |  |
| spiceai/datafusion#169 33c9881a8 | Proper support for date_trunc in BigQueryDialect | present |  |
| spiceai/datafusion#170 ebb1aad3a ec52d75bb | fix(enforce_sorting): remap sort requirement through ProjectionExec on pushdown | upstreamed | apache/datafusion#23199 (31198bace) |
| spiceai/datafusion#171 15498b4c9 | Improve join cardinality estimation for multi-column and computed keys | present |  |
| spiceai/datafusion#172 caa0ff8be efccc623a 5242996d0 793da1595 +8 | feat(physical-optimizer): cost-based eager aggregation rule | present |  |
| spiceai/datafusion#174 9349f7f80 | fix(stats): recompute total_byte_size from per-column sizes after projection | present |  |
| spiceai/datafusion#176 5e447811a | fix(physical-optimizer): decline eager-aggregation pushes that a selective join discards | present |  |
| spiceai/datafusion#177 c94202b4b 1af54a07b | fix(unparser): inline computed projection aliases in ORDER BY expressions | present |  |
| spiceai/datafusion#178 9c4b242dd | feat(physical-optimizer): handle renaming projections in eager-aggregation | present |  |
| spiceai/datafusion#179 f2ca6006e | fix(physical-plan): estimate col=literal selectivity from NDV, not the flat 20% default | present |  |
| spiceai/datafusion#180 39133578c | refactor(physical-optimizer): use log::debug! for eager-aggregation decisions | present |  |
| spiceai/datafusion#181 8668601d3 46fc7da1f db1d14222 5bdc8a81c | fix(unparser): self-contained EXISTS subquery for semi/anti join build side | present |  |
| spiceai/datafusion#182 d5f96cfb7 | fix(physical-optimizer): keep coalesce required by a SinglePartition child slot in parallelize_ | present | tests or build only |
| e5aa73306 | fix(unparser): emit SELECT 1 for empty Projection nodes | present |  |
| spiceai/datafusion#184 be6b94631 e76ce373d 3c74952f1 | fix(unparser): keep bare output-column alias as top-level ORDER BY key | present |  |
| spiceai/datafusion#185 43dcd07b5 | fix(physical-optimizer): preserve eager decimal SUM schema | present |  |
| spiceai/datafusion#235 c2c0bacfb | fix: keep null-aware anti-join NULLs in the pushed dynamic filter | upstreamed | apache/datafusion#23104 (8d680db14) |
| spiceai/datafusion#186 be3013f5c | fix(functions-nested): array_any_value returns NULL for empty list elements | upstreamed | apache/datafusion#23775 (e084034f7) |
| spiceai/datafusion#235 586e68735 | fix: NOT IN with NULL subquery returns wrong results under SortMergeJoin | upstreamed | apache/datafusion#22810 (82f1b3646) |
| 6fb51e7b8 | fix(physical-optimizer): decline eager aggregation for grouping-set aggregates | present |  |
| spiceai/datafusion#235 6e673b00c | fix: skip dynamic filter pushdown for null-aware anti joins with a nullable build key | upstreamed | apache/datafusion#23173 (5975a2d57) |
| spiceai/datafusion#235 260b243b0 | fix: preserve aggregate filter pushdown order | upstreamed | apache/datafusion#22926 (2f25454ad) |
| spiceai/datafusion#235 82c6c7390 | fix: TopK aggregation drops groups whose MIN/MAX value is NULL | upstreamed | apache/datafusion#23684 (f8b9ed81f) |
| 3cebf16eb | fix(unparser): route an outer join's table-scan filters by the side they came from | present |  |
| c09e11106 | perf(unparser): move a join's scan filters instead of cloning them | present |  |
| e5bb89daa | fix(unparser): keep a hoisted join filter out of a null-extending join's WHERE | present |  |
| spiceai/datafusion#235 a57ed5e30 | fix: prevent incorrect results when pushing filters through anti joins | upstreamed | apache/datafusion#24045 (a3f0f939a) |
| spiceai/datafusion#195 fed13d9b9 | fix(unparser): don't emit AT TIME ZONE for fixed-offset timezones on DuckDB | present |  |
| a5d519e09 | add similar regression tests | present | tests or build only |
| edd8861e6 | fix(unparser): isolate a FULL JOIN's single-side scan filter in a derived subquery | present |  |
| ef11cf9be | fix(unparser): downgrade USING/NATURAL to ON for a hoisted null-extending predicate | present |  |
| f00f751a0 | fix(unparser): avoid hoisting full join predicates | present | tests or build only |
| spiceai/datafusion#235 09196c36b | fix: Fix nullability of logical `InSubquery` expression | upstreamed | apache/datafusion#23429 (70c26a067) |
| spiceai/datafusion#200 fe9b9c7fb | fix(unparser): inline a predicate's reference to an unnamed projection output | present |  |
| spiceai/datafusion#235 5f50da741 | fix: re-enable null-equal join dynamic filters with an IS NULL predicate | upstreamed | apache/datafusion#23106 (0d5f9b106) |
| 1c43ad804 | fix(unparser): keep ORDER BY out of a derived table when the sort key is computed | present |  |
| 25d87cdba | fix(common): report a cancelled task as an error, not an unreachable arm | present |  |
| spiceai/datafusion#201 9ec51c6f4 | fix(unparser): scope a bounded EXISTS build side, so its limit selects rows | present |  |
| spiceai/datafusion#202 fc8f8073f | fix(physical-plan): dedup a repeated predicate in `FilterExec::handle_child_pushdown_result` | present |  |
| 704d6e432 | fix(unparser): keep a fetch pushed into a join input, in its own scope | present |  |
| 8855fc018 | fix(unparser): unparse a stacked aggregate as a derived table | present |  |
| b23af4193 | fix(unparser): scope a limited input so a filter above it is not evaluated first | present |  |
| spiceai/datafusion#235 7d9f743b4 | fix: preserve NULL semantics in bitwise xor simplification | upstreamed | apache/datafusion#24248 (50cdbde1e) |
| 8e881090e | fix(unparser): refuse an EXISTS bound it cannot scope, rather than emit wrong rows | present |  |
| spiceai/datafusion#235 b90cb0777 | fix: preserve NULL semantics when simplifying col ~ '.*' | upstreamed | apache/datafusion#24380 (16b08db00) |
| spiceai/datafusion#325 f4b5b9e8b | Feat: add dictionaries as a supported group column type | upstreamed | apache/datafusion#23187 (c1b39bd50) |
| 24e3abe5f | fix(unparser): refuse an EXISTS correlation the subquery's own FROM would capture | present |  |
| dc6c5ec4e | fix(unparser): read the EXISTS body's scope from its FROM, not its output schema | present | tests or build only |
| e3a7cd9d9 | fix(unparser): key the capture refusal on the emitted qualifier, not the reference | present |  |
| e7466c7fb | fix(unparser): key an EXISTS body's alias scope on the identifier actually emitted | present | tests or build only |
| spiceai/datafusion#235 e9dc1dd4d | fix: account for empty scalar subqueries in nullability | upstreamed | apache/datafusion#24516 (4798476d5) |
| 0cd15ce63 | fix(unparser): capture an EXISTS correlation that carries no qualifier | present |  |
| 1241d25b4 | fix(unparser): compare the EXISTS capture guard on what the statement will say | present |  |
| 29e835ab6 | fix(unparser): let either emitted scope capture an outer reference, and key what the guard comp | present |  |
| 2bc07b6a0 | refactor(unparser): let the alias generators own the names, and ask the scope | present |  |
| spiceai/datafusion#235 2c0284f4c | perf: skip building FilterRemapper when there are no parent filters | upstreamed | apache/datafusion#24428 (6cc34421e) |
| 402c6bbaa | refactor(unparser): make an unreadable emitted scope a variant, not a flag beside the lists | present |  |
| 4236e538e | fix(unparser): name the FROM that captures the correlation, not one side of the join | present |  |
| 5662b36ce | fix(unparser): attribute an invented-alias name instead of refusing on sight | present |  |
| 58c1611f9 | fix(unparser): refuse a correlation a Snowflake FLATTEN relation's own columns answer to | present | tests or build only |
| 76122041d | fix(unparser): lose only a FLATTEN's column names, not its whole scope | present |  |
| 7c6b06311 | fix(unparser): name a derived table's unnamed outputs (fixes spiceai/spiceai#12751) | present |  |
| 960383eb7 | test(unparser): pin the filter path's dependence on the invented-alias answer | present | tests or build only |
| 99928544e | test(unparser): cover the folded rename that leaves a name exposed nowhere | present | tests or build only |
| a8f947f45 | fix(unparser): recognise only the numbered aliases the generators can build | present |  |
| bafa3d7e2 | fix(unparser): stop an alias over an extension standing in for the whole emitted FROM | present | tests or build only |
| c342fa6ee | refactor(unparser): keep each guard beside the thing it has to agree with | present |  |
| da87919fc | fix(unparser): refuse a correlation an extension's own emitted FROM would capture | present | tests or build only |
| e66ef4b89 | fix(unparser): refuse a reference reaching past the join from either half of an equi-join key | present |  |
| f77dcaea8 | fix(unparser): match the EXISTS capture guard to what the emitter writes | present |  |
| 04b98c47d | fix(unparser): decide a reference's arrival by an exact relation name | present |  |
| 109c74071 | fix(unparser): reach the outer references a nested subquery holds | present |  |
| 1a5f21987 | fix(unparser): take the names an alias over a join does not replace | present |  |
| 1e812eef2 | fix(unparser): answer for Expr::SetComparison too, and pin each variant separately | present |  |
| spiceai/datafusion#208 d800cb5bf | fix(joins): keep `Inner`/`Full` join metadata stable across an input swap | present | metadata helpers are reused with 56's signature |
| 50d113297 | refactor(unparser): reuse Expr::contains_outer, and fix two doc links that break rustdoc | present |  |
| 5dea42ee2 | fix(unparser): ask whether an alias holds a join, not how many relations | present |  |
| 89b1344be | fix(unparser): see through a build-side alias to the columns it does not shield | present |  |
| b23ff564c | fix(unparser): take the bare name a schema-qualified FROM introduces | present |  |
| c89b33208 | Merge pull request #207 from claudespice/fix/12840-exists-shadowed-correlation | dropped | merge commit; its content is in the rows of its own commits |
| d1c030bd2 | fix(unparser): do not read a buried relation as a reference's destination | present |  |
| d81439f2e | refactor(unparser): record the judgements the two unnest arms rest on | present |  |
| dc4201f77 | fix(unparser): scope a set-operation body's branches separately | present |  |
| e16193bbb | docs(unparser): state which buried set operations this reports on | present | comment only |
| ef07cb764 | fix(unparser): reach an outer reference held below the nearest subquery | present |  |
| spiceai/datafusion#325 700effe7b | perf: cache dictionary arc pointer | upstreamed | apache/datafusion#24418 (66a901f68), apache/datafusion#24416 (615c30b21) |
| spiceai/datafusion#209 947bf0374 | fix(unparser): do not let a DISTINCT ON output alias capture its own key | present |  |
| spiceai/datafusion#210 d7193e96e | fix: emit valid BigQuery set and window syntax | present |  |
| spiceai/datafusion#211 00f6865c0 | fix(unparser): two BigQuery renderings that refuse or reorder | present |  |
| spiceai/datafusion#212 a72bb6e10 | fix(unparser): type and name BigQuery temporal expressions the way BigQuery reads them | present |  |
| spiceai/datafusion#213 dfdde1496 | fix(parquet): pin listing-table footer and page reads to one generation | present |  |
| spiceai/datafusion#214 f9a635e6b | test(unparser): restore the rewrite.rs tests #212 deleted | present |  |
| spiceai/datafusion#235 5b73507ca | fix: preserve nested projection expressions | upstreamed | apache/datafusion#24686 (7a1f46864) |
| spiceai/datafusion#215 6006901cb | fix(substrait): support VarChar literals in consumer | present |  |
| spiceai/datafusion#216 f5edd9da1 24986b9ab d02047bac ddba3685c +5 | fix(unparser): five BigQuery renderings a federated pushdown is refused for | present |  |
| spiceai/datafusion#218 2ed49a363 18c01a884 42bdfdd03 4b734c629 +4 | fix(unparser): three BigQuery aggregate rewrites that change the result, and a decimal that ove | present |  |
| spiceai/datafusion#326 94cf16c40 | fix: RepartitionExec deadlock when its spill pool holds two open files (backport apache/datafus | upstreamed | apache/datafusion#24891 (09a2aff72) |
| 46166d7f6 | fix(spark): give an untyped NULL concat argument a string type | present |  |
| spiceai/datafusion#219 d5ba18b80 | fix(unparser): nine BigQuery rendering fixes — temporal parsing, recursive CTEs, date_part, ord | present |  |
| spiceai/datafusion#235 140c13f49 | fix: sort pushed below `GlobalLimitExec` ignores `skip`, returning too few rows | upstreamed | apache/datafusion#24958 (16ace4f3e) |
| spiceai/datafusion#222 b2806e8a3 | fix(unparser): preserve BigQuery integer division | present |  |
| spiceai/datafusion#223 de901e9a9 | chore: fix existing Rust lint failures | present |  |
| spiceai/datafusion#225 c2fbafe20 | fix(unparser): preserve recursive CTE column lists in joins | present |  |
| spiceai/datafusion#220 066c8c84c | fix(substrait): support enum function arguments for extract | present |  |
| spiceai/datafusion#226 11624fb82 | fix(substrait): give a subquery's scan of an enclosing scope's table its own qualifier | present |  |
| ce0105748 | fix(unparser): name a subquery alias's columns when the scan pushdown renames them (refs spicea | present |  |
| spiceai/datafusion#235 6a4a6983a | fix: aggregate dynamic filtering with unsupported expressions | upstreamed | apache/datafusion#24817 (b3cb365dd) |
| spiceai/datafusion#235 e72572d6b | fix: prevent panic and incorrect results for COUNT with ORDER BY | upstreamed | apache/datafusion#24997 (224cc563c) |
| spiceai/datafusion#325 987688db8 | refactor: widen `GroupColumn::vectorized_equal_to` to `&mut self` | upstreamed | apache/datafusion#25238 (9a1ad7c79) |
| spiceai/datafusion#235 7f292c2ee | fix: map pushed-down filter columns by position instead of by name | upstreamed | apache/datafusion#25259 (b376290aa) |
| spiceai/datafusion#325 9d75d6c36 | perf: reuse cached dictionary value hashes in vectorized_append | upstreamed | apache/datafusion#25185 (a0631edb7) |
| spiceai/datafusion#235 41bcddab7 | fix: `NOT IN (subquery)` with a constant value ignores NULLs in the subquery | upstreamed | apache/datafusion#25348 (edc936f38) |
| spiceai/datafusion#235 9ff4bf518 | fix: only propagate cast statistics through safe conversions | upstreamed | apache/datafusion#25227 (ccfe70480) |
| spiceai/datafusion#325 498648e43 | fix: preserve statistics for safe casts without extrema | upstreamed | apache/datafusion#25517 (993b3f323) |
| spiceai/datafusion#235 0fcd17afd | fix: plan a correlated `NOT IN (subquery)` as the `NOT EXISTS` it equals in a filter | upstreamed | apache/datafusion#21585, apache/datafusion#25339, apache/datafusion#25560: NOT IN plans as a null-aware join; tests kept |
| spiceai/datafusion#231 f9bd47df2 | fix(unparser): keep a FULL JOIN input's scan filters scoped when the input is a join (refs spic | present |  |
| spiceai/datafusion#232 f20e0f3d2 | fix(unparser): refuse an EXISTS build-side key that only the build projection binds (refs spice | present |  |
| 8ba22a65b | fix(unparser): scope a filter on a projection output that cannot be repeated, gated by dialect | present |  |
| ec9264990 | fix(unparser): swap a RightMark join's inputs, so it reads the relation it returns | present |  |
| spiceai/datafusion#243 15edc2c7b | Merge tag '55.1.0' into spiceai-55-patches | dropped | merge commit of 55.1.0; 56.0.0 contains it |
| spiceai/datafusion#243 29cbc4aaa | build: regenerate Cargo.lock against the pushed fork revisions | dropped | lockfile only; Cargo.lock is regenerated |
| spiceai/datafusion#243 75759ff76 | chore: clear the CI lint findings (clippy, rustdoc, rustfmt, taplo) | present |  |
| spiceai/datafusion#239 006f3d218 | fix(physical-plan): drop input sums from inner and outer join statistics | present |  |
| spiceai/datafusion#325 c5fed1bc6 | perf: reuse cached dictionary value slots in vectorized_equal_to | upstreamed | apache/datafusion#25652 (622354ff2) |
| spiceai/datafusion#243 d98ae645f | fix(unparser): keep to the declared MSRV in the ORDER BY unprojection | present |  |
| spiceai/datafusion#242 fc84f2d14 | Merge the Date32 literal fix into spiceai-55-patches-3, without metadata-column pruning | present |  |
| spiceai/datafusion#244 f5b39dca6 | Pin arrow-rs at the spiceai-59 merge (2e2cc330) | dropped | replaced by the arrow-rs 60.2.0 fork pin |
| spiceai/datafusion#249 2288d1a46 | fix(unparser): keep a join that is another join's right input on that join's right (refs spicea | present |  |
| spiceai/datafusion#249 917b07021 | fix(unparser): derive a Limit that is a join input under the scan's own name, unconditionally ( | present |  |
| spiceai/datafusion#249 b4c5b52b4 | test(execution): pin that an evicted entry's hit counter leaves with it (refs spiceai/spiceai#1 | present |  |
| spiceai/datafusion#249 cbda233a6 | refactor(unparser): keep the join arms' bookkeeping out of select_to_sql_recursively_inner's fr | present |  |
| spiceai/datafusion#240 01f433bca | feat(listing): prune file listing by metadata-column predicates (port of #229 to spiceai-55) | present |  |
| spiceai/datafusion#251 d3cfeacf9 | fix(datasource): a file that holds no rows gets no partition-column min/max | present |  |
| spiceai/datafusion#252 eea120e23 | fix(join_selection): keep the join order when a hash join already has a dynamic filter | upstreamed | apache/datafusion#26123: join selection keeps the order when a dynamic filter exists; tests kept |
| spiceai/datafusion#254 7bf101c40 | feat(catalog-listing): select a ListingTable's data files with a ListingFileFilter | present |  |
| spiceai/datafusion#255 f35bfc978 | fix(unparser): cast a MySQL timestamp to DATETIME(6) and cut its literal to the six digits MySQ | upstreamed | apache/datafusion#26886 for the cast precision; the six-digit literal cut is kept |
| spiceai/datafusion#256 f15d70051 | fix(substrait): read string and binary fields over columns of any width (refs spiceai/spiceai#1 | present |  |
| spiceai/datafusion#228 c4efc90b4 | feat(physical-plan): estimate IN lists and OR-of-equalities from NDV | present |  |
| spiceai/datafusion#257 bddf3056b | fix(unparser): correctly handle NULL rows in INTERSECT/EXCEPT (refs spiceai/spiceai#14941) | present |  |
| spiceai/datafusion#258 63df51067 | feat(common-runtime): mark waits on remote I/O with IoWaitExt and an IoWaitHook | present |  |
| spiceai/datafusion#259 72cdbc610 | fix(expr): keep placeholder type inference linear over deep expressions | present |  |
| spiceai/datafusion#260 cf084aa85 | feat(physical-optimizer): push an eliminated sort's fetch through a single-input repartition (r | present | a sort over a source that already has a limit now stays, because apache/datafusion#27079 does not push a sort below a limit; the test expects that |
| spiceai/datafusion#262 ddd5c8ce6 | fix(optimizer): keep a cast that drops decimal digits out of the comparison unwrap (refs spicea | upstreamed | apache/datafusion#22906: unwrap_cast rules; tests kept |
| spiceai/datafusion#266 e8d8abae9 | fix(sort): charge each slice of a shared batch for its own rows | present |  |
| spiceai/datafusion#246 1e8f32df2 | fix(unparser): keep a qualifier that an UNNEST or FLATTEN alias, a schema-qualified table or a | present |  |
| spiceai/datafusion#247 0e01a882f | fix(unparser): scope a sort key reading a projection output that cannot be repeated (refs spice | present |  |
| 51790d401 | fix(unparser): keep a union input's own ORDER BY and LIMIT inside that input | present |  |
| spiceai/datafusion#264 da908a7cb | fix(unparser): list every relation a join input reads when the input lists no columns of its ow | present |  |
| spiceai/datafusion#268 2e8b24f72 | fix(sort): copy a batch only when its rows are slices of larger buffers | present |  |
| spiceai/datafusion#270 790f88e46 c0f4552af a2510a353 546f1b3e5 +4 | Preserve predicate, aggregate, scan, and MySQL length semantics in SQL | present |  |
| spiceai/datafusion#271 b968d75e0 4d7d64213 dd3ff4475 12cac411b +1 | Preserve NOT operands and projected EXISTS input scopes | present |  |
| spiceai/datafusion#272 4740432fd 0b1ad483a 9f75d09a3 184497ab5 +6 | Preserve CASE types, checked unsigned negation, and aggregate dependencies | present | negation stays checked; aggregate dependencies are re-expressed on 56's structure |
| spiceai/datafusion#273 3a75c403e | fix(expr): align scalar UDF literal args with coerced return fields (refs spiceai/spiceai#15652 | upstreamed | apache/datafusion#23232 (c8573822e) |
| spiceai/datafusion#275 92f6fc418 | fix(sql): limit the nesting depth of SQL data types | present |  |
| spiceai/datafusion#279 553ed7ecc | fix(joins): make NestedLoopJoinExec and CrossJoinExec output cooperative | present |  |
| spiceai/datafusion#277 722c0fd40 | perf: materialize remaining ordered-aggregate groups once at end of input | upstreamed | apache/datafusion#25312, apache/datafusion#25639, apache/datafusion#25984: remaining ordered groups are materialized once; test kept |
| spiceai/datafusion#280 da7180153 | fix(joins): make HashJoinExec and SortMergeJoinExec output cooperative | present |  |
| 77b231d16 | fix(unparser): read a computed sort key over SELECT DISTINCT from a SELECT above it (refs spice | present |  |
| 9fab923b4 | fix(unparser): refuse a derived table whose outputs PostgreSQL shortens to one name | present |  |
| spiceai/datafusion#276 0d8d22046 | fix(eager-aggregation): keep an ungrouped COUNT at 0 over an empty join | present |  |
| spiceai/datafusion#283 324981c2f | fix(aggregates): bound grouped top-k preallocation by a constant instead of LIMIT | present | the bound is kept on 56's reworked heap and hash table |
| spiceai/datafusion#285 66e6f7f4a | fix(eager-aggregation): keep a rewritten count non-nullable | present | expected plans updated to 56 |
| spiceai/datafusion#287 c766690ae | fix(count): store a compacted copy of each nested COUNT(DISTINCT) value | present |  |
| spiceai/datafusion#274 6764203e6 | fix(unparser): keep an Unnest under an empty projection | present |  |
| spiceai/datafusion#288 59a3510f0 | fix(parquet): read the whole map when get_field keys into a map inside a struct | present | the map read is kept; its struct-null helper moved into upstream's `apply_parent_nulls`, which keeps a dense union's values shared |
| spiceai/datafusion#286 72692474a | fix(async_func): do not give an async UDF batches larger than its ideal_batch_size | present |  |
| spiceai/datafusion#295 f0f426287 | fix(unparser): write MySQL concatenation, integer division and float literals natively; standar | present |  |
| spiceai/datafusion#296 db1a56ac9 | fix: reject groups accumulator for bit_xor(DISTINCT) | upstreamed | apache/datafusion#24989 (681705e6f) |
| spiceai/datafusion#298 88ca8060e | Merge apache/datafusion 55.3.0 (7941823) into spiceai-55 | dropped | merge commit of 55.3.0; 56.0.0 contains it |
| spiceai/datafusion#300 b076da4bd 1da7ea740 | fix(functions): refuse a levenshtein batch too long to compare in bounded time | present |  |
| spiceai/datafusion#301 6fee662ce | perf(unparser): compile DefaultDialect's identifier regex once | present |  |
| spiceai/datafusion#297 0c8ece098 | refactor(async_func): let the coalescer split large batches instead of slicing by hand | present |  |
| spiceai/datafusion#303 47daf0792 | fix(datasource): decode every member of a concatenated bzip2, xz or zstd stream | present |  |
| spiceai/datafusion#306 de1c73173 | fix: translate SQL wildcards in SIMILAR TO patterns (port apache/datafusion#23188) | present | apache/datafusion#23188 is upstream; the fork's extension of it is kept |
| spiceai/datafusion#308 cf0ca3e1d | fix(optimizer): do not rewrite a regex that matches a backslash to LIKE | present |  |
| spiceai/datafusion#309 eefe301b6 | fix(unparser): quote the qualifier of a wildcard inside an expression | present |  |
| spiceai/datafusion#310 4d16bb8d7 | fix(optimizer): give the column of an ANY/ALL subquery a name of its own | present | expected plans updated to 56 |
| spiceai/datafusion#311 6487773da | fix(optimizer): backport the correlated count-bug fixes for aggregates without GROUP BY | present | apache/datafusion#25391, apache/datafusion#26544 and apache/datafusion#26677 are upstream; the correlation-key check for a HAVING on outer columns and grouped aggregates under a set operation are kept |
| spiceai/datafusion#315 603c0fc5c | fix: Decimal256 support in avg, Parquet bloom filters and hash join keys | present |  |
| spiceai/datafusion#312 f406ecb57 | fix(optimizer): compare with the one row of a groupless aggregate in ANY/ALL | upstreamed | apache/datafusion#26657 (123747e71) |
| spiceai/datafusion#313 f703f41a8 | fix(optimizer): compare with a groupless aggregate's row in ANY/ALL when a HAVING filters it | present |  |
| spiceai/datafusion#318 14ccab7f4 e5b693ee8 | feat: UDTFs for correlated LATERAL calls | present |  |
| spiceai/datafusion#320 74eeca062 2436c78a8 3900b813e | fix(unparser): write a LIKE ESCAPE character as the dialect writes a string literal | present |  |
| spiceai/datafusion#325 267d2da17 | perf: stop looking for the varying key bytes once a radix sort cannot pay | present |  |
| spiceai/datafusion#316 cb79e2d61 | fix(optimizer): apply a lifted HAVING to every value of a correlated scalar subquery | present |  |
| spiceai/datafusion#317 ff1dcac24 | fix: refuse count(DISTINCT <wildcard>), which was planned as count(DISTINCT 1) | present |  |
| spiceai/datafusion#325 4cc381f3d | perf: sort each approx_percentile_cont batch with a radix sort | present |  |
| spiceai/datafusion#325 7bcfcafd7 | bench: approx_percentile_cont's batch update and sort_total_order | present |  |
| spiceai/datafusion#325 abe8fef09 | test: approx_percentile_cont answers as its comparison sort did | present |  |
| spiceai/datafusion#325 bbdd5cbc8 | perf: keep the comparison sort's shortcuts in sort_total_order | present |  |
| spiceai/datafusion#325 d3bacd4f4 | perf: look at a batch's keys only where a radix sort can pay | present |  |
| spiceai/datafusion#325 0da9c03b2 | perf: intern a dictionary whose values a batch all uses without copying them | present | on 56's dictionary group values |
| spiceai/datafusion#325 1d3e5f22d | perf: group a single dictionary column through a key to group table | present |  |
| spiceai/datafusion#325 34bdadec3 | fix: estimate the size of a dictionary encoding cast from its input's | present |  |
| spiceai/datafusion#325 5aa479afe | fix: keep a column's statistics through a cast that only changes its dictionary encoding | present |  |
| spiceai/datafusion#325 65e4abc2d | fix: keep every group findable after GroupValuesColumn emits its first groups | present |  |
| spiceai/datafusion#325 6b4ee3230 | perf: match the dictionary group cache's kind once per batch, not per row | present |  |
| spiceai/datafusion#325 e6f2f67e7 | perf: pack a GROUP BY of dictionaries and integers into one integer key | present |  |
| spiceai/datafusion#325 100e52401 | perf: inline HashTableAllocExt::insert_accounted into its callers | present |  |
| spiceai/datafusion#322 13b562e80 | fix: refuse count(t.*) when t is on the nullable side of an outer join | present |  |
| spiceai/datafusion#323 da39fbc76 | fix: keep the preserved rows of a NATURAL outer join with no common column | present |  |
| spiceai/datafusion#325 66f7475df | fix: keep a dictionary cast's statistics exact only where its keys index every value | present |  |
| spiceai/datafusion#325 7dfcd2e06 | perf: keep the packed group values' new-group insert out of the lookup loop | present |  |
| spiceai/datafusion#324 e9c2f4d85 | fix: disable memory-limited (spilling) execution of NestedLoopJoinExec | present |  |
| spiceai/datafusion#325 9259929cf | test: describe approx_percentile_cont's comparison-sort reference by what it checks | present |  |
| spiceai/datafusion#332 9d75e6f0e | fix(unparser): keep row limits, sorts, join inputs and window columns in scope | present |  |
| spiceai/datafusion#333 c7e5046ae | Revert "fix: keep a correlated subquery predicate where it is" | dropped | net-removed on spiceai-55: reverts 94775cdc4 (apache/datafusion#329) of the same line; the pair leaves no code |
| spiceai/datafusion#269 89902e625 | fix(unparser): read a projection over a sort or limit from a named derived table, and derive st | present |  |
| spiceai/datafusion#335 2c4a88a98 | fix: keep file order for scans that advertise an output ordering (backport apache/datafusion#26 | upstreamed | apache/datafusion#26434 (63af08da1) |
| spiceai/datafusion#337 68a80c9e2 | feat(unparser): pass the cast input's type to the AT TIME ZONE dialect hook | present |  |
| spiceai/datafusion#338 1fbd77704 | fix: keep per-partition constant sort keys in a partitioned TopK (backport apache/datafusion#26 | upstreamed | apache/datafusion#26455 (7032b2317) |
| spiceai/datafusion#342 b71513de9 | fix: list only the partition prefix on a list-files cache miss | present | kept over apache/datafusion#23402, which caches a prefix listing; callers that forget a table remove only its base path |
| spiceai/datafusion#343 e4a823920 | fix(unparser): keep a row limit beside a volatile output where the engine flattens derived tabl | present | derived alias names in snapshots follow 56 |
| spiceai/datafusion#344 76a25fa7f 78bfa46f9 9432b7721 5a2c8a172 +7 | fix(unparser): keep a derived table's references bound where Substrait drops its alias | present |  |
| spiceai/datafusion#340 70738dc3b | test: regression slt for ORDER BY tag, col LIMIT n over a UNION ALL with per-branch literals | present | tests or build only |
| spiceai/datafusion#345 e9e99497e | fix(unparser): keep the cast of round's argument in PostgreSQL | present |  |
| spiceai/datafusion#346 063dd803e 32affcdf1 74ddb9e13 70601ed74 +1 | fix(unparser): name a derived table with qualified outputs on every dialect | present |  |
| spiceai/datafusion#347 706069131 | fix(physical-expr): don't keep constants on the side an outer join pads with NULLs (partial bac | upstreamed | apache/datafusion#26459 (bd219dc19), apache/datafusion#26747 (99e723dd4), apache/datafusion#26836 (503fde857) |
| spiceai/datafusion#348 e7065236a d8eb38828 3cc507a76 40e17def7 +1 | fix: keep the sorts that limits, offsets and merges depend on (backports of apache/datafusion#2 | upstreamed | apache/datafusion#26763 (16c1f26e6); apache/datafusion#24932 (408527ae5); apache/datafusion#27060 (3f197fe0b); apache/datafusion#25408 (7e102d74c); apache/datafusion#26654 (ebf485818) |
| spiceai/datafusion#349 a232f445a | fix: preserve only the maintained input ordering in joins (backport of apache/datafusion#25053) | present |  |
| spiceai/datafusion#351 c6a8d7ddb | fix: wrong window values under a LIMIT when the input has more than one partition (backport of | present |  |
| spiceai/datafusion#353 4786c6ef7 9563f3a32 | fix: keep a sort key that a grouping set or a UNION ALL arm changes | present | apache/datafusion#24422 covers grouping sets; the UNION ALL part is kept |
| spiceai/datafusion#350 d8487f483 | fix: round a timestamp literal by operator when a comparison unwraps a cast | upstreamed | apache/datafusion#22906: unwrap_cast rules; tests kept |
| spiceai/datafusion#352 708751bdf | fix: keep a sort's limit above a window that reads all its input (backport of apache/datafusion | present | on 56's limit pushdown |
| spiceai/datafusion#354 66ca9c289 8d7b5df7b c65798b97 | fix: limit only the groups a TopK aggregation may drop (ports of apache/datafusion#25066 and ap | present |  |
| spiceai/datafusion#355 b745ed97d | fix: keep looking for rows when a TRY_CAST in the filter gives NULL | present | moved into the inverted pruning predicate, so page and row filter skipping are covered too |
| spiceai/datafusion#356 8cbf59fe3 | fix: keep rows on both sides of midnight in a time-of-day filter (backport of apache/datafusion | upstreamed | apache/datafusion#26452 (6110f74f5) |
| spiceai/datafusion#358 c5ad2ae51 | fix: admit groups to the TopK aggregation's heap by the order that the heap keeps | present | forward-port from spiceai-55; 56.0.0 has the bug. The other parts of the pull request, a total order for the grouped `min` and `max` of floats and NaN keys in the hash table, are in 56.0.0 (apache/datafusion#24433, apache/datafusion#26445) |
| spiceai/datafusion#360 8b1f89346 96a66528e 5bd714375 73d3879ae +2 | fix: right min, max and order over Parquet files that store a column as another type than the table | present | forward-port from spiceai-55; 56.0.0 has the bugs. The distinct count of a file is inexact on 56, so two expected values differ |
| spiceai/datafusion#361 db82e2629 4a9a65496 380130ae5 eecd0c6ec +3 | fix: filters with a time zone, and rows and statistics of Parquet files with NULL, without bounds or of another type | present | forward-port from spiceai-55. Three parts are in 56.0.0, and only their tests are ported: NULL in the bounds of a file (apache/datafusion#26280), bounds with missing statistics (apache/datafusion#25228), and files grouped by partition, which 56 does not declare as partitioned once statistics regroup them. Of missing null counts (apache/datafusion#25242 is in 56.0.0), the zero for old parquet-rs writers is ported (apache/datafusion#27546), also into 56's pruning by row group order. 56 already keeps the cast of a timestamp to a time zone in a filter; only the cast to `UTC` or `+00:00` is removed here, see the next row |
| no pull request on `spiceai-55` | fix: read a timestamp without a zone in UTC when it is compared with a constant that has one | present | A timestamp without a zone is read in the session zone. When none is set, it is read in UTC if every operand with a zone is a constant (a literal, a parameter, or a function of these), and else in the zone of the other operand, as in 56.0.0 (apache/datafusion#25094). An explicit cast to a zone reads it in that zone. A comparison with a literal compares the column without the cast, so it can prune and be pushed down |
| spiceai/datafusion#363 23fb8e4b7 | fix: validate Parquet ordering across row groups | present | forward-port from spiceai-55. apache/datafusion#27163 is cherry-picked from upstream main, and the checks for untrusted byte array bounds (apache/datafusion#24525) are in 56.0.0. The fork's own part: a float column, also in a dictionary, counts as not ordered across row groups, and the deprecated bounds of unsigned integers are not used. Those of a BOOLEAN column are used, because its order is the same signed and unsigned. Drop the first part when the base has it |
| spiceai/datafusion#365 37b89c55a | fix: right values for nested windows under a LIMIT, and plan one grouping set over an endless ordered source again | present | forward-port from spiceai-55. 56.0.0 adds up the lookahead of stacked windows (apache/datafusion#26773), so the port is `WindowUDFImpl::reversed_limit_effect`, for a function that the planner reversed, and the single grouping set over an unbounded input, for which 56.0.0 has no plan. A wrapper around a `WindowUDFImpl` has to forward the new method; its default stops the limit |
| spiceai/datafusion#366 ae819c3c8 | fix: spill sorts and finish within the memory limit | present | forward-port from spiceai-55. From upstream main: apache/datafusion#26930, #26264, #28037, #28316, #28298, #28563, and the test of #27028; #27097 came with branch-56. The other changes of the pull request are in 56.0.0. As on spiceai-55, sorted runs are not split into smaller batches (apache/datafusion#26953). A `MemoryPool` with a limit should override the new `MemoryPool::transfer`, because the default counts the bytes twice for a moment, and one that wraps another pool should forward it. Drop when the base has them |
| spiceai/datafusion#250 1749ce4ee | fix(unparser): refuse a mark join whose mark a projection over a join passes up | present | review fix that missed the spiceai-55 backport; cherry-picked onto this line |
| apache/datafusion#27079 e6bd9f932 | feat: exact reverse scan for parquet sort pushdown (a node with a fetch stops sort and filter pushdown) | present | upstream backport from branch-56, e6bd9f932; drop when the base has it |
| apache/datafusion#27067 12d8e9053 | fix: keep nested Parquet binary fields out of the binary-to-string coercion | present | upstream backport from branch-56, 12d8e9053; drop when the base has it |
| apache/datafusion#27892 7fd35d911 | fix: don't drop a limit above a leaf in LimitPushdown | present | upstream backport from branch-56, 7fd35d911; drop when the base has it |
| apache/datafusion#27207 1c5ef36b1 | fix(proto): keep FILTER, IGNORE NULLS and reversal state of window expressions in physical plans | present | upstream backport from branch-56, 1c5ef36b1; drop when the base has it |
| apache/datafusion#27646 ea1e65ee8 | fix: skip volatile expressions when projecting equivalence classes | present | upstream backport from branch-56, ea1e65ee8; drop when the base has it |
| apache/datafusion#27066 f00ee4121 | fix: preserve join predicates during reordering | present | upstream backport from branch-56, f00ee4121; drop when the base has it |
| apache/datafusion#26736 9e9163e5a | fix: preserve local TopK limits during exact sort pushdown (merged with the fork's fetch helper) | present | upstream backport from branch-56, 9e9163e5a; drop when the base has it |
| apache/datafusion#28231 d6a2cf3c9 | fix: avoid over-reserving memory for sliced list build columns in HashJoinExec | present | upstream backport from branch-56, d6a2cf3c9; drop when the base has it |
| apache/datafusion#28048 0672301c9 | Always run the PhysicalExprAdapter on Parquet projections | present | upstream backport from branch-56, 0672301c9; drop when the base has it |
| apache/datafusion#28049 378f19f87 | Read only the leaves under a struct-valued get_field in Parquet projections | present | upstream backport from branch-56, 378f19f87; drop when the base has it |
