// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt::Write as _;
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock},
};

use super::array_origin;
use super::{
    Unparser, utils::bigquery_array_element_to_sql, utils::bigquery_date_trunc_to_sql,
    utils::bigquery_filtered_aggregate_to_sql, utils::bigquery_percentile_to_sql,
    utils::bigquery_renamed_scalar_fn, utils::bigquery_string_to_date_to_sql,
    utils::bigquery_string_to_timestamp_to_sql, utils::bigquery_to_timestamp_to_sql,
    utils::bigquery_to_unixtime_to_sql, utils::character_length_to_sql,
    utils::date_part_to_sql, utils::sqlite_date_trunc_to_sql,
    utils::sqlite_from_unixtime_to_sql,
};
use arrow::array::timezone::Tz;
use arrow::datatypes::{DataType, TimeUnit};
use chrono::DateTime;
use datafusion_common::tree_node::TreeNode;
use datafusion_common::{
    DataFusionError, Result, ScalarValue, internal_err, not_impl_err,
};
use datafusion_expr::utils::is_volatile_over;
use datafusion_expr::{Expr, Operator, SortExpr, lit, when};
use datafusion_functions_nested::{
    expr_fn::{array_has, array_length},
    position::array_position_udf,
};
use regex::Regex;
use sqlparser::tokenizer::Span;
use sqlparser::{
    ast::{
        self, BinaryOperator, Function, Ident, ObjectName, TimezoneInfo,
        WindowFrameBound, helpers::attached_token::AttachedToken,
    },
    keywords::ALL_KEYWORDS,
};

/// An identifier [`DefaultDialect`] can write unquoted. Compiled once:
/// `identifier_quote_style` runs for every identifier the unparser writes, and
/// compiling the pattern on each call was most of the time it took to unparse
/// a short query.
static UNQUOTED_IDENTIFIER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-zA-Z_][a-zA-Z0-9_]*$").unwrap());

pub type ScalarFnToSqlHandler =
    Box<dyn Fn(&Unparser, &[Expr]) -> Result<Option<ast::Expr>> + Send + Sync>;

/// `Dialect` to use for Unparsing
///
/// The default dialect tries to avoid quoting identifiers unless necessary (e.g. `a` instead of `"a"`)
/// but this behavior can be overridden as needed
///
/// **Note**: This trait will eventually be replaced by the Dialect in the SQLparser package
///
/// See <https://github.com/sqlparser-rs/sqlparser-rs/pull/1170>
/// See also the discussion in <https://github.com/apache/datafusion/pull/10625>
pub trait Dialect: Send + Sync {
    /// Return the character used to quote identifiers.
    fn identifier_quote_style(&self, _identifier: &str) -> Option<char>;

    /// The text written for a character inside a quoted identifier, for an
    /// engine that reads escape sequences there.
    ///
    /// Each listed character is written as its text and every other character
    /// as itself. The unparser reads its own identifiers back through the same
    /// list when it compares names, so every text has to start with a
    /// character the list escapes, and no text may start another. The default
    /// writes each character as itself.
    fn quoted_identifier_escapes(&self) -> &'static [(char, &'static str)] {
        &[]
    }

    /// Whether array literals should be rendered with the `ARRAY[...]` keyword.
    fn use_array_keyword_for_array_literals(&self) -> bool {
        false
    }

    /// Does the dialect support specifying `NULLS FIRST/LAST` in `ORDER BY` clauses?
    fn supports_nulls_first_in_sort(&self) -> bool {
        true
    }

    /// Does the dialect use TIMESTAMP to represent Date64 rather than DATETIME?
    /// E.g. Trino, Athena and Dremio does not have DATETIME data type
    fn use_timestamp_for_date64(&self) -> bool {
        false
    }

    fn interval_style(&self) -> IntervalStyle {
        IntervalStyle::PostgresVerbose
    }

    /// Does the dialect use DOUBLE PRECISION to represent Float64 rather than DOUBLE?
    /// E.g. Postgres uses DOUBLE PRECISION instead of DOUBLE
    fn float64_ast_dtype(&self) -> ast::DataType {
        ast::DataType::Double(ast::ExactNumberInfo::None)
    }

    /// How a floating-point literal is written: `FloatLiteralStyle`
    fn float_literal_style(&self) -> FloatLiteralStyle {
        FloatLiteralStyle::Decimal
    }

    /// The SQL type to use for Arrow Utf8 unparsing
    /// Most dialects use VARCHAR, but some, like MySQL, require CHAR
    fn utf8_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Varchar(None)
    }

    /// The SQL type to use for Arrow LargeUtf8 unparsing
    /// Most dialects use TEXT, but some, like MySQL, require CHAR
    fn large_utf8_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Text
    }

    /// The date field extract style to use: `DateFieldExtractStyle`
    fn date_field_extract_style(&self) -> DateFieldExtractStyle {
        DateFieldExtractStyle::DatePart
    }

    /// The style to use when unparsing DISTINCT FROM style expressions
    fn distinct_from_style(&self) -> DistinctFromStyle {
        DistinctFromStyle::FullText
    }

    /// The character length extraction style to use: `CharacterLengthStyle`
    fn character_length_style(&self) -> CharacterLengthStyle {
        CharacterLengthStyle::CharacterLength
    }

    /// The SQL type to use for Arrow Int64 unparsing
    /// Most dialects use BigInt, but some, like MySQL, require SIGNED
    fn int64_cast_dtype(&self) -> ast::DataType {
        ast::DataType::BigInt(None)
    }

    /// The SQL type to use for Arrow Int8 unparsing
    /// Most dialects use TinyInt, but PostgreSQL prefers SmallInt
    fn int8_cast_dtype(&self) -> ast::DataType {
        ast::DataType::TinyInt(None)
    }

    /// The SQL type to use for Arrow Int32 unparsing
    /// Most dialects use Integer, but some, like MySQL, require SIGNED
    fn int32_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Integer(None)
    }

    /// The SQL type to use for Timestamp unparsing
    /// Most dialects use Timestamp, but some, like MySQL, require Datetime
    /// Some dialects like Dremio does not support WithTimeZone and requires always Timestamp
    fn timestamp_cast_dtype(
        &self,
        _time_unit: &TimeUnit,
        tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        let tz_info = match tz {
            Some(_) => TimezoneInfo::WithTimeZone,
            None => TimezoneInfo::None,
        };

        ast::DataType::Timestamp(None, tz_info)
    }

    /// The SQL type to cast a timestamp *literal* to.
    ///
    /// Separate from [`Self::timestamp_cast_dtype`] because a literal is emitted
    /// as text that either carries a zone offset or does not, so the cast target
    /// has to agree with the string and not only with the Arrow type.
    ///
    /// The default discards `tz`, since not every SQL has a type with a zone, as Spark.
    /// A dialect whose `TIMESTAMP` does not keep the instant of such a text has to
    /// override it.
    fn timestamp_literal_cast_dtype(
        &self,
        time_unit: &TimeUnit,
        _tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        self.timestamp_cast_dtype(time_unit, &None)
    }

    /// How this dialect spells a decimal of `precision` and `scale`.
    ///
    /// `None` keeps `DECIMAL(precision, scale)`, which is what every dialect has
    /// always received. A dialect whose decimal types carry different limits has
    /// to select between them here, because the width follows from arithmetic —
    /// dividing two decimals widens the scale — and not from any declared type.
    ///
    /// Both halves of the width matter: `precision - scale` is the integer part,
    /// which is where the digits a sum or a product grows into actually live, so
    /// a dialect selecting on `scale` alone silently narrows it.
    fn decimal_type_to_sql(&self, _precision: u64, _scale: i64) -> Option<ast::DataType> {
        None
    }

    /// The most sub-second digits the dialect's timestamp literals hold, or
    /// `None` when it places no limit of its own.
    ///
    /// A dialect whose timestamp type is less precise than Arrow's may reject a
    /// literal carrying more digits than it can store rather than rounding it, so
    /// the unparser truncates the fractional second first. Truncation drops
    /// precision the target could not have represented anyway, but it does move
    /// the literal earlier in time, which is visible at the boundary of a range
    /// predicate.
    fn timestamp_literal_max_subsecond_digits(&self) -> Option<usize> {
        None
    }

    /// Renders a cast of *text* to a timestamp, when the dialect needs the parse
    /// spelled out rather than written as a cast.
    ///
    /// `tz` is the target's timezone: `Some` for an instant, `None` for a civil
    /// value. Defaults to `None`, which keeps the plain cast.
    ///
    /// `BigQuery` is why this exists. `CAST(text AS DATETIME)` refuses any string
    /// carrying a `Z` or a UTC offset — exactly the strings `CAST(text AS
    /// TIMESTAMP)` accepts — and neither takes more than six sub-second digits,
    /// which is all a BigQuery timestamp can hold.
    fn string_to_timestamp_to_sql(
        &self,
        _value: ast::Expr,
        _tz: Option<&Arc<str>>,
    ) -> Option<ast::Expr> {
        None
    }

    /// Whether this dialect can evaluate a recursive CTE (`WITH RECURSIVE`).
    ///
    /// Defaults to `false`, which keeps a [`LogicalPlan::RecursiveQuery`]
    /// unparseable and so keeps it out of a pushdown — the behaviour every
    /// dialect had before this existed. Only a dialect known to run one opts in,
    /// because a federated statement has no local-execution fallback: emitting
    /// `WITH RECURSIVE` to an engine that does not support it turns a query that
    /// used to evaluate locally into a failure.
    ///
    /// [`LogicalPlan::RecursiveQuery`]: datafusion_expr::LogicalPlan::RecursiveQuery
    fn supports_recursive_cte(&self) -> bool {
        false
    }

    /// Whether this dialect runs a recursive CTE whose terms are combined with
    /// `UNION DISTINCT` rather than `UNION ALL`.
    ///
    /// Separate from [`Self::supports_recursive_cte`] because an engine can
    /// support the construct and only one of its quantifiers. BigQuery is such
    /// an engine — measured, `WITH RECURSIVE g AS (SELECT 1 AS n UNION DISTINCT
    /// SELECT n + 1 FROM g WHERE n < 3)` answers "Only UNION ALL is supported
    /// for WITH RECURSIVE" while the `UNION ALL` form returns its three rows.
    ///
    /// Defaults to following `supports_recursive_cte`, which is what every
    /// dialect did before this existed.
    fn supports_distinct_recursive_cte(&self) -> bool {
        self.supports_recursive_cte()
    }

    /// How this dialect reads a string *as a date*, where its own `DATE` cast
    /// will not.
    ///
    /// Separate from [`Self::string_to_timestamp_to_sql`] because the text a cast
    /// accepts differs by target, not only by dialect. `BigQuery`'s `DATE` cast
    /// takes a bare `YYYY-MM-DD` and refuses *any* time-of-day or zone —
    /// measured, it refuses `'2026-01-15 10:30:00'` as surely as
    /// `'2026-01-15T10:30:00.123456789Z'` — while its `TIMESTAMP` cast takes the
    /// zoned forms. A dialect that has to parse the string first spells that
    /// here.
    ///
    /// `None` keeps the plain `CAST(value AS DATE)`.
    fn string_to_date_to_sql(&self, _value: ast::Expr) -> Option<ast::Expr> {
        None
    }

    /// Whether the dialect refuses to compare a tz-aware timestamp with a
    /// tz-naive one.
    ///
    /// Arrow timestamps are epoch-based, so DataFusion compares the two directly
    /// and reads the naive side as UTC. Most engines coerce the pair the same way
    /// even when they spell the types differently, so this cannot be inferred
    /// from [`Self::timestamp_cast_dtype`]; an engine that has no common
    /// supertype for the pair, and so rejects the whole statement, has to say so.
    ///
    /// When `true` the unparser makes such a comparison agree before unparsing,
    /// by casting the naive side to the other side's zone.
    fn requires_explicit_comparison_coercion(&self) -> bool {
        false
    }

    /// How the dialect spells the integer day number of a date.
    ///
    /// DataFusion reads `Date32` as days since the epoch, so casting one to an
    /// integer yields that day number. An engine that refuses the cast outright
    /// needs its own spelling.
    ///
    /// `date` is the already-unparsed operand, known to be a date expression.
    /// Returning `None` (the default) keeps the plain cast.
    fn date_to_integer_to_sql(&self, _date: ast::Expr) -> Option<ast::Expr> {
        None
    }

    /// How the dialect spells the difference between two dates.
    ///
    /// DataFusion types `date - date` as an `Int64` count of days, but the bare
    /// `-` operator does not mean that everywhere: an engine with an interval
    /// type reads it as a duration, which then has no common supertype with the
    /// integer the plan compares it against.
    ///
    /// `lhs` and `rhs` are the already-unparsed operands, both known to be date
    /// expressions. Returning `None` (the default) keeps the bare `-`.
    fn date_difference_to_sql(
        &self,
        _lhs: ast::Expr,
        _rhs: ast::Expr,
    ) -> Option<ast::Expr> {
        None
    }

    /// How to unparse a cast that attaches a specific timezone to a timestamp —
    /// the logical-plan form `CAST(expr AS Timestamp(_, Some(tz)))` that
    /// DataFusion produces for `expr AT TIME ZONE 'tz'`.
    ///
    /// `input` is the already-unparsed inner expression and `tz` is the
    /// timezone name (e.g. `"America/Los_Angeles"`, `"UTC"`, `"+00:00"`).
    ///
    /// Returning `Some(_)` replaces the default cast rendering produced by
    /// [`Self::timestamp_cast_dtype`], which collapses a named zone down to a
    /// bare `TIMESTAMP WITH TIME ZONE` and silently drops the zone — yielding
    /// SQL whose meaning depends on the remote engine's session timezone.
    /// Returning `None` falls back to that legacy cast rendering.
    ///
    /// The default emits the SQL-standard `input AT TIME ZONE 'tz'`.
    fn timestamp_at_time_zone_to_sql(
        &self,
        input: ast::Expr,
        tz: &str,
    ) -> Option<ast::Expr> {
        Some(at_time_zone_to_ast(input, tz))
    }

    /// [`Self::timestamp_at_time_zone_to_sql`], given the type the cast's input
    /// resolves to.
    ///
    /// `CAST(expr AS Timestamp(_, Some(tz)))` means two different things. A
    /// zone-less input is read as a wall-clock time in `tz`, which makes it an
    /// instant. A timezone-aware input already is an instant, and the cast only
    /// changes the zone it is shown in. `AT TIME ZONE` does not keep that split on
    /// every engine: in PostgreSQL, `timestamptz AT TIME ZONE 'UTC'` turns the
    /// instant into a zone-less wall-clock `timestamp`, and comparing that with a
    /// `timestamptz` reads it back in the session `TimeZone`. A dialect that has
    /// to render the two inputs differently overrides this method.
    ///
    /// `input_type` is the input's logical type: from the schema the unparser was
    /// given, or provable from the expression itself. It is `None` when the type
    /// is not provable, as for a column unparsed without a schema. It says what
    /// the input means, not how the dialect wrote it: a nested cast and a zoned
    /// literal both resolve to a timezone-aware type even when this dialect wrote
    /// zone-less SQL for them. An override that relies on the type should also
    /// look at `input`, the SQL already written for the input.
    ///
    /// Returning `None` falls back to the cast rendering of
    /// [`Self::timestamp_cast_dtype`], as [`Self::timestamp_at_time_zone_to_sql`]
    /// does. Only `tz` has been checked for characters a SQL string literal cannot
    /// hold, so an override that writes a zone taken from `input_type` into the SQL
    /// has to check that zone itself.
    ///
    /// The default ignores `input_type` and returns
    /// [`Self::timestamp_at_time_zone_to_sql`], so a dialect that does not
    /// override this method renders every cast as before.
    fn timestamp_at_time_zone_to_sql_with_input_type(
        &self,
        input: ast::Expr,
        input_type: Option<&DataType>,
        tz: &str,
    ) -> Option<ast::Expr> {
        let _ = input_type;
        self.timestamp_at_time_zone_to_sql(input, tz)
    }

    /// The SQL type to use for Arrow Date32 unparsing
    /// Most dialects use Date, but some, like SQLite require TEXT
    fn date32_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Date
    }

    /// Does the dialect support specifying column aliases as part of alias table definition?
    /// (SELECT col1, col2 from my_table) AS my_table_alias(col1_alias, col2_alias)
    fn supports_column_alias_in_table_alias(&self) -> bool {
        true
    }

    /// Whether the dialect requires a table alias for any subquery in the FROM clause
    /// This affects behavior when deriving logical plans for Sort, Limit, etc.
    fn requires_derived_table_alias(&self) -> bool {
        false
    }

    /// Whether a derived table fixes the value of a volatile expression it computes, so
    /// that the query selecting from it sees, for each row, the one value the derived
    /// table's `SELECT` list produced.
    ///
    /// That is what the SQL standard's scoping says and what PostgreSQL and DuckDB
    /// do: `SELECT r FROM (SELECT random() AS r FROM t) WHERE r > 0.5` returns only rows
    /// whose `r` is above the bound. The unparser relies on it whenever a predicate
    /// reads a volatile projection output, since the expression cannot be repeated at
    /// the point of use without drawing a second value.
    ///
    /// An engine that flattens the derived table and evaluates the expression again for
    /// the predicate — SQLite (measured) and MySQL (documented) do — answers `false` here, and the unparser
    /// refuses the shape rather than emit SQL that returns rows the `SELECT` list never
    /// showed.
    fn derived_table_evaluates_volatile_outputs_once(&self) -> bool {
        true
    }

    /// How many bytes of a longer identifier the engine keeps, when it shortens the
    /// identifier silently rather than refusing it.
    ///
    /// PostgreSQL keeps 63 (`NAMEDATALEN` - 1), so two output names that agree in
    /// their first 63 bytes name one column: a derived table may expose both, but the
    /// query reading it fails with `column reference ... is ambiguous`. The unparser
    /// refuses a derived table whose outputs it would read by name when two of them
    /// agree in this many bytes. `None`, the default, compares names whole.
    fn identifier_max_length(&self) -> Option<usize> {
        None
    }

    /// The division operator for the dialect
    /// Most dialect uses ` BinaryOperator::Divide` (/)
    /// But DuckDB dialect uses `BinaryOperator::DuckIntegerDivide` (//)
    fn division_operator(&self) -> BinaryOperator {
        BinaryOperator::Divide
    }

    /// Renders division whose result has an integer type in the logical plan.
    /// `None` uses the dialect's normal division operator.
    fn integer_division_to_sql(
        &self,
        _lhs: ast::Expr,
        _rhs: ast::Expr,
    ) -> Option<ast::Expr> {
        None
    }

    /// How the dialect spells `lhs || rhs`, DataFusion's string and binary
    /// concatenation, which is `NULL` when either operand is `NULL`.
    ///
    /// `lhs` and `rhs` are the already-unparsed operands. Returning `None` (the
    /// default) keeps the `||` operator, for a dialect where it concatenates.
    fn string_concat_to_sql(
        &self,
        _lhs: ast::Expr,
        _rhs: ast::Expr,
    ) -> Option<ast::Expr> {
        None
    }

    /// How the dialect spells `lhs op rhs` when it does not have DataFusion's `op`, or
    /// reads the symbol as another operation: a function that builds it from the
    /// already-unparsed operands. Returning `None` (the default) keeps the operator.
    ///
    /// The builder takes the operands by value so that a deep one is never copied, which
    /// recurses without protection and can overflow the stack.
    fn binary_operator_to_sql(
        &self,
        _op: Operator,
    ) -> Option<fn(ast::Expr, ast::Expr) -> ast::Expr> {
        None
    }

    /// Whether the SQL is for DataFusion, where each function, comparison and sort has the
    /// same result. `x = ANY (array)` is then written for every array.
    fn is_datafusion(&self) -> bool {
        false
    }

    /// Whether this function of an array, or that returns one, has the same result in the
    /// engine: the same elements in the same order, with their NULLs, and NULL for the same
    /// arguments. `x = ANY (array)` is refused when its array is made with another function.
    /// The comparison itself is the function `array_eq_any`.
    ///
    /// The default has none, so a dialect refuses each `= ANY` and `<> ALL` over an array. A
    /// dialect that wraps another one has to forward this. Add a function only after a
    /// comparison of its results, with NULL, empty and nested arrays, elements that are NULL
    /// or `-0.0`, and arguments out of range. SQL that fails there counts as another result.
    ///
    /// `make_array` without arguments is an empty array. A dialect with `array_eq_any` but
    /// without it refuses each `[]`, also in a query without a comparison.
    fn array_function_is_equivalent(&self, _func_name: &str, _args: &[Expr]) -> bool {
        false
    }

    /// Whether `x = ANY (array)` compares `x` with the elements of an array of arrays.
    fn supports_any_over_nested_arrays(&self) -> bool {
        false
    }

    /// Allows the dialect to override scalar function unparsing if the dialect has specific rules.
    /// Returns None if the default unparsing should be used, or Some(ast::Expr) if there is
    /// a custom implementation for the function.
    fn scalar_function_to_sql_overrides(
        &self,
        _unparser: &Unparser,
        _func_name: &str,
        _args: &[Expr],
    ) -> Result<Option<ast::Expr>> {
        Ok(None)
    }

    /// Allows the dialect to override aggregate function unparsing.
    ///
    /// The counterpart of [`Self::scalar_function_to_sql_overrides`], for an
    /// aggregate the dialect spells differently or has no direct equivalent of.
    /// `Ok(None)` uses the default rendering.
    fn aggregate_function_to_sql_overrides(
        &self,
        _unparser: &Unparser,
        _func_name: &str,
        _args: &[Expr],
        _distinct: bool,
        _filter: Option<&Expr>,
        _order_by: &[SortExpr],
    ) -> Result<Option<ast::Expr>> {
        Ok(None)
    }

    /// Allows the dialect to override higher order function unparsing if the dialect has specific rules.
    /// Returns None if the default unparsing should be used, or Some(ast::Expr) if there is
    /// a custom implementation for the function.
    fn higher_order_function_to_sql_overrides(
        &self,
        _unparser: &Unparser,
        _func_name: &str,
        _args: &[Expr],
    ) -> Result<Option<ast::Expr>> {
        Ok(None)
    }

    /// Allows the dialect to choose to omit window frame in unparsing
    /// based on function name and window frame bound
    /// Returns false if specific function name / window frame bound indicates no window frame is needed in unparsing
    fn window_func_support_window_frame(
        &self,
        _func_name: &str,
        _start_bound: &WindowFrameBound,
        _end_bound: &WindowFrameBound,
    ) -> bool {
        true
    }

    /// The set quantifier to emit for a logical `UNION DISTINCT`.
    ///
    /// Most dialects accept an omitted quantifier as distinct. Dialects whose
    /// grammar requires the choice to be explicit can override this method.
    /// Wrapper dialects must delegate this hook to preserve the inner
    /// dialect's grammar.
    fn union_distinct_set_quantifier(&self) -> ast::SetQuantifier {
        ast::SetQuantifier::None
    }

    /// Extends the dialect's default rules for unparsing scalar functions.
    /// This is useful for supporting application-specific UDFs or custom engine extensions.
    fn with_custom_scalar_overrides(
        self,
        _handlers: Vec<(&str, ScalarFnToSqlHandler)>,
    ) -> Self
    where
        Self: Sized,
    {
        unimplemented!("Custom scalar overrides are not supported by this dialect yet");
    }

    /// Allow to unparse a qualified column with a full qualified name
    /// (e.g. catalog_name.schema_name.table_name.column_name)
    /// Otherwise, the column will be unparsed with only the table name and column name
    /// (e.g. table_name.column_name)
    fn full_qualified_col(&self) -> bool {
        false
    }

    /// Allow to unparse the unnest plan as [ast::TableFactor::UNNEST].
    ///
    /// Some dialects like BigQuery require UNNEST to be used in the FROM clause but
    /// the LogicalPlan planner always puts UNNEST in the SELECT clause. This flag allows
    /// to unparse the UNNEST plan as [ast::TableFactor::UNNEST] instead of a subquery.
    fn unnest_as_table_factor(&self) -> bool {
        false
    }

    /// Unparse the unnest plan as `LATERAL FLATTEN(INPUT => expr, ...)`.
    ///
    /// Snowflake uses FLATTEN as a table function instead of the SQL-standard UNNEST.
    /// When this returns `true`, the unparser emits
    /// `LATERAL FLATTEN(INPUT => <col>, OUTER => <bool>)` in the FROM clause.
    fn unnest_as_lateral_flatten(&self) -> bool {
        false
    }

    /// Allows the dialect to override column alias unparsing if the dialect has specific rules.
    /// Returns None if the default unparsing should be used, or Some(String) if there is
    /// a custom implementation for the alias.
    fn col_alias_overrides(&self, _alias: &str) -> Result<Option<String>> {
        Ok(None)
    }

    /// Allows the dialect to support the QUALIFY clause
    ///
    /// Some dialects, like Postgres, do not support the QUALIFY clause
    fn supports_qualify(&self) -> bool {
        true
    }

    /// Allows the dialect to override logic of formatting datetime with tz into string.
    fn timestamp_with_tz_to_string(&self, dt: DateTime<Tz>, _unit: TimeUnit) -> String {
        dt.to_rfc3339()
    }

    /// Whether the dialect supports an empty select list such as `SELECT FROM table`.
    ///
    /// An empty select list returns rows without any column data, which is useful for:
    /// - Counting rows: `SELECT FROM users WHERE active = true` (combined with `COUNT(*)`)
    /// - Testing row existence without retrieving column data
    /// - Performance optimization when only row counts or existence checks are needed
    ///
    /// # Default
    ///
    /// Returns `false` for maximum compatibility across SQL dialects. When `false`,
    /// the unparser falls back to `SELECT 1 FROM table`.
    ///
    /// # Implementation Note
    ///
    /// Specific dialects should override this method to return `true` if they support
    /// the empty select list syntax (e.g., PostgreSQL).
    ///
    /// # Example SQL Output
    ///
    /// ```sql
    /// -- When supported:
    /// SELECT FROM users WHERE active = true;
    ///
    /// -- Fallback when unsupported:
    /// SELECT 1 FROM users WHERE active = true;
    /// ```
    fn supports_empty_select_list(&self) -> bool {
        false
    }

    /// Override the default string literal unparsing.
    ///
    /// Returns `Some(ast::Expr)` to replace the default single-quoted string,
    /// or `None` to use the default behavior.
    ///
    /// For example, MSSQL requires non-ASCII strings to use national string
    /// literal syntax (`N'datafusion資料融合'`).
    fn string_literal_to_sql(&self, _s: &str) -> Option<ast::Expr> {
        None
    }

    /// Whether the dialect resolves a `GROUP BY` expression against
    /// sub-expressions of the `SELECT` list, or only against a whole select item.
    ///
    /// A `Projection` over an `Aggregate` is unparsed into one `SELECT`, which
    /// puts the grouping expression bare in `GROUP BY` and, where the projection
    /// wraps it, nested inside a select item:
    ///
    /// ```sql
    /// SELECT CAST(date_trunc('week', ts) AS DATE), count(*)
    /// FROM t GROUP BY date_trunc('week', ts)
    /// ```
    ///
    /// PostgreSQL stops descending a target-list expression once a sub-expression
    /// matches a grouping expression, so that binds. `GoogleSQL` matches a whole
    /// select item and a column reference, and nothing in between: it reports the
    /// columns inside the wrapper as "neither grouped nor aggregated" and refuses
    /// the statement.
    ///
    /// A dialect returning `false` gets the `Aggregate` in a scope of its own
    /// whenever a select item wraps a *computed* grouping expression. A grouping
    /// expression that is a bare column needs nothing, because a column reference
    /// is matched wherever it appears.
    ///
    /// Only a scope will do. `GROUP BY <output alias>` and `GROUP BY <ordinal>`
    /// both group by the *wrapped* value, so a wrapper that is not injective over
    /// the grouping expression merges groups and sums their aggregates — fewer
    /// rows than the plan asked for, with no error.
    fn group_by_matches_select_subexpressions(&self) -> bool {
        true
    }

    /// The NULL placement this dialect applies to an `ORDER BY` inside an analytic
    /// function's `RANGE` frame when the statement does not spell one, or `None`
    /// where the dialect accepts any placement spelled there.
    ///
    /// `GoogleSQL` accepts none but its own: `NULLS LAST` with `ASC` and `NULLS
    /// FIRST` with `DESC` are both rejected in a `RANGE` clause ("NULLS LAST not
    /// supported with ascending sort order in RANGE clauses of analytic
    /// functions"), and an `ORDER BY` with no explicit frame implies `RANGE` for an
    /// aggregate, so the plain `SUM(x) OVER (ORDER BY x)` a plan normalizes to
    /// `ASC NULLS LAST` is refused as well.
    ///
    /// The clause cannot simply be dropped for such a dialect, because its default
    /// is the opposite of `DataFusion`'s — NULLs first for `ASC`, last for `DESC`
    /// — so dropping it moves the NULL rows to the other end of the ordering and
    /// changes which rows every frame covers. Reporting the default here lets the
    /// unparser spell the placement as a leading `<expr> IS NULL` key instead,
    /// which needs no clause and orders identically, and only for the placements
    /// the dialect would otherwise refuse.
    fn range_window_default_nulls_first(&self, _asc: bool) -> Option<bool> {
        None
    }
}

/// `IntervalStyle` to use for unparsing
///
/// <https://www.postgresql.org/docs/current/datatype-datetime.html#DATATYPE-INTERVAL-INPUT>
/// different DBMS follows different standards, popular ones are:
/// postgres_verbose: '2 years 15 months 100 weeks 99 hours 123456789 milliseconds' which is
/// compatible with arrow display format, as well as duckdb
/// sql standard format is '1-2' for year-month, or '1 10:10:10.123456' for day-time
/// <https://www.contrib.andrew.cmu.edu/~shadow/sql/sql1992.txt>
#[derive(Clone, Copy)]
pub enum IntervalStyle {
    PostgresVerbose,
    SQLStandard,
    MySQL,
}

/// Datetime subfield extraction style for unparsing
///
/// `<https://www.postgresql.org/docs/current/functions-datetime.html#FUNCTIONS-DATETIME-EXTRACT>`
/// Different DBMSs follow different standards; popular ones are:
/// date_part('YEAR', date '2001-02-16')
/// EXTRACT(YEAR from date '2001-02-16')
/// Some DBMSs, like Postgres, support both, whereas others like MySQL require EXTRACT.
#[derive(Clone, Copy, PartialEq)]
pub enum DateFieldExtractStyle {
    DatePart,
    Extract,
    Strftime,
}

/// `CharacterLengthStyle` to use for unparsing
///
/// Different DBMSs uses different names for function calculating the number of characters in the string
/// `Length` style uses length(x)
/// `SQLStandard` style uses character_length(x)
#[derive(Clone, Copy, PartialEq)]
pub enum CharacterLengthStyle {
    Length,
    CharacterLength,
}

/// How a [`Dialect`] writes a floating-point literal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FloatLiteralStyle {
    /// Decimal notation: `3.0`, `0.25`.
    Decimal,
    /// Scientific notation: `3E0`, `2.5E-1`. For a dialect that reads decimal
    /// notation as an exact `DECIMAL` and only a number with an exponent as a
    /// double.
    Scientific,
}

/// How a [`Dialect`] renders a cast that attaches a specific timezone to a
/// timestamp. DataFusion lowers `expr AT TIME ZONE 'tz'` to
/// `CAST(expr AS Timestamp(_, Some(tz)))`; this selects how that cast is
/// unparsed back to SQL so the zone name is not silently dropped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TimezoneCastStyle {
    /// SQL-standard `expr AT TIME ZONE 'tz'` (PostgreSQL, DuckDB).
    AtTimeZone,
    /// `CAST(CONVERT_TIMEZONE('tz', expr) AS TIMESTAMP_NTZ)` (Snowflake).
    ///
    /// Not Amazon Redshift: Redshift's 2-arg `CONVERT_TIMEZONE(source_tz, ts)`
    /// reads the first argument as the *source* zone and converts to the session
    /// zone, whereas this emits the target zone as the first argument (Snowflake
    /// semantics), so the rendered SQL would mean something different on Redshift.
    ConvertTimezone,
    /// Legacy `CAST(expr AS <timestamp_tz_cast_dtype>)`, which drops the zone
    /// name. Preserves the pre-fix behavior for callers that opt out.
    Cast,
}

/// Whether `tz` is a fixed UTC offset of **zero** — `+00:00`, `-00:00`, `+0000`,
/// `-0000`, `+00` or `-00` — i.e. a spelling of UTC.
///
/// Arrow carries a fixed UTC offset as the timezone rather than an IANA name (Iceberg
/// maps every `timestamptz` column to `+00:00`). Only the zero-offset spellings are
/// recognised here: they denote UTC exactly, so an engine that cannot resolve the
/// spelling loses nothing by falling back. A *non-zero* offset is deliberately not
/// matched — silently reinterpreting one risks returning the wrong instant, so it is
/// better to let the engine reject a zone name it does not understand.
pub(crate) fn is_utc_equivalent_fixed_offset(tz: &str) -> bool {
    let Some(digits) = tz.strip_prefix(['+', '-']) else {
        return false;
    };
    // Accept HH, HHMM and HH:MM, and only when every field is zero.
    matches!(digits, "00" | "0000" | "00:00")
}

/// Build the AST for `input AT TIME ZONE 'tz'`.
pub(crate) fn at_time_zone_to_ast(input: ast::Expr, tz: &str) -> ast::Expr {
    ast::Expr::AtTimeZone {
        timestamp: Box::new(super::precedence::postfix_operand(input)),
        time_zone: Box::new(ast::Expr::value(ast::Value::SingleQuotedString(
            tz.to_string(),
        ))),
    }
}

/// Build the AST for `CAST(CONVERT_TIMEZONE('tz', input) AS TIMESTAMP_NTZ)`
/// (Snowflake).
///
/// The result is cast to a naive `TIMESTAMP_NTZ` (the wall-clock in `tz`) on
/// purpose. DataFusion's `expr AT TIME ZONE 'tz'` is typically compared against
/// a naive timestamp literal, and that comparison is wall-clock based. If this
/// returned a `TIMESTAMP_TZ` instead, Snowflake would coerce the naive literal
/// using the session `TIMEZONE`, reintroducing a session-dependent skew (the
/// original bug). Keeping the result naive makes the comparison
/// `TIMESTAMP_NTZ` vs `TIMESTAMP_NTZ`, i.e. wall-clock vs wall-clock.
///
/// For a nested chain (`x AT TIME ZONE 'A' AT TIME ZONE 'B'`) the inner result
/// is already `TIMESTAMP_NTZ`; the outer `CONVERT_TIMEZONE` then interprets it
/// as local time in the session zone, so the connection's session `TIMEZONE`
/// must be pinned to `UTC` for the chain to compose to the intended instant.
pub(crate) fn convert_timezone_to_ast(input: ast::Expr, tz: &str) -> ast::Expr {
    let convert = ast::Expr::Function(Function {
        name: ObjectName::from(vec![Ident::new("CONVERT_TIMEZONE")]),
        args: ast::FunctionArguments::List(ast::FunctionArgumentList {
            duplicate_treatment: None,
            args: vec![
                ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(ast::Expr::value(
                    ast::Value::SingleQuotedString(tz.to_string()),
                ))),
                ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(input)),
            ],
            clauses: vec![],
        }),
        filter: None,
        null_treatment: None,
        over: None,
        within_group: vec![],
        parameters: ast::FunctionArguments::None,
        uses_odbc_syntax: false,
    });
    // Cast to naive TIMESTAMP_NTZ so a comparison against a naive literal stays
    // wall-clock based and session-TIMEZONE independent for the value.
    ast::Expr::Cast {
        kind: ast::CastKind::Cast,
        expr: Box::new(convert),
        data_type: ast::DataType::Custom(
            ObjectName::from(vec![Ident::new("TIMESTAMP_NTZ")]),
            vec![],
        ),
        format: None,
    }
}

/// `DistinctFromStyle` to use for unparsing `IsDistinctFrom` and `IsNotDistinctFrom` operators
#[derive(Clone, Copy, PartialEq)]
pub enum DistinctFromStyle {
    /// DBMS supports `IS (NOT) DISTINCT FROM`
    FullText,
    /// DBMS supports equivalent operations via `<=>` and `NOT <=>`
    Spaceship,
}

pub struct DefaultDialect {}

impl Dialect for DefaultDialect {
    fn identifier_quote_style(&self, identifier: &str) -> Option<char> {
        let id_upper = identifier.to_uppercase();
        // Special case ignore "ID", see https://github.com/sqlparser-rs/sqlparser-rs/issues/1382
        // ID is a keyword in ClickHouse, but we don't want to quote it when unparsing SQL here
        // Also quote identifiers with uppercase letters since unquoted identifiers are
        // normalized to lowercase by the SQL parser, which would break case-sensitive schemas
        let needs_quote = (id_upper != "ID" && ALL_KEYWORDS.contains(&id_upper.as_str()))
            || !UNQUOTED_IDENTIFIER.is_match(identifier)
            || identifier.chars().any(|c| c.is_ascii_uppercase());
        if needs_quote { Some('"') } else { None }
    }

    fn is_datafusion(&self) -> bool {
        true
    }

    fn array_function_is_equivalent(&self, _func_name: &str, _args: &[Expr]) -> bool {
        true
    }

    fn supports_any_over_nested_arrays(&self) -> bool {
        true
    }
}

pub struct PostgreSqlDialect {}

impl Dialect for PostgreSqlDialect {
    /// `TIMESTAMP` ignores the offset in the text of the literal, which moves the instant.
    fn timestamp_literal_cast_dtype(
        &self,
        time_unit: &TimeUnit,
        tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        self.timestamp_cast_dtype(time_unit, tz)
    }

    fn use_array_keyword_for_array_literals(&self) -> bool {
        true
    }

    fn supports_qualify(&self) -> bool {
        false
    }

    fn requires_derived_table_alias(&self) -> bool {
        true
    }

    fn supports_empty_select_list(&self) -> bool {
        true
    }

    fn identifier_quote_style(&self, _: &str) -> Option<char> {
        Some('"')
    }

    fn identifier_max_length(&self) -> Option<usize> {
        Some(63)
    }

    fn interval_style(&self) -> IntervalStyle {
        IntervalStyle::PostgresVerbose
    }

    fn float64_ast_dtype(&self) -> ast::DataType {
        ast::DataType::DoublePrecision
    }

    fn int8_cast_dtype(&self) -> ast::DataType {
        ast::DataType::SmallInt(None)
    }

    fn distinct_from_style(&self) -> DistinctFromStyle {
        DistinctFromStyle::FullText
    }

    fn array_function_is_equivalent(&self, func_name: &str, args: &[Expr]) -> bool {
        match func_name {
            // `ARRAY[]` has no type.
            "make_array" => !args.is_empty(),
            "array_length" => args.len() == 1,
            // An array of arrays is one array with two dimensions, and `= ANY` reads its
            // numbers, so `supports_any_over_nested_arrays` stays false.
            "array_eq_any" | "array_append" | "array_prepend" | "string_to_array"
            | "cardinality" | "coalesce" | "array_agg" => true,
            _ => false,
        }
    }

    fn scalar_function_to_sql_overrides(
        &self,
        unparser: &Unparser,
        func_name: &str,
        args: &[Expr],
    ) -> Result<Option<ast::Expr>> {
        // A set-returning function there: it makes rows, also of the columns beside it.
        if func_name == "generate_series" {
            return Err(array_origin::array_refusal(
                ", or generate_series as an array in PostgreSQL, which returns a row for each element",
            ));
        }

        if func_name == "array_has" {
            return self.array_has_to_sql(unparser, args);
        }

        if func_name == "array_length"
            && let [array] = args
        {
            return self.array_length_to_sql(unparser, array);
        }

        if func_name == "round" {
            return Ok(Some(
                self.round_to_sql_enforce_numeric(unparser, func_name, args)?,
            ));
        }

        Ok(None)
    }
}

impl PostgreSqlDialect {
    /// `array_length` needs a dimension, and is NULL for an empty array.
    fn array_length_to_sql(
        &self,
        unparser: &Unparser,
        array: &Expr,
    ) -> Result<Option<ast::Expr>> {
        if is_volatile_over(array, &[])? {
            return Err(array_origin::array_refusal(
                ", or array_length of a volatile array in PostgreSQL, which would read the array twice",
            ));
        }
        let array = || unparser.expr_to_sql_with_nesting(array);
        let first = ast::Expr::value(ast::Value::Number("1".to_string(), false));
        Ok(Some(function_call(
            "coalesce",
            [
                function_call("array_length", [array()?, first]),
                function_call("cardinality", [array()?]),
            ],
        )))
    }

    /// `array_has` is false, and not NULL as `= ANY`, when the element is not found and the
    /// array has a NULL. `array_positions` has no element then. It also finds a NULL, where
    /// `array_has` is NULL.
    fn array_has_to_sql(
        &self,
        unparser: &Unparser,
        args: &[Expr],
    ) -> Result<Option<ast::Expr>> {
        let [haystack, needle] = args else {
            return internal_err!("array_has expected 2 arguments, got {}", args.len());
        };
        if is_volatile_over(needle, &[])? {
            return Err(array_origin::array_refusal(
                ", or array_has with a volatile element in PostgreSQL, which would read the element twice",
            ));
        }

        let positions = || {
            Ok::<_, DataFusionError>(function_call(
                "array_positions",
                [
                    unparser.expr_to_sql_with_nesting(haystack)?,
                    unparser.expr_to_sql_with_nesting(needle)?,
                ],
            ))
        };
        let found = ast::Expr::BinaryOp {
            left: Box::new(function_call("cardinality", [positions()?])),
            op: BinaryOperator::Gt,
            right: Box::new(ast::Expr::value(ast::Value::Number("0".to_string(), false))),
        };
        if matches!(needle, Expr::Literal(value, _) if !value.is_null()) {
            return Ok(Some(ast::Expr::Nested(Box::new(found))));
        }
        let mut condition = unparser.expr_to_sql(&needle.clone().is_not_null())?;
        if needle.exists(|e| Ok(matches!(e, Expr::Placeholder(_))))? {
            // PostgreSQL takes the type of a parameter from its first use, and `IS NOT NULL`
            // gives it none.
            condition = ast::Expr::BinaryOp {
                left: Box::new(ast::Expr::IsNotNull(Box::new(positions()?))),
                op: BinaryOperator::And,
                right: Box::new(condition),
            };
        }
        Ok(Some(ast::Expr::Case {
            case_token: AttachedToken::empty(),
            end_token: AttachedToken::empty(),
            operand: None,
            conditions: vec![ast::CaseWhen {
                condition,
                result: found,
            }],
            else_result: None,
        }))
    }

    fn round_to_sql_enforce_numeric(
        &self,
        unparser: &Unparser,
        func_name: &str,
        args: &[Expr],
    ) -> Result<ast::Expr> {
        let mut args = unparser.function_args_to_sql(args)?;

        // PostgreSQL's `round` of a `numeric` breaks a tie away from zero, as
        // DataFusion's does; its `round` of a `double precision` breaks it to
        // even. So the first argument is rounded as a `numeric`.
        if let Some(ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(expr))) =
            args.first_mut()
        {
            match expr {
                // Already a `numeric`: left as written, so
                // `round(CAST(x AS DECIMAL(10, 1)), 0)` still rounds `x` to
                // one place first.
                ast::Expr::Cast {
                    kind: ast::CastKind::Cast | ast::CastKind::DoubleColon,
                    data_type,
                    ..
                } if is_postgres_numeric(data_type) => {}
                // A float's value is rounded, not the value before the cast,
                // which may hold more digits than a float does.
                ast::Expr::Cast {
                    kind: ast::CastKind::Cast | ast::CastKind::DoubleColon,
                    data_type,
                    ..
                } if is_postgres_float(data_type) => wrap_in_numeric(expr),
                // Any other cast becomes the cast to `numeric`, which
                // PostgreSQL reads for every type, such as `BIGINT UNSIGNED`,
                // which it does not.
                ast::Expr::Cast { data_type, .. } => {
                    *data_type = ast::DataType::Numeric(ast::ExactNumberInfo::None);
                }
                _ => wrap_in_numeric(expr),
            }
        }

        Ok(ast::Expr::Function(Function {
            name: ObjectName::from(vec![Ident {
                value: func_name.to_string(),
                quote_style: None,
                span: Span::empty(),
            }]),
            args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                duplicate_treatment: None,
                args,
                clauses: vec![],
            }),
            filter: None,
            null_treatment: None,
            over: None,
            within_group: vec![],
            parameters: ast::FunctionArguments::None,
            uses_odbc_syntax: false,
        }))
    }
}

/// Whether PostgreSQL reads `data_type` as a `numeric`: `NUMERIC`, `DECIMAL`
/// or `DEC`, with a scale of at least zero, which every version accepts.
fn is_postgres_numeric(data_type: &ast::DataType) -> bool {
    match data_type {
        ast::DataType::Numeric(info)
        | ast::DataType::Decimal(info)
        | ast::DataType::Dec(info) => match info {
            ast::ExactNumberInfo::None | ast::ExactNumberInfo::Precision(_) => true,
            ast::ExactNumberInfo::PrecisionAndScale(_, scale) => *scale >= 0,
        },
        _ => false,
    }
}

/// Whether PostgreSQL reads `data_type` as a float.
fn is_postgres_float(data_type: &ast::DataType) -> bool {
    matches!(
        data_type,
        ast::DataType::Float(_)
            | ast::DataType::Real
            | ast::DataType::Float4
            | ast::DataType::Float8
            | ast::DataType::DoublePrecision
    )
}

/// Replaces `expr` with its cast to `numeric`.
fn wrap_in_numeric(expr: &mut ast::Expr) {
    let argument = std::mem::replace(expr, ast::Expr::value(ast::Value::Null));
    *expr = ast::Expr::Cast {
        kind: ast::CastKind::Cast,
        expr: Box::new(argument),
        data_type: ast::DataType::Numeric(ast::ExactNumberInfo::None),
        format: None,
    };
}

fn function_call(name: &str, args: impl IntoIterator<Item = ast::Expr>) -> ast::Expr {
    ast::Expr::Function(Function {
        name: ObjectName::from(vec![Ident::new(name)]),
        args: ast::FunctionArguments::List(ast::FunctionArgumentList {
            duplicate_treatment: None,
            args: args
                .into_iter()
                .map(|arg| ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(arg)))
                .collect(),
            clauses: vec![],
        }),
        filter: None,
        null_treatment: None,
        over: None,
        within_group: vec![],
        parameters: ast::FunctionArguments::None,
        uses_odbc_syntax: false,
    })
}

#[derive(Default)]
pub struct DuckDBDialect {
    custom_scalar_fn_overrides: HashMap<String, ScalarFnToSqlHandler>,
}

impl DuckDBDialect {
    #[must_use]
    pub fn new() -> Self {
        Self {
            custom_scalar_fn_overrides: HashMap::new(),
        }
    }
}

impl Dialect for DuckDBDialect {
    /// `TIMESTAMP` drops the zone, and a comparison then reads the literal in the zone of
    /// the session.
    fn timestamp_literal_cast_dtype(
        &self,
        time_unit: &TimeUnit,
        tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        self.timestamp_cast_dtype(time_unit, tz)
    }

    fn identifier_quote_style(&self, _: &str) -> Option<char> {
        Some('"')
    }

    fn character_length_style(&self) -> CharacterLengthStyle {
        CharacterLengthStyle::Length
    }

    fn division_operator(&self) -> BinaryOperator {
        BinaryOperator::DuckIntegerDivide
    }

    /// DuckDB reads `^` as a power, and its `~` has to match the whole string. It has
    /// no `~*` or `!~*`.
    ///
    /// In a pattern, DuckDB's `\w`, `\d`, `\s` and `\b` know only ASCII and DataFusion's
    /// know Unicode, so `'é' ~ '\w'` is false there with either spelling.
    fn binary_operator_to_sql(
        &self,
        op: Operator,
    ) -> Option<fn(ast::Expr, ast::Expr) -> ast::Expr> {
        fn matches(lhs: ast::Expr, rhs: ast::Expr) -> ast::Expr {
            function_call("regexp_matches", [lhs, rhs])
        }
        fn matches_ignoring_case(lhs: ast::Expr, rhs: ast::Expr) -> ast::Expr {
            let options =
                ast::Expr::value(ast::Value::SingleQuotedString("i".to_string()));
            function_call("regexp_matches", [lhs, rhs, options])
        }
        fn not(expr: ast::Expr) -> ast::Expr {
            ast::Expr::Nested(Box::new(ast::Expr::UnaryOp {
                op: ast::UnaryOperator::Not,
                expr: Box::new(expr),
            }))
        }
        match op {
            Operator::BitwiseXor => Some(|lhs, rhs| function_call("xor", [lhs, rhs])),
            Operator::RegexMatch => Some(matches),
            Operator::RegexIMatch => Some(matches_ignoring_case),
            Operator::RegexNotMatch => Some(|lhs, rhs| not(matches(lhs, rhs))),
            Operator::RegexNotIMatch => {
                Some(|lhs, rhs| not(matches_ignoring_case(lhs, rhs)))
            }
            _ => None,
        }
    }

    fn with_custom_scalar_overrides(
        mut self,
        handlers: Vec<(&str, ScalarFnToSqlHandler)>,
    ) -> Self {
        for (func_name, handler) in handlers {
            self.custom_scalar_fn_overrides
                .insert(func_name.to_string(), handler);
        }
        self
    }

    fn scalar_function_to_sql_overrides(
        &self,
        unparser: &Unparser,
        func_name: &str,
        args: &[Expr],
    ) -> Result<Option<ast::Expr>> {
        if let Some(handler) = self.custom_scalar_fn_overrides.get(func_name) {
            return handler(unparser, args);
        }

        if func_name == "character_length" {
            return character_length_to_sql(
                unparser,
                self.character_length_style(),
                args,
            );
        }

        if func_name == "array_eq_any"
            && let [array, element] = args
        {
            return duckdb_eq_any(array, element)
                .and_then(|expr| unparser.expr_to_sql(&expr))
                .map(Some);
        }

        Ok(None)
    }

    /// DuckDB resolves `AT TIME ZONE` through its ICU extension, which performs a zone
    /// *name* lookup and knows only named IANA zones. Arrow carries a fixed UTC offset
    /// as the timezone — Iceberg maps every `timestamptz` column to `+00:00` — and every
    /// offset spelling (`+00:00`, `+0000`, `+00`, and the negative forms) makes DuckDB
    /// raise `Not implemented Error: Unknown TimeZone '...'`, failing the query outright.
    ///
    /// For the zero-offset spellings, fall back to the plain cast. Those denote UTC, and
    /// an Arrow timestamp is a UTC instant whose timezone is display metadata, so for a
    /// timezone-aware operand `CAST(x AS TIMESTAMP WITH TIME ZONE)` is a no-op that
    /// preserves the instant and compares correctly whatever the session timezone. That
    /// is the shape this actually has in practice: the cast is generated when filtering a
    /// timezone-aware column. Note the cast is *not* session-independent for a naive
    /// `TIMESTAMP` operand — DuckDB resolves that one using the session timezone — so it
    /// is not a general-purpose replacement for an explicit zone conversion.
    ///
    /// A *non-zero* fixed offset is deliberately left alone and still raises the DuckDB
    /// error. ICU has no equivalent spelling to map it onto — `GMT+05:00` is rejected too,
    /// and `Etc/GMT±N` covers only whole hours with an inverted sign — so the only
    /// alternatives are to reject it, as now, or to drop the offset and risk silently
    /// returning a different instant. Failing loudly is the correct trade.
    fn timestamp_at_time_zone_to_sql(
        &self,
        input: ast::Expr,
        tz: &str,
    ) -> Option<ast::Expr> {
        if is_utc_equivalent_fixed_offset(tz) {
            return None;
        }
        Some(at_time_zone_to_ast(input, tz))
    }

    fn distinct_from_style(&self) -> DistinctFromStyle {
        DistinctFromStyle::FullText
    }

    /// Measured with DuckDB 1.5.2 and 2.0.1. Compare again for a new version.
    fn array_function_is_equivalent(&self, func_name: &str, args: &[Expr]) -> bool {
        match func_name {
            "array_eq_any" | "make_array" | "array_append" | "array_prepend"
            | "array_reverse" | "array_pop_front" | "array_pop_back"
            | "array_element" | "named_struct" | "get_field" | "coalesce"
            | "array_agg" => true,
            // DuckDB has only the first dimension.
            "array_length" => args.len() == 1,
            // Not of dates: DuckDB has another day of the month with an interval.
            "range" | "generate_series" => {
                args.len() < 3
                    || matches!(args[2], Expr::Literal(ScalarValue::Int64(_), _))
            }
            // A negative stride starts at another element.
            "array_slice" => {
                args.len() == 3
                    || matches!(
                        args,
                        [_, _, _, Expr::Literal(ScalarValue::Int64(Some(1..)), _)]
                    )
            }
            // NULL for a NULL size here, and empty there.
            "array_resize" => {
                matches!(args.get(1), Some(Expr::Literal(size, _)) if !size.is_null())
            }
            _ => false,
        }
    }

    fn supports_any_over_nested_arrays(&self) -> bool {
        true
    }
}

/// `element = ANY(array)` for DuckDB, which has the operator but plans it as a subquery.
/// That fails in the condition of an outer, semi or anti join and in a lambda, and is
/// false for a NULL array.
fn duckdb_eq_any(array: &Expr, element: &Expr) -> Result<Expr> {
    if is_volatile_over(array, &[])? {
        return Err(array_origin::array_refusal(
            " that is volatile, which the SQL for DuckDB would read more than once",
        ));
    }
    let has_null = array_position_udf()
        .call(vec![array.clone(), lit(ScalarValue::Null)])
        .is_not_null();
    let not_found =
        when(has_null, lit(ScalarValue::Boolean(None))).otherwise(lit(false))?;
    Ok(array_length(array.clone())
        .not_eq(lit(0))
        .and(array_has(array.clone(), element.clone()).or(not_found)))
}

pub struct MySqlDialect {}

impl Dialect for MySqlDialect {
    fn supports_qualify(&self) -> bool {
        false
    }

    /// MySQL merges a derived table into the query selecting from it by default
    /// (`derived_merge`), and the merged query evaluates a volatile expression once
    /// per reference: `SELECT r FROM (SELECT RAND() AS r FROM t) AS s WHERE r > 0.5`
    /// returns rows whose `r` fails the predicate
    /// (<https://bugs.mysql.com/bug.php?id=106198>).
    fn derived_table_evaluates_volatile_outputs_once(&self) -> bool {
        false
    }

    fn identifier_quote_style(&self, _: &str) -> Option<char> {
        Some('`')
    }

    fn supports_nulls_first_in_sort(&self) -> bool {
        false
    }

    fn interval_style(&self) -> IntervalStyle {
        IntervalStyle::MySQL
    }

    fn utf8_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Char(None)
    }

    fn large_utf8_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Char(None)
    }

    fn date_field_extract_style(&self) -> DateFieldExtractStyle {
        DateFieldExtractStyle::Extract
    }

    fn distinct_from_style(&self) -> DistinctFromStyle {
        DistinctFromStyle::Spaceship
    }

    fn int64_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Custom(ObjectName::from(vec![Ident::new("SIGNED")]), vec![])
    }

    fn int32_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Custom(ObjectName::from(vec![Ident::new("SIGNED")]), vec![])
    }

    fn int8_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Custom(ObjectName::from(vec![Ident::new("SIGNED")]), vec![])
    }

    /// `DATETIME` with the fractional precision the Arrow unit calls for: none
    /// for seconds, three digits for milliseconds, and six -- the most MySQL
    /// holds -- for microseconds and nanoseconds.
    ///
    /// A bare `DATETIME` has a fractional-seconds precision of 0, and a cast to it
    /// truncates: `CAST('1994-06-15 12:30:00.5' AS DATETIME)` is `1994-06-15
    /// 12:30:00` on MySQL 8 and MariaDB 11. A filter comparing a `DATETIME(6)` or
    /// `TIMESTAMP(6)` column against a microsecond value cast that way therefore
    /// sees a value a second coarser than the one written -- an equality on a
    /// fractional-second value selects no row, and a range bound moves by up to a
    /// second -- with no error. The precision follows the unit rather than being
    /// six throughout because a cast *into* `Timestamp(Second)` drops the
    /// fractional seconds in DataFusion, and `DATETIME(6)` would keep them.
    fn timestamp_cast_dtype(
        &self,
        time_unit: &TimeUnit,
        _tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        let precision = match time_unit {
            TimeUnit::Second => None,
            TimeUnit::Millisecond => Some(3),
            TimeUnit::Microsecond | TimeUnit::Nanosecond => Some(6),
        };
        ast::DataType::Datetime(precision)
    }

    /// MySQL holds six sub-second digits and *rounds* a longer literal to them, so a
    /// nanosecond value is cut to the six digits the server keeps before it is sent,
    /// rather than rounded up past the instant it names.
    fn timestamp_literal_max_subsecond_digits(&self) -> Option<usize> {
        Some(6)
    }

    fn timestamp_at_time_zone_to_sql(
        &self,
        _input: ast::Expr,
        _tz: &str,
    ) -> Option<ast::Expr> {
        // MySQL has no `AT TIME ZONE` operator; keep the DATETIME cast.
        None
    }

    fn requires_derived_table_alias(&self) -> bool {
        true
    }

    /// MySQL reads a number in decimal notation as an exact `DECIMAL`, and a
    /// division keeps only `div_precision_increment` (4 by default) more digits
    /// than its dividend: `1 / 30000.0` is `0.0000`. A number with an exponent
    /// is a `DOUBLE`, the type of the plan's float literal.
    fn float_literal_style(&self) -> FloatLiteralStyle {
        FloatLiteralStyle::Scientific
    }

    /// MySQL's `/` divides integers exactly, `7 / 2` is `3.5000`, where the
    /// plan's integer division truncates toward zero. `DIV` truncates toward
    /// zero as well. Like `/`, it answers `NULL` for a zero divisor where the
    /// plan raises an error, so a caller that must preserve that error keeps a
    /// division by a possible zero out of the SQL it sends.
    fn integer_division_to_sql(
        &self,
        lhs: ast::Expr,
        rhs: ast::Expr,
    ) -> Option<ast::Expr> {
        Some(ast::Expr::Nested(Box::new(super::precedence::binary(
            lhs,
            BinaryOperator::MyIntegerDivide,
            rhs,
        ))))
    }

    /// MySQL and MariaDB read `||` as logical `OR` unless the session's
    /// `sql_mode` includes `PIPES_AS_CONCAT`, which neither enables by default:
    /// `SELECT 'a' || 'b'` answers `0`, and a filter over it selects other rows.
    /// `CONCAT` concatenates under every `sql_mode`, and like `||` it is `NULL`
    /// when any argument is `NULL`.
    fn string_concat_to_sql(&self, lhs: ast::Expr, rhs: ast::Expr) -> Option<ast::Expr> {
        Some(function_call("CONCAT", [lhs, rhs]))
    }

    fn scalar_function_to_sql_overrides(
        &self,
        unparser: &Unparser,
        func_name: &str,
        args: &[Expr],
    ) -> Result<Option<ast::Expr>> {
        if func_name == "length" && args.len() == 1 {
            // Spark's length counts characters for strings and bytes for binary.
            // MySQL's LENGTH counts bytes for both, while CHARACTER_LENGTH
            // follows the connection character set even for a binary value.
            return match unparser.resolved_data_type(&args[0]) {
                Some(DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View) => {
                    character_length_to_sql(
                        unparser,
                        CharacterLengthStyle::CharacterLength,
                        args,
                    )
                }
                Some(
                    DataType::Binary
                    | DataType::LargeBinary
                    | DataType::BinaryView
                    | DataType::FixedSizeBinary(_),
                ) => Ok(None),
                _ => not_impl_err!(
                    "Unparsing MySQL length requires a known string or binary argument type"
                ),
            };
        }

        if func_name == "date_part" {
            return date_part_to_sql(unparser, self.date_field_extract_style(), args);
        }

        // https://dev.mysql.com/doc/refman/9.7/en/mathematical-functions.html#function_rand
        if func_name == "random" {
            return Ok(Some(unparser.scalar_function_to_sql("rand", args)?));
        }

        Ok(None)
    }
}

pub struct SqliteDialect {}

impl Dialect for SqliteDialect {
    fn supports_qualify(&self) -> bool {
        false
    }

    /// SQLite flattens a derived table into the query selecting from it and evaluates a
    /// volatile expression separately for the `SELECT` list and for a predicate reading
    /// it: `SELECT r FROM (SELECT random() AS r FROM t) WHERE r > 0.5` returns rows whose
    /// `r` is below the bound (measured on SQLite 3.51: 492 of 990 returned rows).
    fn derived_table_evaluates_volatile_outputs_once(&self) -> bool {
        false
    }

    fn identifier_quote_style(&self, _: &str) -> Option<char> {
        Some('`')
    }

    fn date_field_extract_style(&self) -> DateFieldExtractStyle {
        DateFieldExtractStyle::Strftime
    }

    fn date32_cast_dtype(&self) -> ast::DataType {
        ast::DataType::Text
    }

    fn character_length_style(&self) -> CharacterLengthStyle {
        CharacterLengthStyle::Length
    }

    fn distinct_from_style(&self) -> DistinctFromStyle {
        DistinctFromStyle::FullText
    }

    fn supports_column_alias_in_table_alias(&self) -> bool {
        false
    }

    fn timestamp_cast_dtype(
        &self,
        _time_unit: &TimeUnit,
        _tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        ast::DataType::Text
    }

    fn timestamp_at_time_zone_to_sql(
        &self,
        _input: ast::Expr,
        _tz: &str,
    ) -> Option<ast::Expr> {
        // SQLite has no `AT TIME ZONE` operator; keep the legacy TEXT cast.
        None
    }

    fn scalar_function_to_sql_overrides(
        &self,
        unparser: &Unparser,
        func_name: &str,
        args: &[Expr],
    ) -> Result<Option<ast::Expr>> {
        match func_name {
            "date_part" => {
                date_part_to_sql(unparser, self.date_field_extract_style(), args)
            }
            "character_length" => {
                character_length_to_sql(unparser, self.character_length_style(), args)
            }
            "from_unixtime" => sqlite_from_unixtime_to_sql(unparser, args),
            "date_trunc" => sqlite_date_trunc_to_sql(unparser, args),
            _ => Ok(None),
        }
    }
}

/// The `date_part` fields `BigQuery` names differently from `DataFusion`.
///
/// `date_part_to_sql`'s `Extract` arm renders only `year`/`month`/`day`/`hour`/
/// `minute`/`second` and answers `Ok(None)` for anything else — which makes the
/// unparser emit `date_part(…)` verbatim, and `BigQuery` answer `Function not
/// found: date_part`. A customer statement worked around exactly that by
/// deriving a weekday from the text of a timestamp difference, which is far more
/// fragile than the extraction it replaced.
///
/// Each mapping below is measured against `BigQuery` rather than assumed, on
/// dates spanning a week boundary and a quarter boundary:
///
/// | `date_part` | `BigQuery` | agrees |
/// |---|---|---|
/// | `doy` | `DAYOFYEAR` | yes |
/// | `week` | `ISOWEEK` | yes |
/// | `quarter` | `QUARTER` | yes |
///
/// `week` is the one that matters: `BigQuery`'s bare `WEEK` is Sunday-based and
/// answered 13 where `DataFusion` answered 14, so the obvious mapping is a wrong
/// number with no error. `ISOWEEK` agrees on every date measured.
///
/// Anything not listed falls through to the shared helper, and from there to a
/// verbatim `date_part` — a loud remote error rather than a wrong answer.
fn bigquery_date_part_to_sql(
    unparser: &Unparser,
    args: &[Expr],
) -> Result<Option<ast::Expr>> {
    let [Expr::Literal(field, _), operand] = args else {
        return Ok(None);
    };
    // Every string literal type the planner may produce, not just `Utf8`.
    // Matching one of them meant the rewrite silently never fired for an
    // `EXTRACT(DOW FROM …)`, and the call reached BigQuery as `date_part(…)`,
    // which has no such function.
    let (ScalarValue::Utf8(Some(field))
    | ScalarValue::LargeUtf8(Some(field))
    | ScalarValue::Utf8View(Some(field))) = field
    else {
        return Ok(None);
    };

    // `dow` is deliberately absent. Two spellings of a weekday reach this
    // function as the *same* call — a `ScalarFunction` named `date_part` —
    // carrying different implementations: `date_part('dow', c)` resolves through
    // the registry to `datafusion_spark`'s, which counts Sunday as 1, while
    // `EXTRACT(DOW FROM c)` is planned straight onto `DataFusion`'s, which counts
    // Sunday as 0. Measured on a Wednesday: `4` and `3`. The name cannot separate
    // them, so any single rendering answers one of the two a day short. Declining
    // leaves the call to evaluate locally, where each spelling keeps the value it
    // has today. `doy`, `week`, `quarter` and the plain field names were measured
    // to agree between the two spellings, so they render.
    let field = match field.to_lowercase().as_str() {
        "doy" => ast::DateTimeField::DayOfYear,
        "week" => ast::DateTimeField::IsoWeek,
        "quarter" => ast::DateTimeField::Quarter,
        _ => return Ok(None),
    };

    Ok(Some(ast::Expr::Extract {
        field,
        expr: Box::new(unparser.expr_to_sql(operand)?),
        syntax: ast::ExtractSyntax::From,
    }))
}

/// The widest scale a BigQuery `NUMERIC` holds. Measured: a thirteenth
/// fractional digit is *rounded away silently*, not refused —
/// `CAST('1.234567890123' AS NUMERIC)` returns `1.23456789`.
const NUMERIC_MAX_SCALE: i64 = 9;

/// The most integer digits a BigQuery `NUMERIC` holds. Measured by bisection:
/// twenty-nine, and a value needing a thirtieth is refused outright with
/// "Invalid NUMERIC value".
const NUMERIC_MAX_INTEGER_DIGITS: u64 = 29;

#[derive(Default)]
pub struct BigQueryDialect {}

impl Dialect for BigQueryDialect {
    fn identifier_quote_style(&self, _: &str) -> Option<char> {
        Some('`')
    }

    fn quoted_identifier_escapes(&self) -> &'static [(char, &'static str)] {
        // GoogleSQL reads a backslash in a backtick identifier as the start of
        // an escape, reads no doubled backtick there, and refuses a raw line
        // break.
        &[
            ('\\', "\\\\"),
            ('`', "\\u0060"),
            ('\r', "\\r"),
            ('\n', "\\n"),
        ]
    }

    fn group_by_matches_select_subexpressions(&self) -> bool {
        false
    }

    fn range_window_default_nulls_first(&self, asc: bool) -> Option<bool> {
        // NULLs first ascending, last descending.
        Some(asc)
    }

    fn col_alias_overrides(&self, alias: &str) -> Result<Option<String>> {
        // Check if alias contains any special characters not supported by BigQuery col names
        // https://cloud.google.com/bigquery/docs/schemas#flexible-column-names
        let special_chars: [char; 20] = [
            '!', '"', '$', '(', ')', '*', ',', '.', '/', ';', '?', '@', '[', '\\', ']',
            '^', '`', '{', '}', '~',
        ];

        if alias.chars().any(|c| special_chars.contains(&c)) {
            let mut encoded_name = String::new();
            for c in alias.chars() {
                if special_chars.contains(&c) {
                    write!(encoded_name, "_{}", c as u32).ok();
                } else {
                    encoded_name.push(c);
                }
            }
            Ok(Some(encoded_name))
        } else {
            Ok(Some(alias.to_string()))
        }
    }

    fn decimal_type_to_sql(&self, precision: u64, scale: i64) -> Option<ast::DataType> {
        // A cast target carries no precision or scale — `CAST(x AS NUMERIC(38, 9))`
        // is refused as a parameterized type — so the choice of type is the only
        // way to keep the width. The two halves of that width fail differently on
        // BigQuery, which is what decides the rendering.
        //
        // **Scale past the widest type is rounded away silently**, and that is
        // accepted here rather than declined. Measured: `BIGNUMERIC` given
        // thirty-nine fractional digits keeps thirty-eight, with no error.
        //
        // Declining instead would fail the statement — a federated statement has
        // no local-execution fallback, and the `DECIMAL(p, s)` spelling is itself
        // refused — and the imprecision does not justify that. Reaching a scale
        // past 38 needs a `BIGNUMERIC` source column (which arrives as
        // `Decimal256(76, 38)`) *and* a division: `big / num` types as
        // `Decimal256(76, 42)`. Measured on that shape, the rounding is 4.4e-39
        // absolute and 1.3e-38 relative — the thirty-ninth decimal place. No
        // decimal a query carries is meaningful there, so a failed query is the
        // worse of the two answers.
        //
        // **Integer width is refused loudly.** Measured by bisection: `NUMERIC`
        // takes twenty-nine integer digits and `BIGNUMERIC` thirty-nine, and one
        // more is "Invalid NUMERIC value" / "Invalid BIGNUMERIC value" rather
        // than a wrapped or truncated number. So the widest type is always worth
        // emitting: it computes correctly for every value that fits, and a value
        // that does not fit fails at the remote instead of arriving wrong. That
        // is why a precision past `BIGNUMERIC` does *not* decline — DataFusion's
        // arithmetic inflates a decimal's declared precision far beyond the
        // values it carries, so declining on the type would fail queries whose
        // data fits comfortably.
        let integer_digits = precision.saturating_sub(scale.unsigned_abs());
        Some(
            if scale > NUMERIC_MAX_SCALE || integer_digits > NUMERIC_MAX_INTEGER_DIGITS {
                ast::DataType::BigNumeric(ast::ExactNumberInfo::None)
            } else {
                ast::DataType::Numeric(ast::ExactNumberInfo::None)
            },
        )
    }

    fn unnest_as_table_factor(&self) -> bool {
        true
    }

    fn supports_column_alias_in_table_alias(&self) -> bool {
        false
    }

    fn timestamp_at_time_zone_to_sql(
        &self,
        _input: ast::Expr,
        _tz: &str,
    ) -> Option<ast::Expr> {
        // BigQuery has no `AT TIME ZONE` operator; keep the legacy cast.
        None
    }

    fn float64_ast_dtype(&self) -> ast::DataType {
        ast::DataType::Float64
    }

    fn utf8_cast_dtype(&self) -> ast::DataType {
        ast::DataType::String(None)
    }

    fn large_utf8_cast_dtype(&self) -> ast::DataType {
        ast::DataType::String(None)
    }

    /// BigQuery splits the two halves of Arrow's `Timestamp` across two types:
    /// `TIMESTAMP` is the absolute instant, `DATETIME` the civil date-and-time.
    /// Neither is spelled with a timezone qualifier, so the zone has to pick the
    /// type rather than decorate it.
    ///
    /// Collapsing both onto `TIMESTAMP` types a tz-naive value as an instant. It
    /// parses, so nothing complains locally, but a `DATETIME` column compared
    /// against it has no common supertype and BigQuery refuses the whole
    /// statement: "No matching signature for operator >= for argument types:
    /// DATETIME, TIMESTAMP".
    fn timestamp_cast_dtype(
        &self,
        _time_unit: &TimeUnit,
        tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        if tz.is_some() {
            ast::DataType::Timestamp(None, TimezoneInfo::None)
        } else {
            ast::DataType::Datetime(None)
        }
    }

    /// Without this, the tz-blind default would send a tz-aware literal — which
    /// renders with its offset — to `DATETIME`, and BigQuery refuses an
    /// offset-bearing string as a datetime ("Invalid datetime string").
    fn timestamp_literal_cast_dtype(
        &self,
        time_unit: &TimeUnit,
        tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        self.timestamp_cast_dtype(time_unit, tz)
    }

    /// BigQuery holds microseconds, and its client refuses a longer literal
    /// outright rather than rounding: seven digits or more come back as "Invalid
    /// timestamp: '...'" / "Invalid datetime string ...", failing the statement.
    fn timestamp_literal_max_subsecond_digits(&self) -> Option<usize> {
        Some(6)
    }

    /// `DATETIME` and `TIMESTAMP` have no common supertype in BigQuery: "No
    /// matching signature for operator >= for argument types: DATETIME,
    /// TIMESTAMP".
    fn requires_explicit_comparison_coercion(&self) -> bool {
        true
    }

    fn string_to_timestamp_to_sql(
        &self,
        value: ast::Expr,
        tz: Option<&Arc<str>>,
    ) -> Option<ast::Expr> {
        Some(bigquery_string_to_timestamp_to_sql(value, tz.is_some()))
    }

    fn string_to_date_to_sql(&self, value: ast::Expr) -> Option<ast::Expr> {
        Some(bigquery_string_to_date_to_sql(value))
    }

    /// Measured on BigQuery: `WITH RECURSIVE counted AS (SELECT 1 AS n UNION ALL
    /// SELECT n + 1 FROM counted WHERE n < 5)` returns `1..5`.
    fn supports_recursive_cte(&self) -> bool {
        true
    }

    /// Only the `UNION ALL` form. Measured: the `UNION DISTINCT` spelling answers
    /// "Only UNION ALL is supported for WITH RECURSIVE", so a plan carrying
    /// `is_distinct` has to stay off BigQuery rather than render and be refused
    /// there.
    fn supports_distinct_recursive_cte(&self) -> bool {
        false
    }

    fn integer_division_to_sql(
        &self,
        lhs: ast::Expr,
        rhs: ast::Expr,
    ) -> Option<ast::Expr> {
        // BigQuery's `/` produces a fraction and an integer cast rounds it.
        // DIV preserves the logical plan's integer quotient.
        Some(ast::Expr::Function(Function {
            name: ObjectName::from(vec![Ident::new("DIV")]),
            args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                duplicate_treatment: None,
                args: vec![
                    ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(lhs)),
                    ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(rhs)),
                ],
                clauses: vec![],
            }),
            filter: None,
            null_treatment: None,
            over: None,
            within_group: vec![],
            parameters: ast::FunctionArguments::None,
            uses_odbc_syntax: false,
        }))
    }

    /// BigQuery has no cast from `DATE` to `INT64` at all — "Invalid cast from
    /// DATE to INT64" — and `UNIX_DATE` is the day number DataFusion means:
    /// zero at the epoch, negative before it.
    fn date_to_integer_to_sql(&self, date: ast::Expr) -> Option<ast::Expr> {
        Some(ast::Expr::Function(Function {
            name: ObjectName::from(vec![Ident {
                value: "UNIX_DATE".to_string(),
                quote_style: None,
                span: Span::empty(),
            }]),
            args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                duplicate_treatment: None,
                args: vec![ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(date))],
                clauses: vec![],
            }),
            filter: None,
            null_treatment: None,
            over: None,
            within_group: vec![],
            parameters: ast::FunctionArguments::None,
            uses_odbc_syntax: false,
        }))
    }

    /// BigQuery types `DATE - DATE` as an `INTERVAL`, so the plan's integer day
    /// count arrives as a duration: comparing it to a number fails with "No
    /// matching signature for operator < for argument types: INTERVAL, INT64",
    /// and casting it fails with "Invalid cast from INTERVAL to INT64".
    /// `DATE_DIFF(lhs, rhs, DAY)` is the same quantity as an `INT64`.
    fn date_difference_to_sql(
        &self,
        lhs: ast::Expr,
        rhs: ast::Expr,
    ) -> Option<ast::Expr> {
        Some(ast::Expr::Function(Function {
            name: ObjectName::from(vec![Ident {
                value: "DATE_DIFF".to_string(),
                quote_style: None,
                span: Span::empty(),
            }]),
            args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                duplicate_treatment: None,
                args: vec![
                    ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(lhs)),
                    ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(rhs)),
                    // The date part is a bare keyword, not a string literal.
                    ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(
                        ast::Expr::Identifier(Ident {
                            value: "DAY".to_string(),
                            quote_style: None,
                            span: Span::empty(),
                        }),
                    )),
                ],
                clauses: vec![],
            }),
            filter: None,
            null_treatment: None,
            over: None,
            within_group: vec![],
            parameters: ast::FunctionArguments::None,
            uses_odbc_syntax: false,
        }))
    }

    fn date_field_extract_style(&self) -> DateFieldExtractStyle {
        DateFieldExtractStyle::Extract
    }

    fn interval_style(&self) -> IntervalStyle {
        IntervalStyle::SQLStandard
    }

    fn window_func_support_window_frame(
        &self,
        func_name: &str,
        _start_bound: &WindowFrameBound,
        _end_bound: &WindowFrameBound,
    ) -> bool {
        // Measured on BigQuery: these refuse a framing clause outright. The
        // navigation functions that *do* take one — `first_value`, `last_value`,
        // `nth_value` — are deliberately absent, because dropping their frame
        // would change which rows contribute rather than fix a rejection.
        ![
            "row_number",
            "rank",
            "dense_rank",
            "percent_rank",
            "cume_dist",
            "ntile",
            "lead",
            "lag",
        ]
        .iter()
        .any(|unframed| func_name.eq_ignore_ascii_case(unframed))
    }

    fn union_distinct_set_quantifier(&self) -> ast::SetQuantifier {
        ast::SetQuantifier::Distinct
    }

    /// BigQuery has no aggregate percentile: `PERCENTILE_CONT` exists only as an
    /// analytic function, and says so — "percentile_cont aggregate function is not
    /// supported". `APPROX_QUANTILES` is an aggregate but answers a different
    /// question: over `[1,2,3,4]` it returns 2 where the median is 2.5.
    ///
    /// Both are rendered by ordering the group into an array and interpolating
    /// between the two values the percentile falls between. That is what
    /// `PERCENTILE_CONT` does, and what DataFusion's `median` does — it averages
    /// the two middle values, coercing integers to float first.
    fn aggregate_function_to_sql_overrides(
        &self,
        unparser: &Unparser,
        func_name: &str,
        args: &[Expr],
        distinct: bool,
        filter: Option<&Expr>,
        order_by: &[SortExpr],
    ) -> Result<Option<ast::Expr>> {
        // BigQuery has no `FILTER (WHERE ...)`; it restricts the rows by moving
        // the predicate inside the aggregate instead.
        //
        // The ordering is deliberately not consulted here. Every aggregate the
        // rewrite accepts skips nulls and ignores input order, so dropping an
        // `ORDER BY` gives the same answer — and refusing one instead is not a
        // lost pushdown but a failed query, since the fallback is a generic
        // `FILTER` clause BigQuery cannot parse.
        //
        // `avg` reads as the exception and is not one. It inherits
        // `AggregateUDFImpl`'s `HardRequirement` ordering rather than declaring
        // itself insensitive the way `sum`, `min` and `max` do, which suggests
        // dropping its `ORDER BY` could shift a float result. Measured instead
        // of assumed, on values chosen so summation order would show —
        // `1e16, 1.0, -1e16, 2.0, -1.0` — DataFusion answers `0.4` under `ASC`,
        // under `DESC` and unordered alike. The declared sensitivity is an
        // unoverridden default, not a statement that the value depends on order.
        if let Some(predicate) = filter {
            return bigquery_filtered_aggregate_to_sql(
                unparser, func_name, args, distinct, predicate,
            );
        }

        match func_name {
            // A descending sort makes DataFusion take the percentile from the
            // other end, and that does not survive the rendering below.
            // Computing over the wrong rows quietly is worse than not
            // translating, so these decline — but only these: the check used to
            // sit above the `FILTER` branch, where it also declined aggregates
            // whose ordering does not matter and left them emitting a `FILTER`
            // clause that fails at BigQuery.
            "median" | "approx_percentile_cont"
                if order_by.iter().any(|sort| !sort.asc) =>
            {
                Ok(None)
            }
            "median" => bigquery_percentile_to_sql(unparser, args, None, distinct),
            "approx_percentile_cont" => {
                bigquery_percentile_to_sql(unparser, args, Some(1), distinct)
            }
            _ => Ok(None),
        }
    }

    fn scalar_function_to_sql_overrides(
        &self,
        unparser: &Unparser,
        func_name: &str,
        args: &[Expr],
    ) -> Result<Option<ast::Expr>> {
        if func_name == "date_part" {
            // Tried first, and deliberately not folded into `date_part_to_sql`:
            // that helper's `Extract` arm is shared with `MySqlDialect`, which
            // spells these differently or not at all — MySQL has a `DAYOFWEEK()`
            // *function* rather than an `EXTRACT` field, and its `WEEK` numbering
            // follows `default_week_format`. Widening the shared arm would emit
            // invalid SQL for one engine to fix another.
            if let Some(extracted) = bigquery_date_part_to_sql(unparser, args)? {
                return Ok(Some(extracted));
            }
            return date_part_to_sql(unparser, self.date_field_extract_style(), args);
        }

        if func_name == "date_trunc" {
            return bigquery_date_trunc_to_sql(unparser, args);
        }

        // DataFusion's name for the SQL-standard `TRIM(BOTH ...)`; BigQuery's
        // `TRIM` trims both ends and takes the optional character set in the same
        // position, so the name is the only difference.
        if func_name == "btrim" {
            return bigquery_renamed_scalar_fn(unparser, "TRIM", args);
        }

        // `now()` carries the session timezone, which is unset by default, so its
        // declared type is the civil one and `CURRENT_DATETIME` is the match.
        // `CURRENT_TIMESTAMP` would be an instant, which a `DATETIME` column has
        // no common supertype with.
        if func_name == "now" {
            return bigquery_renamed_scalar_fn(unparser, "CURRENT_DATETIME", args);
        }

        // These depend on their operand's type, so they read it off the
        // expression rather than being renamed outright.
        //
        // `unix_seconds` shares BigQuery's own spelling, so it resolves on name
        // alone — but only for an instant operand. It needs the same civil-to-
        // instant conversion as `to_unixtime`, or a `DATETIME` reaches it and
        // BigQuery refuses the signature.
        if func_name == "to_unixtime" || func_name == "unix_seconds" {
            return bigquery_to_unixtime_to_sql(unparser, args);
        }

        if func_name == "to_timestamp" {
            return bigquery_to_timestamp_to_sql(unparser, args);
        }

        // A bare subscript is 0-based in BigQuery, where `array_element` is
        // 1-based, so the generic rendering reads the neighbouring element.
        if func_name == "array_element" {
            return bigquery_array_element_to_sql(unparser, args);
        }

        // https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/mathematical_functions#rand
        if func_name == "random" {
            return Ok(Some(unparser.scalar_function_to_sql("rand", args)?));
        }

        Ok(None)
    }
}

impl BigQueryDialect {
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }
}

/// Dialect for Snowflake SQL.
///
/// Key differences from the default dialect:
/// - Uses double-quote identifier quoting
/// - Supports `NULLS FIRST`/`NULLS LAST` in `ORDER BY`
/// - Does not support empty select lists (`SELECT FROM t`)
/// - Does not support column aliases in table alias definitions
///   (Snowflake accepts the syntax but silently ignores the renames in join contexts)
/// - Unparses `UNNEST` plans as `LATERAL FLATTEN(INPUT => expr, ...)`
pub struct SnowflakeDialect {}

#[expect(clippy::new_without_default)]
impl SnowflakeDialect {
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }
}

impl Dialect for SnowflakeDialect {
    /// `TIMESTAMP` is `TIMESTAMP_NTZ` unless the account maps it otherwise, and that
    /// ignores the offset in the text of the literal.
    fn timestamp_literal_cast_dtype(
        &self,
        time_unit: &TimeUnit,
        tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        self.timestamp_cast_dtype(time_unit, tz)
    }

    fn identifier_quote_style(&self, _: &str) -> Option<char> {
        Some('"')
    }

    fn supports_nulls_first_in_sort(&self) -> bool {
        true
    }

    fn supports_empty_select_list(&self) -> bool {
        false
    }

    fn supports_column_alias_in_table_alias(&self) -> bool {
        false
    }

    fn timestamp_cast_dtype(
        &self,
        _time_unit: &TimeUnit,
        tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        if tz.is_some() {
            ast::DataType::Timestamp(None, TimezoneInfo::WithTimeZone)
        } else {
            ast::DataType::Timestamp(None, TimezoneInfo::None)
        }
    }

    fn unnest_as_lateral_flatten(&self) -> bool {
        true
    }
}

pub struct CustomDialect {
    identifier_quote_style: Option<char>,
    supports_nulls_first_in_sort: bool,
    use_timestamp_for_date64: bool,
    interval_style: IntervalStyle,
    float64_ast_dtype: ast::DataType,
    float_literal_style: FloatLiteralStyle,
    utf8_cast_dtype: ast::DataType,
    large_utf8_cast_dtype: ast::DataType,
    date_field_extract_style: DateFieldExtractStyle,
    character_length_style: CharacterLengthStyle,
    int8_cast_dtype: ast::DataType,
    int64_cast_dtype: ast::DataType,
    int32_cast_dtype: ast::DataType,
    timestamp_cast_dtype: ast::DataType,
    timestamp_tz_cast_dtype: ast::DataType,
    date32_cast_dtype: ast::DataType,
    supports_column_alias_in_table_alias: bool,
    requires_derived_table_alias: bool,
    derived_table_evaluates_volatile_outputs_once: bool,
    identifier_max_length: Option<usize>,
    division_operator: BinaryOperator,
    window_func_support_window_frame: bool,
    full_qualified_col: bool,
    unnest_as_table_factor: bool,
    timezone_cast_style: TimezoneCastStyle,
    unnest_as_lateral_flatten: bool,
}

impl Default for CustomDialect {
    fn default() -> Self {
        Self {
            identifier_quote_style: None,
            supports_nulls_first_in_sort: true,
            use_timestamp_for_date64: false,
            interval_style: IntervalStyle::SQLStandard,
            float64_ast_dtype: ast::DataType::Double(ast::ExactNumberInfo::None),
            float_literal_style: FloatLiteralStyle::Decimal,
            utf8_cast_dtype: ast::DataType::Varchar(None),
            large_utf8_cast_dtype: ast::DataType::Text,
            date_field_extract_style: DateFieldExtractStyle::DatePart,
            character_length_style: CharacterLengthStyle::CharacterLength,
            int8_cast_dtype: ast::DataType::TinyInt(None),
            int64_cast_dtype: ast::DataType::BigInt(None),
            int32_cast_dtype: ast::DataType::Integer(None),
            timestamp_cast_dtype: ast::DataType::Timestamp(None, TimezoneInfo::None),
            timestamp_tz_cast_dtype: ast::DataType::Timestamp(
                None,
                TimezoneInfo::WithTimeZone,
            ),
            date32_cast_dtype: ast::DataType::Date,
            supports_column_alias_in_table_alias: true,
            requires_derived_table_alias: false,
            derived_table_evaluates_volatile_outputs_once: true,
            identifier_max_length: None,
            division_operator: BinaryOperator::Divide,
            window_func_support_window_frame: true,
            full_qualified_col: false,
            unnest_as_table_factor: false,
            timezone_cast_style: TimezoneCastStyle::Cast,
            unnest_as_lateral_flatten: false,
        }
    }
}

impl Dialect for CustomDialect {
    fn identifier_quote_style(&self, _: &str) -> Option<char> {
        self.identifier_quote_style
    }

    fn supports_nulls_first_in_sort(&self) -> bool {
        self.supports_nulls_first_in_sort
    }

    fn use_timestamp_for_date64(&self) -> bool {
        self.use_timestamp_for_date64
    }

    fn interval_style(&self) -> IntervalStyle {
        self.interval_style
    }

    fn float64_ast_dtype(&self) -> ast::DataType {
        self.float64_ast_dtype.clone()
    }

    fn float_literal_style(&self) -> FloatLiteralStyle {
        self.float_literal_style
    }

    fn utf8_cast_dtype(&self) -> ast::DataType {
        self.utf8_cast_dtype.clone()
    }

    fn large_utf8_cast_dtype(&self) -> ast::DataType {
        self.large_utf8_cast_dtype.clone()
    }

    fn date_field_extract_style(&self) -> DateFieldExtractStyle {
        self.date_field_extract_style
    }

    fn character_length_style(&self) -> CharacterLengthStyle {
        self.character_length_style
    }

    fn int64_cast_dtype(&self) -> ast::DataType {
        self.int64_cast_dtype.clone()
    }

    fn int8_cast_dtype(&self) -> ast::DataType {
        self.int8_cast_dtype.clone()
    }

    fn int32_cast_dtype(&self) -> ast::DataType {
        self.int32_cast_dtype.clone()
    }

    fn timestamp_cast_dtype(
        &self,
        _time_unit: &TimeUnit,
        tz: &Option<Arc<str>>,
    ) -> ast::DataType {
        if tz.is_some() {
            self.timestamp_tz_cast_dtype.clone()
        } else {
            self.timestamp_cast_dtype.clone()
        }
    }

    fn timestamp_at_time_zone_to_sql(
        &self,
        input: ast::Expr,
        tz: &str,
    ) -> Option<ast::Expr> {
        match self.timezone_cast_style {
            TimezoneCastStyle::AtTimeZone => Some(at_time_zone_to_ast(input, tz)),
            TimezoneCastStyle::ConvertTimezone => {
                Some(convert_timezone_to_ast(input, tz))
            }
            TimezoneCastStyle::Cast => None,
        }
    }

    fn date32_cast_dtype(&self) -> ast::DataType {
        self.date32_cast_dtype.clone()
    }

    fn supports_column_alias_in_table_alias(&self) -> bool {
        self.supports_column_alias_in_table_alias
    }

    fn scalar_function_to_sql_overrides(
        &self,
        unparser: &Unparser,
        func_name: &str,
        args: &[Expr],
    ) -> Result<Option<ast::Expr>> {
        match func_name {
            "date_part" => {
                date_part_to_sql(unparser, self.date_field_extract_style(), args)
            }
            "character_length" => {
                character_length_to_sql(unparser, self.character_length_style(), args)
            }
            _ => Ok(None),
        }
    }

    fn requires_derived_table_alias(&self) -> bool {
        self.requires_derived_table_alias
    }

    fn derived_table_evaluates_volatile_outputs_once(&self) -> bool {
        self.derived_table_evaluates_volatile_outputs_once
    }

    fn identifier_max_length(&self) -> Option<usize> {
        self.identifier_max_length
    }

    fn division_operator(&self) -> BinaryOperator {
        self.division_operator.clone()
    }

    fn window_func_support_window_frame(
        &self,
        _func_name: &str,
        _start_bound: &WindowFrameBound,
        _end_bound: &WindowFrameBound,
    ) -> bool {
        self.window_func_support_window_frame
    }

    fn full_qualified_col(&self) -> bool {
        self.full_qualified_col
    }

    fn unnest_as_table_factor(&self) -> bool {
        self.unnest_as_table_factor
    }

    fn unnest_as_lateral_flatten(&self) -> bool {
        self.unnest_as_lateral_flatten
    }
}

/// `CustomDialectBuilder` to build `CustomDialect` using builder pattern
///
///
/// # Examples
///
/// Building a custom dialect with all default options set in CustomDialectBuilder::new()
/// but with `use_timestamp_for_date64` overridden to `true`
///
/// ```
/// use datafusion_sql::unparser::dialect::CustomDialectBuilder;
/// let dialect = CustomDialectBuilder::new()
///     .with_use_timestamp_for_date64(true)
///     .build();
/// ```
pub struct CustomDialectBuilder {
    identifier_quote_style: Option<char>,
    supports_nulls_first_in_sort: bool,
    use_timestamp_for_date64: bool,
    interval_style: IntervalStyle,
    float64_ast_dtype: ast::DataType,
    float_literal_style: FloatLiteralStyle,
    utf8_cast_dtype: ast::DataType,
    large_utf8_cast_dtype: ast::DataType,
    date_field_extract_style: DateFieldExtractStyle,
    character_length_style: CharacterLengthStyle,
    int8_cast_dtype: ast::DataType,
    int64_cast_dtype: ast::DataType,
    int32_cast_dtype: ast::DataType,
    timestamp_cast_dtype: ast::DataType,
    timestamp_tz_cast_dtype: ast::DataType,
    date32_cast_dtype: ast::DataType,
    supports_column_alias_in_table_alias: bool,
    requires_derived_table_alias: bool,
    derived_table_evaluates_volatile_outputs_once: bool,
    identifier_max_length: Option<usize>,
    division_operator: BinaryOperator,
    window_func_support_window_frame: bool,
    full_qualified_col: bool,
    unnest_as_table_factor: bool,
    timezone_cast_style: TimezoneCastStyle,
    unnest_as_lateral_flatten: bool,
}

impl Default for CustomDialectBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl CustomDialectBuilder {
    pub fn new() -> Self {
        Self {
            identifier_quote_style: None,
            supports_nulls_first_in_sort: true,
            use_timestamp_for_date64: false,
            interval_style: IntervalStyle::PostgresVerbose,
            float64_ast_dtype: ast::DataType::Double(ast::ExactNumberInfo::None),
            float_literal_style: FloatLiteralStyle::Decimal,
            utf8_cast_dtype: ast::DataType::Varchar(None),
            large_utf8_cast_dtype: ast::DataType::Text,
            date_field_extract_style: DateFieldExtractStyle::DatePart,
            character_length_style: CharacterLengthStyle::CharacterLength,
            int8_cast_dtype: ast::DataType::TinyInt(None),
            int64_cast_dtype: ast::DataType::BigInt(None),
            int32_cast_dtype: ast::DataType::Integer(None),
            timestamp_cast_dtype: ast::DataType::Timestamp(None, TimezoneInfo::None),
            timestamp_tz_cast_dtype: ast::DataType::Timestamp(
                None,
                TimezoneInfo::WithTimeZone,
            ),
            date32_cast_dtype: ast::DataType::Date,
            supports_column_alias_in_table_alias: true,
            requires_derived_table_alias: false,
            derived_table_evaluates_volatile_outputs_once: true,
            identifier_max_length: None,
            division_operator: BinaryOperator::Divide,
            window_func_support_window_frame: true,
            full_qualified_col: false,
            unnest_as_table_factor: false,
            timezone_cast_style: TimezoneCastStyle::Cast,
            unnest_as_lateral_flatten: false,
        }
    }

    pub fn build(self) -> CustomDialect {
        CustomDialect {
            identifier_quote_style: self.identifier_quote_style,
            supports_nulls_first_in_sort: self.supports_nulls_first_in_sort,
            use_timestamp_for_date64: self.use_timestamp_for_date64,
            interval_style: self.interval_style,
            float64_ast_dtype: self.float64_ast_dtype,
            float_literal_style: self.float_literal_style,
            utf8_cast_dtype: self.utf8_cast_dtype,
            large_utf8_cast_dtype: self.large_utf8_cast_dtype,
            date_field_extract_style: self.date_field_extract_style,
            character_length_style: self.character_length_style,
            int8_cast_dtype: self.int8_cast_dtype,
            int64_cast_dtype: self.int64_cast_dtype,
            int32_cast_dtype: self.int32_cast_dtype,
            timestamp_cast_dtype: self.timestamp_cast_dtype,
            timestamp_tz_cast_dtype: self.timestamp_tz_cast_dtype,
            date32_cast_dtype: self.date32_cast_dtype,
            supports_column_alias_in_table_alias: self
                .supports_column_alias_in_table_alias,
            requires_derived_table_alias: self.requires_derived_table_alias,
            derived_table_evaluates_volatile_outputs_once: self
                .derived_table_evaluates_volatile_outputs_once,
            identifier_max_length: self.identifier_max_length,
            division_operator: self.division_operator,
            window_func_support_window_frame: self.window_func_support_window_frame,
            full_qualified_col: self.full_qualified_col,
            unnest_as_table_factor: self.unnest_as_table_factor,
            timezone_cast_style: self.timezone_cast_style,
            unnest_as_lateral_flatten: self.unnest_as_lateral_flatten,
        }
    }

    /// Customize the dialect with a specific identifier quote style, e.g. '`', '"'
    pub fn with_identifier_quote_style(mut self, identifier_quote_style: char) -> Self {
        self.identifier_quote_style = Some(identifier_quote_style);
        self
    }

    /// Customize the dialect to support `NULLS FIRST` in `ORDER BY` clauses
    pub fn with_supports_nulls_first_in_sort(
        mut self,
        supports_nulls_first_in_sort: bool,
    ) -> Self {
        self.supports_nulls_first_in_sort = supports_nulls_first_in_sort;
        self
    }

    /// Customize the dialect to uses TIMESTAMP when casting Date64 rather than DATETIME
    pub fn with_use_timestamp_for_date64(
        mut self,
        use_timestamp_for_date64: bool,
    ) -> Self {
        self.use_timestamp_for_date64 = use_timestamp_for_date64;
        self
    }

    /// Customize the dialect with a specific interval style listed in `IntervalStyle`
    pub fn with_interval_style(mut self, interval_style: IntervalStyle) -> Self {
        self.interval_style = interval_style;
        self
    }

    /// Customize the dialect with a specific character_length_style listed in `CharacterLengthStyle`
    pub fn with_character_length_style(
        mut self,
        character_length_style: CharacterLengthStyle,
    ) -> Self {
        self.character_length_style = character_length_style;
        self
    }

    /// Customize the dialect with a specific SQL type for Int8 casting: TinyInt, SmallInt, etc.
    pub fn with_int8_cast_dtype(mut self, int8_cast_dtype: ast::DataType) -> Self {
        self.int8_cast_dtype = int8_cast_dtype;
        self
    }

    /// Customize the dialect with a specific SQL type for Float64 casting: DOUBLE, DOUBLE PRECISION, etc.
    pub fn with_float64_ast_dtype(mut self, float64_ast_dtype: ast::DataType) -> Self {
        self.float64_ast_dtype = float64_ast_dtype;
        self
    }

    /// Customize the dialect with how it writes a floating-point literal
    pub fn with_float_literal_style(mut self, style: FloatLiteralStyle) -> Self {
        self.float_literal_style = style;
        self
    }

    /// Customize the dialect with a specific SQL type for Utf8 casting: VARCHAR, CHAR, etc.
    pub fn with_utf8_cast_dtype(mut self, utf8_cast_dtype: ast::DataType) -> Self {
        self.utf8_cast_dtype = utf8_cast_dtype;
        self
    }

    /// Customize the dialect with a specific SQL type for LargeUtf8 casting: TEXT, CHAR, etc.
    pub fn with_large_utf8_cast_dtype(
        mut self,
        large_utf8_cast_dtype: ast::DataType,
    ) -> Self {
        self.large_utf8_cast_dtype = large_utf8_cast_dtype;
        self
    }

    /// Customize the dialect with a specific date field extract style listed in `DateFieldExtractStyle`
    pub fn with_date_field_extract_style(
        mut self,
        date_field_extract_style: DateFieldExtractStyle,
    ) -> Self {
        self.date_field_extract_style = date_field_extract_style;
        self
    }

    /// Customize the dialect with a specific SQL type for Int64 casting: BigInt, SIGNED, etc.
    pub fn with_int64_cast_dtype(mut self, int64_cast_dtype: ast::DataType) -> Self {
        self.int64_cast_dtype = int64_cast_dtype;
        self
    }

    /// Customize the dialect with a specific SQL type for Int32 casting: Integer, SIGNED, etc.
    pub fn with_int32_cast_dtype(mut self, int32_cast_dtype: ast::DataType) -> Self {
        self.int32_cast_dtype = int32_cast_dtype;
        self
    }

    /// Customize the dialect with a specific SQL type for Timestamp casting: Timestamp, Datetime, etc.
    pub fn with_timestamp_cast_dtype(
        mut self,
        timestamp_cast_dtype: ast::DataType,
        timestamp_tz_cast_dtype: ast::DataType,
    ) -> Self {
        self.timestamp_cast_dtype = timestamp_cast_dtype;
        self.timestamp_tz_cast_dtype = timestamp_tz_cast_dtype;
        self
    }

    /// Customize how a cast that attaches a timezone to a timestamp is rendered
    /// (the lowering of `expr AT TIME ZONE 'tz'`). Defaults to
    /// [`TimezoneCastStyle::Cast`], which preserves the legacy zone-dropping
    /// `CAST(... AS TIMESTAMP WITH TIME ZONE)` behavior.
    pub fn with_timezone_cast_style(mut self, style: TimezoneCastStyle) -> Self {
        self.timezone_cast_style = style;
        self
    }

    pub fn with_date32_cast_dtype(mut self, date32_cast_dtype: ast::DataType) -> Self {
        self.date32_cast_dtype = date32_cast_dtype;
        self
    }

    /// Customize the dialect to support column aliases as part of alias table definition
    pub fn with_supports_column_alias_in_table_alias(
        mut self,
        supports_column_alias_in_table_alias: bool,
    ) -> Self {
        self.supports_column_alias_in_table_alias = supports_column_alias_in_table_alias;
        self
    }

    pub fn with_requires_derived_table_alias(
        mut self,
        requires_derived_table_alias: bool,
    ) -> Self {
        self.requires_derived_table_alias = requires_derived_table_alias;
        self
    }

    /// Customize the dialect to say whether a derived table fixes the value of a
    /// volatile expression it computes; see
    /// [`Dialect::derived_table_evaluates_volatile_outputs_once`].
    pub fn with_derived_table_evaluates_volatile_outputs_once(
        mut self,
        derived_table_evaluates_volatile_outputs_once: bool,
    ) -> Self {
        self.derived_table_evaluates_volatile_outputs_once =
            derived_table_evaluates_volatile_outputs_once;
        self
    }

    /// Customize how many bytes of a longer identifier the dialect's engine keeps; see
    /// [`Dialect::identifier_max_length`].
    pub fn with_identifier_max_length(
        mut self,
        identifier_max_length: Option<usize>,
    ) -> Self {
        self.identifier_max_length = identifier_max_length;
        self
    }

    pub fn with_division_operator(mut self, division_operator: BinaryOperator) -> Self {
        self.division_operator = division_operator;
        self
    }

    pub fn with_window_func_support_window_frame(
        mut self,
        window_func_support_window_frame: bool,
    ) -> Self {
        self.window_func_support_window_frame = window_func_support_window_frame;
        self
    }

    /// Customize the dialect to allow full qualified column names
    pub fn with_full_qualified_col(mut self, full_qualified_col: bool) -> Self {
        self.full_qualified_col = full_qualified_col;
        self
    }

    pub fn with_unnest_as_table_factor(mut self, unnest_as_table_factor: bool) -> Self {
        self.unnest_as_table_factor = unnest_as_table_factor;
        self
    }

    pub fn with_unnest_as_lateral_flatten(
        mut self,
        unnest_as_lateral_flatten: bool,
    ) -> Self {
        self.unnest_as_lateral_flatten = unnest_as_lateral_flatten;
        self
    }
}
