// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Decides where the emitted SQL needs parentheses.
//!
//! An operand goes without them only when it binds tighter than the operator
//! next to it on every engine. The same rule adds parentheses when an expression
//! is built and keeps them when pretty output removes the redundant ones.
//!
//! Removing parentheses never makes an engine evaluate operands in another
//! grouping, with one exception: a chain of `AND`, or one of `OR`. Those are
//! associative over true, false and NULL. Arithmetic is not: `a + (b + c)` and
//! `a + b + c` differ for floating-point values, and in where they overflow.

use sqlparser::ast::{self, BinaryOperator, UnaryOperator};

/// How tightly an expression binds, loosest first.
///
/// `Predicate` holds the comparisons and the predicates. Engines order those
/// differently, so none of them is taken to bind tighter than, or to chain with,
/// another one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Binding {
    /// An expression not known here, or an operator that engines place differently:
    /// `||` binds tighter than `*` on SQLite, and `->` looser than `AND` on DuckDB.
    /// It always takes parentheses.
    Unknown,
    Or,
    And,
    Not,
    Predicate,
    Additive,
    Multiplicative,
    Unary,
    Postfix,
    Atom,
}

impl Binding {
    /// The binding of `expr` as an operand.
    pub(super) fn of(expr: &ast::Expr) -> Self {
        match expr {
            ast::Expr::Identifier(_)
            | ast::Expr::CompoundIdentifier(_)
            | ast::Expr::CompoundFieldAccess { .. }
            | ast::Expr::Nested(_)
            | ast::Expr::Value(_)
            | ast::Expr::TypedString(_)
            | ast::Expr::Interval(_)
            | ast::Expr::Function(_)
            | ast::Expr::Subquery(_)
            | ast::Expr::Exists { negated: false, .. }
            | ast::Expr::Cast { .. }
            | ast::Expr::Convert { .. }
            | ast::Expr::Case { .. }
            | ast::Expr::Extract { .. }
            | ast::Expr::Ceil { .. }
            | ast::Expr::Floor { .. }
            | ast::Expr::Position { .. }
            | ast::Expr::Substring { .. }
            | ast::Expr::Trim { .. }
            | ast::Expr::Overlay { .. }
            | ast::Expr::Array(_)
            | ast::Expr::Struct { .. }
            | ast::Expr::Dictionary(_)
            | ast::Expr::Map(_)
            | ast::Expr::Tuple(_)
            | ast::Expr::Wildcard(_)
            | ast::Expr::QualifiedWildcard(..) => Self::Atom,
            ast::Expr::AtTimeZone { .. } => Self::Postfix,
            ast::Expr::UnaryOp {
                op: UnaryOperator::Not,
                ..
            }
            | ast::Expr::Exists { negated: true, .. } => Self::Not,
            ast::Expr::UnaryOp {
                op: UnaryOperator::Minus | UnaryOperator::Plus,
                ..
            } => Self::Unary,
            ast::Expr::BinaryOp { op, .. } => Self::of_operator(op),
            ast::Expr::IsNull(_)
            | ast::Expr::IsNotNull(_)
            | ast::Expr::IsTrue(_)
            | ast::Expr::IsNotTrue(_)
            | ast::Expr::IsFalse(_)
            | ast::Expr::IsNotFalse(_)
            | ast::Expr::IsUnknown(_)
            | ast::Expr::IsNotUnknown(_)
            | ast::Expr::IsDistinctFrom(..)
            | ast::Expr::IsNotDistinctFrom(..)
            | ast::Expr::InList { .. }
            | ast::Expr::InSubquery { .. }
            | ast::Expr::Between { .. }
            | ast::Expr::Like { .. }
            | ast::Expr::ILike { .. }
            | ast::Expr::AnyOp { .. }
            | ast::Expr::AllOp { .. } => Self::Predicate,
            _ => Self::Unknown,
        }
    }

    fn of_operator(op: &BinaryOperator) -> Self {
        match op {
            BinaryOperator::Or => Self::Or,
            BinaryOperator::And => Self::And,
            BinaryOperator::Plus | BinaryOperator::Minus => Self::Additive,
            BinaryOperator::Multiply
            | BinaryOperator::Divide
            | BinaryOperator::Modulo
            | BinaryOperator::DuckIntegerDivide
            | BinaryOperator::MyIntegerDivide => Self::Multiplicative,
            BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::LtEq
            | BinaryOperator::Gt
            | BinaryOperator::GtEq
            | BinaryOperator::Spaceship => Self::Predicate,
            _ => Self::Unknown,
        }
    }

    /// The loosest binding an operand of `op` can have without parentheses.
    fn required_beside(op: &BinaryOperator) -> Self {
        match op {
            BinaryOperator::Or | BinaryOperator::And => Self::of_operator(op),
            BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::LtEq
            | BinaryOperator::Gt
            | BinaryOperator::GtEq
            | BinaryOperator::Spaceship => Self::Additive,
            BinaryOperator::Plus | BinaryOperator::Minus => Self::Multiplicative,
            // `*`, `/` and `%`, and the operators that engines order differently
            // against arithmetic.
            _ => Self::Unary,
        }
    }
}

/// Puts `expr` in parentheses unless it binds at least as tightly as `required`.
fn nest_below(expr: ast::Expr, required: Binding) -> ast::Expr {
    if Binding::of(&expr) >= required {
        expr
    } else {
        ast::Expr::Nested(Box::new(expr))
    }
}

/// `expr` as an operand of `op`.
pub(super) fn operand_of(expr: ast::Expr, op: &BinaryOperator) -> ast::Expr {
    nest_below(expr, Binding::required_beside(op))
}

/// `expr` as an operand of a predicate such as `IN`, `BETWEEN`, `LIKE` or `IS`.
pub(super) fn predicate_operand(expr: ast::Expr) -> ast::Expr {
    nest_below(expr, Binding::Additive)
}

/// `expr` as the operand of a postfix operator such as `[1]` or `AT TIME ZONE`.
pub(super) fn postfix_operand(expr: ast::Expr) -> ast::Expr {
    nest_below(expr, Binding::Postfix)
}

/// `-expr`. A second minus sign directly after the first starts a comment.
pub(super) fn negate(expr: ast::Expr) -> ast::Expr {
    let starts_with_minus = matches!(
        &expr,
        ast::Expr::Value(value)
            if matches!(&value.value, ast::Value::Number(number, _) if number.starts_with('-'))
    );
    let operand = if starts_with_minus {
        ast::Expr::Nested(Box::new(expr))
    } else {
        nest_below(expr, Binding::Postfix)
    };
    ast::Expr::UnaryOp {
        op: UnaryOperator::Minus,
        expr: Box::new(operand),
    }
}

/// `left op right`, each side in parentheses where `op` would otherwise split it.
pub(super) fn binary(left: ast::Expr, op: BinaryOperator, right: ast::Expr) -> ast::Expr {
    ast::Expr::BinaryOp {
        left: Box::new(operand_of(left, &op)),
        right: Box::new(operand_of(right, &op)),
        op,
    }
}

/// Whether `expr` reads the same without parentheses between `left_op` and
/// `right_op`, the operators on either side of it.
pub(super) fn is_redundant_nesting(
    expr: &ast::Expr,
    left_op: &BinaryOperator,
    right_op: &BinaryOperator,
) -> bool {
    let binding = Binding::of(expr);
    // `(a - b) - c` is how every engine reads `a - b - c`.
    let groups_to_the_left = binding == Binding::of_operator(right_op)
        && matches!(binding, Binding::Additive | Binding::Multiplicative);
    binding >= Binding::required_beside(left_op)
        && (binding >= Binding::required_beside(right_op) || groups_to_the_left)
}
