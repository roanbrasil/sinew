//! Subset of DMN FEEL (Friendly Enough Expression Language) unary tests.
//!
//! Supports:
//! - Wildcard: `""` or `"-"` (matches any value)
//! - Negation: `not(test1, test2, ...)`
//! - Disjunction: comma-separated list of unary tests, e.g. `"US", "EU", "UK"` or `< 0, > 100`
//! - Comparisons: `< n`, `<= n`, `> n`, `>= n`, `= v`, `== v`, `!= v`
//! - Ranges / intervals: `[a..b]`, `(a..b)`, `[a..b)`, `(a..b]`, `]a..b[`
//! - Literals: numbers (`42`, `-3.5`), double-quoted strings (`"gold"`), booleans (`true`, `false`), `null`

use serde_json::Value;

use super::DmnError;

const MAX_DEPTH: usize = 16;

/// Evaluates a FEEL unary test expression against `value`.
///
/// ```
/// use serde_json::json;
/// use sinew_core::dmn::matches_unary_test;
///
/// assert!(matches_unary_test("[10..100]", &json!(50)).unwrap());
/// assert!(!matches_unary_test("(10..100)", &json!(10)).unwrap());
/// assert!(matches_unary_test(r#""US", "EU""#, &json!("EU")).unwrap());
/// assert!(matches_unary_test(r#"not("blocked", "suspended")"#, &json!("active")).unwrap());
/// assert!(matches_unary_test("-", &json!(null)).unwrap());
/// ```
pub fn matches_unary_test(expr: &str, value: &Value) -> Result<bool, DmnError> {
    eval_unary(expr, value, 0)
}

fn eval_unary(expr: &str, value: &Value, depth: usize) -> Result<bool, DmnError> {
    if depth > MAX_DEPTH {
        return Err(DmnError::Feel(format!(
            "expression exceeds maximum nesting depth ({MAX_DEPTH})"
        )));
    }
    let s = expr.trim();
    if s.is_empty() || s == "-" {
        return Ok(true);
    }
    if let Some(inner) = strip_not(s) {
        return Ok(!eval_disjunction(inner, value, depth + 1)?);
    }
    eval_disjunction(s, value, depth + 1)
}

fn strip_not(s: &str) -> Option<&str> {
    let rest = s.strip_prefix("not")?;
    let rest = rest.trim_start();
    if !rest.starts_with('(') || !rest.ends_with(')') {
        return None;
    }
    // Verify the opening '(' matches the final ')' (not e.g. `not(1), 2`).
    let bytes = rest.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'(' => depth += 1,
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && i + 1 < bytes.len() {
                    return None;
                }
            }
            _ => {}
        }
    }
    (depth == 0 && !in_str).then(|| &rest[1..rest.len() - 1])
}

fn eval_disjunction(s: &str, value: &Value, depth: usize) -> Result<bool, DmnError> {
    let parts = split_top_level_commas(s)?;
    if parts.is_empty() {
        return Err(DmnError::Feel("empty expression".into()));
    }
    for part in parts {
        if eval_atom(part.trim(), value, depth)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn split_top_level_commas(s: &str) -> Result<Vec<&str>, DmnError> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, ch) in s.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '(' => paren += 1,
            ')' => paren = paren.saturating_sub(1),
            '[' => bracket += 1,
            ']' => bracket = bracket.saturating_sub(1),
            ',' if paren == 0 && bracket == 0 => {
                let piece = s[start..i].trim();
                if piece.is_empty() {
                    return Err(DmnError::Feel(format!("empty item in list `{s}`")));
                }
                out.push(piece);
                start = i + 1;
            }
            _ => {}
        }
    }
    if in_str {
        return Err(DmnError::Feel(format!("unterminated string in `{s}`")));
    }
    let tail = s[start..].trim();
    if tail.is_empty() && !out.is_empty() {
        return Err(DmnError::Feel(format!("trailing comma in `{s}`")));
    }
    if !tail.is_empty() {
        out.push(tail);
    }
    Ok(out)
}

fn eval_atom(atom: &str, value: &Value, depth: usize) -> Result<bool, DmnError> {
    if atom.is_empty() {
        return Err(DmnError::Feel("empty unary test".into()));
    }
    if atom == "-" {
        return Ok(true);
    }
    if let Some(inner) = strip_not(atom) {
        return Ok(!eval_disjunction(inner, value, depth + 1)?);
    }
    // Range / interval: starts with [, (, or ] and ends with ], ), or [ and contains `..`.
    if is_range(atom) {
        return eval_range(atom, value);
    }
    // Comparison operators (check two-char operators first).
    if let Some(rhs) = atom.strip_prefix("<=") {
        return eval_ord(rhs.trim(), value, |a, b| a <= b);
    }
    if let Some(rhs) = atom.strip_prefix(">=") {
        return eval_ord(rhs.trim(), value, |a, b| a >= b);
    }
    if let Some(rhs) = atom.strip_prefix("!=") {
        let lit = parse_literal(rhs.trim())?;
        return Ok(!values_equal(value, &lit));
    }
    if let Some(rhs) = atom.strip_prefix("==") {
        let lit = parse_literal(rhs.trim())?;
        return Ok(values_equal(value, &lit));
    }
    if let Some(rhs) = atom.strip_prefix('<') {
        return eval_ord(rhs.trim(), value, |a, b| a < b);
    }
    if let Some(rhs) = atom.strip_prefix('>') {
        return eval_ord(rhs.trim(), value, |a, b| a > b);
    }
    if let Some(rhs) = atom.strip_prefix('=') {
        let lit = parse_literal(rhs.trim())?;
        return Ok(values_equal(value, &lit));
    }
    let lit = parse_literal(atom)?;
    Ok(values_equal(value, &lit))
}

fn is_range(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 4 {
        return false;
    }
    let open = matches!(bytes[0], b'[' | b'(' | b']');
    let close = matches!(bytes[bytes.len() - 1], b']' | b')' | b'[');
    open && close && s[1..s.len() - 1].contains("..")
}

fn eval_range(atom: &str, value: &Value) -> Result<bool, DmnError> {
    let bytes = atom.as_bytes();
    let low_inclusive = bytes[0] == b'[';
    let high_inclusive = bytes[bytes.len() - 1] == b']';
    let inner = &atom[1..atom.len() - 1];
    let (lo_s, hi_s) = inner
        .split_once("..")
        .ok_or_else(|| DmnError::Feel(format!("invalid range `{atom}`")))?;
    let lo = parse_number(lo_s.trim())?;
    let hi = parse_number(hi_s.trim())?;
    let Some(n) = value.as_f64() else {
        return Ok(false);
    };
    let low_ok = if low_inclusive { n >= lo } else { n > lo };
    let high_ok = if high_inclusive { n <= hi } else { n < hi };
    Ok(low_ok && high_ok)
}

fn eval_ord(rhs: &str, value: &Value, cmp: fn(f64, f64) -> bool) -> Result<bool, DmnError> {
    let target = parse_number(rhs)?;
    let Some(actual) = value.as_f64() else {
        return Ok(false);
    };
    Ok(cmp(actual, target))
}

fn parse_number(s: &str) -> Result<f64, DmnError> {
    s.parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
        .ok_or_else(|| DmnError::Feel(format!("expected finite number, got `{s}`")))
}

/// Parses a FEEL literal (number, double-quoted string, boolean, or null) into a [`Value`].
pub(crate) fn parse_literal(s: &str) -> Result<Value, DmnError> {
    let s = s.trim();
    if s.is_empty() {
        return Err(DmnError::Feel("empty literal".into()));
    }
    if s == "null" {
        return Ok(Value::Null);
    }
    if s == "true" {
        return Ok(Value::Bool(true));
    }
    if s == "false" {
        return Ok(Value::Bool(false));
    }
    if s.starts_with('"') {
        return serde_json::from_str::<String>(s)
            .map(Value::String)
            .map_err(|e| DmnError::Feel(format!("invalid string literal `{s}`: {e}")));
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(Value::Number(i.into()));
    }
    if let Ok(f) = s.parse::<f64>() {
        if let Some(num) = serde_json::Number::from_f64(f) {
            return Ok(Value::Number(num));
        }
    }
    // Also allow JSON arrays/objects in output entries (e.g. `["/token"]`).
    if s.starts_with('[') || s.starts_with('{') {
        return serde_json::from_str::<Value>(s)
            .map_err(|e| DmnError::Feel(format!("invalid JSON literal `{s}`: {e}")));
    }
    Err(DmnError::Feel(format!("unsupported FEEL literal `{s}`")))
}

fn values_equal(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => (x - y).abs() == 0.0,
        _ => a == b,
    }
}
