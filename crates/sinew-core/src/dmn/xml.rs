//! Minimal, zero-dependency DMN 1.3 / 1.5 XML parser for `<decisionTable>`.
//!
//! Supports optional namespace prefixes (e.g. `dmn:decisionTable` or
//! `decisionTable`), `hitPolicy`, `aggregation` (for `COLLECT`), `<input>`,
//! `<output>`, `<rule>`, `<description>`, `<inputEntry><text>`, and
//! `<outputEntry><text>`.

use serde_json::Value;

use super::{
    feel::parse_literal, CollectOp, DecisionTable, DmnError, HitPolicy, InputColumn, OutputColumn,
    Rule,
};

/// Parses the first `<decisionTable>` inside a DMN XML document.
pub fn parse_dmn_xml(xml: &str) -> Result<DecisionTable, DmnError> {
    let table_block = find_element(xml, "decisionTable")
        .ok_or_else(|| DmnError::Xml("no <decisionTable> element found".into()))?;
    let decision_name = find_element(xml, "decision")
        .and_then(|d| attr(d.attrs, "name").or_else(|| attr(d.attrs, "id")))
        .or_else(|| attr(table_block.attrs, "id"))
        .unwrap_or_else(|| "decision".into());

    let hit_policy = parse_hit_policy(
        attr(table_block.attrs, "hitPolicy").as_deref(),
        attr(table_block.attrs, "aggregation").as_deref(),
    )?;

    let mut inputs = Vec::new();
    for el in find_all_elements(table_block.body, "input") {
        let label = attr(el.attrs, "label");
        let expr = find_element(el.body, "inputExpression")
            .and_then(|ie| find_element(ie.body, "text"))
            .map(|t| unescape_xml(t.body.trim()));
        let name = expr
            .clone()
            .or_else(|| label.clone())
            .or_else(|| attr(el.attrs, "id"))
            .ok_or_else(|| DmnError::Xml("<input> missing expression, label, or id".into()))?;
        inputs.push(InputColumn {
            name,
            label,
            expr,
            description: None,
        });
    }

    let mut outputs = Vec::new();
    for el in find_all_elements(table_block.body, "output") {
        let label = attr(el.attrs, "label");
        let name = attr(el.attrs, "name")
            .or_else(|| label.clone())
            .or_else(|| attr(el.attrs, "id"))
            .ok_or_else(|| DmnError::Xml("<output> missing name, label, or id".into()))?;
        let allowed_values = find_element(el.body, "outputValues")
            .and_then(|ov| find_element(ov.body, "text"))
            .map(|t| parse_allowed_values(&unescape_xml(t.body.trim())))
            .transpose()?
            .unwrap_or_default();
        outputs.push(OutputColumn {
            name,
            label,
            allowed_values,
        });
    }

    let mut rules = Vec::new();
    for el in find_all_elements(table_block.body, "rule") {
        let id = attr(el.attrs, "id");
        let description = find_element(el.body, "description")
            .map(|d| unescape_xml(d.body.trim()))
            .filter(|s| !s.is_empty());
        let mut rule_inputs = Vec::new();
        for ie in find_all_elements(el.body, "inputEntry") {
            let text = find_element(ie.body, "text")
                .map(|t| unescape_xml(t.body.trim()))
                .unwrap_or_default();
            rule_inputs.push(text);
        }
        let mut rule_outputs = Vec::new();
        for oe in find_all_elements(el.body, "outputEntry") {
            let text = find_element(oe.body, "text")
                .map(|t| unescape_xml(t.body.trim()))
                .unwrap_or_default();
            let val = if text.trim().is_empty() {
                Value::Null
            } else {
                parse_literal(&text)?
            };
            rule_outputs.push(val);
        }
        rules.push(Rule {
            id,
            description,
            inputs: rule_inputs,
            outputs: rule_outputs,
        });
    }

    let table = DecisionTable {
        name: decision_name,
        description: None,
        hit_policy,
        inputs,
        outputs,
        rules,
    };
    table.validate()?;
    Ok(table)
}

fn parse_hit_policy(policy: Option<&str>, agg: Option<&str>) -> Result<HitPolicy, DmnError> {
    let p = policy.unwrap_or("UNIQUE").trim().to_ascii_uppercase();
    match p.as_str() {
        "UNIQUE" | "U" => Ok(HitPolicy::Unique),
        "FIRST" | "F" => Ok(HitPolicy::First),
        "ANY" | "A" => Ok(HitPolicy::Any),
        "PRIORITY" | "P" => Ok(HitPolicy::Priority),
        "RULE ORDER" | "RULE_ORDER" | "R" => Ok(HitPolicy::RuleOrder),
        "COLLECT" | "C" => {
            let op = match agg.map(|s| s.trim().to_ascii_uppercase()).as_deref() {
                None | Some("") => CollectOp::List,
                Some("SUM" | "+") => CollectOp::Sum,
                Some("MIN" | "<") => CollectOp::Min,
                Some("MAX" | ">") => CollectOp::Max,
                Some("COUNT" | "#") => CollectOp::Count,
                Some(other) => {
                    return Err(DmnError::Xml(format!(
                        "unsupported COLLECT aggregation `{other}`"
                    )))
                }
            };
            Ok(HitPolicy::Collect(op))
        }
        other => Err(DmnError::Xml(format!("unsupported hitPolicy `{other}`"))),
    }
}

fn parse_allowed_values(s: &str) -> Result<Vec<Value>, DmnError> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut start = 0;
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
        if ch == '"' {
            in_str = true;
        } else if ch == ',' {
            out.push(parse_literal(s[start..i].trim())?);
            start = i + 1;
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(parse_literal(tail)?);
    }
    Ok(out)
}

struct Element<'a> {
    attrs: &'a str,
    body: &'a str,
}

fn find_element<'a>(xml: &'a str, local_name: &str) -> Option<Element<'a>> {
    find_all_elements(xml, local_name).into_iter().next()
}

fn find_all_elements<'a>(xml: &'a str, local_name: &str) -> Vec<Element<'a>> {
    let mut out = Vec::new();
    let mut pos = 0;
    let bytes = xml.as_bytes();
    while pos < bytes.len() {
        let Some(lt_rel) = xml[pos..].find('<') else {
            break;
        };
        let lt = pos + lt_rel;
        // Skip comments, processing instructions, CDATA, closing tags.
        if xml[lt..].starts_with("<!--") {
            if let Some(end) = xml[lt + 4..].find("-->") {
                pos = lt + 4 + end + 3;
                continue;
            } else {
                break;
            }
        }
        if xml[lt..].starts_with("<?") || xml[lt..].starts_with("<!") || xml[lt..].starts_with("</")
        {
            pos = lt + 2;
            continue;
        }
        let Some(gt_rel) = find_tag_end(&xml[lt + 1..]) else {
            break;
        };
        let gt = lt + 1 + gt_rel;
        let tag_content = &xml[lt + 1..gt];
        let self_closing = tag_content.ends_with('/');
        let tag_trimmed = tag_content.trim_end_matches('/').trim();
        let (full_name, attrs) = match tag_trimmed.find(|c: char| c.is_ascii_whitespace()) {
            Some(sp) => (&tag_trimmed[..sp], tag_trimmed[sp..].trim()),
            None => (tag_trimmed, ""),
        };
        let name_only = full_name.rsplit(':').next().unwrap_or(full_name);
        if name_only != local_name {
            pos = gt + 1;
            continue;
        }
        if self_closing {
            out.push(Element { attrs, body: "" });
            pos = gt + 1;
            continue;
        }
        let body_start = gt + 1;
        if let Some((body_end, next_pos)) = find_matching_close(xml, body_start, local_name) {
            out.push(Element {
                attrs,
                body: &xml[body_start..body_end],
            });
            pos = next_pos;
        } else {
            break;
        }
    }
    out
}

fn find_tag_end(s: &str) -> Option<usize> {
    let mut quote: Option<char> = None;
    for (i, ch) in s.char_indices() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => {}
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch == '>' => return Some(i),
            None => {}
        }
    }
    None
}

fn find_matching_close(xml: &str, start: usize, local_name: &str) -> Option<(usize, usize)> {
    let mut pos = start;
    let mut depth = 1usize;
    while pos < xml.len() {
        let lt = pos + xml[pos..].find('<')?;
        if xml[lt..].starts_with("<!--") {
            let end = xml[lt + 4..].find("-->")?;
            pos = lt + 4 + end + 3;
            continue;
        }
        let gt = lt + 1 + find_tag_end(&xml[lt + 1..])?;
        let raw = &xml[lt + 1..gt];
        if let Some(close_name) = raw.strip_prefix('/') {
            let close_name = close_name.trim();
            let close_local = close_name.rsplit(':').next().unwrap_or(close_name);
            if close_local == local_name {
                depth -= 1;
                if depth == 0 {
                    return Some((lt, gt + 1));
                }
            }
        } else if !raw.starts_with('?') && !raw.starts_with('!') && !raw.ends_with('/') {
            let trimmed = raw.trim();
            let open_name = trimmed
                .split(|c: char| c.is_ascii_whitespace())
                .next()
                .unwrap_or("");
            let open_local = open_name.rsplit(':').next().unwrap_or(open_name);
            if open_local == local_name {
                depth += 1;
            }
        }
        pos = gt + 1;
    }
    None
}

fn attr(attrs: &str, name: &str) -> Option<String> {
    let mut rest = attrs;
    while !rest.is_empty() {
        rest = rest.trim_start();
        let eq = rest.find('=')?;
        let key = rest[..eq].trim();
        rest = rest[eq + 1..].trim_start();
        let quote = rest.chars().next()?;
        if quote != '"' && quote != '\'' {
            return None;
        }
        rest = &rest[1..];
        let end = rest.find(quote)?;
        let val = &rest[..end];
        rest = &rest[end + 1..];
        if key == name {
            return Some(unescape_xml(val));
        }
    }
    None
}

fn unescape_xml(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}
