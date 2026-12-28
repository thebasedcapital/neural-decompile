use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::HashSet;
use std::path::Path;

/// Parsed decompiled program — ready to convert back to weight matrices
#[derive(Debug, Clone)]
pub struct ParsedProgram {
    pub hidden_dim: usize,
    pub input_dim: usize,
    pub output_dim: usize,
    /// Transition: h_new[i] = ReLU(sum W_hh[i,j]*h[j] + sum W_hx[i,k]*x[k] + b_h[i])
    pub w_hh: Vec<Vec<f64>>, // [hidden_dim][hidden_dim]
    pub w_hx: Vec<Vec<f64>>, // [hidden_dim][input_dim]
    pub b_h: Vec<f64>,       // [hidden_dim]
    /// Output: logit[i] = sum W_y[i,j]*h[j] + b_y[i]
    pub w_y: Vec<Vec<f64>>,  // [output_dim][hidden_dim]
    pub b_y: Vec<f64>,       // [output_dim]
}

#[derive(Deserialize)]
struct RawRnnWeights {
    #[serde(rename = "W_hh")]
    w_hh: Vec<Vec<f64>>,
    #[serde(rename = "W_hx")]
    w_hx: Vec<Vec<f64>>,
    b_h: Vec<f64>,
    #[serde(rename = "W_y")]
    w_y: Vec<Vec<f64>>,
    b_y: Vec<f64>,
}

/// Parse an RNN JSON weight file into a `ParsedProgram`.
pub fn parse_json_weights(json_str: &str) -> Result<ParsedProgram> {
    let raw: RawRnnWeights =
        serde_json::from_str(json_str).context("Failed to parse RNN weight JSON")?;
    let hidden_dim = raw.b_h.len();
    let input_dim = raw.w_hx.first().map(|r| r.len()).unwrap_or(0);
    let output_dim = raw.b_y.len();
    if raw.w_hh.len() != hidden_dim || raw.w_hh.iter().any(|r| r.len() != hidden_dim) {
        bail!("W_hh shape does not match hidden_dim={}", hidden_dim);
    }
    if raw.w_hx.len() != hidden_dim || raw.w_hx.iter().any(|r| r.len() != input_dim) {
        bail!("W_hx shape does not match [{}x{}]", hidden_dim, input_dim);
    }
    if raw.w_y.len() != output_dim || raw.w_y.iter().any(|r| r.len() != hidden_dim) {
        bail!("W_y shape does not match [{}x{}]", output_dim, hidden_dim);
    }
    Ok(ParsedProgram {
        hidden_dim,
        input_dim,
        output_dim,
        w_hh: raw.w_hh,
        w_hx: raw.w_hx,
        b_h: raw.b_h,
        w_y: raw.w_y,
        b_y: raw.b_y,
    })
}

/// Parse a term like "2*h[1]", "-1*x[0]", "h[0]", "-h[2]", "3", or "-1".
/// Returns (coefficient, variable_type, index) where variable_type is 'h', 'x', or 'c'.
fn parse_term(term: &str) -> Result<(f64, char, usize)> {
    let term = term.trim();
    if term.is_empty() {
        bail!("Empty term");
    }

    // Handle leading unary sign without '*' (e.g. "-h[0]" or "+x[1]" or bare "h[0]")
    let (sign, rest) = if let Some(r) = term.strip_prefix('-') {
        (-1.0, r.trim())
    } else if let Some(r) = term.strip_prefix('+') {
        (1.0, r.trim())
    } else {
        (1.0, term)
    };

    if !rest.contains('*') {
        if rest.starts_with("h[") && rest.ends_with(']') {
            let idx: usize = rest[2..rest.len() - 1]
                .parse()
                .with_context(|| format!("Bad h index: '{}'", rest))?;
            return Ok((sign, 'h', idx));
        } else if rest.starts_with("x[") && rest.ends_with(']') {
            let idx: usize = rest[2..rest.len() - 1]
                .parse()
                .with_context(|| format!("Bad x index: '{}'", rest))?;
            return Ok((sign, 'x', idx));
        }
    }

    // Pattern: COEFF*h[IDX] or COEFF*x[IDX]
    if let Some(star_pos) = term.find('*') {
        let coeff_str = term[..star_pos].trim().replace(' ', "");
        let var_part = term[star_pos + 1..].trim();

        let coeff: f64 = coeff_str
            .parse()
            .with_context(|| format!("Bad coefficient: '{}'", coeff_str))?;

        if var_part.starts_with("h[") && var_part.ends_with(']') {
            let idx: usize = var_part[2..var_part.len() - 1]
                .parse()
                .with_context(|| format!("Bad h index: '{}'", var_part))?;
            return Ok((coeff, 'h', idx));
        } else if var_part.starts_with("x[") && var_part.ends_with(']') {
            let idx: usize = var_part[2..var_part.len() - 1]
                .parse()
                .with_context(|| format!("Bad x index: '{}'", var_part))?;
            return Ok((coeff, 'x', idx));
        } else {
            bail!("Unknown variable: '{}'", var_part);
        }
    }

    // Bare constant (bias term)
    let compact = term.replace(' ', "");
    let coeff: f64 = compact
        .parse()
        .with_context(|| format!("Bad constant: '{}'", term))?;
    Ok((coeff, 'c', 0))
}

/// Split "2*h[1] + -1*x[0] - h[2] - 1" into signed terms.
/// Supports both `+ -1*x[0]` and binary subtraction `a - b` while preserving scientific
/// notation exponents like `1e-5` and unary minus after `+` or `*`.
fn split_terms(expr: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut current = String::new();
    let mut depth = 0usize;
    let chars: Vec<char> = expr.chars().collect();

    for (i, &ch) in chars.iter().enumerate() {
        match ch {
            '[' => {
                depth += 1;
                current.push(ch);
            }
            ']' => {
                depth = depth.saturating_sub(1);
                current.push(ch);
            }
            '+' if depth == 0 => {
                let prev_non_ws = current.trim_end().chars().last();
                if matches!(prev_non_ws, Some('e' | 'E')) {
                    current.push(ch);
                } else {
                    let t = current.trim().to_string();
                    if !t.is_empty() {
                        terms.push(t);
                    }
                    current.clear();
                }
            }
            '-' if depth == 0 => {
                let trimmed = current.trim_end();
                let prev_non_ws = trimmed.chars().last();
                let is_unary = trimmed.is_empty()
                    || matches!(prev_non_ws, Some('e' | 'E' | '*' | '+' | '-'));
                if is_unary {
                    current.push(ch);
                } else {
                    terms.push(trimmed.to_string());
                    current.clear();
                    current.push('-');
                }
            }
            _ => {
                let _ = i;
                current.push(ch);
            }
        }
    }
    let t = current.trim().to_string();
    if !t.is_empty() {
        terms.push(t);
    }
    terms
}

/// Parse "max(0, EXPR)" or just "0" for dead neurons
fn parse_transition_line(
    line: &str,
    hidden_dim: usize,
    input_dim: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    // Dead neuron: "h0 = 0"
    let rhs = line.trim();
    if rhs == "0" {
        return Ok((vec![0.0; hidden_dim], vec![0.0; input_dim], 0.0));
    }

    // Strip "max(0, " and trailing ")"
    let inner = if let Some(s) = rhs.strip_prefix("max(0,") {
        let s = s.trim();
        s.strip_suffix(')').unwrap_or(s)
    } else {
        bail!("Expected 'max(0, ...)' or '0', got: '{}'", rhs);
    };

    let mut w_hh_row = vec![0.0; hidden_dim];
    let mut w_hx_row = vec![0.0; input_dim];
    let mut bias = 0.0;

    for term_str in split_terms(inner) {
        let (coeff, var_type, idx) = parse_term(&term_str)?;
        match var_type {
            'h' => {
                if idx >= hidden_dim {
                    bail!("h[{}] out of range (hidden_dim={})", idx, hidden_dim);
                }
                w_hh_row[idx] += coeff;
            }
            'x' => {
                if idx >= input_dim {
                    bail!("x[{}] out of range (input_dim={})", idx, input_dim);
                }
                w_hx_row[idx] += coeff;
            }
            'c' => {
                bias += coeff;
            }
            _ => unreachable!(),
        }
    }

    Ok((w_hh_row, w_hx_row, bias))
}

/// Parse "COEFF*h[J] + COEFF*h[K] + BIAS" for output logit
fn parse_logit_line(line: &str, hidden_dim: usize) -> Result<(Vec<f64>, f64)> {
    let mut w_y_row = vec![0.0; hidden_dim];
    let mut bias = 0.0;

    for term_str in split_terms(line.trim()) {
        let (coeff, var_type, idx) = parse_term(&term_str)?;
        match var_type {
            'h' => {
                if idx >= hidden_dim {
                    bail!("h[{}] out of range (hidden_dim={})", idx, hidden_dim);
                }
                w_y_row[idx] += coeff;
            }
            'c' => {
                bias += coeff;
            }
            'x' => bail!("Unexpected x[] in output logit"),
            _ => unreachable!(),
        }
    }

    Ok((w_y_row, bias))
}

/// Parse a decompiled Python program back into weight matrices
pub fn parse_program(source: &str) -> Result<ParsedProgram> {
    let lines: Vec<&str> = source.lines().collect();

    // Extract dimensions from header comment
    let mut hidden_dim = 0;
    let mut input_dim = 0;
    let mut output_dim = 0;

    for line in &lines {
        if line.contains("Hidden dim:") {
            // Parse "# Hidden dim: 3, Input dim: 2, Output dim: 2"
            for part in line.split(',') {
                let part = part.trim().trim_start_matches('#').trim();
                if part.starts_with("Hidden dim:") {
                    hidden_dim = part.split(':').nth(1).unwrap().trim().parse()?;
                } else if part.starts_with("Input dim:") {
                    input_dim = part.split(':').nth(1).unwrap().trim().parse()?;
                } else if part.starts_with("Output dim:") {
                    output_dim = part.split(':').nth(1).unwrap().trim().parse()?;
                }
            }
        }
    }

    if hidden_dim == 0 || input_dim == 0 || output_dim == 0 {
        // Try to infer from code
        for line in &lines {
            let trimmed = line.trim();
            if trimmed.starts_with("h = [0.0] *") {
                hidden_dim = trimmed
                    .rsplit("* ")
                    .next()
                    .unwrap_or("0")
                    .trim()
                    .parse()
                    .unwrap_or(0);
            }
        }
        if hidden_dim == 0 {
            bail!("Cannot determine dimensions — add '# Hidden dim: N, Input dim: M, Output dim: K' comment");
        }
    }

    let mut w_hh = vec![vec![0.0; hidden_dim]; hidden_dim];
    let mut w_hx = vec![vec![0.0; input_dim]; hidden_dim];
    let mut b_h = vec![0.0; hidden_dim];
    let mut w_y = Vec::new();
    let mut b_y = Vec::new();

    let mut in_transition = false;
    let mut in_logits = false;

    for line in &lines {
        let trimmed = line.trim();

        // Detect transition block
        if trimmed == "for x in input_sequence:" {
            in_transition = true;
            continue;
        }

        // Transition lines: "h0 = max(0, ...)" or "h0 = 0"
        if in_transition && !in_logits {
            if let Some(eq_pos) = trimmed.find(" = ") {
                let lhs = &trimmed[..eq_pos];
                if lhs.starts_with('h')
                    && lhs.len() > 1
                    && lhs[1..].chars().all(|c| c.is_ascii_digit())
                {
                    let neuron_idx: usize = lhs[1..].parse()?;
                    if neuron_idx < hidden_dim {
                        let rhs = &trimmed[eq_pos + 3..];
                        let (hh_row, hx_row, bias) =
                            parse_transition_line(rhs, hidden_dim, input_dim)?;
                        w_hh[neuron_idx] = hh_row;
                        w_hx[neuron_idx] = hx_row;
                        b_h[neuron_idx] = bias;
                    }
                    continue;
                }
            }

            if trimmed.starts_with("h = [") {
                continue;
            }
        }

        // Logit lines: "logits.append(...)"
        if trimmed.starts_with("logits.append(") && trimmed.ends_with(')') {
            in_logits = true;
            let inner = &trimmed[14..trimmed.len() - 1];
            let (y_row, bias) = parse_logit_line(inner, hidden_dim)?;
            w_y.push(y_row);
            b_y.push(bias);
            continue;
        }
    }

    if output_dim == 0 {
        output_dim = w_y.len();
    }

    if w_y.len() != output_dim {
        bail!("Expected {} output logits, found {}", output_dim, w_y.len());
    }

    Ok(ParsedProgram {
        hidden_dim,
        input_dim,
        output_dim,
        w_hh,
        w_hx,
        b_h,
        w_y,
        b_y,
    })
}

/// Zero-extra-parameter in-place splice of `patch` into `base`'s hidden `slots`.
///
/// Guarantees:
///   1. `out.hidden_dim == base.hidden_dim` (zero extra parameters).
///   2. Zero cross-edges between spliced `slots` and untouched neurons in `W_hh`.
///   3. Every untouched neuron's `W_hx`, `b_h`, and untouched-to-untouched `W_hh` entries
///      are preserved bit-for-bit identically.
///   4. Any `zero_slots` are completely zeroed in `W_hh` (row+col), `W_hx`, `b_h`, and `W_y`.
pub fn splice_rnn(
    base: &ParsedProgram,
    patch: &ParsedProgram,
    slots: &[usize],
    zero_slots: &[usize],
    replace_output: bool,
) -> Result<ParsedProgram> {
    if patch.input_dim != base.input_dim {
        bail!(
            "Input dim mismatch: base={}, patch={}",
            base.input_dim,
            patch.input_dim
        );
    }
    if patch.output_dim != base.output_dim {
        bail!(
            "Output dim mismatch: base={}, patch={}",
            base.output_dim,
            patch.output_dim
        );
    }
    if slots.len() != patch.hidden_dim {
        bail!(
            "Slot count ({}) must equal patch hidden_dim ({})",
            slots.len(),
            patch.hidden_dim
        );
    }
    let mut seen = HashSet::new();
    for &s in slots {
        if s >= base.hidden_dim {
            bail!("Slot {} out of range (base hidden_dim={})", s, base.hidden_dim);
        }
        if !seen.insert(s) {
            bail!("Duplicate slot index: {}", s);
        }
    }
    for &z in zero_slots {
        if z >= base.hidden_dim {
            bail!(
                "Zero slot {} out of range (base hidden_dim={})",
                z,
                base.hidden_dim
            );
        }
        if seen.contains(&z) {
            bail!("Slot {} cannot be in both --slots and --zero", z);
        }
    }

    let mut out = base.clone();

    // Zero requested dead slots
    for &z in zero_slots {
        for j in 0..out.hidden_dim {
            out.w_hh[z][j] = 0.0;
            out.w_hh[j][z] = 0.0;
        }
        for k in 0..out.input_dim {
            out.w_hx[z][k] = 0.0;
        }
        out.b_h[z] = 0.0;
        for o in 0..out.output_dim {
            out.w_y[o][z] = 0.0;
        }
    }

    // Clear all cross-edges into/out of spliced slots
    for &dst in slots {
        for j in 0..out.hidden_dim {
            out.w_hh[dst][j] = 0.0;
            out.w_hh[j][dst] = 0.0;
        }
    }

    // Write spliced sub-circuit into destination slots
    for (li, &dst_i) in slots.iter().enumerate() {
        for (lj, &dst_j) in slots.iter().enumerate() {
            out.w_hh[dst_i][dst_j] = patch.w_hh[li][lj];
        }
        out.w_hx[dst_i] = patch.w_hx[li].clone();
        out.b_h[dst_i] = patch.b_h[li];
    }

    if replace_output {
        for o in 0..out.output_dim {
            out.w_y[o] = vec![0.0; out.hidden_dim];
            for (li, &dst_i) in slots.iter().enumerate() {
                out.w_y[o][dst_i] = patch.w_y[o][li];
            }
        }
        out.b_y = patch.b_y.clone();
    } else {
        for o in 0..out.output_dim {
            for (li, &dst_i) in slots.iter().enumerate() {
                out.w_y[o][dst_i] = patch.w_y[o][li];
            }
        }
    }

    Ok(out)
}

/// Convert parsed program back to JSON weight format
pub fn program_to_json(prog: &ParsedProgram) -> String {
    let mut out = String::new();
    out.push_str("{\n");

    // W_hh
    out.push_str("  \"W_hh\": [\n");
    for (i, row) in prog.w_hh.iter().enumerate() {
        out.push_str(&format!(
            "    [{}]",
            row.iter()
                .map(|v| format_weight(*v))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        if i < prog.hidden_dim - 1 {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ],\n");

    // W_hx
    out.push_str("  \"W_hx\": [\n");
    for (i, row) in prog.w_hx.iter().enumerate() {
        out.push_str(&format!(
            "    [{}]",
            row.iter()
                .map(|v| format_weight(*v))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        if i < prog.hidden_dim - 1 {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ],\n");

    // b_h
    out.push_str(&format!(
        "  \"b_h\": [{}],\n",
        prog.b_h
            .iter()
            .map(|v| format_weight(*v))
            .collect::<Vec<_>>()
            .join(", ")
    ));

    // W_y
    out.push_str("  \"W_y\": [\n");
    for (i, row) in prog.w_y.iter().enumerate() {
        out.push_str(&format!(
            "    [{}]",
            row.iter()
                .map(|v| format_weight(*v))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        if i < prog.output_dim - 1 {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ],\n");

    // b_y
    out.push_str(&format!(
        "  \"b_y\": [{}]\n",
        prog.b_y
            .iter()
            .map(|v| format_weight(*v))
            .collect::<Vec<_>>()
            .join(", ")
    ));

    out.push_str("}\n");
    out
}

fn format_weight(v: f64) -> String {
    v.to_string()
}

/// Load a decompiled program from file and convert to weight JSON
pub fn patch_file(source_path: &Path, output_path: Option<&Path>) -> Result<()> {
    patch_file_with_options(source_path, output_path, None, None, None, false)
}

/// Load a decompiled program from file and optionally splice it in-place into a base JSON model.
pub fn patch_file_with_options(
    source_path: &Path,
    output_path: Option<&Path>,
    splice_into: Option<&Path>,
    slots: Option<&[usize]>,
    zero_slots: Option<&[usize]>,
    replace_output: bool,
) -> Result<()> {
    let source = std::fs::read_to_string(source_path)
        .with_context(|| format!("Failed to read {}", source_path.display()))?;

    let parsed = parse_program(&source)?;

    let prog = if let Some(base_path) = splice_into {
        let base_str = std::fs::read_to_string(base_path)
            .with_context(|| format!("Failed to read base model {}", base_path.display()))?;
        let base = parse_json_weights(&base_str)?;
        let default_slots: Vec<usize> = (0..parsed.hidden_dim).collect();
        let target_slots = slots.unwrap_or(&default_slots);
        let target_zeros = zero_slots.unwrap_or(&[]);
        splice_rnn(&base, &parsed, target_slots, target_zeros, replace_output)?
    } else {
        parsed
    };

    eprintln!(
        "Parsed: hidden_dim={}, input_dim={}, output_dim={}",
        prog.hidden_dim, prog.input_dim, prog.output_dim
    );

    let total = prog.hidden_dim * prog.hidden_dim
        + prog.hidden_dim * prog.input_dim
        + prog.hidden_dim
        + prog.output_dim * prog.hidden_dim
        + prog.output_dim;
    let nonzero = prog
        .w_hh
        .iter()
        .flat_map(|r| r.iter())
        .filter(|&&v| v.abs() > 0.001)
        .count()
        + prog
            .w_hx
            .iter()
            .flat_map(|r| r.iter())
            .filter(|&&v| v.abs() > 0.001)
            .count()
        + prog.b_h.iter().filter(|&&v| v.abs() > 0.001).count()
        + prog
            .w_y
            .iter()
            .flat_map(|r| r.iter())
            .filter(|&&v| v.abs() > 0.001)
            .count()
        + prog.b_y.iter().filter(|&&v| v.abs() > 0.001).count();
    eprintln!(
        "Weights: {}/{} non-zero ({:.0}% sparse)",
        nonzero,
        total,
        (1.0 - nonzero as f64 / total as f64) * 100.0
    );

    let json = program_to_json(&prog);

    match output_path {
        Some(path) => {
            std::fs::write(path, &json)?;
            eprintln!("Wrote: {}", path.display());
        }
        None => print!("{}", json),
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_subtraction_and_bare_variables() {
        let src = r#"
# Hidden dim: 2, Input dim: 2, Output dim: 2
def forward(input_sequence):
    h = [0.0] * 2
    for x in input_sequence:
        h0 = max(0, x[1] - h[0] - h[1])
        h1 = max(0, h[0] + x[0] - 1)
        h = [h0, h1]
    logits = []
    logits.append(h[0] + h[1])
    logits.append(-h[0] - h[1] + 1)
    return logits
"#;
        let prog = parse_program(src).expect("should parse subtraction syntax");
        assert_eq!(prog.w_hh[0], vec![-1.0, -1.0]);
        assert_eq!(prog.w_hx[0], vec![0.0, 1.0]);
        assert_eq!(prog.b_h[0], 0.0);
        assert_eq!(prog.w_hh[1], vec![1.0, 0.0]);
        assert_eq!(prog.w_hx[1], vec![1.0, 0.0]);
        assert_eq!(prog.b_h[1], -1.0);
        assert_eq!(prog.w_y[0], vec![1.0, 1.0]);
        assert_eq!(prog.b_y[0], 0.0);
        assert_eq!(prog.w_y[1], vec![-1.0, -1.0]);
        assert_eq!(prog.b_y[1], 1.0);
    }

    #[test]
    fn test_splice_rnn_preserves_untouched_and_zeroes_cross_edges() {
        let base = ParsedProgram {
            hidden_dim: 4,
            input_dim: 2,
            output_dim: 2,
            w_hh: vec![
                vec![1.5, 2.5, 3.5, 4.5],
                vec![5.5, 6.5, 7.5, 8.5],
                vec![9.5, 10.5, 11.5, 12.5],
                vec![13.5, 14.5, 15.5, 16.5],
            ],
            w_hx: vec![
                vec![0.1, 0.2],
                vec![0.3, 0.4],
                vec![0.5, 0.6],
                vec![0.7, 0.8],
            ],
            b_h: vec![1.0, 2.0, 3.0, 4.0],
            w_y: vec![vec![1.0, 2.0, 3.0, 4.0], vec![-1.0, -2.0, -3.0, -4.0]],
            b_y: vec![0.5, -0.5],
        };
        let patch = ParsedProgram {
            hidden_dim: 2,
            input_dim: 2,
            output_dim: 2,
            w_hh: vec![vec![-1.0, -1.0], vec![1.0, 0.0]],
            w_hx: vec![vec![0.0, 1.0], vec![1.0, 0.0]],
            b_h: vec![0.0, -1.0],
            w_y: vec![vec![1.0, 1.0], vec![-1.0, -1.0]],
            b_y: vec![0.0, 1.0],
        };

        let out = splice_rnn(&base, &patch, &[1, 3], &[2], false).expect("splice should succeed");
        assert_eq!(out.hidden_dim, 4);
        // Untouched neuron 0 preserved bit-for-bit
        assert_eq!(out.w_hh[0][0].to_bits(), base.w_hh[0][0].to_bits());
        assert_eq!(out.w_hx[0], base.w_hx[0]);
        assert_eq!(out.b_h[0].to_bits(), base.b_h[0].to_bits());
        // Cross-edges between untouched 0 and spliced {1, 3} are 0
        assert_eq!(out.w_hh[0][1], 0.0);
        assert_eq!(out.w_hh[1][0], 0.0);
        assert_eq!(out.w_hh[0][3], 0.0);
        assert_eq!(out.w_hh[3][0], 0.0);
        // Zeroed slot 2 is completely zeroed
        assert_eq!(out.w_hh[2], vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(out.b_h[2], 0.0);
        assert_eq!(out.w_y[0][2], 0.0);
        // Spliced slots [1, 3] carry exact patch weights
        assert_eq!(out.w_hh[1][1], -1.0);
        assert_eq!(out.w_hh[1][3], -1.0);
        assert_eq!(out.w_hh[3][1], 1.0);
        assert_eq!(out.w_hh[3][3], 0.0);
    }
}
