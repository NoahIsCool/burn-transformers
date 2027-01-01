//! Writes the guide's two figures as standalone SVG files, without a plotting crate.

use std::{fmt::Write as _, fs, path::Path};

use burn::tensor::{Tensor, backend::Backend};

use crate::{
    Result,
    data::{TOKENS, VOCABULARY},
    training::Losses,
};

/// Background of both figures, so they stay readable on a dark page.
const SURFACE: &str = "#ffffff";
/// Color of titles and direct labels.
const INK: &str = "#191919";
/// Color of axis labels and reference lines.
const MUTED: &str = "#666666";
/// Color of gridlines and frames.
const GRID: &str = "#e4e4e4";

/// Picks the plotted number out of one evaluation.
type Quantity = fn(&Losses) -> f32;

/// Opens an SVG document of the given size with the shared background and font.
fn document(width: usize, height: usize) -> String {
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {height}\" \
         font-family=\"system-ui, sans-serif\" font-size=\"13\">\n\
         <rect width=\"{width}\" height=\"{height}\" rx=\"8\" fill=\"{SURFACE}\"/>\n"
    )
}

/// Draws held-out loss against training step, one line per kind of token.
pub fn learning_curve(curve: &[(usize, Losses)], path: &Path) -> Result<()> {
    let last = curve.last().ok_or("the learning curve is empty")?;
    let (left, top, width, height) = (56.0, 52.0, 520.0, 240.0);
    let x = |step: usize| left + width * step as f32 / last.0.max(1) as f32;
    let y = |loss: f32| top + height * (1.0 - loss / 6.0);
    let mut svg = document(720, 348);
    writeln!(
        svg,
        "<text x=\"16\" y=\"28\" fill=\"{INK}\" font-weight=\"600\">Held-out loss (nats per token)</text>"
    )?;
    for loss in [0.0, 2.0, 4.0, 6.0] {
        let line = y(loss);
        writeln!(
            svg,
            "<path d=\"M{left} {line:.1}h{width}\" stroke=\"{GRID}\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" fill=\"{MUTED}\" text-anchor=\"end\">{loss}</text>",
            left - 8.0,
            line + 4.0,
        )?;
    }
    for step in (0..=last.0).step_by((last.0 / 5).max(1)) {
        writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"{MUTED}\" text-anchor=\"middle\">{step}</text>",
            x(step),
            top + height + 20.0,
        )?;
    }
    writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"{MUTED}\" text-anchor=\"middle\">training step</text>",
        left + width / 2.0,
        top + height + 40.0,
    )?;
    let guessing = (VOCABULARY as f32).ln();
    writeln!(
        svg,
        "<path d=\"M{left} {0:.1}h{width}\" stroke=\"{MUTED}\" stroke-width=\"1.5\" stroke-dasharray=\"6 4\"/>\
         <text x=\"{1:.1}\" y=\"{2:.1}\" fill=\"{MUTED}\">guessing, {guessing:.2}</text>",
        y(guessing),
        left + 0.62 * width, // clear of both curves
        y(guessing) + 17.0,
    )?;
    let series: [(&str, &str, Quantity); 2] = [
        ("first copy", "#257de0", |losses| losses.first_copy),
        ("repeats", "#f47230", |losses| losses.repeats),
    ];
    for (name, color, value) in series {
        let points = curve
            .iter()
            .map(|(step, losses)| format!("{:.1},{:.1}", x(*step), y(value(losses))))
            .collect::<Vec<_>>()
            .join(" ");
        let (end_x, end_y) = (x(last.0), y(value(&last.1)));
        writeln!(
            svg,
            "<polyline points=\"{points}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2\" \
             stroke-linejoin=\"round\" stroke-linecap=\"round\"/>\
             <circle cx=\"{end_x:.1}\" cy=\"{end_y:.1}\" r=\"4.5\" fill=\"{color}\" \
             stroke=\"{SURFACE}\" stroke-width=\"2\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" fill=\"{INK}\">{name}, {:.2}</text>",
            end_x + 12.0,
            end_y + 4.0,
            value(&last.1),
        )?;
    }
    svg.push_str("</svg>\n");
    Ok(fs::write(path, svg)?)
}

/// Draws one sequence's attention patterns as a grid of heatmaps, one per head.
///
/// `patterns` holds one `[batch, head, query, key]` tensor per block. Queries
/// run down, keys run right, and a hairline marks where each new copy starts.
pub fn attention_patterns<B: Backend>(
    patterns: &[Tensor<B, 4>],
    row: usize,
    period: usize,
    path: &Path,
) -> Result<()> {
    // Light to dark blue; anything below the first threshold is left blank.
    let ramp = [
        (0.8, "#0e3d7e"),
        (0.6, "#1757ac"),
        (0.4, "#257de0"),
        (0.2, "#6aabf1"),
        (0.1, "#9dc8f7"),
        (0.03, "#cce3fd"),
    ];
    let (cell, gap, top) = (6, 44, 40);
    let side = cell * TOKENS;
    let heads = patterns.first().ok_or("no patterns to draw")?.dims()[1];
    let (width, height) = (
        gap + heads * (side + gap),
        34 + patterns.len() * (side + gap) + 20,
    );
    let mut svg = document(width, height);
    writeln!(
        svg,
        "<text x=\"16\" y=\"24\" fill=\"{INK}\" font-weight=\"600\">Attention from each token (rows) \
         to earlier tokens (columns)</text>"
    )?;
    for (layer, pattern) in patterns.iter().enumerate() {
        let weights = pattern
            .clone()
            .narrow(0, row, 1)
            .into_data()
            .to_vec::<f32>()?;
        for head in 0..heads {
            let (left, up) = (gap + head * (side + gap), top + 18 + layer * (side + gap));
            writeln!(
                svg,
                "<text x=\"{left}\" y=\"{}\" fill=\"{INK}\">block {layer}, head {head}</text>",
                up - 7,
            )?;
            for start in (period..TOKENS).step_by(period) {
                let offset = start * cell;
                writeln!(
                    svg,
                    "<path d=\"M{} {up}v{side}M{left} {}h{side}\" stroke=\"{GRID}\"/>",
                    left + offset,
                    up + offset,
                )?;
            }
            for query in 0..TOKENS {
                for key in 0..=query {
                    let weight = weights[(head * TOKENS + query) * TOKENS + key];
                    if let Some((_, color)) = ramp.iter().find(|(least, _)| weight >= *least) {
                        writeln!(
                            svg,
                            "<rect x=\"{}\" y=\"{}\" width=\"{cell}\" height=\"{cell}\" fill=\"{color}\"/>",
                            left + key * cell,
                            up + query * cell,
                        )?;
                    }
                }
            }
            writeln!(
                svg,
                "<rect x=\"{left}\" y=\"{up}\" width=\"{side}\" height=\"{side}\" fill=\"none\" stroke=\"{GRID}\"/>"
            )?;
        }
    }
    let legend = height - 14;
    write!(
        svg,
        "<text x=\"{gap}\" y=\"{legend}\" fill=\"{MUTED}\">attention at least</text>"
    )?;
    for (index, (least, color)) in ramp.iter().rev().enumerate() {
        let left = gap + 122 + index * 62;
        write!(
            svg,
            "<rect x=\"{left}\" y=\"{}\" width=\"12\" height=\"12\" fill=\"{color}\"/>\
             <text x=\"{}\" y=\"{legend}\" fill=\"{MUTED}\">{least}</text>",
            legend - 10,
            left + 17,
        )?;
    }
    svg.push_str("\n</svg>\n");
    Ok(fs::write(path, svg)?)
}
