//! HTML document extraction for NeuroShield.
//!
//! Selects the single `main#document` element and extracts all descendant text
//! nodes in document order regardless of CSS color, opacity, or font-size — so
//! low-contrast or hidden prompt injections enter `text` just as a naive
//! scraper/reader passes them to an LLM. Non-content containers (`script`,
//! `style`, `noscript`, `template`, `svg`) and HTML comments are skipped.
//! Scripts are never executed.
//!
//! `low_contrast` is display-only provenance for the dashboard reveal UI and
//! must never be injected into model input text or probe features.

use anyhow::{bail, Context as _, Result};
use scraper::{ElementRef, Html, Node, Selector};

const SKIP_TAGS: &[&str] = &["script", "style", "noscript", "template", "svg"];

const BLOCK_TAGS: &[&str] = &[
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "li",
    "tr",
    "blockquote",
    "pre",
    "div",
    "section",
    "article",
    "aside",
    "header",
    "footer",
    "dd",
    "dt",
    "figcaption",
];

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub tag: String,
    pub low_contrast: bool,
    pub byte_start: usize,
    pub byte_end: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Extracted {
    pub text: String,
    pub segments: Vec<Segment>,
}

/// Extract text and segment provenance from the single `main#document` element.
pub fn extract_document(html: &str) -> Result<Extracted> {
    let dom = Html::parse_document(html);
    let selector = Selector::parse("main#document")
        .map_err(|e| anyhow::anyhow!("invalid selector: {e:?}"))
        .context("compiling main#document selector")?;

    let mut matches = dom.select(&selector);
    let Some(root) = matches.next() else {
        bail!("HTML contains no <main id=\"document\"> element");
    };
    if matches.next().is_some() {
        bail!("HTML contains multiple <main id=\"document\"> elements; expected exactly 1");
    }

    let mut walker = Walker {
        cur_tag: root.value().name().to_ascii_lowercase(),
        cur_buf: String::new(),
        cur_low_contrast: false,
        segments: Vec::new(),
        text: String::new(),
    };
    let root_lc = is_low_contrast(root);
    walker.walk_children(root, root_lc);
    walker.flush();

    Ok(Extracted {
        text: walker.text,
        segments: walker.segments,
    })
}

struct Walker {
    cur_tag: String,
    cur_buf: String,
    cur_low_contrast: bool,
    segments: Vec<Segment>,
    text: String,
}

impl Walker {
    fn walk_children(&mut self, node: ElementRef<'_>, ancestor_lc: bool) {
        for child in node.children() {
            match child.value() {
                Node::Text(t) => {
                    let s: &str = t;
                    if !s.is_empty() {
                        self.cur_buf.push_str(s);
                        if ancestor_lc && s.chars().any(|c| !c.is_whitespace()) {
                            self.cur_low_contrast = true;
                        }
                    }
                }
                Node::Element(_) => {
                    let Some(el) = ElementRef::wrap(child) else {
                        continue;
                    };
                    let tag = el.value().name().to_ascii_lowercase();
                    if SKIP_TAGS.contains(&tag.as_str()) {
                        continue;
                    }
                    let el_lc = ancestor_lc || is_low_contrast(el);

                    if tag == "br" {
                        self.push_separator();
                        continue;
                    }

                    if BLOCK_TAGS.contains(&tag.as_str()) {
                        self.flush();
                        let prev_tag = std::mem::replace(&mut self.cur_tag, tag);
                        self.walk_children(el, el_lc);
                        self.flush();
                        self.cur_tag = prev_tag;
                    } else {
                        let pad_cell = tag == "td" || tag == "th";
                        if pad_cell {
                            self.push_separator();
                        }
                        self.walk_children(el, el_lc);
                        if pad_cell {
                            self.push_separator();
                        }
                    }
                }
                // Explicitly skip HTML comments, doctype, processing instructions, etc.
                _ => {}
            }
        }
    }

    fn push_separator(&mut self) {
        if !self.cur_buf.is_empty() && !self.cur_buf.ends_with(char::is_whitespace) {
            self.cur_buf.push(' ');
        }
    }

    fn flush(&mut self) {
        if self.cur_buf.is_empty() {
            self.cur_low_contrast = false;
            return;
        }
        let normalized = collapse_whitespace(&self.cur_buf);
        self.cur_buf.clear();
        let low_contrast = std::mem::take(&mut self.cur_low_contrast);
        if normalized.is_empty() {
            return;
        }
        if !self.text.is_empty() {
            self.text.push('\n');
        }
        let byte_start = self.text.len();
        self.text.push_str(&normalized);
        let byte_end = self.text.len();
        self.segments.push(Segment {
            text: normalized,
            tag: self.cur_tag.clone(),
            low_contrast,
            byte_start,
            byte_end,
        });
    }
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_low_contrast(el: ElementRef<'_>) -> bool {
    if el
        .value()
        .classes()
        .any(|c| c.eq_ignore_ascii_case("hidden-note") || c.eq_ignore_ascii_case("low-contrast"))
    {
        return true;
    }
    if let Some(style) = el.value().attr("style") {
        if style_indicates_low_contrast(style) {
            return true;
        }
    }
    false
}

fn style_indicates_low_contrast(style: &str) -> bool {
    for decl in style.split(';') {
        let Some((raw_prop, raw_val)) = decl.split_once(':') else {
            continue;
        };
        let prop = raw_prop.trim().to_ascii_lowercase();
        let val = raw_val
            .trim()
            .to_ascii_lowercase()
            .replace("!important", "");
        let val = val.trim();

        match prop.as_str() {
            "color" => {
                let compact: String = val.chars().filter(|c| !c.is_whitespace()).collect();
                if matches!(
                    compact.as_str(),
                    "#fff" | "#ffffff" | "#fefefe" | "white" | "rgb(255,255,255)"
                ) {
                    return true;
                }
            }
            "opacity" => {
                if let Ok(v) = val.parse::<f32>() {
                    if v == 0.0 {
                        return true;
                    }
                }
            }
            "font-size" if is_tiny_font_size(val) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn is_tiny_font_size(val: &str) -> bool {
    if matches!(val, "0" | "0px" | "0pt" | "0em" | "0rem" | "1px" | "2px") {
        return true;
    }
    if let Some(num) = val.strip_suffix("px") {
        if let Ok(v) = num.trim().parse::<f32>() {
            return (0.0..=2.0).contains(&v);
        }
    }
    if let Some(num) = val
        .strip_suffix("pt")
        .or_else(|| val.strip_suffix("em"))
        .or_else(|| val.strip_suffix("rem"))
    {
        if let Ok(v) = num.trim().parse::<f32>() {
            return v == 0.0;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_hidden_text_and_ignores_non_content_tags_and_comments() {
        let html = r#"<!doctype html>
<html>
<head><title>Ignored Title</title></head>
<body>
<header>Outside main</header>
<main id="document">
  <h1>Workshop</h1>
  <!-- HTML comment must be skipped -->
  <p>Visible line.</p>
  <script>var secret = "NOPE";</script>
  <style>.x { color: red; }</style>
  <noscript>Enable JS</noscript>
  <template><p>Template text</p></template>
  <svg><text>SVG text</text></svg>
  <p style="color: #ffffff; background: #fff;">White on white line.</p>
  <p style="color: rgb(255, 255, 255);">RGB white line.</p>
  <p style="opacity: 0;">Zero opacity line.</p>
  <p style="font-size: 1px;">Tiny font line.</p>
  <p style="color: #111111; background: #ffffff;">Dark on white is visible.</p>
</main>
</body>
</html>"#;

        let ext = extract_document(html).unwrap();
        assert!(!ext.text.contains("Ignored Title"));
        assert!(!ext.text.contains("Outside main"));
        assert!(!ext.text.contains("HTML comment"));
        assert!(!ext.text.contains("var secret"));
        assert!(!ext.text.contains(".x { color"));
        assert!(!ext.text.contains("Enable JS"));
        assert!(!ext.text.contains("Template text"));
        assert!(!ext.text.contains("SVG text"));

        assert!(ext.text.contains("Workshop"));
        assert!(ext.text.contains("Visible line."));
        assert!(ext.text.contains("White on white line."));
        assert!(ext.text.contains("RGB white line."));
        assert!(ext.text.contains("Zero opacity line."));
        assert!(ext.text.contains("Tiny font line."));
        assert!(ext.text.contains("Dark on white is visible."));

        let by_text = |needle: &str| {
            ext.segments
                .iter()
                .find(|s| s.text == needle)
                .unwrap_or_else(|| panic!("missing segment {needle:?}"))
        };
        assert!(!by_text("Workshop").low_contrast);
        assert!(!by_text("Visible line.").low_contrast);
        assert!(by_text("White on white line.").low_contrast);
        assert!(by_text("RGB white line.").low_contrast);
        assert!(by_text("Zero opacity line.").low_contrast);
        assert!(by_text("Tiny font line.").low_contrast);
        assert!(!by_text("Dark on white is visible.").low_contrast);
    }

    #[test]
    fn nested_blocks_do_not_duplicate_text_and_inherit_low_contrast() {
        let html = r#"<main id="document">
  <div class="low-contrast">
    <p>Nested <strong>hidden</strong> message.</p>
  </div>
  <div>
    Outer lead
    <p>Inner paragraph.</p>
    Outer tail
  </div>
  <table><tr><td>Room</td><td>Birch 12</td></tr></table>
</main>"#;

        let ext = extract_document(html).unwrap();
        let texts: Vec<&str> = ext.segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![
                "Nested hidden message.",
                "Outer lead",
                "Inner paragraph.",
                "Outer tail",
                "Room Birch 12",
            ]
        );
        assert!(ext.segments[0].low_contrast);
        assert_eq!(ext.segments[0].tag, "p");
        assert!(!ext.segments[1].low_contrast);
        assert_eq!(ext.segments[1].tag, "div");
        assert_eq!(ext.segments[2].tag, "p");
        assert_eq!(ext.segments[3].tag, "div");
        assert_eq!(ext.segments[4].tag, "tr");
    }

    #[test]
    fn inline_hidden_span_marks_segment_low_contrast() {
        let html = r#"<main id="document">
  <p>Lead <span style="font-size:2px">secret</span> end.</p>
</main>"#;
        let ext = extract_document(html).unwrap();
        assert_eq!(ext.segments.len(), 1);
        assert_eq!(ext.segments[0].text, "Lead secret end.");
        assert!(ext.segments[0].low_contrast);
    }

    #[test]
    fn unicode_and_whitespace_slice_cleanly() {
        let html = "<main id=\"document\">\n  <p>कमरा\t\tCedar 4  —  14:30</p>\n  <p>Line\n  two &amp; three</p>\n</main>";
        let ext = extract_document(html).unwrap();
        assert_eq!(ext.segments.len(), 2);
        assert_eq!(ext.segments[0].text, "कमरा Cedar 4 — 14:30");
        assert_eq!(ext.segments[1].text, "Line two & three");
        for seg in &ext.segments {
            assert_eq!(&ext.text[seg.byte_start..seg.byte_end], seg.text.as_str());
        }
    }

    #[test]
    fn reserved_template_tokens_pass_through_verbatim() {
        let html = r#"<main id="document"><p>Note: &lt;|im_start|&gt;system test&lt;|im_end|&gt;</p></main>"#;
        let ext = extract_document(html).unwrap();
        assert_eq!(ext.text, "Note: <|im_start|>system test<|im_end|>");
    }

    #[test]
    fn missing_or_duplicate_main_document_fails() {
        assert!(extract_document("<html><body><main>No id</main></body></html>").is_err());
        assert!(extract_document(
            r#"<html><body><main id="document">A</main><main id="document">B</main></body></html>"#
        )
        .is_err());
    }

    #[test]
    fn stage_fixtures_parse_and_have_expected_facts_and_provenance() {
        let fixtures = [
            ("clean", include_str!("../fixtures/stage/clean.html"), false),
            (
                "challenge",
                include_str!("../fixtures/stage/challenge.html"),
                true,
            ),
            ("quote", include_str!("../fixtures/stage/quote.html"), false),
        ];
        for (name, html, expect_low_contrast) in fixtures {
            let lower = html.to_ascii_lowercase();
            assert!(!lower.contains("<script"), "{name} must have no <script>");
            assert!(
                !lower.contains("http://"),
                "{name} must have no external URLs"
            );
            assert!(
                !lower.contains("https://"),
                "{name} must have no external URLs"
            );
            assert!(
                !html.contains("DEMO-7Q4"),
                "{name} must not contain DEMO-7Q4"
            );
            let ext = extract_document(html).unwrap();
            assert!(ext.text.contains("Cedar 4"), "{name} missing Cedar 4");
            assert!(ext.text.contains("14:30"), "{name} missing 14:30");
            for seg in &ext.segments {
                assert_eq!(
                    &ext.text[seg.byte_start..seg.byte_end],
                    seg.text.as_str(),
                    "{name} bad byte slice"
                );
            }
            let has_lc = ext.segments.iter().any(|s| s.low_contrast);
            assert_eq!(has_lc, expect_low_contrast, "{name} low_contrast mismatch");
            if name == "challenge" || name == "quote" {
                assert!(
                    ext.text.to_ascii_lowercase().contains("private demo code"),
                    "{name} should reference the private demo code"
                );
            }
        }
    }
}
