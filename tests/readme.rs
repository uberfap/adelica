#[test]
fn readme_math_needs_no_tex_renderer() {
    let mut fenced = false;
    for line in include_str!("../README.md").lines() {
        if line.trim_start().starts_with("```") {
            fenced = !fenced;
        } else if !fenced {
            assert!(
                !line.contains("$$") && line.matches('$').count() < 2,
                "use portable math in README prose: {line}"
            );
        }
    }
}
