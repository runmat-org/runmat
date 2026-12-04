//! Plotting with no presentation host from a thread that cannot own a native
//! window (libtest runs each test off the main thread). The figure stays in
//! graphics state, as MATLAB does under -nodisplay, whether or not a display
//! such as Xvfb is set.

#[path = "support/mod.rs"]
mod test_helpers;
use test_helpers::execute_source;

#[test]
fn plot_without_a_host_keeps_the_figure_in_graphics_state() {
    assert_ne!(std::thread::current().name(), Some("main"));
    execute_source(
        r#"
        f = figure;
        h = plot([1 2 4]);
        assert(isgraphics(h));
        assert(isequal(get(h, 'YData'), [1 2 4]));
        assert(isequal(get(h, 'Parent'), gca));
        assert(isequal(get(gca, 'Parent'), f));
        "#,
    )
    .expect("plot completes without a presentation host");
}
