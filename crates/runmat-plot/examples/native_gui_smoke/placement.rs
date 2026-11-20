use runmat_execution::CancellationToken;
use runmat_plot::gui::frame_command::NativeWindowGeometry;
use runmat_plot::gui::host_loop::{
    NativeGraphicsHost, NativePlacementError, NativePlacementReceipt, WindowOpenPort,
};
use runmat_plot::gui::{register_main_thread, WindowConfig};
use runmat_plot::plots::{Figure, LinePlot};
use runmat_plot::presentation::WindowPlacement;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease};
use std::io;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
    register_main_thread();
    let host =
        NativeGraphicsHost::new(NonZeroUsize::new(4).unwrap(), NonZeroUsize::new(1).unwrap())?;
    let port = host.open_port();
    let workload = std::thread::spawn(move || {
        struct Shutdown(WindowOpenPort);
        impl Drop for Shutdown {
            fn drop(&mut self) {
                self.0.shutdown();
            }
        }
        let owner = Shutdown(port);
        pollster::block_on(exercise(&owner.0)).map_err(|error| error.to_string())
    });
    host.run()?;
    workload
        .join()
        .map_err(|_| io::Error::other("native placement workload panicked"))?
        .map_err(io::Error::other)?;
    Ok(())
}

async fn exercise(port: &WindowOpenPort) -> Result<(), Box<dyn std::error::Error>> {
    let receiver = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 1 }, 1);
    let scene = GraphicsSceneLease::candidate(1);
    let mut figure = Figure::new();
    figure.add_line_plot(
        LinePlot::new(vec![0.0, 1.0, 2.0], vec![0.0, 2.0, 1.0]).map_err(io::Error::other)?,
    );
    let window = port
        .open(
            1,
            WindowConfig {
                title: "RunMat native placement smoke".to_owned(),
                width: 320,
                height: 240,
                ..WindowConfig::default()
            },
        )
        .await?;
    let frame = window.frame_port();
    frame.present_selected(figure, &receiver, &scene).await?;

    let deadline = Instant::now() + Duration::from_secs(3);
    let first = loop {
        let result = port
            .place(
                frame,
                &receiver,
                &scene,
                WindowPlacement::Edges { x: 60.0, y: 70.0 },
                CancellationToken::default(),
                |claim| claim(),
            )?
            .await;
        match result {
            // The window can take another desktop turn to become visible.
            // This error precedes dispatch; never retry an uncertain move.
            Err(NativePlacementError::WindowState) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(16));
            }
            other => break other?,
        }
    };
    let first_geometry = frame.query_window_geometry(&receiver, &scene).await?;
    let second = port
        .place(
            frame,
            &receiver,
            &scene,
            WindowPlacement::Edges { x: 110.0, y: 125.0 },
            CancellationToken::default(),
            |claim| claim(),
        )?
        .await?;
    let second_geometry = frame.query_window_geometry(&receiver, &scene).await?;
    let backend = verify_observations(first, second, first_geometry, second_geometry)?;

    let stale = GraphicsSceneLease::candidate(1);
    let rejected = port
        .place(
            frame,
            &receiver,
            &stale,
            WindowPlacement::Onscreen,
            CancellationToken::default(),
            |_| panic!("stale scene reached the dispatch claim"),
        )?
        .await;
    if !matches!(rejected, Err(NativePlacementError::SceneMismatch)) {
        return Err(io::Error::other("native placement accepted the unpresented scene").into());
    }
    let current = frame.query_window_geometry(&receiver, &scene).await?;
    if current != second_geometry {
        return Err(
            io::Error::other("the observed native window moved after the refused request").into(),
        );
    }
    println!(
        "{backend} placement: two exact frame observations, content readback, stale scene refused"
    );
    Ok(())
}

fn verify_observations(
    first: NativePlacementReceipt,
    second: NativePlacementReceipt,
    before: NativeWindowGeometry,
    after: NativeWindowGeometry,
) -> io::Result<&'static str> {
    use NativePlacementReceipt::*;

    fn close(actual: [f64; 2], expected: [f64; 2], tolerance: f64) -> bool {
        actual
            .into_iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() <= tolerance)
    }

    for content in [
        first.figure_content_pixels(),
        second.figure_content_pixels(),
    ] {
        if !content.is_some_and(|rect| {
            rect.iter().all(|x| x.is_finite()) && rect[2] > 0.0 && rect[3] > 0.0
        }) {
            return Err(io::Error::other(
                "the native window returned no finite content rectangle",
            ));
        }
    }
    let same_extent =
        before.inner_size == after.inner_size && before.outer_size == after.outer_size;
    let observed = match (first, second) {
        (X11 { outer_rect: a, .. }, X11 { outer_rect: b, .. })
            if cfg!(target_os = "linux")
                && before.outer_position.map(i64::from) == [a[0], a[1]]
                && after.outer_position.map(i64::from) == [b[0], b[1]]
                && std::array::from_fn::<_, 4, _>(|i| b[i] - a[i]) == [50, -55, 50, -55] =>
        {
            "X11"
        }
        (Win32 { outer_rect: a, .. }, Win32 { outer_rect: b, .. })
            if cfg!(windows)
                && before.outer_position == [a[0], a[1]]
                && after.outer_position == [b[0], b[1]]
                && before.scale_factor == after.scale_factor
                && close(
                    [
                        f64::from(b[0]) - f64::from(a[0]),
                        f64::from(b[1]) - f64::from(a[1]),
                    ],
                    [50.0 * after.scale_factor, -55.0 * after.scale_factor],
                    1.0,
                ) =>
        {
            "Win32"
        }
        (
            AppKit {
                origin: a,
                size: a_size,
                ..
            },
            AppKit {
                origin: b,
                size: b_size,
                ..
            },
        ) if cfg!(target_os = "macos")
            && a_size == b_size
            && close([b[0] - a[0], b[1] - a[1]], [37.5, 41.25], 1.0) =>
        {
            use runmat_plot::gui::frame_command::NativeMonitorWorkArea::AppKit as WorkArea;
            let (Some(WorkArea(first)), Some(WorkArea(second))) =
                (before.monitor_work_area, after.monitor_work_area)
            else {
                return Err(io::Error::other(
                    "AppKit did not report the selected screen",
                ));
            };
            if first.display_id != second.display_id
                || !close(first.window_frame.origin, a, 0.5)
                || !close(second.window_frame.origin, b, 0.5)
                || first.window_frame.size != a_size
                || second.window_frame.size != b_size
            {
                return Err(io::Error::other(
                    "AppKit frame readback does not match placement",
                ));
            }
            "AppKit"
        }
        _ => {
            return Err(io::Error::other(
                "observed frame movement does not match the requested offsets",
            ))
        }
    };
    if !same_extent {
        return Err(io::Error::other(
            "position-only requests changed the window extent",
        ));
    }
    Ok(observed)
}
