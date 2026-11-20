use runmat_execution::CancellationToken;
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
        .map_err(|_| io::Error::other("X11 placement workload panicked"))?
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
                title: "RunMat X11 placement smoke".to_owned(),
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
            // Mapping by the WM can lag the first frame. This state means
            // no command was dispatched; never retry an uncertain move.
            Err(NativePlacementError::WindowState) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(16));
            }
            other => break other?,
        }
    };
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
    let (
        NativePlacementReceipt::X11 {
            outer_rect: [left, top, right, bottom],
            ..
        },
        NativePlacementReceipt::X11 {
            outer_rect: [new_left, new_top, new_right, new_bottom],
            content_pixels: Some(content),
        },
    ) = (first, second)
    else {
        return Err(
            io::Error::other("expected observed X11 outer bounds and content pixels").into(),
        );
    };
    if [
        new_left - left,
        new_top - top,
        new_right - right,
        new_bottom - bottom,
    ] != [50, -55, 50, -55]
        || content[2] <= 0.0
        || content[3] <= 0.0
    {
        return Err(io::Error::other("X11 offsets, extent, or content readback differ").into());
    }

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
        return Err(io::Error::other("X11 placement accepted the unpresented scene").into());
    }
    let current = frame.query_window_geometry(&receiver, &scene).await?;
    if current.outer_position.map(i64::from) != [new_left, new_top] {
        return Err(
            io::Error::other("the observed native window moved after the refused request").into(),
        );
    }
    println!("X11 placement: two exact frame observations, content readback, stale scene refused");
    Ok(())
}
