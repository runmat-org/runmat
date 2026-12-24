//! A plane on a host's drawing surface.

use super::frame::View;
use super::gpu::PlanePainter;
use super::plane::Plane;
use crate::context::SharedWgpuContext;
use crate::web::{pick_alpha_mode, pick_surface_format, WebCanvas, WebRendererError};
use std::sync::Arc;

/// Draws a plane on one canvas or native layer with the graphics card.
pub struct PlaneSurface {
    canvas: WebCanvas,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    config: wgpu::SurfaceConfiguration,
    painter: PlanePainter,
}

impl PlaneSurface {
    /// Opens the canvas on the shared device, or on a device of its own when there is none. The
    /// error is why the host should paint on the processor instead.
    pub async fn open(
        canvas: WebCanvas,
        shared: Option<SharedWgpuContext>,
    ) -> Result<Self, WebRendererError> {
        let instance = match &shared {
            Some(shared) => shared.instance.clone(),
            None => Arc::new(crate::wgpu_compat::instance_new(wgpu::InstanceDescriptor {
                backends: crate::context::plot_render_backends(),
                ..Default::default()
            })),
        };
        let surface = canvas.surface(&instance)?;
        let (adapter, device, queue) = match shared {
            Some(shared) => {
                let (device, queue) = shared
                    .access
                    .with_shared(|e| (e.device().clone(), e.queue().clone()))?;
                (shared.adapter, device, queue)
            }
            None => {
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        compatible_surface: Some(&surface),
                        ..Default::default()
                    })
                    .await
                    .ok_or(WebRendererError::AdapterUnavailable)?;
                let descriptor = crate::wgpu_compat::device_descriptor(
                    Some("plane"),
                    wgpu::Features::empty(),
                    adapter.limits(),
                );
                let (device, queue) = adapter.request_device(&descriptor, None).await?;
                (Arc::new(adapter), device, queue)
            }
        };
        let capabilities = surface.get_capabilities(&adapter);
        let format = pick_surface_format(&capabilities.formats);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: 0,
            height: 0,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 1,
            alpha_mode: pick_alpha_mode(&capabilities),
            view_formats: Vec::new(),
        };
        Ok(Self {
            painter: PlanePainter::new(device.clone(), queue, format),
            canvas,
            surface,
            device,
            config,
        })
    }

    pub fn painter(&mut self) -> &mut PlanePainter {
        &mut self.painter
    }

    /// Draws the view. A new size takes effect in the same frame.
    pub fn draw(&mut self, plane: &Plane, view: &View) -> Result<(), WebRendererError> {
        let [width, height] = view.size.map(|v| v.max(1));
        if (self.config.width, self.config.height) != (width, height) {
            self.canvas.set_width(width);
            self.canvas.set_height(height);
            (self.config.width, self.config.height) = (width, height);
            self.surface.configure(&self.device, &self.config);
        }
        let shown = match self.surface.get_current_texture() {
            Ok(texture) => texture,
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(_) => {
                self.surface.configure(&self.device, &self.config);
                let again = self.surface.get_current_texture();
                again.map_err(|e| WebRendererError::Render(e.to_string()))?
            }
        };
        let target = shown.texture.create_view(&Default::default());
        self.painter
            .draw(plane, &plane.frame(view), &target, [width, height]);
        shown.present();
        Ok(())
    }
}
