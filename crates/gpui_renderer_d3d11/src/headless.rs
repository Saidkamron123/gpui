use std::rc::Rc;

use anyhow::{Context, Result};
use gpui::{DevicePixels, PlatformAtlas, Scene, Size};

use crate::FontRenderingParams;
use crate::directx_devices::DirectXDevices;
use crate::directx_renderer::D3D11Renderer;

/// Headless frames start from opaque black, like the Metal and wgpu headless renderers.
const CLEAR_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Renders scenes into an offscreen Direct3D 11 texture, with the same pipelines
/// that draw GPUI windows on Windows.
pub struct D3D11HeadlessRenderer {
    renderer: D3D11Renderer,
    #[cfg(feature = "bench-support")]
    gpu_frame_profiler: profiler::GpuFrameProfiler,
}

impl D3D11HeadlessRenderer {
    /// Creates a renderer on the first adapter that supports GPUI's feature level.
    /// Machines without a GPU get the WARP software adapter.
    pub fn new() -> Result<Self> {
        let devices = DirectXDevices::new().context("Creating DirectX devices")?;
        let renderer = D3D11Renderer::new_offscreen(&devices, headless_font_rendering_params())
            .context("Creating headless DirectX renderer")?;
        Ok(Self {
            #[cfg(feature = "bench-support")]
            gpu_frame_profiler: profiler::GpuFrameProfiler::new(renderer.device_context().clone()),
            renderer,
        })
    }

    fn render(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        let max_dimension = self.renderer.sprite_atlas().max_texture_dimension();
        anyhow::ensure!(
            size.width.0 > 0
                && size.height.0 > 0
                && size.width <= max_dimension
                && size.height <= max_dimension,
            "invalid headless render target size: {size:?}"
        );
        self.renderer.try_resize(size)?;
        self.renderer.render(scene, CLEAR_COLOR)?;
        self.renderer.check_device()
    }

    #[cfg(test)]
    fn render_target(&self) -> Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D> {
        self.renderer.render_target()
    }
}

/// Fixed text rendering parameters, so output doesn't depend on the machine's
/// ClearType settings. These match the wgpu renderer's defaults.
fn headless_font_rendering_params() -> FontRenderingParams {
    FontRenderingParams {
        gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
        grayscale_enhanced_contrast: 1.0,
        subpixel_enhanced_contrast: 0.5,
        is_bgr: false,
    }
}

impl gpui::PlatformHeadlessRenderer for D3D11HeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<gpui::BgraImage> {
        self.render(scene, size)?;
        self.renderer
            .read_render_target(gpui::WindowBackgroundAppearance::Opaque)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        #[cfg(feature = "bench-support")]
        let frame = self.gpu_frame_profiler.begin_frame()?;
        self.render(scene, size)?;
        #[cfg(feature = "bench-support")]
        self.gpu_frame_profiler.end_frame(frame)?;
        // Submit the frame without waiting for it, like presenting a window would.
        self.renderer.flush();
        Ok(())
    }

    fn supports_backdrop_effects(&self) -> bool {
        self.renderer.supports_backdrop_effects()
    }

    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.renderer.sprite_atlas()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        let stats = self.gpu_frame_profiler.take_stats()?;
        self.renderer.check_device()?;
        Ok(stats)
    }
}

#[cfg(feature = "bench-support")]
mod profiler {
    use std::collections::VecDeque;
    use std::time::{Duration, Instant};

    use anyhow::{Context, Result};
    use windows::Win32::Foundation::S_OK;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_QUERY_DATA_PIPELINE_STATISTICS,
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT, D3D11_QUERY_DESC, D3D11_QUERY_PIPELINE_STATISTICS,
        D3D11_QUERY_TIMESTAMP, D3D11_QUERY_TIMESTAMP_DISJOINT, ID3D11Asynchronous,
        ID3D11DeviceContext, ID3D11Query,
    };
    use windows::core::Interface;

    /// How long `take_stats` waits for the GPU to finish the pending frames.
    const READ_TIMEOUT: Duration = Duration::from_secs(30);

    /// The queries recorded around one frame.
    pub(super) struct FrameQueries {
        /// Makes the timestamps comparable and reports their frequency.
        disjoint: ID3D11Query,
        start: ID3D11Query,
        end: ID3D11Query,
        statistics: ID3D11Query,
    }

    /// One frame's results.
    struct FrameStats {
        frame_time: Option<Duration>,
        vertex_shader_invocations: u64,
        fragment_shader_invocations: u64,
    }

    /// Measures frames submitted by `render_scene` with GPU queries: a start and
    /// end timestamp and the pipeline statistics of each frame.
    ///
    /// Rendering never waits on the GPU. Finished frames are read as later frames
    /// are submitted, and the rest are waited for when stats are taken.
    pub(super) struct GpuFrameProfiler {
        device_context: ID3D11DeviceContext,
        /// Frames whose queries haven't been read yet, in submission order.
        pending: VecDeque<FrameQueries>,
        /// Read queries, reused by later frames.
        free: Vec<FrameQueries>,
        stats: gpui::GpuStats,
    }

    impl GpuFrameProfiler {
        pub(super) fn new(device_context: ID3D11DeviceContext) -> Self {
            Self {
                device_context,
                pending: VecDeque::new(),
                free: Vec::new(),
                stats: gpui::GpuStats::default(),
            }
        }

        pub(super) fn begin_frame(&mut self) -> Result<FrameQueries> {
            let frame = match self.free.pop() {
                Some(frame) => frame,
                None => self.create_frame_queries()?,
            };
            // SAFETY: the queries were created on this context's device, and every
            // `Begin` is paired with an `End` in `end_frame`.
            unsafe {
                self.device_context.Begin(&frame.disjoint);
                self.device_context.End(&frame.start);
                self.device_context.Begin(&frame.statistics);
            }
            Ok(frame)
        }

        pub(super) fn end_frame(&mut self, frame: FrameQueries) -> Result<()> {
            // SAFETY: `begin_frame` began these queries on this context.
            unsafe {
                self.device_context.End(&frame.statistics);
                self.device_context.End(&frame.end);
                self.device_context.End(&frame.disjoint);
            }
            self.pending.push_back(frame);
            // Read what has finished so a long measurement doesn't keep every
            // frame's queries alive.
            while let Some(frame) = self.pending.front() {
                let Some(stats) = self.read_frame(frame, false)? else {
                    break;
                };
                self.record(stats);
            }
            Ok(())
        }

        pub(super) fn take_stats(&mut self) -> Result<gpui::GpuStats> {
            let deadline = Instant::now() + READ_TIMEOUT;
            while let Some(frame) = self.pending.front() {
                // The first wait flushes the context, so the GPU has every frame.
                let stats = loop {
                    if let Some(stats) = self.read_frame(frame, true)? {
                        break stats;
                    }
                    anyhow::ensure!(
                        Instant::now() < deadline,
                        "timed out waiting for GPU frame queries"
                    );
                    std::thread::yield_now();
                };
                self.record(stats);
            }
            Ok(std::mem::take(&mut self.stats))
        }

        fn create_frame_queries(&self) -> Result<FrameQueries> {
            // SAFETY: every device context belongs to a device.
            let device = unsafe { self.device_context.GetDevice() }?;
            let create = |query| -> Result<ID3D11Query> {
                let desc = D3D11_QUERY_DESC {
                    Query: query,
                    MiscFlags: 0,
                };
                let mut query = None;
                // SAFETY: `desc` is a valid query description, and `CreateQuery`
                // writes the new query to `query`.
                unsafe { device.CreateQuery(&desc, Some(&mut query))? };
                query.context("creating GPU frame query")
            };
            Ok(FrameQueries {
                disjoint: create(D3D11_QUERY_TIMESTAMP_DISJOINT)?,
                start: create(D3D11_QUERY_TIMESTAMP)?,
                end: create(D3D11_QUERY_TIMESTAMP)?,
                statistics: create(D3D11_QUERY_PIPELINE_STATISTICS)?,
            })
        }

        /// Adds the oldest pending frame's stats and recycles its queries.
        fn record(&mut self, stats: FrameStats) {
            if let Some(frame_time) = stats.frame_time {
                self.stats.frame_times.push(frame_time);
            }
            self.stats
                .vertex_shader_invocations
                .push(stats.vertex_shader_invocations);
            self.stats
                .fragment_shader_invocations
                .push(stats.fragment_shader_invocations);
            let frame = self.pending.pop_front().unwrap();
            self.free.push(frame);
        }

        /// Returns a frame's stats, or `None` if the GPU hasn't finished the frame
        /// yet. `flush` submits pending work to the GPU so that a frame being
        /// waited on can finish.
        fn read_frame(&self, frame: &FrameQueries, flush: bool) -> Result<Option<FrameStats>> {
            // The disjoint query ends last, so once it's ready the others are too.
            let Some(disjoint) =
                self.query_data::<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>(&frame.disjoint, flush)?
            else {
                return Ok(None);
            };
            let start = self.query_data::<u64>(&frame.start, flush)?;
            let end = self.query_data::<u64>(&frame.end, flush)?;
            let statistics =
                self.query_data::<D3D11_QUERY_DATA_PIPELINE_STATISTICS>(&frame.statistics, flush)?;
            let (Some(start), Some(end), Some(statistics)) = (start, end, statistics) else {
                return Ok(None);
            };

            // A disjoint frame's timestamps aren't comparable, for example because
            // the GPU clock changed, so only its invocation counts are kept.
            let frame_time = (!disjoint.Disjoint.as_bool()
                && disjoint.Frequency > 0
                && end >= start)
                .then(|| Duration::from_secs_f64((end - start) as f64 / disjoint.Frequency as f64));
            Ok(Some(FrameStats {
                frame_time,
                vertex_shader_invocations: statistics.VSInvocations,
                fragment_shader_invocations: statistics.PSInvocations,
            }))
        }

        /// Returns a query's result, or `None` while the GPU is still working on it.
        fn query_data<T: Default>(&self, query: &ID3D11Query, flush: bool) -> Result<Option<T>> {
            let mut data = T::default();
            let flags = if flush {
                0
            } else {
                D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32
            };
            let query: ID3D11Asynchronous = query.cast()?;
            // SAFETY: `data` is a `T`, the result type of this query, and lives
            // for the whole call. The wrapper in `windows` maps `S_FALSE` (not
            // ready yet) to `Ok`, so this calls through the vtable to see it.
            let result = unsafe {
                (Interface::vtable(&self.device_context).GetData)(
                    Interface::as_raw(&self.device_context),
                    query.as_raw(),
                    (&raw mut data).cast(),
                    std::mem::size_of::<T>() as u32,
                    flags,
                )
            };
            result.ok().context("reading GPU frame query")?;
            Ok((result == S_OK).then_some(data))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        AtlasKey, AtlasTile, Bounds, ContentMask, Corners, PlatformHeadlessRenderer, ScaledPixels,
    };
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    use windows::core::{GUID, IUnknown, Interface};

    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: gpui::Hsla) -> gpui::Quad {
        use gpui::{BorderStyle, Edges, Point, Quad};

        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            corner_curve: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    #[test]
    fn renderer_restores_rasterizer_after_another_renderer_drops() -> Result<()> {
        let devices = DirectXDevices::new()?;
        let mut renderer =
            D3D11Renderer::new_offscreen(&devices, headless_font_rendering_params())?;
        let mut other = D3D11Renderer::new_offscreen(&devices, headless_font_rendering_params())?;
        let scene = Scene::default();
        renderer.render(&scene, CLEAR_COLOR)?;
        // SAFETY: both renderers share this live immediate context on the test thread.
        let rasterizer = || unsafe { devices.device_context.RSGetState() };
        let expected = rasterizer().expect("first frame should bind a rasterizer");

        other.render(&scene, CLEAR_COLOR)?;
        drop(other);
        assert!(rasterizer().is_err(), "expected the default rasterizer");

        renderer.render(&scene, CLEAR_COLOR)?;
        assert_eq!(
            rasterizer().expect("next frame should rebind the rasterizer"),
            expected
        );
        Ok(())
    }

    #[test]
    fn dropping_a_renderer_destroys_its_target_view_without_another_frame() -> Result<()> {
        const MARKER: GUID = GUID::from_u128(0x6d0f4b0e_39d5_4a53_9d0c_0b7f0f6a3920);

        let devices = DirectXDevices::new()?;
        let mut renderer =
            D3D11Renderer::new_offscreen(&devices, headless_font_rendering_params())?;
        renderer.render(&Scene::default(), CLEAR_COLOR)?;

        // The view holds a reference to its private data until D3D11 destroys it.
        // SAFETY: the call has no preconditions.
        let marker: IUnknown = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }?.cast()?;
        let reference_count = || {
            let reference = std::mem::ManuallyDrop::new(marker.clone());
            // SAFETY: this releases the reference that `clone` just added.
            unsafe { (Interface::vtable(&*reference).Release)(Interface::as_raw(&*reference)) }
        };
        let unmarked = reference_count();
        // SAFETY: the slice provides one output slot and the view retains the marker.
        unsafe {
            let mut targets = [None];
            devices
                .device_context
                .OMGetRenderTargets(Some(&mut targets), None);
            let [target] = targets;
            let target = target.expect("render should bind a target view");
            target.SetPrivateDataInterface(&MARKER, &marker)?;
        }
        assert!(reference_count() > unmarked);

        drop(renderer);
        assert_eq!(reference_count(), unmarked);
        Ok(())
    }

    /// Rectangles skip the shader's work on corners and borders. An invisibly small corner
    /// radius makes the same rectangle take the long way. The two may round differently.
    #[test]
    fn gradients_look_the_same_with_and_without_the_shortcut_for_rectangles() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let bounds = gpui::Bounds {
            origin: gpui::point(3.0.into(), 5.0.into()),
            size: gpui::size(50.0.into(), 40.0.into()),
        };
        let mut render = |background: gpui::Background, corner_radius: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                order: 0,
                border_style: gpui::BorderStyle::Solid,
                corner_curve: gpui::CornerCurve::Circular,
                bounds,
                content_mask: gpui::ContentMask { bounds },
                background,
                border_color: gpui::Hsla::default(),
                corner_radii: gpui::Corners::all(corner_radius.into()),
                border_widths: gpui::Edges::default(),
            });
            scene.finish();
            renderer.render_scene_to_image(&scene, device_size(60, 50))
        };
        for angle in [0.0, 45.0, 90.0, 200.0, -30.0, 400.0] {
            for color_space in [gpui::ColorSpace::Srgb, gpui::ColorSpace::Oklab] {
                for (start, end) in [(0.0, 1.0), (0.2, 0.7), (0.5, 0.5)] {
                    let background = gpui::linear_gradient(
                        angle,
                        gpui::linear_color_stop(gpui::red(), start),
                        gpui::linear_color_stop(gpui::blue().opacity(0.6), end),
                    )
                    .color_space(color_space);
                    let rectangle = render(background, 0.0)?;
                    let long_way = render(background, 1e-6)?;
                    let mut channels = rectangle.as_bytes().iter().zip(long_way.as_bytes());
                    assert!(
                        channels.all(|(a, b)| a.abs_diff(*b) <= 1),
                        "{angle} degrees, {color_space:?}, stops at {start} and {end}"
                    );
                    assert!(rectangle != render(gpui::red().into(), 0.0)?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gradients_change_color_between_their_stops() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let mut red_at = |stops: (f32, f32), columns: [usize; 4]| -> Result<[u8; 4]> {
            let mut quad = solid_quad(0.0, 0.0, 100.0, 1.0, gpui::red());
            quad.background = gpui::linear_gradient(
                90.0,
                gpui::linear_color_stop(gpui::black(), stops.0),
                gpui::linear_color_stop(gpui::red(), stops.1),
            );
            let image =
                renderer.render_scene_to_image(&scene(&[quad.into()]), device_size(100, 1))?;
            Ok(columns.map(|column| image.pixels()[column][2]))
        };
        let [start, near_start, near_end, end] = red_at((0.2, 0.6), [19, 30, 50, 60])?;
        assert!(start <= 1 && end >= 252);
        // The centers of these pixels are 10.5 and 30.5 pixels into the 40 between the stops.
        assert!(near_start.abs_diff(67) <= 3 && near_end.abs_diff(194) <= 3);
        for stops in [(0.5, 0.5), (0.5, 0.3)] {
            let [first, before, after, last] = red_at(stops, [0, 49, 50, 99])?;
            assert!(first <= 1 && before <= 1, "{stops:?}");
            assert!(after >= 252 && last >= 252, "{stops:?}");
        }
        Ok(())
    }

    /// Quads without a border skip the work on borders. A border color that can't be seen,
    /// because the border has no width and the quad is of the same color, makes the same quad
    /// take the long way.
    #[test]
    fn borderless_quads_look_the_same_with_and_without_their_shortcut() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let color = gpui::red();
        let mut render = |quad: &gpui::Quad, border_color| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                border_color,
                ..*quad
            });
            scene.finish();
            renderer.render_scene_to_image(&scene, device_size(70, 60))
        };
        for (x, y, width, height) in [(3.0, 5.0, 50.0, 40.0), (3.3, 5.6, 40.5, 20.2)] {
            for corner_curve in [gpui::CornerCurve::Circular, gpui::CornerCurve::Continuous] {
                for radii in [
                    [6.0; 4],
                    [10.1; 4],
                    [0.0, 3.0, 8.0, 10.0],
                    [0.0, 0.0, 9.0, 0.0],
                ] {
                    let [top_left, top_right, bottom_right, bottom_left] =
                        radii.map(ScaledPixels::from);
                    let quad = gpui::Quad {
                        corner_curve,
                        corner_radii: Corners {
                            top_left,
                            top_right,
                            bottom_right,
                            bottom_left,
                        },
                        ..solid_quad(x, y, width, height, color)
                    };
                    assert!(
                        render(&quad, gpui::Hsla::default())? == render(&quad, color)?,
                        "{corner_curve:?} corners of {radii:?} at {x}, {y}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = renderer.render_target();
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(renderer.render_target(), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(renderer.render_target(), first);
        Ok(())
    }

    #[test]
    fn targets_larger_than_a_texture_are_clamped() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(20_000, 16))?;
        renderer.render(&Scene::default(), CLEAR_COLOR)?;
        let image = renderer.read_render_target(gpui::WindowBackgroundAppearance::Opaque)?;
        assert_eq!(image.size(), device_size(16_384, 16));
        Ok(())
    }

    fn scaled_bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: gpui::point(x.into(), y.into()),
            size: gpui::size(width.into(), height.into()),
        }
    }

    fn scene(primitives: &[gpui::Primitive]) -> Scene {
        let mut scene = Scene::default();
        for primitive in primitives {
            scene.insert_primitive(primitive.clone());
        }
        scene.finish();
        scene
    }

    #[test]
    fn opaque_pass_covers_only_the_solid_interior_of_shaped_quads() -> Result<()> {
        use gpui::{BorderStyle, CornerCurve, Edges, WindowBackgroundAppearance};

        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(128, 128))?;
        for curve in [CornerCurve::Circular, CornerCurve::Continuous] {
            for (width, height) in [(118.5, 50.0), (50.0, 118.5)] {
                let mut card = solid_quad(3.25, 4.5, width, height, gpui::red());
                card.corner_curve = curve;
                card.corner_radii = Corners {
                    top_left: 18.0.into(),
                    top_right: 7.5.into(),
                    bottom_right: 12.0.into(),
                    bottom_left: 0.0.into(),
                };
                card.border_style = BorderStyle::Dashed;
                card.border_color = gpui::green();
                card.border_widths = Edges {
                    top: 1.5.into(),
                    right: 3.25.into(),
                    bottom: 0.0.into(),
                    left: 2.0.into(),
                };
                card.content_mask.bounds = scaled_bounds(6.75, 7.25, 103.0, 105.0);
                let mut behind = solid_quad(0.0, 0.0, 128.0, 128.0, gpui::blue());
                behind.background = gpui::checkerboard(gpui::blue(), 5.0);
                let above = solid_quad(21.0, 28.0, 64.0, 46.0, gpui::green().opacity(0.5));
                let scene = scene(&[behind.into(), card.into(), above.into()]);
                let (opaque, expected) = renderer.isolated_quad_passes(&scene)?;
                let center = (4 + height as usize / 2) * 128 + 3 + width as usize / 2;
                assert_eq!(opaque.pixels()[center], [0, 0, 255, 255]);
                assert_eq!(opaque.pixels()[0], [0; 4]);
                renderer.render(&scene, [0.0; 4])?;
                let actual = renderer.read_render_target(WindowBackgroundAppearance::Opaque)?;
                assert!(actual == expected, "{curve:?} {width}x{height}");
            }
        }
        Ok(())
    }

    #[test]
    fn clearing_solid_quads_matches_drawing_them() -> Result<()> {
        use gpui::{CornerCurve, Edges};

        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        if !renderer.supports_sparse_damage() {
            return Ok(());
        }
        renderer.try_resize(device_size(400, 300))?;
        let fractions = [0.0, 0.25, 0.495, 0.5, 0.505, 0.52, 0.75, 0.999];
        for (index, fraction) in fractions.into_iter().enumerate() {
            let quads = (0..160).map(|i| {
                let step = |multiplier: usize, count: usize| ((i * multiplier) % count) as f32;
                let mut quad = solid_quad(
                    step(37, 380) - 10.0 + fraction,
                    step(53, 280) - 10.0 + fractions[(i + index) % fractions.len()],
                    step(29, 90) + 1.0 + fractions[(i / 3) % fractions.len()],
                    step(31, 80) + 1.0,
                    gpui::hsla(step(17, 100) / 99.0, 0.7, step(13, 100) / 99.0, 1.0),
                );
                match i % 5 {
                    0 => quad.background = gpui::red().opacity(0.5).into(),
                    1 => quad.corner_radii = Corners::all(9.5.into()),
                    2 => {
                        quad.corner_radii.top_left = 14.0.into();
                        quad.corner_curve = CornerCurve::Continuous;
                        quad.border_widths = Edges::all(1.5.into());
                        quad.border_color = gpui::blue();
                    }
                    3 => quad.content_mask.bounds = scaled_bounds(50.3, 40.0, 250.0, 199.6),
                    _ => {}
                }
                quad.into()
            });
            let (cleared, drawn) =
                renderer.cleared_and_drawn_quads(&scene(&quads.collect::<Vec<_>>()))?;
            assert!(cleared.pixels().iter().any(|pixel| pixel[3] == 255));
            assert!(cleared == drawn, "{fraction}");
        }
        Ok(())
    }

    fn assert_nearly_equal(actual: &gpui::BgraImage, expected: &gpui::BgraImage, case: &str) {
        for (index, (a, b)) in actual.pixels().iter().zip(expected.pixels()).enumerate() {
            assert!(
                a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= 2),
                "{case}: {a:?} instead of {b:?} at pixel {index}"
            );
        }
    }

    /// Without the opaque pass, dithering leaves an opaque gradient at least 99.4% opaque,
    /// so what's behind it can change a color by up to two steps.
    #[test]
    fn opaque_pass_draws_gradients_like_the_quad_pass() -> Result<()> {
        use gpui::{ColorSpace, WindowBackgroundAppearance, linear_color_stop, linear_gradient};

        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(128, 128))?;
        let mut behind = solid_quad(0.0, 0.0, 128.0, 128.0, gpui::blue());
        behind.background = gpui::checkerboard(gpui::white(), 5.0);
        let above = solid_quad(21.0, 28.0, 64.0, 46.0, gpui::green().opacity(0.5));
        for (start_alpha, is_opaque) in [(1.0, true), (0.9, false)] {
            for color_space in [ColorSpace::Srgb, ColorSpace::Oklab] {
                for angle in [0.0, 60.0, 200.0] {
                    // The last one is invisibly small, to draw a rectangle in both passes.
                    for (origin, radius) in [(3.0, 12.0), (3.25, 0.0), (3.0, 1e-6)] {
                        let mut card = solid_quad(origin, origin, 90.0, 60.0, gpui::red());
                        card.corner_radii = Corners::all(radius.into());
                        card.background = linear_gradient(
                            angle,
                            linear_color_stop(gpui::red().opacity(start_alpha), 0.2),
                            linear_color_stop(gpui::green(), 0.9),
                        )
                        .color_space(color_space);
                        let case = format!(
                            "alpha {start_alpha}, {color_space:?}, {angle} degrees, \
                             at {origin}, radius {radius}"
                        );
                        let quads = scene(&[behind.into(), card.into(), above.into()]);
                        let (opaque, expected) = renderer.isolated_quad_passes(&quads)?;
                        assert_eq!(
                            opaque.pixels()[34 * 128 + 48][3] == 255,
                            is_opaque,
                            "{case}"
                        );
                        assert_eq!(opaque.pixels()[0], [0; 4], "{case}");
                        renderer.render(&quads, [0.0; 4])?;
                        let actual =
                            renderer.read_render_target(WindowBackgroundAppearance::Opaque)?;
                        assert_nearly_equal(&actual, &expected, &case);

                        if radius == 1e-6 {
                            card.corner_radii = Corners::default();
                            let quads = scene(&[behind.into(), card.into(), above.into()]);
                            renderer.render(&quads, [0.0; 4])?;
                            let rectangle =
                                renderer.read_render_target(WindowBackgroundAppearance::Opaque)?;
                            assert_nearly_equal(&rectangle, &expected, &case);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn insert_image(renderer: &D3D11Renderer, key: &AtlasKey, bgra: [u8; 4]) -> Result<AtlasTile> {
        let bytes = bgra.repeat(16 * 16);
        renderer
            .sprite_atlas()
            .get_or_insert_with(key.clone(), &mut || {
                Ok(Some((device_size(16, 16), bytes.as_slice().into())))
            })?
            .context("the atlas has no room for the image")
    }

    fn image_key(id: usize) -> AtlasKey {
        AtlasKey::Image(gpui::RenderImageParams {
            image_id: gpui::ImageId(id),
            frame_index: 0,
        })
    }

    #[test]
    fn growing_the_glyph_atlas_preserves_recorded_sprites() -> Result<()> {
        use gpui::{FontId, GlyphId, PolychromeSprite, RenderGlyphParams};

        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(96, 16))?;
        let atlas = renderer.sprite_atlas();
        let mut sprites = Vec::new();
        let mut expected = [[0, 0, 0, 255]; 96 * 16];
        let mut keys = Vec::new();
        // Straddle row 128 on the fourth upload, then spill onto a second page.
        let sizes = [
            (256, 32),
            (256, 32),
            (512, 64),
            (512, 128),
            (512, 256),
            (512, 512),
        ];
        for (i, (width, height)) in sizes.into_iter().enumerate() {
            let key = AtlasKey::Glyph(RenderGlyphParams {
                font_id: FontId(0),
                glyph_id: GlyphId(i as u32),
                font_size: gpui::px(16.),
                subpixel_variant: Default::default(),
                scale_factor: 1.,
                is_emoji: true,
                subpixel_rendering: false,
                dilation: 0,
            });
            let color = |x, y| [40 * i as u8, 10 * x as u8, 10 * y as u8, 255];
            let mut bytes = Vec::new();
            for y in 0..height {
                for x in 0..width {
                    bytes.extend(color(16 * x / width, 16 * y / height));
                }
            }
            let dimensions = device_size(width, height);
            let tile = atlas
                .get_or_insert_with(key.clone(), &mut || {
                    Ok(Some((dimensions, bytes.as_slice().into())))
                })?
                .context("missing emoji")?;
            keys.push(key);
            let bounds = scaled_bounds(i as f32 * 16., 0., 16., 16.);
            sprites.push(
                PolychromeSprite {
                    order: 0,
                    corner_curve: Default::default(),
                    pad: 0,
                    tile,
                    grayscale: false.into(),
                    opacity: 1.,
                    bounds,
                    content_mask: ContentMask { bounds },
                    corner_radii: Corners::default(),
                }
                .into(),
            );
            let scene = scene(&sprites);
            assert_eq!(scene.batches().count(), if i < 5 { 1 } else { 2 });
            assert_eq!(scene.polychrome_sprites.len(), i + 1);
            let first = scene.polychrome_sprites[0].tile.texture_id;
            let rows = if i < 3 { 128 } else { 512 };
            assert_eq!(atlas.texture_bytes(first), 512 * rows * 4);
            if i == 5 {
                assert_ne!(tile.texture_id, first);
                assert_eq!(atlas.texture_bytes(tile.texture_id), 1024 * 1024 * 4);
            } else {
                assert_eq!(tile.texture_id, first);
            }
            for y in 0..16 {
                for x in 0..16 {
                    expected[y * 96 + i * 16 + x] = color(x as i32, y as i32);
                }
            }
            let (partial, image) = partial_and_full(&mut renderer, &scene)?;
            assert!(partial == image);
            assert!(image.pixels() == expected, "wrong pixels after glyph {i}");
        }
        let first = scene(&sprites).polychrome_sprites[0].tile;
        let cached = atlas.get_or_insert_with(keys[0].clone(), &mut || panic!("rebuilt glyph"))?;
        assert_eq!(cached, Some(first));
        for key in keys {
            atlas.remove(&key);
        }
        assert_eq!(atlas.texture_bytes(first.texture_id), 0);
        Ok(())
    }

    /// Redraws what changed, and returns the result next to a frame drawn from scratch.
    fn partial_and_full(
        renderer: &mut D3D11Renderer,
        scene: &Scene,
    ) -> Result<(gpui::BgraImage, gpui::BgraImage)> {
        let opaque = gpui::WindowBackgroundAppearance::Opaque;
        renderer.render_changes(scene, CLEAR_COLOR, 1)?;
        let partial = renderer.read_render_target(opaque)?;
        renderer.render_region(scene, CLEAR_COLOR, None)?;
        Ok((partial, renderer.read_render_target(opaque)?))
    }

    #[test]
    fn distant_changes_leave_the_gap_untouched() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(640, 480))?;
        let make_scene = |offset: f32, middle| {
            scene(&[
                solid_quad(0.0, 0.0, 640.0, 480.0, gpui::black()).into(),
                solid_quad(8.0 + offset, 8.0, 24.0, 24.0, gpui::red().opacity(0.6)).into(),
                solid_quad(16.0, 12.0, 22.0, 22.0, gpui::blue().opacity(0.5)).into(),
                solid_quad(580.0 - offset, 440.0, 24.0, 24.0, gpui::blue()).into(),
                solid_quad(120.0, 180.0, 400.0, 120.0, middle).into(),
            ])
        };
        renderer.render_changes(&make_scene(0.0, gpui::green()), CLEAR_COLOR, 1)?;
        // Mark the gap without advancing the history. Painting it again would erase the mark.
        renderer.render_region(&make_scene(0.0, gpui::red()), CLEAR_COLOR, None)?;
        renderer.render_changes(&make_scene(12.5, gpui::green()), CLEAR_COLOR, 1)?;
        let partial = renderer.read_render_target(gpui::WindowBackgroundAppearance::Opaque)?;
        // Without depth-only ClearView the bounding scissor repaints the middle too.
        let middle = if renderer.supports_sparse_damage() {
            gpui::red()
        } else {
            gpui::green()
        };
        renderer.render_region(&make_scene(12.5, middle), CLEAR_COLOR, None)?;
        let expected = renderer.read_render_target(gpui::WindowBackgroundAppearance::Opaque)?;
        assert!(
            partial == expected,
            "unexpected pixels after redrawing two distant corners"
        );
        Ok(())
    }

    #[test]
    fn quads_keep_their_order_in_both_depth_formats() -> Result<()> {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D32_FLOAT,
        };
        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(16, 16))?;
        let stack = |count: usize| {
            let colors = [gpui::red(), gpui::blue(), gpui::green()];
            let quads = (0..count).map(|index| {
                let color = colors[(index + 3 - count % 3) % 3];
                solid_quad(0.0, 0.0, 16.0, 16.0, color).into()
            });
            scene(&quads.collect::<Vec<_>>())
        };
        let mut images = Vec::new();
        for (count, depth_format) in [
            (3, DXGI_FORMAT_D16_UNORM),
            (32_767, DXGI_FORMAT_D16_UNORM),
            (32_768, DXGI_FORMAT_D32_FLOAT),
            (3, DXGI_FORMAT_D16_UNORM),
        ] {
            let scene = stack(count);
            assert_eq!(scene.quads.len(), count);
            renderer.render(&scene, CLEAR_COLOR)?;
            assert_eq!(renderer.depth_format(), Some(depth_format), "{count} quads");
            images.push(renderer.read_render_target(gpui::WindowBackgroundAppearance::Opaque)?);
        }
        let top = scene(&[solid_quad(0.0, 0.0, 16.0, 16.0, gpui::green()).into()]);
        renderer.render(&top, CLEAR_COLOR)?;
        let expected = renderer.read_render_target(gpui::WindowBackgroundAppearance::Opaque)?;
        for image in images {
            assert!(image == expected, "a covered quad is visible");
        }
        Ok(())
    }

    #[test]
    fn redrawing_changes_matches_redrawing_everything() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(128, 128))?;
        let tile = insert_image(&renderer, &image_key(1), [40, 90, 200, 255])?;
        for (name, mut scenes) in [
            ("plain", gpui::ChangingScene::new(0x5eed, tile)),
            (
                "with effects",
                gpui::ChangingScene::new(0x5eed, tile).with_effects(),
            ),
        ] {
            for frame in 0..200 {
                let (partial, full) = partial_and_full(&mut renderer, &scenes.next_frame())?;
                assert!(partial == full, "frame {frame} {name} differs");
            }
        }
        Ok(())
    }

    #[test]
    fn sprites_are_redrawn_when_their_atlas_tile_is_replaced() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(64, 64))?;
        let (kept, replaced) = (image_key(1), image_key(2));
        insert_image(&renderer, &kept, [0, 0, 0, 255])?;
        let sprite = |tile, offset| {
            let bounds = scaled_bounds(offset, offset, 16.0, 16.0);
            gpui::Primitive::from(gpui::PolychromeSprite {
                order: 0,
                corner_curve: Default::default(),
                pad: 0,
                tile,
                grayscale: false.into(),
                opacity: 1.0,
                bounds,
                content_mask: ContentMask { bounds },
                corner_radii: Corners::default(),
            })
        };

        let red = insert_image(&renderer, &replaced, [0, 0, 255, 255])?;
        let sprites = scene(&[sprite(red, 4.0), sprite(red, 44.0)]);
        let (before, _) = partial_and_full(&mut renderer, &sprites)?;
        renderer.sprite_atlas().remove(&replaced);
        let blue = insert_image(&renderer, &replaced, [255, 0, 0, 255])?;
        assert_eq!(red.bounds, blue.bounds, "the atlas should reuse the tile");
        let (partial, full) = partial_and_full(&mut renderer, &sprites)?;
        assert!(partial == full);
        assert!(partial != before);
        Ok(())
    }

    #[cfg(feature = "bench-support")]
    #[test]
    fn headless_renderer_measures_each_rendered_frame_on_the_gpu() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;

        let mut quad_scene = Scene::default();
        quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        quad_scene.finish();

        let mut two_quad_scene = Scene::default();
        two_quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        two_quad_scene.insert_primitive(solid_quad(0.0, 0.0, 16.0, 16.0, gpui::blue()));
        two_quad_scene.finish();

        let frame_count = 9;
        for frame in 0..frame_count {
            let scene = if frame % 2 == 0 {
                &quad_scene
            } else {
                &two_quad_scene
            };
            renderer.render_scene(scene, device_size(32, 32))?;
        }
        // Readback frames aren't measured.
        renderer.render_scene_to_image(&quad_scene, device_size(32, 32))?;

        let stats = renderer.take_gpu_stats()?;
        // Frames whose timestamps were disjoint have no time.
        assert!(stats.frame_times.len() <= frame_count);
        assert_eq!(stats.vertex_shader_invocations.len(), frame_count);
        assert_eq!(stats.fragment_shader_invocations.len(), frame_count);
        // Invocations are deterministic, and drawing another quad runs more shaders.
        for (frame, invocations) in stats.vertex_shader_invocations.iter().enumerate() {
            assert_eq!(invocations, &stats.vertex_shader_invocations[frame % 2]);
        }
        if let [quad_frame, two_quad_frame, ..] = stats.vertex_shader_invocations.as_slice() {
            assert!(two_quad_frame > quad_frame && *quad_frame > 0);
        }

        let stats = renderer.take_gpu_stats()?;
        assert!(stats.frame_times.is_empty());
        assert!(stats.vertex_shader_invocations.is_empty());
        Ok(())
    }
}
