use std::{
    ops::Range,
    rc::Rc,
    slice,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context, Result};
use gpui::{
    AtlasTextureId, CornerCurve, Corners, Damage, DamageRegion, DevicePixels, Edges, FrameDamage,
    FrameTarget, GpuSpecs, Hsla, MAX_DAMAGE_REGIONS, MonochromeSprite, PaintCustom, PaintSurface,
    PaintedFrame, PaintedPath, PathCurve, PathPaint, PathTile, PlacedEffect, PlatformAtlas,
    PolychromeSprite, PrimitiveBatch, Quad, Rgba, Scene, Shadow, Size, SubpixelSprite, Underline,
    WindowBackgroundAppearance, quad_depth, quad_depth_scale,
};
use gpui_util::ResultExt;
#[cfg(any(test, feature = "headless-renderer"))]
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_USAGE_STAGING,
};
#[cfg(debug_assertions)]
use windows::Win32::Graphics::Direct3D11::{D3D11_RLDO_DETAIL, ID3D11Debug};
use windows::{
    Win32::{
        Foundation::{HWND, RECT, S_OK},
        Graphics::{
            Direct3D::{D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP},
            Direct3D11::{
                D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_RENDER_TARGET,
                D3D11_BIND_SHADER_RESOURCE, D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA,
                D3D11_BLEND_INV_SRC1_COLOR, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
                D3D11_BLEND_SRC_ALPHA, D3D11_BLEND_SRC1_COLOR, D3D11_BLEND_ZERO, D3D11_BUFFER_DESC,
                D3D11_CLEAR_DEPTH, D3D11_COLOR_WRITE_ENABLE_ALL, D3D11_COLOR_WRITE_ENABLE_ALPHA,
                D3D11_COMPARISON_ALWAYS, D3D11_COMPARISON_GREATER, D3D11_CPU_ACCESS_WRITE,
                D3D11_CULL_NONE, D3D11_DEFAULT_STENCIL_READ_MASK, D3D11_DEFAULT_STENCIL_WRITE_MASK,
                D3D11_DEPTH_STENCIL_DESC, D3D11_DEPTH_STENCILOP_DESC, D3D11_DEPTH_WRITE_MASK,
                D3D11_DEPTH_WRITE_MASK_ALL, D3D11_DEPTH_WRITE_MASK_ZERO,
                D3D11_FEATURE_D3D11_OPTIONS1, D3D11_FEATURE_DATA_D3D11_OPTIONS1, D3D11_FILL_SOLID,
                D3D11_FILTER_MIN_MAG_MIP_LINEAR, D3D11_FLOAT32_MAX, D3D11_MAP_WRITE_DISCARD,
                D3D11_RASTERIZER_DESC, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, D3D11_SAMPLER_DESC,
                D3D11_STENCIL_OP_KEEP, D3D11_TEXTURE_ADDRESS_CLAMP, D3D11_TEXTURE2D_DESC,
                D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC, D3D11_VIEWPORT, ID3D11BlendState,
                ID3D11Buffer, ID3D11DepthStencilState, ID3D11DepthStencilView, ID3D11Device,
                ID3D11DeviceContext, ID3D11DeviceContext1, ID3D11PixelShader,
                ID3D11RasterizerState, ID3D11RenderTargetView, ID3D11SamplerState,
                ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11VertexShader,
                ID3DUserDefinedAnnotation,
            },
            DirectComposition::{
                DCompositionCreateDevice, IDCompositionDevice, IDCompositionTarget,
                IDCompositionVisual,
            },
            Dxgi::{
                Common::{
                    DXGI_ALPHA_MODE_IGNORE, DXGI_ALPHA_MODE_PREMULTIPLIED, DXGI_FORMAT,
                    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D32_FLOAT,
                    DXGI_SAMPLE_DESC,
                },
                DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_PRESENT, DXGI_SCALING_NONE, DXGI_SCALING_STRETCH,
                DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
                DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIAdapter1, IDXGIDevice, IDXGIFactory6,
                IDXGISwapChain1,
            },
        },
    },
    core::{HSTRING, Interface},
};

use crate::FontRenderingParams;
use crate::directx_atlas::DirectXAtlas;
use crate::directx_devices::{
    DirectXDevices, max_texture_dimension, try_to_recover_from_device_lost,
};
use crate::directx_effects::{DirectXEffects, EffectContext, EffectFrame, supports_effects};
use crate::directx_renderer::shader_resources::{ShaderModule, ShaderStage, shader_bytes};

const RENDER_TARGET_FORMAT: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;
const INSTANCE_BUFFER_SHRINK_DIVISOR: usize = 4;
const INSTANCE_BUFFER_SHRINK_FRAMES: u32 = 64;
const MIN_DEPTH16_QUAD_DEPTH_STEP: f32 = 1.0 / 32_768.0;

fn scene_depth_format(depth_scale: f32) -> DXGI_FORMAT {
    // A unorm16 depth step is 1/65,535, so single-step power-of-two depths can
    // quantize together. Keep adjacent quads at least two steps apart.
    if depth_scale >= MIN_DEPTH16_QUAD_DEPTH_STEP {
        DXGI_FORMAT_D16_UNORM
    } else {
        DXGI_FORMAT_D32_FLOAT
    }
}

/// Where a renderer's frames go.
#[derive(Clone, Copy)]
enum RenderTargetKind {
    /// A swap chain presented to a window, through DirectComposition unless
    /// `disable_direct_composition` is set.
    Window {
        hwnd: HWND,
        disable_direct_composition: bool,
    },
    /// A texture that is read back or discarded, never presented.
    #[cfg(any(test, feature = "headless-renderer"))]
    Offscreen,
}

impl RenderTargetKind {
    fn uses_direct_composition(&self) -> bool {
        matches!(
            self,
            RenderTargetKind::Window {
                disable_direct_composition: false,
                ..
            }
        )
    }
}

/// Renders GPUI scenes into a window using Direct3D 11.
pub struct D3D11Renderer {
    target: RenderTargetKind,
    atlas: Rc<DirectXAtlas>,
    resources: Option<DirectXResources>,
    globals: DirectXGlobalElements,
    pipelines: DirectXRenderPipelines,
    effects: DirectXEffects,
    direct_composition: Option<DirectComposition>,
    font_rendering_params: FontRenderingParams,
    invalidate_devices: Arc<AtomicBool>,

    width: u32,
    height: u32,

    /// Whether we want to skip drwaing due to device lost events.
    ///
    /// In that case we want to discard the first frame that we draw as we got reset in the middle of a frame
    /// meaning we lost all the allocated gpu textures and scene resources.
    skip_draws: bool,

    damage: FrameDamage,

    /// What the swap chain last presented, unless the next frame has to be presented anyway.
    presented: Option<(WindowBackgroundAppearance, PaintedFrame)>,

    /// Declared last because dropping it flushes the context, which has to happen
    /// after the fields above release their resources.
    devices: Option<DirectXRendererDevices>,
}

/// Direct3D objects
pub(crate) struct DirectXRendererDevices {
    pub(crate) adapter: IDXGIAdapter1,
    pub(crate) dxgi_factory: IDXGIFactory6,
    pub(crate) device: ID3D11Device,
    pub(crate) device_context: ID3D11DeviceContext,
    device_context1: Option<ID3D11DeviceContext1>,
    dxgi_device: Option<IDXGIDevice>,
    annotation: Option<ID3DUserDefinedAnnotation>,
    /// Whether the processor draws the frames, as on machines without a GPU.
    is_software: bool,
    clear_depth_rects: bool,
    supports_effects: bool,
}

struct DirectXResources {
    // Direct3D rendering objects
    /// `None` for offscreen renderers, which draw into a plain texture.
    swap_chain: Option<IDXGISwapChain1>,
    render_target: Option<ID3D11Texture2D>,
    render_target_view: Option<ID3D11RenderTargetView>,
    depth_stencil_texture: ID3D11Texture2D,
    depth_stencil_view: Option<ID3D11DepthStencilView>,
    depth_format: DXGI_FORMAT,

    // Cached viewport
    viewport: D3D11_VIEWPORT,
}

struct DirectXRenderPipelines {
    shadow_pipeline: PipelineState<Shadow>,
    quad_pipeline: PipelineState<Quad>,
    opaque_quad_pipeline: OpaqueQuadPipeline,
    path_tile_pipeline: PipelineState<PathTile>,
    path_curves: StructuredBuffer<PathCurve>,
    path_paints: StructuredBuffer<PathPaint>,
    underline_pipeline: PipelineState<Underline>,
    mono_sprites: PipelineState<MonochromeSprite>,
    subpixel_sprites: PipelineState<SubpixelSprite>,
    poly_sprites: PipelineState<PolychromeSprite>,
}

struct DirectXGlobalElements {
    rasterizer: ID3D11RasterizerState,
    global_params_buffer: Option<ID3D11Buffer>,
    batch_params_buffer: Option<ID3D11Buffer>,
    sampler: Option<ID3D11SamplerState>,
}

struct Annotation<'a>(&'a ID3DUserDefinedAnnotation);

impl<'a> Annotation<'a> {
    fn new(annotation: &'a ID3DUserDefinedAnnotation, label: HSTRING) -> Self {
        unsafe { annotation.BeginEvent(&label) };
        Self(annotation)
    }
}

impl Drop for Annotation<'_> {
    fn drop(&mut self) {
        unsafe { self.0.EndEvent() };
    }
}

struct DirectComposition {
    comp_device: IDCompositionDevice,
    comp_target: IDCompositionTarget,
    comp_visual: IDCompositionVisual,
}

impl DirectXRendererDevices {
    pub(crate) fn new(
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
    ) -> Result<Self> {
        let DirectXDevices {
            adapter,
            dxgi_factory,
            device,
            device_context,
        } = directx_devices;
        let dxgi_device = if disable_direct_composition {
            None
        } else {
            Some(device.cast().context("Creating DXGI device")?)
        };
        let annotation = device_context.cast().ok();
        let device_context1 = device_context.cast().ok();
        // SAFETY: the adapter is a live COM object.
        let is_software = unsafe { adapter.GetDesc1() }
            .is_ok_and(|desc| desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        let clear_depth_rects = device_context1.is_some()
            && (is_software || cfg!(test))
            && supports_depth_clear_view(device);

        Ok(Self {
            adapter: adapter.clone(),
            dxgi_factory: dxgi_factory.clone(),
            device: device.clone(),
            device_context: device_context.clone(),
            device_context1,
            dxgi_device,
            annotation,
            is_software,
            clear_depth_rects,
            supports_effects: supports_effects(device),
        })
    }

    /// How many buffers a window's swap chain has. Without a GPU the processor finishes a
    /// frame before presenting it, so a third buffer would only take memory.
    fn buffer_count(&self) -> usize {
        if self.is_software { 2 } else { 3 }
    }
}

fn supports_depth_clear_view(device: &ID3D11Device) -> bool {
    let mut options = D3D11_FEATURE_DATA_D3D11_OPTIONS1::default();
    // SAFETY: the feature selects OPTIONS1, and the matching output buffer lives through the call.
    let result = unsafe {
        device.CheckFeatureSupport(
            D3D11_FEATURE_D3D11_OPTIONS1,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    result.is_ok() && options.ClearViewAlsoSupportsDepthOnlyFormats.as_bool()
}

/// A smaller interior isn't worth clearing. The quad pass draws it with the edges.
const MIN_CLEARED_INTERIOR: i64 = 1024;

/// The part of a quad that's one opaque color.
enum SolidFill {
    None,
    /// An edge is too close to the center of a pixel to tell which side it's on.
    Uncertain,
    Pixels(DamageRegion, Hsla),
}

fn solid_fill(quad: &Quad) -> SolidFill {
    let Some(color) = quad.background.as_solid().filter(|color| color.a >= 1.0) else {
        return SolidFill::None;
    };
    let clip = quad.bounds.intersect(&quad.content_mask.bounds);
    let edges = [clip.left(), clip.top(), clip.right(), clip.bottom()].map(|edge| edge.as_f32());
    let is_shaped =
        quad.corner_radii != Corners::default() || quad.border_widths != Edges::default();
    let [left, top, right, bottom] = if is_shaped {
        // The same interior as in `opaque_quad_position`, without the pixels on its edges.
        let radii = &quad.corner_radii;
        let radius = radii
            .top_left
            .max(radii.top_right)
            .max(radii.bottom_left)
            .max(radii.bottom_right)
            .as_f32();
        let reach = match quad.corner_curve {
            CornerCurve::Circular => radius,
            CornerCurve::Continuous => radius * 1.53,
        };
        let borders = &quad.border_widths;
        let mut inset_x = borders.left.max(borders.right).as_f32();
        let mut inset_y = borders.top.max(borders.bottom).as_f32();
        if quad.bounds.size.width >= quad.bounds.size.height {
            inset_x = inset_x.max(reach);
        } else {
            inset_y = inset_y.max(reach);
        }
        [
            edges[0]
                .max(quad.bounds.left().as_f32() + inset_x + 1.0)
                .ceil(),
            edges[1]
                .max(quad.bounds.top().as_f32() + inset_y + 1.0)
                .ceil(),
            edges[2]
                .min(quad.bounds.right().as_f32() - inset_x - 1.0)
                .floor(),
            edges[3]
                .min(quad.bounds.bottom().as_f32() - inset_y - 1.0)
                .floor(),
        ]
    } else {
        // Drawing a rectangle fills the pixels whose center is inside.
        let is_uncertain = |edge: &f32| (edge - edge.floor() - 0.5).abs() < 0.01;
        if edges.iter().any(is_uncertain) {
            return SolidFill::Uncertain;
        }
        edges.map(f32::round)
    };
    let region = DamageRegion {
        left: left as i32,
        top: top as i32,
        right: right as i32,
        bottom: bottom as i32,
    };
    if region.is_empty() || (is_shaped && region.area() < MIN_CLEARED_INTERIOR) {
        return SolidFill::None;
    }
    SolidFill::Pixels(region, color)
}

fn rect(region: DamageRegion) -> RECT {
    RECT {
        left: region.left,
        top: region.top,
        right: region.right,
        bottom: region.bottom,
    }
}

impl Drop for DirectXRendererDevices {
    /// Lets D3D11 destroy the renderer's resources. The context keeps whatever it
    /// has bound alive, and only destroys released objects at the next flush or
    /// present, which may never come if no other window draws.
    fn drop(&mut self) {
        // SAFETY: the immediate context is still alive and each renderer binds
        // its own pipeline state before drawing on this shared context.
        unsafe {
            self.device_context.ClearState();
            self.device_context.Flush();
        }
    }
}

impl D3D11Renderer {
    pub(crate) fn new(
        hwnd: HWND,
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
        font_rendering_params: FontRenderingParams,
        invalidate_devices: Arc<AtomicBool>,
    ) -> Result<Self> {
        if disable_direct_composition {
            log::info!("Direct Composition is disabled.");
        }
        Self::with_target(
            RenderTargetKind::Window {
                hwnd,
                disable_direct_composition,
            },
            directx_devices,
            font_rendering_params,
            invalidate_devices,
        )
    }

    /// Creates a renderer that draws into an offscreen texture instead of a window.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn new_offscreen(
        directx_devices: &DirectXDevices,
        font_rendering_params: FontRenderingParams,
    ) -> Result<Self> {
        Self::with_target(
            RenderTargetKind::Offscreen,
            directx_devices,
            font_rendering_params,
            Arc::new(AtomicBool::new(false)),
        )
    }

    fn with_target(
        target: RenderTargetKind,
        directx_devices: &DirectXDevices,
        font_rendering_params: FontRenderingParams,
        invalidate_devices: Arc<AtomicBool>,
    ) -> Result<Self> {
        let devices =
            DirectXRendererDevices::new(directx_devices, !target.uses_direct_composition())
                .context("Creating DirectX devices")?;
        let atlas = Rc::new(DirectXAtlas::new(&devices.device, &devices.device_context));

        let resources =
            DirectXResources::new(&devices, 1, 1, target).context("Creating DirectX resources")?;
        let globals = DirectXGlobalElements::new(&devices.device)
            .context("Creating DirectX global elements")?;
        let pipelines = DirectXRenderPipelines::new(&devices.device)
            .context("Creating DirectX render pipelines")?;
        let direct_composition = create_direct_composition(&devices, &resources, target)?;

        Ok(Self {
            target,
            atlas,
            devices: Some(devices),
            resources: Some(resources),
            globals,
            pipelines,
            effects: DirectXEffects::default(),
            direct_composition,
            font_rendering_params,
            invalidate_devices,
            width: 1,
            height: 1,
            skip_draws: false,
            damage: FrameDamage::default(),
            presented: None,
        })
    }

    /// Returns the atlas used to store sprites for this renderer.
    pub fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.atlas.clone()
    }

    #[cfg(feature = "bench-support")]
    pub(crate) fn device_context(&self) -> &ID3D11DeviceContext {
        &self
            .devices
            .as_ref()
            .expect("offscreen renderers keep their devices")
            .device_context
    }

    /// Submits recorded commands to the GPU without waiting for them.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn flush(&self) {
        if let Some(devices) = &self.devices {
            unsafe { devices.device_context.Flush() };
        }
    }

    /// Fails if the device was removed, which offscreen renderers don't recover from.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn check_device(&self) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe { devices.device.GetDeviceRemovedReason() }
            .context("DirectX device was lost during headless rendering")
    }

    #[cfg(test)]
    pub(crate) fn render_target(&self) -> Option<ID3D11Texture2D> {
        self.resources.as_ref()?.render_target.clone()
    }

    /// Draw each pass in isolation. For a scene of shaped quads the second pass
    /// alone paints every pixel, giving us a reference without early depth rejection.
    #[cfg(test)]
    pub(crate) fn isolated_quad_passes(
        &mut self,
        scene: &Scene,
    ) -> Result<(gpui::BgraImage, gpui::BgraImage)> {
        let count = scene.quads.len();
        let scale = quad_depth_scale(count);
        let raw = WindowBackgroundAppearance::Opaque;
        self.pre_draw(&[0.0; 4], scale, None)?;
        self.upload_scene_buffers(scene)?;
        self.draw_opaque_quads(&scene.quads, 0..count, true)?;
        let opaque = self.read_render_target(raw)?;
        self.pre_draw(&[0.0; 4], scale, None)?;
        self.draw_quads(0, count)?;
        Ok((opaque, self.read_render_target(raw)?))
    }

    /// Renders the quads of `scene` with solid ones cleared, and with all of them drawn.
    #[cfg(test)]
    pub(crate) fn cleared_and_drawn_quads(
        &mut self,
        scene: &Scene,
    ) -> Result<(gpui::BgraImage, gpui::BgraImage)> {
        let count = scene.quads.len();
        let scale = quad_depth_scale(count);
        let raw = WindowBackgroundAppearance::Opaque;
        self.pre_draw(&[0.0; 4], scale, None)?;
        self.upload_scene_buffers(scene)?;
        self.clear_opaque_quads(&scene.quads, 0..count, scale, None)?;
        self.draw_quads(0, count)?;
        let cleared = self.read_render_target(raw)?;
        self.pre_draw(&[0.0; 4], scale, None)?;
        self.draw_opaque_quads(&scene.quads, 0..count, true)?;
        self.draw_quads(0, count)?;
        Ok((cleared, self.read_render_target(raw)?))
    }

    /// Whether backdrop effects are drawn. They need compute shaders that write textures.
    pub fn supports_backdrop_effects(&self) -> bool {
        self.devices
            .as_ref()
            .is_some_and(|devices| devices.supports_effects)
    }

    pub(crate) fn supports_sparse_damage(&self) -> bool {
        self.devices
            .as_ref()
            .is_some_and(|devices| devices.clear_depth_rects)
    }

    fn pre_draw(
        &self,
        clear_color: &[f32; 4],
        depth_scale: f32,
        damage: Option<&Damage>,
    ) -> Result<()> {
        let resources = self.resources.as_ref().expect("resources missing");
        let devices = self.devices.as_ref().expect("devices missing");
        let device_context = &devices.device_context;
        // Clearing part of a target takes Direct3D 11.1.
        let partial = devices.device_context1.as_ref().zip(damage);
        let clear_depth_rects = self.supports_sparse_damage();
        let regions = damage
            .filter(|_| clear_depth_rects)
            .and_then(Damage::sparse_regions);
        let scissor = match partial {
            Some((_, damage)) => rect(damage.bounds),
            None => RECT {
                left: 0,
                top: 0,
                right: self.width as i32,
                bottom: self.height as i32,
            },
        };
        let FontRenderingParams {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr,
        } = self.font_rendering_params;
        update_buffer(
            device_context,
            self.globals.global_params_buffer.as_ref().unwrap(),
            &[GlobalParams {
                gamma_ratios,
                viewport_size: [resources.viewport.Width, resources.viewport.Height],
                grayscale_enhanced_contrast,
                subpixel_enhanced_contrast,
                is_bgr: is_bgr as u32,
                depth_scale,
                sparse_damage: regions.is_some() as u32,
                _pad: 0,
            }],
        )?;
        let render_target_view = resources
            .render_target_view
            .as_ref()
            .context("missing render target view")?;
        let depth_view = resources
            .depth_stencil_view
            .as_ref()
            .context("missing depth stencil view")?;
        // SAFETY: both views belong to this device. The clipped rectangle slices and
        // constant buffer references live through their respective D3D calls.
        unsafe {
            if let Some((context, damage)) = partial {
                let bounds = slice::from_ref(&scissor);
                // All pipelines test GREATER with depths in [0, 1]. A depth of 1 rejects
                // every fragment in the gaps, so one submission covers all regions.
                let depth = if regions.is_some() { 1.0 } else { 0.0 };
                // WARP clears the whole depth buffer faster than a large subrectangle.
                // For small updates the scissor protects the pixels we leave uncleared.
                if clear_depth_rects
                    && damage.bounds.area() <= i64::from(self.width) * i64::from(self.height) / 2
                {
                    context.ClearView(depth_view, &[depth; 4], Some(bounds));
                } else {
                    device_context.ClearDepthStencilView(depth_view, D3D11_CLEAR_DEPTH.0, depth, 0);
                }
                let mut rects = [RECT::default(); MAX_DAMAGE_REGIONS];
                let rects = if let Some(regions) = regions {
                    for (target, region) in rects.iter_mut().zip(regions) {
                        *target = rect(*region);
                    }
                    let rects = &rects[..regions.len()];
                    context.ClearView(depth_view, &[0.0; 4], Some(rects));
                    rects
                } else {
                    bounds
                };
                context.ClearView(render_target_view, clear_color, Some(rects));
            } else {
                device_context.ClearRenderTargetView(render_target_view, clear_color);
                device_context.ClearDepthStencilView(depth_view, D3D11_CLEAR_DEPTH.0, 0.0, 0);
            }
        }
        self.bind_frame(&scissor)
    }

    /// Binds the render target and what all pipelines share.
    fn bind_frame(&self, scissor: &RECT) -> Result<()> {
        let resources = self.resources.as_ref().context("resources missing")?;
        let devices = self.devices.as_ref().context("devices missing")?;
        let device_context = &devices.device_context;
        // SAFETY: every object belongs to the context's device, and the slices outlive their calls.
        unsafe {
            device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
            device_context.RSSetState(&self.globals.rasterizer);
            device_context.RSSetScissorRects(Some(slice::from_ref(scissor)));
            device_context.RSSetViewports(Some(slice::from_ref(&resources.viewport)));
            device_context
                .VSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
            device_context
                .VSSetConstantBuffers(1, Some(slice::from_ref(&self.globals.batch_params_buffer)));
            device_context
                .PSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
        }
        Ok(())
    }

    fn use_depth_format(&mut self, depth_format: DXGI_FORMAT) -> Result<()> {
        let resources = self.resources.as_mut().context("resources missing")?;
        if resources.depth_format == depth_format {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let (texture, view) = create_depth_stencil_texture_and_view(
            &devices.device,
            self.width,
            self.height,
            depth_format,
        )?;
        resources.depth_stencil_texture = texture;
        resources.depth_stencil_view = view;
        resources.depth_format = depth_format;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn depth_format(&self) -> Option<DXGI_FORMAT> {
        Some(self.resources.as_ref()?.depth_format)
    }

    fn discard_depth_buffer(&self) -> Option<()> {
        let context1 = self.devices.as_ref()?.device_context1.as_ref()?;
        let depth_stencil_view = self.resources.as_ref()?.depth_stencil_view.as_ref()?;
        unsafe { context1.DiscardView(depth_stencil_view) };
        Some(())
    }

    #[inline]
    /// Presents the back buffer. Returns whether DXGI reported nothing that would hide it.
    fn present(&mut self) -> Result<bool> {
        let swap_chain = self
            .resources
            .as_ref()
            .context("resources missing")?
            .swap_chain
            .as_ref()
            .context("offscreen renderers have no swap chain to present")?;
        let result = unsafe { swap_chain.Present(0, DXGI_PRESENT(0)) };
        result.ok().context("Presenting swap chain failed")?;
        // Other success codes, such as `DXGI_STATUS_OCCLUDED`, may mean nobody sees the frame.
        Ok(result == S_OK)
    }

    pub(crate) fn handle_device_lost(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        try_to_recover_from_device_lost(|| {
            self.handle_device_lost_impl(directx_devices)
                .context("D3D11Renderer handling device lost")
        })
    }

    fn handle_device_lost_impl(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        let target = self.target;

        #[cfg(debug_assertions)]
        let old_device = self.devices.as_ref().map(|devices| devices.device.clone());
        #[cfg(debug_assertions)]
        if let Some(device) = &old_device {
            report_live_objects(device)
                .context("Failed to report live objects after device lost")
                .log_err();
        }

        self.resources.take();
        self.effects = DirectXEffects::default();
        self.direct_composition.take();
        self.devices.take();

        #[cfg(debug_assertions)]
        if let Some(device) = old_device {
            report_live_objects(&device)
                .context("Failed to report live objects after device lost")
                .log_err();
        }

        let devices =
            DirectXRendererDevices::new(directx_devices, !target.uses_direct_composition())
                .context("Recreating DirectX devices")?;
        let max_dimension = max_texture_dimension(&devices.device);
        self.width = self.width.min(max_dimension);
        self.height = self.height.min(max_dimension);
        let resources = DirectXResources::new(&devices, self.width, self.height, target)
            .context("Creating DirectX resources")?;
        let globals = DirectXGlobalElements::new(&devices.device)
            .context("Creating DirectXGlobalElements")?;
        let pipelines = DirectXRenderPipelines::new(&devices.device)
            .context("Creating DirectXRenderPipelines")?;

        let direct_composition = create_direct_composition(&devices, &resources, target)?;

        self.atlas
            .handle_device_lost(&devices.device, &devices.device_context);

        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
        }
        self.devices = Some(devices);
        self.resources = Some(resources);
        self.globals = globals;
        self.pipelines = pipelines;
        self.direct_composition = direct_composition;
        self.skip_draws = true;
        self.damage.reset();
        self.presented = None;
        Ok(())
    }

    /// Renders and presents a scene unless drawing is paused after device recovery.
    pub fn draw(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<()> {
        if self.skip_draws {
            // skip drawing this frame, we just recovered from a device lost event
            // and so likely do not have the textures anymore that are required for drawing
            return Ok(());
        }
        let mut painted = self
            .presented
            .take()
            .map(|(_, painted)| painted)
            .unwrap_or_default();
        self.render(scene, clear_color(background_appearance))?;
        // The frame shows the tiles as they are now. Without a GPU, `render` already took these.
        self.atlas.take_changes();
        if self.present()? && painted.record(scene) {
            self.presented = Some((background_appearance, painted));
        }
        Ok(())
    }

    /// Whether the window already shows `scene`, so that presenting it would change nothing.
    pub fn shows(&self, scene: &Scene, background_appearance: WindowBackgroundAppearance) -> bool {
        !self.skip_draws
            && !self.atlas.has_changes()
            && self
                .presented
                .as_ref()
                .is_some_and(|(appearance, painted)| {
                    *appearance == background_appearance && painted.matches(scene)
                })
    }

    /// Makes the next frame be presented even if its scene is the same.
    pub fn forget_presented_frame(&mut self) {
        self.presented = None;
    }

    /// Draws `scene` over `clear_color` into the render target, without presenting.
    /// Shared by [`draw`](Self::draw) (which then presents) and
    /// [`render_to_image`](Self::render_to_image) (which reads the target back
    /// instead), so the two cannot drift.
    ///
    /// Without a GPU, windows only redraw what their next buffer doesn't show yet. With one,
    /// finding the changes takes more processor time than it saves. Offscreen frames are
    /// drawn from scratch, so that each of them can be measured.
    pub(crate) fn render(&mut self, scene: &Scene, clear_color: [f32; 4]) -> Result<()> {
        let software_buffer_count = self
            .devices
            .as_ref()
            .filter(|devices| devices.is_software)
            .map(DirectXRendererDevices::buffer_count);
        match (self.target, software_buffer_count) {
            (RenderTargetKind::Window { .. }, Some(buffer_count)) => {
                self.render_changes(scene, clear_color, buffer_count)
            }
            (RenderTargetKind::Window { .. }, None) => self.render_region(scene, clear_color, None),
            #[cfg(any(test, feature = "headless-renderer"))]
            (RenderTargetKind::Offscreen, _) => self.render_region(scene, clear_color, None),
        }
    }

    /// Redraws what changed since the render target was last drawn, `buffer_count` frames ago.
    pub(crate) fn render_changes(
        &mut self,
        scene: &Scene,
        clear_color: [f32; 4],
        buffer_count: usize,
    ) -> Result<()> {
        let damage = self.damage.advance(
            scene,
            &self.atlas.take_changes(),
            FrameTarget {
                width: self.width,
                height: self.height,
                clear_color,
            },
            buffer_count,
        );
        if damage.bounds.is_empty() {
            return Ok(());
        }
        let result = self.render_region(scene, clear_color, Some(&damage));
        if result.is_err() {
            self.damage.reset();
        }
        result
    }

    /// Clear the damaged regions of the render target, or all of it, to `clear_color` and encode
    /// every primitive batch of `scene` into it.
    pub(crate) fn render_region(
        &mut self,
        scene: &Scene,
        clear_color: [f32; 4],
        damage: Option<&Damage>,
    ) -> Result<()> {
        self.effects.begin_frame();
        let draws_effects = self.supports_backdrop_effects()
            && scene.customs.iter().any(|custom| custom.effect().is_some());
        // An effect may read pixels outside of the damaged regions.
        let damage = damage.filter(|_| !draws_effects);
        // Only the opaque quads below the next effect are drawn ahead of the rest, so that no effect sees a quad
        // that belongs above it. These are the ends of those ranges, one for each effect.
        let mut effect_quads = scene
            .customs
            .iter()
            .filter(|custom| draws_effects && custom.effect().is_some())
            .map(|custom| {
                scene
                    .quads
                    .partition_point(|quad| quad.order <= custom.order)
            });
        let mut painted_quads = effect_quads.next().unwrap_or(scene.quads.len());

        let depth_scale = quad_depth_scale(scene.quads.len());
        self.use_depth_format(scene_depth_format(depth_scale))?;
        self.pre_draw(&clear_color, depth_scale, damage)?;
        self.upload_scene_buffers(scene)?;

        let annotation = self
            .devices
            .as_ref()
            .and_then(|devices| devices.annotation.clone())
            .filter(|annotation| unsafe { annotation.GetStatus().as_bool() });

        if !scene.quads.is_empty() {
            let _annotation = annotation.as_ref().map(|annotation| {
                Annotation::new(
                    annotation,
                    HSTRING::from(format!("opaque quads ({painted_quads})")),
                )
            });
            self.fill_opaque_quads(&scene.quads, 0..painted_quads, depth_scale, damage)?;
        }

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        for batch in scene.batches() {
            let _annotation = annotation
                .as_ref()
                .map(|annotation| Annotation::new(annotation, HSTRING::from(batch.label())));

            // Quad shaders assign each quad its own depth.
            // In every other batch type, the depth is fixed to the position of the quad cursor.
            if matches!(&batch, PrimitiveBatch::Quads(_)) {
                self.set_viewport_depth_range(0.0, 1.0)?;
            } else {
                let depth = quad_depth(quad_cursor, depth_scale);
                self.set_viewport_depth_range(depth, depth)?;
            }

            match batch {
                PrimitiveBatch::Shadows(range) => self.draw_shadows(range.start, range.len()),
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_quads(range.start, range.len())
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_paths(tiles_start..path_tile_cursor)
                }
                PrimitiveBatch::Underlines(range) => self.draw_underlines(range.start, range.len()),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                    self.draw_monochrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                    self.draw_subpixel_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                    self.draw_polychrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::Customs(range) if draws_effects => {
                    // Custom passes other than effects are written for Metal and wgpu.
                    for placed in scene.customs[range].iter().filter_map(PaintCustom::effect) {
                        self.draw_effect(scene, placed)?;
                        let start = painted_quads;
                        painted_quads = effect_quads.next().unwrap_or(scene.quads.len());
                        self.fill_opaque_quads(
                            &scene.quads,
                            start..painted_quads,
                            depth_scale,
                            None,
                        )?;
                    }
                    Ok(())
                }
                PrimitiveBatch::Customs(_) => Ok(()),
                PrimitiveBatch::Surfaces(range) => self.draw_surfaces(&scene.surfaces[range]),
                // Native views are only composited on macOS.
                PrimitiveBatch::NativeViews(_) => Ok(()),
            }
            .with_context(|| {
                format!(
                    "scene too large:\
                    {} paths, {} shadows, {} quads, {} underlines, {} mono, {} subpixel, {} poly, {} surfaces",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.surfaces.len(),
                )
            })?;
        }
        self.discard_depth_buffer();
        Ok(())
    }

    /// Render `scene` to an offscreen CPU image **without presenting** so
    /// the window need never be shown or visible (the macOS headless path
    /// goes through MetalRenderer; this is the Windows analogue). Draws into
    /// the existing render target, copies it into a `D3D11_USAGE_STAGING`
    /// texture, and reads back its BGRA pixels.
    #[cfg(feature = "test-support")]
    pub fn render_to_image(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        // A pending device-lost recovery (`skip_draws`) leaves the atlas holding
        // tile references from the previous device; drawing before the forced
        // re-render rebuilds them panics in `DirectXAtlasTextures::texture`.
        anyhow::ensure!(
            !self.skip_draws,
            "render_to_image unavailable while recovering from a lost device"
        );
        self.render(scene, clear_color(background_appearance))?;
        // Without a present, the next frame draws into this buffer again.
        self.damage.reset();
        self.presented = None;
        self.read_render_target(background_appearance)
    }

    /// Copies the render target into a CPU-readable texture and returns it as BGRA.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn read_render_target(
        &self,
        background: WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let device = &devices.device;
        let context = &devices.device_context;
        let resources = self.resources.as_ref().context("resources missing")?;
        let render_target = resources
            .render_target
            .as_ref()
            .context("render target missing")?;

        // A CPU-readable copy of the render target.
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { render_target.GetDesc(&mut desc) };
        let width = desc.Width;
        let height = desc.Height;
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            MipLevels: 1,
            ArraySize: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..desc
        };
        let mut staging: Option<ID3D11Texture2D> = None;
        unsafe { device.CreateTexture2D(&staging_desc, None, Some(&mut staging))? };
        let staging = staging.context("creating staging texture")?;
        unsafe { context.CopyResource(&staging, render_target) };

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe { context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))? };
        let row_bytes = (width as usize) * 4;
        let mut pixels = vec![0u8; row_bytes * height as usize];
        // SAFETY: `Map` succeeded, so `pData` points at `RowPitch * height`
        // readable bytes for as long as the mapping is held, and `RowPitch >=
        // row_bytes` (it only ever adds trailing padding). `pixels` is sized
        // `row_bytes * height`, so every copy stays in bounds on both sides,
        // and the regions cannot overlap (`pixels` is a fresh allocation).
        unsafe {
            let src = mapped.pData as *const u8;
            for row in 0..height as usize {
                let s = src.add(row * mapped.RowPitch as usize);
                let d = pixels.as_mut_ptr().add(row * row_bytes);
                std::ptr::copy_nonoverlapping(s, d, row_bytes);
            }
            context.Unmap(&staging, 0);
        }
        if background == WindowBackgroundAppearance::Opaque {
            gpui::BgraImage::from_bgra(width, height, pixels)
        } else {
            gpui::BgraImage::from_premultiplied_bgra(width, height, pixels)
        }
    }

    fn set_viewport_depth_range(&self, minimum_depth: f32, maximum_depth: f32) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        // Equal endpoints collapse every shader depth to the same value.
        let viewport = D3D11_VIEWPORT {
            MinDepth: minimum_depth,
            MaxDepth: maximum_depth,
            ..resources.viewport
        };
        unsafe {
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&viewport)))
        };
        Ok(())
    }

    /// Runs `placed` over what was drawn so far, and gets ready to draw the rest of `scene`.
    fn draw_effect(&mut self, scene: &Scene, placed: &PlacedEffect) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        self.effects.run(
            &EffectContext {
                device: &devices.device,
                context: &devices.device_context,
                rasterizer: &self.globals.rasterizer,
                sampler: self.globals.sampler.as_ref().context("sampler missing")?,
            },
            &EffectFrame {
                texture: resources
                    .render_target
                    .as_ref()
                    .context("missing render target")?,
                view: resources
                    .render_target_view
                    .as_ref()
                    .context("missing render target view")?,
                size: [self.width, self.height],
            },
            placed,
        )?;
        self.bind_frame(&RECT {
            left: 0,
            top: 0,
            right: self.width as i32,
            bottom: self.height as i32,
        })?;
        self.bind_path_buffers(scene)
    }

    /// Draws the opaque ones of `quads[range]` ahead of the batches that they belong to.
    fn fill_opaque_quads(
        &self,
        quads: &[Quad],
        range: Range<usize>,
        depth_scale: f32,
        damage: Option<&Damage>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        if self.supports_sparse_damage() {
            self.clear_opaque_quads(quads, range, depth_scale, damage)
        } else {
            self.draw_opaque_quads(quads, range, true)
        }
    }

    /// Has the same result as [`draw_opaque_quads`](Self::draw_opaque_quads), but clears the
    /// color and depth of solid quads instead of drawing them, which is much cheaper on WARP.
    fn clear_opaque_quads(
        &self,
        quads: &[Quad],
        range: Range<usize>,
        depth_scale: f32,
        damage: Option<&Damage>,
    ) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        let context = devices
            .device_context1
            .as_ref()
            .context("clearing rectangles takes Direct3D 11.1")?;
        let render_target_view = resources
            .render_target_view
            .as_ref()
            .context("missing render target view")?;
        let depth_view = resources
            .depth_stencil_view
            .as_ref()
            .context("missing depth stencil view")?;
        let whole_target = DamageRegion {
            left: 0,
            top: 0,
            right: self.width as i32,
            bottom: self.height as i32,
        };
        let regions = match damage {
            Some(damage) => damage
                .sparse_regions()
                .unwrap_or(slice::from_ref(&damage.bounds)),
            None => slice::from_ref(&whole_target),
        };

        let mut draw_solid = false;
        for quad_id in range.clone() {
            let (region, color) = match solid_fill(&quads[quad_id]) {
                SolidFill::None => continue,
                SolidFill::Uncertain => {
                    draw_solid = true;
                    continue;
                }
                SolidFill::Pixels(region, color) => (region, color),
            };
            let mut rects = [RECT::default(); MAX_DAMAGE_REGIONS];
            let mut count = 0;
            for damaged in regions {
                let cleared = region.intersect(*damaged);
                if !cleared.is_empty() {
                    rects[count] = rect(cleared);
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let rects = &rects[..count];
            let color = Rgba::from(color);
            let depth = quad_depth(quad_id as u32, depth_scale);
            // SAFETY: both views belong to the context's device, and the colors and rectangles
            // outlive the calls.
            unsafe {
                context.ClearView(
                    render_target_view,
                    &[color.r, color.g, color.b, 1.0],
                    Some(rects),
                );
                context.ClearView(depth_view, &[depth; 4], Some(rects));
            }
        }
        // The depth test skips the pixels that were cleared.
        self.draw_opaque_quads(quads, range, draw_solid)
    }

    fn draw_opaque_quads(
        &self,
        quads: &[Quad],
        range: Range<usize>,
        draw_solid: bool,
    ) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.opaque_quad_pipeline.draw(
            &devices.device_context,
            &self.pipelines.quad_pipeline,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            quads,
            range,
            draw_solid,
        )
    }

    /// Resizes the render target, requesting device recovery if the resize fails.
    pub fn resize(&mut self, new_size: Size<DevicePixels>) {
        if let Err(error) = self.try_resize(new_size) {
            log::error!("Failed to resize renderer, invalidating devices: {error}");
            // The vsync thread must recreate the devices because the window lost its render target.
            self.invalidate_devices.store(true, Ordering::Release);
        }
    }

    pub(crate) fn try_resize(&mut self, new_size: Size<DevicePixels>) -> Result<()> {
        // A window can span more pixels than fit in a texture. Recovery wouldn't help then.
        let max_dimension = self.atlas.max_texture_dimension().0;
        let width = new_size.width.0.clamp(1, max_dimension) as u32;
        let height = new_size.height.0.clamp(1, max_dimension) as u32;
        if self.width == width && self.height == height {
            return Ok(());
        }
        self.width = width;
        self.height = height;
        self.damage.reset();
        self.presented = None;

        // Clear the render target before resizing
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe { devices.device_context.OMSetRenderTargets(None, None) };
        let resources = self.resources.as_mut().context("resources missing")?;
        resources.render_target.take();
        resources.render_target_view.take();

        // Resizing the swap chain requires a call to the underlying DXGI adapter, which can return the device removed error.
        // The app might have moved to a monitor that's attached to a different graphics device.
        // When a graphics device is removed or reset, the desktop resolution often changes, resulting in a window size change.
        // But here we just return the error, because we are handling device lost scenarios elsewhere.
        if let Some(swap_chain) = &resources.swap_chain {
            unsafe {
                swap_chain
                    .ResizeBuffers(
                        devices.buffer_count() as u32,
                        width,
                        height,
                        RENDER_TARGET_FORMAT,
                        DXGI_SWAP_CHAIN_FLAG(0),
                    )
                    .context("Failed to resize swap chain")?;
            }
        }

        resources.recreate_resources(devices, width, height)?;

        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
        }

        Ok(())
    }

    fn upload_scene_buffers(&mut self, scene: &Scene) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let mut shrunk = false;

        shrunk |= self.pipelines.shadow_pipeline.update_buffer(
            &devices.device,
            &devices.device_context,
            &scene.shadows,
        )?;

        shrunk |= self.pipelines.quad_pipeline.update_buffer(
            &devices.device,
            &devices.device_context,
            &scene.quads,
        )?;

        if !scene.paths.is_empty() {
            let mut paints = Vec::with_capacity(scene.paths.len());
            let mut curves = Vec::new();
            let mut tiles = Vec::new();
            for path in &scene.paths {
                path.append_to(&mut paints, &mut curves, &mut tiles);
            }

            shrunk |= self.pipelines.path_tile_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &tiles,
            )?;
            shrunk |= self.pipelines.path_curves.write(
                &devices.device,
                &devices.device_context,
                &curves,
            )?;
            shrunk |= self.pipelines.path_paints.write(
                &devices.device,
                &devices.device_context,
                &paints,
            )?;
        } else {
            shrunk |= self.pipelines.path_tile_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &[],
            )?;
            shrunk |=
                self.pipelines
                    .path_curves
                    .write(&devices.device, &devices.device_context, &[])?;
            shrunk |=
                self.pipelines
                    .path_paints
                    .write(&devices.device, &devices.device_context, &[])?;
        }

        shrunk |= self.pipelines.underline_pipeline.update_buffer(
            &devices.device,
            &devices.device_context,
            &scene.underlines,
        )?;

        shrunk |= self.pipelines.mono_sprites.update_buffer(
            &devices.device,
            &devices.device_context,
            &scene.monochrome_sprites,
        )?;

        shrunk |= self.pipelines.subpixel_sprites.update_buffer(
            &devices.device,
            &devices.device_context,
            &scene.subpixel_sprites,
        )?;

        shrunk |= self.pipelines.poly_sprites.update_buffer(
            &devices.device,
            &devices.device_context,
            &scene.polychrome_sprites,
        )?;

        if shrunk {
            // Release any replaced buffers still bound to shader resource slots on the
            // immediate context. Active passes rebind slot 1 before drawing, and slots
            // 2..=3 are rebound below whenever this frame draws paths.
            let unbound = [None, None, None];
            // SAFETY: the immediate context is live and `unbound` holds three null SRV slots.
            unsafe {
                devices
                    .device_context
                    .VSSetShaderResources(1, Some(&unbound));
                devices
                    .device_context
                    .PSSetShaderResources(1, Some(&unbound));
            }
        }

        self.bind_path_buffers(scene)
    }

    fn bind_path_buffers(&self, scene: &Scene) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        if !scene.paths.is_empty() {
            let buffers = [
                self.pipelines.path_curves.view.clone(),
                self.pipelines.path_paints.view.clone(),
            ];
            // SAFETY: the immediate context is live and both SRVs belong to this device.
            unsafe {
                devices
                    .device_context
                    .VSSetShaderResources(2, Some(&buffers));
                devices
                    .device_context
                    .PSSetShaderResources(2, Some(&buffers));
            }
        }

        Ok(())
    }

    fn draw_shadows(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.shadow_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_quads(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.quad_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_paths(&mut self, tile_range: Range<usize>) -> Result<()> {
        if tile_range.is_empty() {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.path_tile_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            tile_range.start as u32,
            tile_range.len() as u32,
        )
    }

    fn draw_underlines(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.underline_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_monochrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.mono_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_subpixel_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.subpixel_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_polychrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.poly_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_surfaces(&mut self, surfaces: &[PaintSurface]) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }
        Ok(())
    }

    /// Returns the specifications of the GPU used by this renderer.
    pub fn gpu_specs(&self) -> Result<GpuSpecs> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let desc = unsafe { devices.adapter.GetDesc1() }?;
        let is_software_emulated = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
        let device_name = String::from_utf16_lossy(&desc.Description)
            .trim_matches(char::from(0))
            .to_string();
        let driver_name = match desc.VendorId {
            0x10DE => "NVIDIA Corporation".to_string(),
            0x1002 => "AMD Corporation".to_string(),
            0x8086 => "Intel Corporation".to_string(),
            id => format!("Unknown Vendor (ID: {:#X})", id),
        };
        let driver_version = unsafe { devices.adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .map(|version| {
                format!(
                    "{}.{}.{}.{}",
                    version >> 48,
                    (version >> 32) & 0xFFFF,
                    (version >> 16) & 0xFFFF,
                    version & 0xFFFF
                )
            })
            .context("Failed to get gpu driver info")
            .log_err()
            .unwrap_or("Unknown Driver".to_string());
        Ok(GpuSpecs {
            is_software_emulated,
            device_name,
            driver_name,
            driver_info: driver_version,
        })
    }

    /// Resumes drawing after the scene has been rebuilt with the recovered device.
    pub fn mark_drawable(&mut self) {
        self.skip_draws = false;
    }
}

impl DirectXResources {
    fn new(
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
        target: RenderTargetKind,
    ) -> Result<Self> {
        let swap_chain = match target {
            RenderTargetKind::Window {
                hwnd,
                disable_direct_composition: true,
            } => Some(create_swap_chain(
                &devices.dxgi_factory,
                &devices.device,
                hwnd,
                width,
                height,
                devices.buffer_count(),
            )?),
            RenderTargetKind::Window {
                disable_direct_composition: false,
                ..
            } => Some(create_swap_chain_for_composition(
                &devices.dxgi_factory,
                &devices.device,
                width,
                height,
                devices.buffer_count(),
            )?),
            #[cfg(any(test, feature = "headless-renderer"))]
            RenderTargetKind::Offscreen => None,
        };

        let depth_format = DXGI_FORMAT_D16_UNORM;
        let (
            render_target,
            render_target_view,
            depth_stencil_texture,
            depth_stencil_view,
            viewport,
        ) = create_resources(devices, swap_chain.as_ref(), width, height, depth_format)?;

        Ok(Self {
            swap_chain,
            render_target: Some(render_target),
            render_target_view,
            depth_stencil_texture,
            depth_stencil_view,
            depth_format,
            viewport,
        })
    }

    #[inline]
    fn recreate_resources(
        &mut self,
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let (
            render_target,
            render_target_view,
            depth_stencil_texture,
            depth_stencil_view,
            viewport,
        ) = create_resources(
            devices,
            self.swap_chain.as_ref(),
            width,
            height,
            self.depth_format,
        )?;
        self.render_target = Some(render_target);
        self.render_target_view = render_target_view;
        self.depth_stencil_texture = depth_stencil_texture;
        self.depth_stencil_view = depth_stencil_view;
        self.viewport = viewport;
        Ok(())
    }
}

impl DirectXRenderPipelines {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let shadow_pipeline = PipelineState::new(
            device,
            "shadow_pipeline",
            ShaderModule::Shadow,
            4,
            create_blend_state(device)?,
        )?;
        let quad_pipeline = PipelineState::new(
            device,
            "quad_pipeline",
            ShaderModule::Quad,
            64,
            create_blend_state(device)?,
        )?;
        let path_tile_pipeline = PipelineState::new(
            device,
            "path_tile_pipeline",
            ShaderModule::PathTile,
            64,
            create_blend_state(device)?,
        )?;
        let path_curves = StructuredBuffer::new(device, "path_curves", 256)?;
        let path_paints = StructuredBuffer::new(device, "path_paints", 64)?;
        let underline_pipeline = PipelineState::new(
            device,
            "underline_pipeline",
            ShaderModule::Underline,
            4,
            create_blend_state(device)?,
        )?;
        let mono_sprites = PipelineState::new(
            device,
            "monochrome_sprite_pipeline",
            ShaderModule::MonochromeSprite,
            512,
            create_blend_state(device)?,
        )?;
        let subpixel_sprites = PipelineState::new(
            device,
            "subpixel_sprite_pipeline",
            ShaderModule::SubpixelSprite,
            512,
            create_blend_state_for_subpixel_rendering(device)?,
        )?;
        let poly_sprites = PipelineState::new(
            device,
            "polychrome_sprite_pipeline",
            ShaderModule::PolychromeSprite,
            16,
            create_blend_state(device)?,
        )?;
        let opaque_quad_pipeline = OpaqueQuadPipeline::new(device)?;

        Ok(Self {
            shadow_pipeline,
            quad_pipeline,
            opaque_quad_pipeline,
            path_tile_pipeline,
            path_curves,
            path_paints,
            underline_pipeline,
            mono_sprites,
            subpixel_sprites,
            poly_sprites,
        })
    }
}

impl DirectComposition {
    fn new(dxgi_device: &IDXGIDevice, hwnd: HWND) -> Result<Self> {
        let comp_device = get_comp_device(dxgi_device)?;
        let comp_target = unsafe { comp_device.CreateTargetForHwnd(hwnd, false) }?;
        let comp_visual = unsafe { comp_device.CreateVisual() }?;

        Ok(Self {
            comp_device,
            comp_target,
            comp_visual,
        })
    }

    fn set_swap_chain(&self, swap_chain: &IDXGISwapChain1) -> Result<()> {
        unsafe {
            self.comp_visual.SetContent(swap_chain)?;
            self.comp_target.SetRoot(&self.comp_visual)?;
            self.comp_device.Commit()?;
        }
        Ok(())
    }
}

impl DirectXGlobalElements {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let global_params_buffer = create_constant_buffer::<GlobalParams>(device)?;
        let batch_params_buffer = create_constant_buffer::<BatchParams>(device)?;

        let sampler = unsafe {
            let desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                MipLODBias: 0.0,
                MaxAnisotropy: 1,
                ComparisonFunc: D3D11_COMPARISON_ALWAYS,
                BorderColor: [0.0; 4],
                MinLOD: 0.0,
                MaxLOD: D3D11_FLOAT32_MAX,
            };
            let mut output = None;
            device.CreateSamplerState(&desc, Some(&mut output))?;
            output
        };

        Ok(Self {
            rasterizer: create_rasterizer_state(device)?,
            global_params_buffer,
            batch_params_buffer,
            sampler,
        })
    }
}

#[derive(Debug, Default)]
#[repr(C)]
struct GlobalParams {
    gamma_ratios: [f32; 4],
    viewport_size: [f32; 2],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    depth_scale: f32,
    sparse_damage: u32,
    _pad: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct BatchParams {
    start_index: u32,
    _padding: [u32; 3],
}

struct StructuredBuffer<T> {
    label: &'static str,
    buffer: ID3D11Buffer,
    capacity: usize,
    initial_capacity: usize,
    low_usage_frames: u32,
    peak_low_len: usize,
    view: Option<ID3D11ShaderResourceView>,
    _marker: std::marker::PhantomData<T>,
}

impl<T> StructuredBuffer<T> {
    fn new(device: &ID3D11Device, label: &'static str, initial_capacity: usize) -> Result<Self> {
        let buffer = create_buffer(device, std::mem::size_of::<T>(), initial_capacity)?;
        let view = create_buffer_view(device, &buffer)?;
        Ok(StructuredBuffer {
            label,
            buffer,
            capacity: initial_capacity,
            initial_capacity,
            low_usage_frames: 0,
            peak_low_len: 0,
            view,
            _marker: std::marker::PhantomData,
        })
    }

    fn write(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<bool> {
        let shrunk = self.prepare_capacity(device, data.len())?;
        if !data.is_empty() {
            update_buffer(device_context, &self.buffer, data)?;
        }
        Ok(shrunk)
    }

    fn prepare_capacity(&mut self, device: &ID3D11Device, len: usize) -> Result<bool> {
        if self.capacity < len {
            self.low_usage_frames = 0;
            self.peak_low_len = 0;
            let element_size = std::mem::size_of::<T>().max(1);
            let max_capacity = MAX_INSTANCE_BUFFER_SIZE / element_size;
            let required_size = len.checked_mul(element_size);
            anyhow::ensure!(
                required_size.is_some_and(|size| size <= MAX_INSTANCE_BUFFER_SIZE),
                "{} buffer needs {len} elements of {element_size} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE} bytes",
                self.label
            );
            let new_capacity = len
                .checked_next_power_of_two()
                .unwrap_or(max_capacity)
                .min(max_capacity);
            log::debug!(
                "Updating {} buffer size from {} to {}",
                self.label,
                self.capacity,
                new_capacity
            );
            self.reallocate(device, new_capacity)?;
            return Ok(false);
        }

        if let Some(target) = self.shrink_target(len) {
            log::debug!(
                "Shrinking {} buffer size from {} to {}",
                self.label,
                self.capacity,
                target
            );
            self.reallocate(device, target)?;
            return Ok(true);
        }

        Ok(false)
    }

    fn shrink_target(&mut self, len: usize) -> Option<usize> {
        if self.capacity > self.initial_capacity
            && len <= self.capacity / INSTANCE_BUFFER_SHRINK_DIVISOR
        {
            self.peak_low_len = self.peak_low_len.max(len);
            self.low_usage_frames += 1;
            if self.low_usage_frames >= INSTANCE_BUFFER_SHRINK_FRAMES {
                let element_size = std::mem::size_of::<T>().max(1);
                let max_capacity = MAX_INSTANCE_BUFFER_SIZE / element_size;
                let target = self
                    .peak_low_len
                    .saturating_mul(2)
                    .checked_next_power_of_two()
                    .unwrap_or(max_capacity)
                    .clamp(self.initial_capacity, max_capacity);
                self.low_usage_frames = 0;
                self.peak_low_len = 0;
                if target < self.capacity {
                    return Some(target);
                }
            }
        } else {
            self.low_usage_frames = 0;
            self.peak_low_len = 0;
        }
        None
    }

    fn reallocate(&mut self, device: &ID3D11Device, new_capacity: usize) -> Result<()> {
        let buffer = create_buffer(device, std::mem::size_of::<T>(), new_capacity)?;
        let view = create_buffer_view(device, &buffer)?;
        self.buffer = buffer;
        self.view = view;
        self.capacity = new_capacity;
        Ok(())
    }
}

struct PipelineState<T> {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
    instances: StructuredBuffer<T>,
    blend_state: ID3D11BlendState,
    depth_stencil_state: ID3D11DepthStencilState,
}

impl<T> PipelineState<T> {
    fn new(
        device: &ID3D11Device,
        label: &'static str,
        shader_module: ShaderModule,
        buffer_size: usize,
        blend_state: ID3D11BlendState,
    ) -> Result<Self> {
        let vertex =
            create_vertex_shader(device, shader_bytes(shader_module, ShaderStage::Vertex)?)?;
        let fragment =
            create_fragment_shader(device, shader_bytes(shader_module, ShaderStage::Fragment)?)?;

        Ok(PipelineState {
            vertex,
            fragment,
            instances: StructuredBuffer::new(device, label, buffer_size)?,
            blend_state,
            depth_stencil_state: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ZERO)?,
        })
    }

    fn update_buffer(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<bool> {
        self.instances.write(device, device_context, data)
    }

    fn draw_range(
        &self,
        device_context: &ID3D11DeviceContext,
        batch_params_buffer: &ID3D11Buffer,
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        self.ensure_range(first_instance, instance_count)?;
        update_batch_start(device_context, batch_params_buffer, first_instance)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.instances.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
            &self.depth_stencil_state,
        );
        unsafe {
            device_context.DrawInstanced(4, instance_count, 0, 0);
        }
        Ok(())
    }

    fn draw_range_with_texture(
        &self,
        device_context: &ID3D11DeviceContext,
        texture: &[Option<ID3D11ShaderResourceView>],
        batch_params_buffer: &ID3D11Buffer,
        sampler: &[Option<ID3D11SamplerState>],
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        self.ensure_range(first_instance, instance_count)?;
        update_batch_start(device_context, batch_params_buffer, first_instance)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.instances.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
            &self.depth_stencil_state,
        );
        unsafe {
            device_context.PSSetSamplers(0, Some(sampler));
            device_context.VSSetShaderResources(0, Some(texture));
            device_context.PSSetShaderResources(0, Some(texture));
            device_context.DrawInstanced(4, instance_count, 0, 0);
            let unbound = [None];
            device_context.VSSetShaderResources(0, Some(&unbound));
            device_context.PSSetShaderResources(0, Some(&unbound));
        }
        Ok(())
    }

    fn ensure_range(&self, first_instance: u32, instance_count: u32) -> Result<()> {
        anyhow::ensure!(
            first_instance as usize + instance_count as usize <= self.instances.capacity,
            "DirectX instance range exceeds the {} buffer",
            self.instances.label
        );
        Ok(())
    }
}

/// Draws opaque rectangles ahead of everything else, writing depth so that
/// later passes skip the pixels they cover.
struct OpaqueQuadPipeline {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
    gradient_vertex: ID3D11VertexShader,
    gradient_fragment: ID3D11PixelShader,
    blend_state: ID3D11BlendState,
    depth_stencil_state: ID3D11DepthStencilState,
}

impl OpaqueQuadPipeline {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let vertex = create_vertex_shader(
            device,
            shader_bytes(ShaderModule::OpaqueQuad, ShaderStage::Vertex)?,
        )?;
        let fragment = create_fragment_shader(
            device,
            shader_bytes(ShaderModule::OpaqueQuad, ShaderStage::Fragment)?,
        )?;
        let gradient_vertex = create_vertex_shader(
            device,
            shader_bytes(ShaderModule::OpaqueGradient, ShaderStage::Vertex)?,
        )?;
        let gradient_fragment = create_fragment_shader(
            device,
            shader_bytes(ShaderModule::OpaqueGradient, ShaderStage::Fragment)?,
        )?;
        Ok(OpaqueQuadPipeline {
            vertex,
            fragment,
            gradient_vertex,
            gradient_fragment,
            blend_state: create_opaque_blend_state(device)?,
            depth_stencil_state: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ALL)?,
        })
    }

    /// Draws every quad of `quads[range]`, last first. The vertex shader keeps only opaque
    /// interiors, leaving borders and rounded corners to the quad pass.
    fn draw(
        &self,
        device_context: &ID3D11DeviceContext,
        quad_pipeline: &PipelineState<Quad>,
        batch_params_buffer: &ID3D11Buffer,
        quads: &[Quad],
        range: Range<usize>,
        draw_solid: bool,
    ) -> Result<()> {
        let draw_gradients = quads[range.clone()]
            .iter()
            .any(|quad| quad.background.as_solid().is_none());
        if range.is_empty() || !(draw_solid || draw_gradients) {
            return Ok(());
        }
        let quad_count = range.len() as u32;
        quad_pipeline.ensure_range(range.start as u32, quad_count)?;
        // Drawing front to back lets the depth test skip pixels that a later
        // quad already covers.
        update_batch_start(device_context, batch_params_buffer, range.end as u32 - 1)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&quad_pipeline.instances.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
            &self.depth_stencil_state,
        );
        if draw_solid {
            unsafe { device_context.DrawInstanced(4, quad_count, 0, 0) };
        }
        if draw_gradients {
            unsafe {
                device_context.VSSetShader(&self.gradient_vertex, None);
                device_context.PSSetShader(&self.gradient_fragment, None);
                device_context.DrawInstanced(4, quad_count, 0, 0);
            }
        }
        Ok(())
    }
}

impl Drop for D3D11Renderer {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        if let Some(devices) = &self.devices {
            report_live_objects(&devices.device).ok();
        }
    }
}

/// Attaches a window's composition swap chain to the window, if it uses DirectComposition.
fn create_direct_composition(
    devices: &DirectXRendererDevices,
    resources: &DirectXResources,
    target: RenderTargetKind,
) -> Result<Option<DirectComposition>> {
    let RenderTargetKind::Window {
        hwnd,
        disable_direct_composition: false,
    } = target
    else {
        return Ok(None);
    };
    let dxgi_device = devices
        .dxgi_device
        .as_ref()
        .context("DirectComposition needs a DXGI device")?;
    let swap_chain = resources
        .swap_chain
        .as_ref()
        .context("DirectComposition needs a swap chain")?;
    let composition =
        DirectComposition::new(dxgi_device, hwnd).context("Creating DirectComposition")?;
    composition
        .set_swap_chain(swap_chain)
        .context("Setting swap chain for DirectComposition")?;
    Ok(Some(composition))
}

/// The color a window's frame starts from before the scene is drawn.
fn clear_color(background_appearance: WindowBackgroundAppearance) -> [f32; 4] {
    match background_appearance {
        WindowBackgroundAppearance::Opaque => [1.0f32; 4],
        _ => [0.0f32; 4],
    }
}

#[inline]
fn get_comp_device(dxgi_device: &IDXGIDevice) -> Result<IDCompositionDevice> {
    Ok(unsafe { DCompositionCreateDevice(dxgi_device)? })
}

fn create_swap_chain_for_composition(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    width: u32,
    height: u32,
    buffer_count: usize,
) -> Result<IDXGISwapChain1> {
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: buffer_count as u32,
        // Composition SwapChains only support the DXGI_SCALING_STRETCH Scaling.
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: DXGI_ALPHA_MODE_PREMULTIPLIED,
        Flags: 0,
    };
    Ok(unsafe { dxgi_factory.CreateSwapChainForComposition(device, &desc, None)? })
}

fn create_swap_chain(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    hwnd: HWND,
    width: u32,
    height: u32,
    buffer_count: usize,
) -> Result<IDXGISwapChain1> {
    use windows::Win32::Graphics::Dxgi::DXGI_MWA_NO_ALT_ENTER;

    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: buffer_count as u32,
        Scaling: DXGI_SCALING_NONE,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: DXGI_ALPHA_MODE_IGNORE,
        Flags: 0,
    };
    let swap_chain =
        unsafe { dxgi_factory.CreateSwapChainForHwnd(device, hwnd, &desc, None, None) }?;
    unsafe { dxgi_factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) }?;
    Ok(swap_chain)
}

#[inline]
fn create_resources(
    devices: &DirectXRendererDevices,
    swap_chain: Option<&IDXGISwapChain1>,
    width: u32,
    height: u32,
    depth_format: DXGI_FORMAT,
) -> Result<(
    ID3D11Texture2D,
    Option<ID3D11RenderTargetView>,
    ID3D11Texture2D,
    Option<ID3D11DepthStencilView>,
    D3D11_VIEWPORT,
)> {
    let (render_target, render_target_view) =
        create_render_target_and_its_view(swap_chain, &devices.device, width, height)?;
    let (depth_stencil_texture, depth_stencil_view) =
        create_depth_stencil_texture_and_view(&devices.device, width, height, depth_format)?;
    let viewport = set_viewport(&devices.device_context, width as f32, height as f32);
    Ok((
        render_target,
        render_target_view,
        depth_stencil_texture,
        depth_stencil_view,
        viewport,
    ))
}

#[inline]
fn create_render_target_and_its_view(
    swap_chain: Option<&IDXGISwapChain1>,
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<(ID3D11Texture2D, Option<ID3D11RenderTargetView>)> {
    let render_target: ID3D11Texture2D = match swap_chain {
        Some(swap_chain) => unsafe { swap_chain.GetBuffer(0) }?,
        None => {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: RENDER_TARGET_FORMAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let mut texture = None;
            unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
            texture.context("creating offscreen render target")?
        }
    };
    let mut render_target_view = None;
    unsafe { device.CreateRenderTargetView(&render_target, None, Some(&mut render_target_view))? };
    Ok((render_target, render_target_view))
}

#[inline]
fn set_viewport(device_context: &ID3D11DeviceContext, width: f32, height: f32) -> D3D11_VIEWPORT {
    let viewport = [D3D11_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: width,
        Height: height,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    }];
    unsafe { device_context.RSSetViewports(Some(&viewport)) };
    viewport[0]
}

#[inline]
fn create_depth_stencil_texture_and_view(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    depth_format: DXGI_FORMAT,
) -> Result<(ID3D11Texture2D, Option<ID3D11DepthStencilView>)> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: depth_format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_DEPTH_STENCIL.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.unwrap()
    };
    let mut view = None;
    unsafe { device.CreateDepthStencilView(&texture, None, Some(&mut view))? };
    Ok((texture, view))
}

#[inline]
fn create_rasterizer_state(device: &ID3D11Device) -> Result<ID3D11RasterizerState> {
    let desc = D3D11_RASTERIZER_DESC {
        FillMode: D3D11_FILL_SOLID,
        CullMode: D3D11_CULL_NONE,
        FrontCounterClockwise: false.into(),
        DepthBias: 0,
        DepthBiasClamp: 0.0,
        SlopeScaledDepthBias: 0.0,
        DepthClipEnable: true.into(),
        ScissorEnable: true.into(),
        MultisampleEnable: true.into(),
        AntialiasedLineEnable: false.into(),
    };
    let mut state = None;
    // SAFETY: the descriptor and output slot are valid for the duration of the call.
    unsafe { device.CreateRasterizerState(&desc, Some(&mut state))? };
    state.context("Creating rasterizer state returned no state")
}

// https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ns-d3d11-d3d11_blend_desc
#[inline]
fn create_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_opaque_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = false.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_depth_stencil_state(
    device: &ID3D11Device,
    write_mask: D3D11_DEPTH_WRITE_MASK,
) -> Result<ID3D11DepthStencilState> {
    let stencil_op = D3D11_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D11_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D11_STENCIL_OP_KEEP,
        StencilPassOp: D3D11_STENCIL_OP_KEEP,
        StencilFunc: D3D11_COMPARISON_ALWAYS,
    };
    let desc = D3D11_DEPTH_STENCIL_DESC {
        DepthEnable: true.into(),
        DepthWriteMask: write_mask,
        DepthFunc: D3D11_COMPARISON_GREATER,
        StencilEnable: false.into(),
        StencilReadMask: D3D11_DEFAULT_STENCIL_READ_MASK as u8,
        StencilWriteMask: D3D11_DEFAULT_STENCIL_WRITE_MASK as u8,
        FrontFace: stencil_op,
        BackFace: stencil_op,
    };
    unsafe {
        let mut state = None;
        device.CreateDepthStencilState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_blend_state_for_subpixel_rendering(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC1_COLOR;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC1_COLOR;
    // It does not make sense to draw transparent subpixel-rendered text, since it cannot be meaningfully alpha-blended onto anything else.
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].RenderTargetWriteMask =
        D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8 & !D3D11_COLOR_WRITE_ENABLE_ALPHA.0 as u8;

    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_vertex_shader(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11VertexShader> {
    unsafe {
        let mut shader = None;
        device.CreateVertexShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
fn create_fragment_shader(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11PixelShader> {
    unsafe {
        let mut shader = None;
        device.CreatePixelShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
fn create_constant_buffer<T>(device: &ID3D11Device) -> Result<Option<ID3D11Buffer>> {
    const { assert!(std::mem::size_of::<T>() != 0 && std::mem::size_of::<T>().is_multiple_of(16)) };
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: std::mem::size_of::<T>() as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer)
}

#[inline]
fn create_buffer(
    device: &ID3D11Device,
    element_size: usize,
    buffer_size: usize,
) -> Result<ID3D11Buffer> {
    let byte_width = element_size
        .checked_mul(buffer_size)
        .and_then(|size| u32::try_from(size).ok())
        .context("structured buffer size overflows u32")?;
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: u32::try_from(element_size)
            .context("structured buffer stride overflows u32")?,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer.unwrap())
}

#[inline]
fn create_buffer_view(
    device: &ID3D11Device,
    buffer: &ID3D11Buffer,
) -> Result<Option<ID3D11ShaderResourceView>> {
    let mut view = None;
    unsafe { device.CreateShaderResourceView(buffer, None, Some(&mut view)) }?;
    Ok(view)
}

#[inline]
fn update_buffer<T>(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    data: &[T],
) -> Result<()> {
    unsafe {
        let mut dest = std::mem::zeroed();
        device_context.Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut dest))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), dest.pData as _, data.len());
        device_context.Unmap(buffer, 0);
    }
    Ok(())
}

#[inline]
fn update_batch_start(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    first_instance: u32,
) -> Result<()> {
    update_buffer(
        device_context,
        buffer,
        &[BatchParams {
            start_index: first_instance,
            _padding: [0; 3],
        }],
    )
}

#[inline]
fn set_pipeline_state(
    device_context: &ID3D11DeviceContext,
    buffer_view: &[Option<ID3D11ShaderResourceView>],
    topology: D3D_PRIMITIVE_TOPOLOGY,
    vertex_shader: &ID3D11VertexShader,
    fragment_shader: &ID3D11PixelShader,
    blend_state: &ID3D11BlendState,
    depth_stencil_state: &ID3D11DepthStencilState,
) {
    unsafe {
        device_context.VSSetShaderResources(1, Some(buffer_view));
        device_context.PSSetShaderResources(1, Some(buffer_view));
        device_context.IASetPrimitiveTopology(topology);
        device_context.VSSetShader(vertex_shader, None);
        device_context.PSSetShader(fragment_shader, None);
        device_context.OMSetBlendState(blend_state, None, 0xFFFFFFFF);
        device_context.OMSetDepthStencilState(depth_stencil_state, 0);
    }
}

#[cfg(debug_assertions)]
fn report_live_objects(device: &ID3D11Device) -> Result<()> {
    let debug_device: ID3D11Debug = device.cast()?;
    unsafe {
        debug_device.ReportLiveDeviceObjects(D3D11_RLDO_DETAIL)?;
    }
    Ok(())
}

pub(crate) mod shader_resources {
    use anyhow::Result;

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub(crate) enum ShaderModule {
        Quad,
        OpaqueQuad,
        OpaqueGradient,
        Shadow,
        Underline,
        PathTile,
        MonochromeSprite,
        SubpixelSprite,
        PolychromeSprite,
    }

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub(crate) enum ShaderStage {
        Vertex,
        Fragment,
    }

    macro_rules! compiled_shader {
        ($name:literal) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".cso"))
        };
    }

    pub(crate) fn shader_bytes(module: ShaderModule, stage: ShaderStage) -> Result<&'static [u8]> {
        let bytes: &'static [u8] = match (module, stage) {
            (ShaderModule::Quad, ShaderStage::Vertex) => compiled_shader!("quad_vs"),
            (ShaderModule::Quad, ShaderStage::Fragment) => compiled_shader!("quad_ps"),
            (ShaderModule::OpaqueQuad, ShaderStage::Vertex) => compiled_shader!("opaque_quad_vs"),
            (ShaderModule::OpaqueQuad, ShaderStage::Fragment) => compiled_shader!("opaque_quad_ps"),
            (ShaderModule::OpaqueGradient, ShaderStage::Vertex) => {
                compiled_shader!("opaque_gradient_vs")
            }
            (ShaderModule::OpaqueGradient, ShaderStage::Fragment) => {
                compiled_shader!("opaque_gradient_ps")
            }
            (ShaderModule::Shadow, ShaderStage::Vertex) => compiled_shader!("shadow_vs"),
            (ShaderModule::Shadow, ShaderStage::Fragment) => compiled_shader!("shadow_ps"),
            (ShaderModule::Underline, ShaderStage::Vertex) => compiled_shader!("underline_vs"),
            (ShaderModule::Underline, ShaderStage::Fragment) => compiled_shader!("underline_ps"),
            (ShaderModule::PathTile, ShaderStage::Vertex) => compiled_shader!("path_tile_vs"),
            (ShaderModule::PathTile, ShaderStage::Fragment) => compiled_shader!("path_tile_ps"),
            (ShaderModule::MonochromeSprite, ShaderStage::Vertex) => {
                compiled_shader!("monochrome_sprite_vs")
            }
            (ShaderModule::MonochromeSprite, ShaderStage::Fragment) => {
                compiled_shader!("monochrome_sprite_ps")
            }
            (ShaderModule::SubpixelSprite, ShaderStage::Vertex) => {
                compiled_shader!("subpixel_sprite_vs")
            }
            (ShaderModule::SubpixelSprite, ShaderStage::Fragment) => {
                compiled_shader!("subpixel_sprite_ps")
            }
            (ShaderModule::PolychromeSprite, ShaderStage::Vertex) => {
                compiled_shader!("polychrome_sprite_vs")
            }
            (ShaderModule::PolychromeSprite, ShaderStage::Fragment) => {
                compiled_shader!("polychrome_sprite_ps")
            }
        };
        // The build script emits empty placeholders when it cannot run fxc.exe.
        anyhow::ensure!(
            !bytes.is_empty(),
            "gpui_renderer_d3d11 was built without compiled shaders; see build.rs"
        );
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, Bounds, ContentMask, Corners, Edges, PathBuilder, Point, ScaledPixels,
    };
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    use windows::core::{GUID, IUnknown, Interface};

    const TEST_CLEAR_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

    fn test_renderer(width: i32, height: i32) -> Result<D3D11Renderer> {
        let devices = DirectXDevices::new()?;
        let font_params = FontRenderingParams {
            gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
            grayscale_enhanced_contrast: 1.0,
            subpixel_enhanced_contrast: 0.5,
            is_bgr: false,
        };
        let mut renderer = D3D11Renderer::new_offscreen(&devices, font_params)?;
        renderer.try_resize(Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        })?;
        Ok(renderer)
    }

    fn scaled_bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        }
    }

    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: gpui::Hsla) -> Quad {
        let bounds = scaled_bounds(x, y, width, height);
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

    fn test_shadow(x: f32, y: f32) -> Shadow {
        let bounds = scaled_bounds(x, y, 16.0, 16.0);
        Shadow {
            order: 0,
            blur_radius: 2.0.into(),
            bounds,
            corner_radii: Corners::default(),
            content_mask: ContentMask { bounds },
            color: gpui::black().opacity(0.5),
            shape_bounds: bounds,
            shape_corner_radii: Corners::default(),
            inset: false.into(),
            corner_curve: Default::default(),
            pad: 0,
        }
    }

    fn triangle_path(offset_x: f32, mask: ContentMask<gpui::Pixels>) -> Result<PaintedPath> {
        let mut builder = PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(offset_x), gpui::px(0.0)));
        builder.line_to(gpui::point(gpui::px(offset_x + 24.0), gpui::px(0.0)));
        builder.line_to(gpui::point(gpui::px(offset_x + 12.0), gpui::px(24.0)));
        builder.close();
        Ok(PaintedPath::new(
            builder.build()?,
            1.0,
            mask,
            gpui::blue().into(),
        ))
    }

    #[test]
    fn instance_buffers_shrink_after_sustained_low_usage() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        let path_mask = ContentMask {
            bounds: Bounds {
                origin: gpui::point(gpui::px(0.0), gpui::px(0.0)),
                size: gpui::size(gpui::px(64.0), gpui::px(64.0)),
            },
        };

        let mut spike_scene = Scene::default();
        for i in 0..4_000u32 {
            let mut quad = solid_quad(
                (i % 32) as f32,
                ((i / 32) % 32) as f32,
                16.0,
                16.0,
                gpui::red(),
            );
            quad.order = i;
            spike_scene.insert_primitive(quad);
        }
        for i in 0..64u32 {
            let mut shadow = test_shadow((i % 32) as f32, 0.0);
            shadow.order = i;
            spike_scene.insert_primitive(shadow);
        }
        for i in 0..120u32 {
            spike_scene.insert_primitive(triangle_path((i % 32) as f32, path_mask)?);
        }
        spike_scene.finish();

        renderer.render(&spike_scene, TEST_CLEAR_COLOR)?;
        assert_eq!(renderer.pipelines.quad_pipeline.instances.capacity, 4_096);
        assert_eq!(renderer.pipelines.shadow_pipeline.instances.capacity, 64);
        assert!(renderer.pipelines.path_tile_pipeline.instances.capacity > 64);
        assert!(renderer.pipelines.path_curves.capacity > 256);
        assert!(renderer.pipelines.path_paints.capacity > 64);

        let mut small_scene = Scene::default();
        small_scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 64.0, gpui::blue()));
        small_scene.finish();

        let mut single_path_scene = Scene::default();
        single_path_scene.insert_primitive(triangle_path(8.0, path_mask)?);
        single_path_scene.finish();

        renderer.render(&small_scene, TEST_CLEAR_COLOR)?;
        let expected_image = renderer.read_render_target(WindowBackgroundAppearance::Opaque)?;
        for _ in 0..29 {
            renderer.render(&small_scene, TEST_CLEAR_COLOR)?;
        }
        assert_eq!(renderer.pipelines.quad_pipeline.instances.capacity, 4_096);

        let mut medium_scene = Scene::default();
        for i in 0..1_500u32 {
            let mut quad = solid_quad(0.0, 0.0, 16.0, 16.0, gpui::green());
            quad.order = i;
            medium_scene.insert_primitive(quad);
        }
        medium_scene.finish();
        renderer.render(&medium_scene, TEST_CLEAR_COLOR)?;
        assert_eq!(renderer.pipelines.quad_pipeline.instances.capacity, 4_096);

        for _ in 0..(INSTANCE_BUFFER_SHRINK_FRAMES - 1) {
            renderer.render(&small_scene, TEST_CLEAR_COLOR)?;
        }
        // Quads had their streak reset by `medium_scene`, while unused shadow and
        // path buffers crossed the low-usage window and already shrank back.
        assert_eq!(renderer.pipelines.quad_pipeline.instances.capacity, 4_096);
        assert_eq!(renderer.pipelines.shadow_pipeline.instances.capacity, 4);
        assert_eq!(renderer.pipelines.path_tile_pipeline.instances.capacity, 64);
        assert_eq!(renderer.pipelines.path_curves.capacity, 256);
        assert_eq!(renderer.pipelines.path_paints.capacity, 64);

        renderer.render(&small_scene, TEST_CLEAR_COLOR)?;
        assert_eq!(renderer.pipelines.quad_pipeline.instances.capacity, 64);
        let shrunk_image = renderer.read_render_target(WindowBackgroundAppearance::Opaque)?;
        assert!(shrunk_image == expected_image);

        // Drawing paths again after the path buffers shrank rebinds slots 2..=3 cleanly.
        renderer.render(&single_path_scene, TEST_CLEAR_COLOR)?;
        let path_image = renderer.read_render_target(WindowBackgroundAppearance::Opaque)?;
        assert!(path_image != expected_image);
        assert!(path_image.pixels().iter().any(|pixel| pixel[0] > 0));
        Ok(())
    }

    #[test]
    fn instance_buffer_shrinks_to_twice_peak_low_usage() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;

        let mut spike_scene = Scene::default();
        for i in 0..4_000u32 {
            let mut quad = solid_quad(0.0, 0.0, 16.0, 16.0, gpui::red());
            quad.order = i;
            spike_scene.insert_primitive(quad);
        }
        spike_scene.finish();
        renderer.render(&spike_scene, TEST_CLEAR_COLOR)?;
        assert_eq!(renderer.pipelines.quad_pipeline.instances.capacity, 4_096);

        let mut small_scene = Scene::default();
        small_scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 64.0, gpui::blue()));
        small_scene.finish();

        let mut peak_low_scene = Scene::default();
        for i in 0..200u32 {
            let mut quad = solid_quad(0.0, 0.0, 16.0, 16.0, gpui::green());
            quad.order = i;
            peak_low_scene.insert_primitive(quad);
        }
        peak_low_scene.finish();

        for frame in 0..INSTANCE_BUFFER_SHRINK_FRAMES {
            let scene = if frame == 10 {
                &peak_low_scene
            } else {
                &small_scene
            };
            renderer.render(scene, TEST_CLEAR_COLOR)?;
        }
        // Peak low usage was 200 quads, so target is next_power_of_two(200 * 2) = 512.
        assert_eq!(renderer.pipelines.quad_pipeline.instances.capacity, 512);

        for _ in 0..INSTANCE_BUFFER_SHRINK_FRAMES {
            renderer.render(&small_scene, TEST_CLEAR_COLOR)?;
        }
        assert_eq!(renderer.pipelines.quad_pipeline.instances.capacity, 64);
        Ok(())
    }

    #[test]
    fn shrinking_unused_path_buffers_unbinds_them_from_context() -> Result<()> {
        const MARKER: GUID = GUID::from_u128(0x9b5a61f3_8d21_44a2_91de_6c2e4b018f77);

        let mut renderer = test_renderer(64, 64)?;
        let path_mask = ContentMask {
            bounds: Bounds {
                origin: gpui::point(gpui::px(0.0), gpui::px(0.0)),
                size: gpui::size(gpui::px(64.0), gpui::px(64.0)),
            },
        };
        let mut spike_scene = Scene::default();
        for i in 0..120u32 {
            spike_scene.insert_primitive(triangle_path((i % 32) as f32, path_mask)?);
        }
        spike_scene.finish();
        renderer.render(&spike_scene, TEST_CLEAR_COLOR)?;
        assert!(renderer.pipelines.path_curves.capacity > 256);

        // SAFETY: the call has no preconditions.
        let marker: IUnknown = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }?.cast()?;
        let reference_count = || {
            let reference = std::mem::ManuallyDrop::new(marker.clone());
            // SAFETY: this releases the reference that `clone` just added.
            unsafe { (Interface::vtable(&*reference).Release)(Interface::as_raw(&*reference)) }
        };
        let unmarked = reference_count();
        // SAFETY: the SRV is a live COM object belonging to this device.
        unsafe {
            renderer
                .pipelines
                .path_curves
                .view
                .as_ref()
                .expect("path_curves should have an SRV")
                .SetPrivateDataInterface(&MARKER, &marker)?;
        }
        assert!(reference_count() > unmarked);

        let empty_scene = Scene::default();
        for _ in 0..INSTANCE_BUFFER_SHRINK_FRAMES {
            renderer.render(&empty_scene, TEST_CLEAR_COLOR)?;
        }
        assert_eq!(renderer.pipelines.path_curves.capacity, 256);

        // Verify slots 2..=3 were unbound on the immediate context so the old SRV is released.
        let context = &renderer
            .devices
            .as_ref()
            .expect("devices missing")
            .device_context;
        let mut vs_views = [None, None];
        let mut ps_views = [None, None];
        // SAFETY: the immediate context is live and both slices hold two output slots.
        unsafe {
            context.VSGetShaderResources(2, Some(&mut vs_views));
            context.PSGetShaderResources(2, Some(&mut ps_views));
        }
        assert!(vs_views.iter().all(Option::is_none));
        assert!(ps_views.iter().all(Option::is_none));

        renderer.flush();
        assert_eq!(reference_count(), unmarked);
        Ok(())
    }
}
