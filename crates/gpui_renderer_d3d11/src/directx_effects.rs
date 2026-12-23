//! Runs [`gpui::BackdropEffect`]s: copies the frame below each effect, then runs its compute and draw steps.
//!
//! Naga translates the WGSL of each entry point to HLSL when an effect first uses it, and `D3DCompile` builds it. That
//! can take half a second for a large shader, so an effect's shaders are built in parallel and shared by all windows.

use std::{
    collections::HashMap,
    ffi::CString,
    rc::{Rc, Weak},
    slice,
    sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError},
};

use anyhow::{Context, Result};
use gpui::{
    Bounds, EffectBinding, EffectBlend, EffectContents, EffectFormat, EffectImage, EffectShader,
    EffectStep, EffectTarget, EffectTexture, PlacedEffect, ScaledPixels, effect_scissor,
};
use naga::{ShaderStage, back::hlsl};
use windows::{
    Win32::{
        Foundation::RECT,
        Graphics::{
            Direct3D::{
                D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
                D3D11_SRV_DIMENSION_BUFFEREX, D3D11_SRV_DIMENSION_TEXTURE2D,
                Fxc::{D3DCOMPILE_ENABLE_STRICTNESS, D3DCompile},
                ID3DBlob,
            },
            Direct3D11::*,
            Dxgi::Common::{
                DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8_UNORM,
                DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT,
                DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC,
            },
        },
    },
    core::PCSTR,
};

use crate::directx_devices::max_texture_dimension;

/// While the temporary textures take more than this, only those of the latest frame are kept.
const POOL_BYTES: u64 = 128 << 20;
/// How many frames a temporary texture or buffer survives without being used.
const IDLE_FRAMES: u64 = 2;
const MIN_BUFFER_BYTES: usize = 256;
const MAX_UNIFORM_BYTES: usize = D3D11_REQ_CONSTANT_BUFFER_ELEMENT_COUNT as usize * 16;
const MAX_STORAGE_BYTES: usize = 128 << 20;

/// Whether `device` can run compute shaders that write textures.
pub(crate) fn supports_effects(device: &ID3D11Device) -> bool {
    // SAFETY: the device is a live COM object.
    unsafe { device.GetFeatureLevel() }.0 >= D3D_FEATURE_LEVEL_11_0.0
}

/// The frame that effects read and draw to.
pub(crate) struct EffectFrame<'a> {
    pub(crate) texture: &'a ID3D11Texture2D,
    pub(crate) view: &'a ID3D11RenderTargetView,
    pub(crate) size: [u32; 2],
}

/// The device objects that effects share with the rest of the renderer.
pub(crate) struct EffectContext<'a> {
    pub(crate) device: &'a ID3D11Device,
    pub(crate) context: &'a ID3D11DeviceContext,
    /// Tests the scissor and culls nothing.
    pub(crate) rasterizer: &'a ID3D11RasterizerState,
    /// Filters linearly and clamps to the edge.
    pub(crate) sampler: &'a ID3D11SamplerState,
}

/// GPU objects for backdrop effects, reused across frames.
#[derive(Default)]
pub(crate) struct DirectXEffects {
    draws: HashMap<(*const str, &'static str, &'static str), Result<Pipeline, String>>,
    computes: HashMap<(*const str, &'static str), Result<Pipeline, String>>,
    source_over: Option<ID3D11BlendState>,
    /// A texture is free while nothing else holds it.
    pool: Vec<Pooled<PoolKey, Texture>>,
    buffers: Vec<Pooled<BufferKey, Buffer>>,
    images: HashMap<*const EffectImage, CachedImage>,
    frame: u64,
}

/// An entry point of an [`EffectShader`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct EntryPoint {
    source: &'static str,
    stage: ShaderStage,
    name: &'static str,
    /// The fragment shader that a vertex shader is used with. Its inputs must match the outputs.
    fragment: Option<&'static str>,
}

/// The bytecode of an entry point and where it expects its bindings.
struct Code {
    bytes: Vec<u8>,
    slots: Vec<Slot>,
}

type CodeCache = HashMap<EntryPoint, Result<Arc<Code>, String>>;

fn code_cache() -> MutexGuard<'static, CodeCache> {
    static CACHE: LazyLock<Mutex<CodeCache>> = LazyLock::new(Default::default);
    CACHE.lock().unwrap_or_else(PoisonError::into_inner)
}

impl EntryPoint {
    fn compute(shader: &EffectShader, name: &'static str) -> Self {
        Self {
            source: shader.source,
            stage: ShaderStage::Compute,
            name,
            fragment: None,
        }
    }

    fn draw(shader: &EffectShader, vertex: &'static str, fragment: &'static str) -> [Self; 2] {
        let source = shader.source;
        [
            Self {
                source,
                stage: ShaderStage::Vertex,
                name: vertex,
                fragment: Some(fragment),
            },
            Self {
                source,
                stage: ShaderStage::Fragment,
                name: fragment,
                fragment: None,
            },
        ]
    }

    /// Compiles the entry points that aren't cached yet, each on its own thread.
    fn compile_all(mut entry_points: Vec<Self>) {
        {
            let cache = code_cache();
            let mut seen = std::collections::HashSet::new();
            entry_points.retain(|entry| !cache.contains_key(entry) && seen.insert(*entry));
        }
        std::thread::scope(|scope| {
            for entry in entry_points {
                scope.spawn(move || {
                    let code = entry
                        .compile()
                        .map(Arc::new)
                        .map_err(|error| format!("{error:#}"));
                    code_cache().insert(entry, code);
                });
            }
        });
    }

    fn code(self) -> Result<Arc<Code>> {
        let cached = code_cache().get(&self).cloned();
        cached
            .context("the shader wasn't compiled")?
            .map_err(anyhow::Error::msg)
    }

    fn compile(self) -> Result<Code> {
        let module = Module::parse(self.source)?;
        let (bytes, slots) = compile(&module, self.stage, self.name, self.fragment)?;
        Ok(Code { bytes, slots })
    }
}

struct Module {
    module: naga::Module,
    info: naga::valid::ModuleInfo,
}

#[derive(Clone)]
enum Pipeline {
    Draw {
        vertex: Rc<Stage<ID3D11VertexShader>>,
        fragment: Rc<Stage<ID3D11PixelShader>>,
    },
    Compute(Rc<Stage<ID3D11ComputeShader>>),
}

struct Stage<T> {
    shader: T,
    slots: Vec<Slot>,
}

/// Where a shader stage expects one of a step's bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
    binding: usize,
    kind: SlotKind,
    register: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotKind {
    Texture,
    Storage,
    Uniform,
    Sampler,
    Target,
}

impl SlotKind {
    fn accepts(self, binding: &EffectBinding) -> bool {
        self == match binding {
            EffectBinding::Frame
            | EffectBinding::Texture(_)
            | EffectBinding::TextureMip(..)
            | EffectBinding::Image(_) => Self::Texture,
            EffectBinding::LinearSampler => Self::Sampler,
            EffectBinding::Uniform(_) => Self::Uniform,
            EffectBinding::Storage(_) => Self::Storage,
            EffectBinding::Target => Self::Target,
        }
    }
}

struct Pooled<K, T> {
    key: K,
    object: Rc<T>,
    last_used: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum PoolKey {
    Intermediate(EffectTexture),
    /// A copy of the frame. Only the parts below effects are kept up to date.
    Snapshot([u32; 2]),
}

impl PoolKey {
    fn bytes(self) -> u64 {
        let (size, mips, texel) = match self {
            Self::Intermediate(texture) => (
                texture.size,
                texture.mip_levels,
                texture.format.bytes_per_texel(),
            ),
            Self::Snapshot(size) => (size, 1, 4),
        };
        (0..mips)
            .map(|mip| {
                let [width, height] = mip_size(size, mip).map(u64::from);
                width * height * u64::from(texel)
            })
            .sum()
    }
}

#[derive(Clone, Copy, PartialEq)]
struct BufferKey {
    /// Bindings of one step never share a buffer.
    binding: usize,
    is_uniform: bool,
    capacity: usize,
}

struct Buffer {
    buffer: ID3D11Buffer,
    /// `None` for uniform buffers.
    view: Option<ID3D11ShaderResourceView>,
}

struct Texture {
    texture: ID3D11Texture2D,
    size: [u32; 2],
    /// Reads all mip levels.
    view: ID3D11ShaderResourceView,
    levels: Vec<Level>,
}

struct Level {
    view: ID3D11ShaderResourceView,
    /// `None` for textures that steps can't write.
    target: Option<(ID3D11RenderTargetView, ID3D11UnorderedAccessView)>,
}

struct CachedImage {
    owner: Weak<EffectImage>,
    texture: Rc<Texture>,
}

/// What a step's bindings can refer to.
struct Sources<'a> {
    textures: &'a [Rc<Texture>],
    snapshot: Option<&'a Texture>,
    /// The image that the steps belong to.
    image: Option<&'a Texture>,
}

impl Sources<'_> {
    fn level(&self, target: EffectTarget) -> Result<(&Texture, u32, &Level)> {
        let (texture, mip) = match target {
            EffectTarget::Texture { index, mip } => (self.texture(index)?, mip),
            EffectTarget::Image => (self.image.context("no image to write")?, 0),
            EffectTarget::Frame => anyhow::bail!("the frame isn't an effect texture"),
        };
        let level = texture
            .levels
            .get(mip as usize)
            .context("no such mip level")?;
        Ok((texture, mip, level))
    }

    fn texture(&self, index: usize) -> Result<&Texture> {
        Ok(self.textures.get(index).context("no such effect texture")?)
    }
}

enum Resource {
    View(ID3D11ShaderResourceView),
    Uniform(ID3D11Buffer),
    Sampler(ID3D11SamplerState),
    Target(ID3D11UnorderedAccessView),
}

impl DirectXEffects {
    /// Starts a frame, dropping what the last frames didn't use.
    pub(crate) fn begin_frame(&mut self) {
        self.frame += 1;
        let frame = self.frame;
        let bytes: u64 = self.pool.iter().map(|pooled| pooled.key.bytes()).sum();
        let idle = if bytes > POOL_BYTES { 1 } else { IDLE_FRAMES };
        self.pool.retain(|pooled| pooled.last_used + idle >= frame);
        self.buffers
            .retain(|pooled| pooled.last_used + IDLE_FRAMES >= frame);
        self.images
            .retain(|_, image| image.owner.strong_count() > 0);
    }

    /// Runs an effect over `frame`. One that can't be prepared is logged and left out.
    ///
    /// Leaves no render target bound, and changes the shaders, their resources, the viewport, the scissor and the
    /// output merger's state.
    pub(crate) fn run(
        &mut self,
        gpu: &EffectContext<'_>,
        frame: &EffectFrame<'_>,
        placed: &PlacedEffect,
    ) -> Result<()> {
        let effect = &placed.effect;
        let pipelines = match self.prepare(gpu, &effect.textures, None, &effect.steps) {
            Ok(pipelines) => pipelines,
            Err(error) => {
                log::error!("skipping a backdrop effect: {error:#}");
                return Ok(());
            }
        };
        let textures = self.allocate(gpu.device, &effect.textures)?;
        let snapshot = effect
            .steps
            .iter()
            .any(EffectStep::reads_frame)
            .then(|| self.acquire(gpu.device, PoolKey::Snapshot(frame.size)))
            .transpose()?;
        let sources = Sources {
            textures: &textures,
            snapshot: snapshot.as_deref(),
            image: None,
        };
        // The part of the frame that changed since it was last copied to the snapshot.
        let mut stale = Some(effect.bounds);
        for (step, pipeline) in effect.steps.iter().zip(&pipelines) {
            if step.reads_frame()
                && let Some(snapshot) = &snapshot
                && let Some(area) = stale.take()
            {
                copy_area(gpu.context, frame, snapshot, area);
            }
            self.run_step(gpu, step, pipeline, &sources, Some((frame, placed)))?;
            if let EffectStep::Draw {
                target: EffectTarget::Frame,
                area: Some(area),
                ..
            } = step
            {
                stale = Some(stale.map_or(*area, |stale| stale.union(area)));
            }
        }
        Ok(())
    }

    /// Checks `steps` and builds the pipelines and images that they need.
    fn prepare(
        &mut self,
        gpu: &EffectContext<'_>,
        textures: &[EffectTexture],
        image: Option<EffectFormat>,
        steps: &[EffectStep],
    ) -> Result<Vec<Pipeline>> {
        validate(gpu.device, textures, image, steps)?;
        self.compile_missing(steps);
        steps
            .iter()
            .map(|step| {
                for binding in step.bindings() {
                    if let EffectBinding::Image(image) = binding {
                        self.prepare_image(gpu, image)?;
                    }
                }
                let (pipeline, label) = match step {
                    EffectStep::Compute { shader, entry, .. } => (
                        self.compute_pipeline(gpu.device, shader, entry)?,
                        shader.label,
                    ),
                    EffectStep::Draw {
                        shader,
                        vertex,
                        fragment,
                        blend,
                        ..
                    } => {
                        if *blend == EffectBlend::SourceOver && self.source_over.is_none() {
                            self.source_over = Some(source_over_blend_state(gpu.device)?);
                        }
                        (
                            self.draw_pipeline(gpu.device, shader, vertex, fragment)?,
                            shader.label,
                        )
                    }
                };
                pipeline
                    .check_bindings(step.bindings())
                    .with_context(|| label)?;
                Ok(pipeline)
            })
            .collect()
    }

    /// Builds the shaders of the pipelines that `steps` still lack, at the same time.
    fn compile_missing(&self, steps: &[EffectStep]) {
        let mut entry_points = Vec::new();
        for step in steps {
            match step {
                EffectStep::Compute { shader, entry, .. } => {
                    let key = (std::ptr::from_ref(shader.source), *entry);
                    if !self.computes.contains_key(&key) {
                        entry_points.push(EntryPoint::compute(shader, entry));
                    }
                }
                EffectStep::Draw {
                    shader,
                    vertex,
                    fragment,
                    ..
                } => {
                    let key = (std::ptr::from_ref(shader.source), *vertex, *fragment);
                    if !self.draws.contains_key(&key) {
                        entry_points.extend(EntryPoint::draw(shader, vertex, fragment));
                    }
                }
            }
        }
        if !entry_points.is_empty() {
            EntryPoint::compile_all(entry_points);
        }
    }

    fn prepare_image(&mut self, gpu: &EffectContext<'_>, image: &Rc<EffectImage>) -> Result<()> {
        let key = Rc::as_ptr(image);
        if self.images.contains_key(&key) {
            return Ok(());
        }
        let description = image.texture;
        validate_texture(gpu.device, &description)?;
        let texture = match &image.contents {
            EffectContents::Pixels(pixels) => {
                Rc::new(Texture::with_pixels(gpu.device, &description, pixels)?)
            }
            EffectContents::Steps { textures, steps } => {
                anyhow::ensure!(
                    steps
                        .iter()
                        .all(|step| !step.reads_frame() && step.target() != EffectTarget::Frame),
                    "an effect image can't use the frame"
                );
                let pipelines = self.prepare(gpu, textures, Some(description.format), steps)?;
                let texture = Rc::new(Texture::writable(gpu.device, &description)?);
                let textures = self.allocate(gpu.device, textures)?;
                let sources = Sources {
                    textures: &textures,
                    snapshot: None,
                    image: Some(&texture),
                };
                for (step, pipeline) in steps.iter().zip(&pipelines) {
                    self.run_step(gpu, step, pipeline, &sources, None)?;
                }
                texture
            }
        };
        self.images.insert(
            key,
            CachedImage {
                owner: Rc::downgrade(image),
                texture,
            },
        );
        Ok(())
    }

    fn allocate(
        &mut self,
        device: &ID3D11Device,
        descriptions: &[EffectTexture],
    ) -> Result<Vec<Rc<Texture>>> {
        descriptions
            .iter()
            .map(|description| self.acquire(device, PoolKey::Intermediate(*description)))
            .collect()
    }

    fn acquire(&mut self, device: &ID3D11Device, key: PoolKey) -> Result<Rc<Texture>> {
        let frame = self.frame;
        if let Some(pooled) = self
            .pool
            .iter_mut()
            .find(|pooled| pooled.key == key && Rc::strong_count(&pooled.object) == 1)
        {
            pooled.last_used = frame;
            return Ok(pooled.object.clone());
        }
        let texture = Rc::new(match key {
            PoolKey::Intermediate(description) => Texture::writable(device, &description)?,
            PoolKey::Snapshot(size) => Texture::new(
                device,
                size,
                1,
                DXGI_FORMAT_B8G8R8A8_UNORM,
                D3D11_USAGE_DEFAULT,
                false,
                None,
            )?,
        });
        self.pool.push(Pooled {
            key,
            object: texture.clone(),
            last_used: frame,
        });
        Ok(texture)
    }

    /// Runs a step that [`Self::prepare`] accepted. `frame` is `None` for the steps of an image.
    fn run_step(
        &mut self,
        gpu: &EffectContext<'_>,
        step: &EffectStep,
        pipeline: &Pipeline,
        sources: &Sources<'_>,
        frame: Option<(&EffectFrame<'_>, &PlacedEffect)>,
    ) -> Result<()> {
        match (step, pipeline) {
            (EffectStep::Compute { workgroups, .. }, Pipeline::Compute(stage)) => {
                let resources = self.resolve(gpu, step, sources)?;
                bind(gpu.context, ShaderStage::Compute, &stage.slots, &resources);
                // SAFETY: the shader and everything bound belong to the context's device. The views are unbound
                // again, so that later steps can bind the same textures in another way.
                unsafe {
                    gpu.context.CSSetShader(&stage.shader, None);
                    gpu.context.Dispatch(workgroups[0], workgroups[1], 1);
                }
                unbind(gpu.context, ShaderStage::Compute, &stage.slots);
                Ok(())
            }
            (
                EffectStep::Draw {
                    target,
                    blend,
                    vertices,
                    area,
                    ..
                },
                Pipeline::Draw { vertex, fragment },
            ) => {
                let (view, [width, height], clip) = match target {
                    EffectTarget::Frame => {
                        let (frame, placed) = frame.context("the frame isn't available")?;
                        (frame.view, frame.size, Some(&placed.clip))
                    }
                    target => {
                        let (texture, mip, level) = sources.level(*target)?;
                        let (view, _) = level.target.as_ref().context("a read-only texture")?;
                        (view, mip_size(texture.size, mip), None)
                    }
                };
                let scissor = match area {
                    Some(area) => effect_scissor(*area, clip, width, height),
                    None => {
                        // SAFETY: the view belongs to the context's device.
                        unsafe { gpu.context.ClearRenderTargetView(view, &[0.; 4]) };
                        Some([0, 0, width, height])
                    }
                };
                let Some([x, y, scissor_width, scissor_height]) = scissor else {
                    return Ok(());
                };
                let resources = self.resolve(gpu, step, sources)?;
                let context = gpu.context;
                let blend = match blend {
                    EffectBlend::Replace => None,
                    EffectBlend::SourceOver => self.source_over.as_ref(),
                };
                // SAFETY: every object belongs to the context's device, and the slices outlive their calls.
                unsafe {
                    context.OMSetRenderTargets(Some(&[Some(view.clone())]), None);
                    context.OMSetBlendState(blend, None, u32::MAX);
                    context.OMSetDepthStencilState(None, 0);
                    context.RSSetState(gpu.rasterizer);
                    context.RSSetViewports(Some(&[D3D11_VIEWPORT {
                        Width: width as f32,
                        Height: height as f32,
                        MaxDepth: 1.,
                        ..Default::default()
                    }]));
                    context.RSSetScissorRects(Some(&[RECT {
                        left: x as i32,
                        top: y as i32,
                        right: (x + scissor_width) as i32,
                        bottom: (y + scissor_height) as i32,
                    }]));
                    context.IASetInputLayout(None);
                    context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    context.VSSetShader(&vertex.shader, None);
                    context.PSSetShader(&fragment.shader, None);
                }
                bind(context, ShaderStage::Vertex, &vertex.slots, &resources);
                bind(context, ShaderStage::Fragment, &fragment.slots, &resources);
                let drawn = draw_vertices(gpu, vertices.start, vertices.len() as u32);
                unbind(context, ShaderStage::Vertex, &vertex.slots);
                unbind(context, ShaderStage::Fragment, &fragment.slots);
                // SAFETY: unbinding takes no resources. The next step may read what this one drew.
                unsafe { context.OMSetRenderTargets(None, None) };
                drawn
            }
            _ => anyhow::bail!("the pipeline belongs to another kind of step"),
        }
    }

    /// The step's resources, in the order of its bindings.
    fn resolve(
        &mut self,
        gpu: &EffectContext<'_>,
        step: &EffectStep,
        sources: &Sources<'_>,
    ) -> Result<Vec<Resource>> {
        step.bindings()
            .iter()
            .enumerate()
            .map(|(index, binding)| {
                Ok(match binding {
                    EffectBinding::Frame => Resource::View(
                        sources
                            .snapshot
                            .context("the frame isn't available")?
                            .view
                            .clone(),
                    ),
                    EffectBinding::Texture(texture) => {
                        Resource::View(sources.texture(*texture)?.view.clone())
                    }
                    EffectBinding::TextureMip(index, mip) => {
                        let target = EffectTarget::Texture {
                            index: *index,
                            mip: *mip,
                        };
                        Resource::View(sources.level(target)?.2.view.clone())
                    }
                    EffectBinding::Image(image) => Resource::View(
                        self.images
                            .get(&Rc::as_ptr(image))
                            .context("effect image wasn't prepared")?
                            .texture
                            .view
                            .clone(),
                    ),
                    EffectBinding::LinearSampler => Resource::Sampler(gpu.sampler.clone()),
                    EffectBinding::Uniform(values) => {
                        Resource::Uniform(self.upload(gpu, index, true, values)?.buffer.clone())
                    }
                    EffectBinding::Storage(values) => Resource::View(
                        self.upload(gpu, index, false, values)?
                            .view
                            .clone()
                            .context("a storage buffer has a view")?,
                    ),
                    EffectBinding::Target => {
                        let (_, _, level) = sources.level(step.target())?;
                        let (_, view) = level.target.as_ref().context("a read-only texture")?;
                        Resource::Target(view.clone())
                    }
                })
            })
            .collect()
    }

    /// Writes `values` to a buffer for one step. Discarding its old contents lets the next step use it again.
    fn upload(
        &mut self,
        gpu: &EffectContext<'_>,
        binding: usize,
        is_uniform: bool,
        values: &[f32],
    ) -> Result<Rc<Buffer>> {
        let key = BufferKey {
            binding,
            is_uniform,
            capacity: size_of_val(values)
                .max(MIN_BUFFER_BYTES)
                .next_power_of_two(),
        };
        let buffer = match self.buffers.iter_mut().find(|pooled| pooled.key == key) {
            Some(pooled) => {
                pooled.last_used = self.frame;
                pooled.object.clone()
            }
            None => {
                let object = Rc::new(Buffer::new(gpu.device, is_uniform, key.capacity)?);
                self.buffers.push(Pooled {
                    key,
                    object: object.clone(),
                    last_used: self.frame,
                });
                object
            }
        };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: `Map` gives write access to the buffer's `capacity` bytes until `Unmap`. `values` takes at most
        // that much, and the rest is cleared so that no shader sees what was there before.
        unsafe {
            gpu.context.Map(
                &buffer.buffer,
                0,
                D3D11_MAP_WRITE_DISCARD,
                0,
                Some(&mut mapped),
            )?;
            let target = mapped.pData.cast::<u8>();
            let length = size_of_val(values);
            std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), target, length);
            std::ptr::write_bytes(target.add(length), 0, key.capacity - length);
            gpu.context.Unmap(&buffer.buffer, 0);
        }
        Ok(buffer)
    }

    fn compute_pipeline(
        &mut self,
        device: &ID3D11Device,
        shader: &EffectShader,
        entry: &'static str,
    ) -> Result<Pipeline> {
        let key = (std::ptr::from_ref(shader.source), entry);
        if let Some(pipeline) = self.computes.get(&key) {
            return pipeline.clone().map_err(anyhow::Error::msg);
        }
        let pipeline = EntryPoint::compute(shader, entry)
            .code()
            .and_then(|code| {
                let mut compiled = None;
                // SAFETY: `code` is compute shader bytecode from `D3DCompile`.
                unsafe { device.CreateComputeShader(&code.bytes, None, Some(&mut compiled))? };
                Ok(Pipeline::Compute(Rc::new(Stage {
                    shader: compiled.context("creating a compute shader")?,
                    slots: code.slots.clone(),
                })))
            })
            .map_err(|error| format!("{}: {entry}: {error:#}", shader.label));
        self.computes.insert(key, pipeline.clone());
        pipeline.map_err(anyhow::Error::msg)
    }

    fn draw_pipeline(
        &mut self,
        device: &ID3D11Device,
        shader: &EffectShader,
        vertex: &'static str,
        fragment: &'static str,
    ) -> Result<Pipeline> {
        let key = (std::ptr::from_ref(shader.source), vertex, fragment);
        if let Some(pipeline) = self.draws.get(&key) {
            return pipeline.clone().map_err(anyhow::Error::msg);
        }
        let pipeline = new_draw_pipeline(device, shader, vertex, fragment)
            .map_err(|error| format!("{}: {vertex}, {fragment}: {error:#}", shader.label));
        self.draws.insert(key, pipeline.clone());
        pipeline.map_err(anyhow::Error::msg)
    }
}

impl Pipeline {
    fn check_bindings(&self, bindings: &[EffectBinding]) -> Result<()> {
        let (first, second) = match self {
            Self::Draw { vertex, fragment } => (&vertex.slots, &fragment.slots[..]),
            Self::Compute(stage) => (&stage.slots, &[][..]),
        };
        for slot in first.iter().chain(second) {
            let binding = bindings
                .get(slot.binding)
                .with_context(|| format!("binding {} is missing", slot.binding))?;
            anyhow::ensure!(
                slot.kind.accepts(binding),
                "binding {} is declared as {:?}",
                slot.binding,
                slot.kind
            );
        }
        Ok(())
    }
}

fn new_draw_pipeline(
    device: &ID3D11Device,
    shader: &EffectShader,
    vertex: &'static str,
    fragment: &'static str,
) -> Result<Pipeline> {
    let [vertex_code, fragment_code] = EntryPoint::draw(shader, vertex, fragment);
    let (vertex_code, fragment_code) = (vertex_code.code()?, fragment_code.code()?);
    let (mut vertex, mut fragment) = (None, None);
    // SAFETY: both are bytecode from `D3DCompile`, each for its own stage.
    unsafe {
        device.CreateVertexShader(&vertex_code.bytes, None, Some(&mut vertex))?;
        device.CreatePixelShader(&fragment_code.bytes, None, Some(&mut fragment))?;
    }
    Ok(Pipeline::Draw {
        vertex: Rc::new(Stage {
            shader: vertex.context("creating a vertex shader")?,
            slots: vertex_code.slots.clone(),
        }),
        fragment: Rc::new(Stage {
            shader: fragment.context("creating a pixel shader")?,
            slots: fragment_code.slots.clone(),
        }),
    })
}

impl Module {
    fn parse(source: &str) -> Result<Self> {
        let module = naga::front::wgsl::parse_str(source)
            .map_err(|error| anyhow::anyhow!("{}", error.emit_to_string(source)))?;
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .map_err(|error| anyhow::anyhow!("{}", error.emit_to_string(source)))?;
        // Buffers are larger than their contents, so the length would be wrong.
        let functions = module.functions.iter().map(|(_, function)| function);
        let entry_points = module.entry_points.iter().map(|entry| &entry.function);
        anyhow::ensure!(
            !functions
                .chain(entry_points)
                .flat_map(|function| function.expressions.iter())
                .any(|(_, expression)| matches!(expression, naga::Expression::ArrayLength(_))),
            "arrayLength is not supported"
        );
        Ok(Self { module, info })
    }

    /// Gives the resources that an entry point uses their registers. Direct3D counts them separately for each kind,
    /// and entry points of one module may use the same binding number for different resources.
    fn slots(&self, stage: ShaderStage, entry: &str) -> Result<Vec<Slot>> {
        let index = self
            .module
            .entry_points
            .iter()
            .position(|point| point.name == entry && point.stage == stage)
            .with_context(|| format!("no {stage:?} entry point {entry}"))?;
        let uses = self.info.get_entry_point(index);
        let (mut views, mut uniforms, mut samplers, mut targets) = (0, 0, 0, 0);
        let mut slots = Vec::new();
        for (handle, variable) in self.module.global_variables.iter() {
            let Some(binding) = variable.binding.filter(|_| !uses[handle].is_empty()) else {
                continue;
            };
            anyhow::ensure!(binding.group == 0, "all bindings belong to group 0");
            let (kind, next, limit) = match (variable.space, &self.module.types[variable.ty].inner)
            {
                (naga::AddressSpace::Uniform, _) => (
                    SlotKind::Uniform,
                    &mut uniforms,
                    D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT,
                ),
                (naga::AddressSpace::Storage { access }, _) => {
                    anyhow::ensure!(
                        !access.contains(naga::StorageAccess::STORE),
                        "storage buffers are read-only"
                    );
                    (
                        SlotKind::Storage,
                        &mut views,
                        D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT,
                    )
                }
                (_, naga::TypeInner::Sampler { comparison: false }) => (
                    SlotKind::Sampler,
                    &mut samplers,
                    D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT,
                ),
                (
                    _,
                    naga::TypeInner::Image {
                        class: naga::ImageClass::Storage { .. },
                        ..
                    },
                ) => (SlotKind::Target, &mut targets, 1),
                (_, naga::TypeInner::Image { .. }) => (
                    SlotKind::Texture,
                    &mut views,
                    D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT,
                ),
                _ => anyhow::bail!("binding {} has an unsupported type", binding.binding),
            };
            anyhow::ensure!(*next < limit, "too many {kind:?} bindings");
            slots.push(Slot {
                binding: binding.binding as usize,
                kind,
                register: *next,
            });
            *next += 1;
        }
        Ok(slots)
    }

    /// Translates an entry point to HLSL. A vertex shader needs its fragment shader, whose inputs must match its
    /// outputs. Returns the source and the entry point's name in it.
    fn translate(
        &self,
        stage: ShaderStage,
        entry: &str,
        fragment: Option<&str>,
        slots: &[Slot],
    ) -> Result<(String, String)> {
        let options = hlsl::Options {
            shader_model: hlsl::ShaderModel::V5_0,
            binding_map: slots
                .iter()
                .map(|slot| {
                    let binding = naga::ResourceBinding {
                        group: 0,
                        binding: slot.binding as u32,
                    };
                    let target = hlsl::BindTarget {
                        register: slot.register,
                        ..Default::default()
                    };
                    (binding, target)
                })
                .collect(),
            sampler_buffer_binding_map: [(
                hlsl::SamplerIndexBufferKey { group: 0 },
                hlsl::BindTarget::default(),
            )]
            .into(),
            fake_missing_bindings: false,
            zero_initialize_workgroup_memory: false,
            restrict_indexing: false,
            force_loop_bounding: false,
            ..Default::default()
        };
        let pipeline_options = hlsl::PipelineOptions {
            entry_point: Some((stage, entry.to_string())),
            ..Default::default()
        };
        let fragment = fragment
            .map(|name| {
                hlsl::FragmentEntryPoint::new(&self.module, name)
                    .with_context(|| format!("no fragment entry point {name}"))
            })
            .transpose()?;
        let mut source = String::new();
        let reflection = hlsl::Writer::new(&mut source, &options, &pipeline_options).write(
            &self.module,
            &self.info,
            fragment.as_ref(),
        )?;
        let name = reflection
            .entry_point_names
            .into_iter()
            .next()
            .context("the entry point wasn't translated")?
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok((declare_samplers(&source)?, name))
    }
}

/// Naga reads samplers from a heap, which only Direct3D 12 has. Declares each sampler in its own register instead.
fn declare_samplers(source: &str) -> Result<String> {
    let mut result = String::with_capacity(source.len());
    for line in source.lines() {
        let is_heap = line.starts_with("SamplerState nagaSamplerHeap[")
            || line.starts_with("SamplerComparisonState nagaComparisonSamplerHeap[")
            || line.starts_with("StructuredBuffer<uint> nagaGroup0SamplerIndexArray");
        if is_heap {
            continue;
        }
        match line
            .strip_prefix("static const SamplerState ")
            .and_then(|sampler| sampler.split_once(" = nagaSamplerHeap["))
        {
            Some((name, index)) => {
                let register: u32 = index
                    .strip_suffix("]];")
                    .and_then(|index| index.rsplit_once('['))
                    .and_then(|(_, register)| register.parse().ok())
                    .context("unexpected sampler declaration")?;
                result.push_str(&format!("SamplerState {name} : register(s{register});"));
            }
            None => result.push_str(line),
        }
        result.push('\n');
    }
    anyhow::ensure!(
        !result.contains("SamplerHeap["),
        "a sampler is still read from a heap"
    );
    Ok(result)
}

/// Builds the bytecode of an entry point and says where it expects its bindings.
fn compile(
    module: &Module,
    stage: ShaderStage,
    entry: &str,
    fragment: Option<&str>,
) -> Result<(Vec<u8>, Vec<Slot>)> {
    let slots = module.slots(stage, entry)?;
    let (source, name) = module.translate(stage, entry, fragment, &slots)?;
    let target = match stage {
        ShaderStage::Vertex => windows::core::s!("vs_5_0"),
        ShaderStage::Fragment => windows::core::s!("ps_5_0"),
        ShaderStage::Compute => windows::core::s!("cs_5_0"),
        _ => anyhow::bail!("effects have no {stage:?} shaders"),
    };
    let name = CString::new(name)?;
    let mut code = None;
    let mut messages = None;
    // SAFETY: the source, the names and both output slots outlive the call.
    let result = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            None,
            None,
            None,
            PCSTR(name.as_ptr().cast()),
            target,
            D3DCOMPILE_ENABLE_STRICTNESS,
            0,
            &mut code,
            Some(&mut messages),
        )
    };
    if let Err(error) = result {
        let messages = messages.map(|blob| blob_bytes(&blob)).unwrap_or_default();
        anyhow::bail!("{error}: {}", String::from_utf8_lossy(&messages));
    }
    Ok((blob_bytes(&code.context("no bytecode")?), slots))
}

fn blob_bytes(blob: &ID3DBlob) -> Vec<u8> {
    // SAFETY: the blob owns `GetBufferSize` initialized bytes at `GetBufferPointer` for as long as it lives.
    unsafe {
        slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
    }
}

fn bind(context: &ID3D11DeviceContext, stage: ShaderStage, slots: &[Slot], resources: &[Resource]) {
    for slot in slots {
        let register = slot.register;
        // `Pipeline::check_bindings` made sure that every slot has a binding of its kind.
        let Some(resource) = resources.get(slot.binding) else {
            continue;
        };
        // SAFETY: the resources belong to the context's device, which keeps references to what is bound.
        unsafe {
            match resource {
                Resource::View(view) => set_view(context, stage, register, Some(view.clone())),
                Resource::Uniform(buffer) => {
                    let buffers = Some(&[Some(buffer.clone())][..]);
                    match stage {
                        ShaderStage::Vertex => context.VSSetConstantBuffers(register, buffers),
                        ShaderStage::Fragment => context.PSSetConstantBuffers(register, buffers),
                        _ => context.CSSetConstantBuffers(register, buffers),
                    }
                }
                Resource::Sampler(sampler) => {
                    let samplers = Some(&[Some(sampler.clone())][..]);
                    match stage {
                        ShaderStage::Vertex => context.VSSetSamplers(register, samplers),
                        ShaderStage::Fragment => context.PSSetSamplers(register, samplers),
                        _ => context.CSSetSamplers(register, samplers),
                    }
                }
                Resource::Target(view) => set_target(context, register, Some(view.clone())),
            }
        }
    }
}

/// Unbinds the views, so that their textures can be written or read again.
fn unbind(context: &ID3D11DeviceContext, stage: ShaderStage, slots: &[Slot]) {
    for slot in slots {
        match slot.kind {
            SlotKind::Texture | SlotKind::Storage => set_view(context, stage, slot.register, None),
            SlotKind::Target => set_target(context, slot.register, None),
            SlotKind::Uniform | SlotKind::Sampler => {}
        }
    }
}

fn set_view(
    context: &ID3D11DeviceContext,
    stage: ShaderStage,
    register: u32,
    view: Option<ID3D11ShaderResourceView>,
) {
    let views = [view];
    // SAFETY: the view belongs to the context's device, which keeps a reference to it.
    unsafe {
        match stage {
            ShaderStage::Vertex => context.VSSetShaderResources(register, Some(&views)),
            ShaderStage::Fragment => context.PSSetShaderResources(register, Some(&views)),
            _ => context.CSSetShaderResources(register, Some(&views)),
        }
    }
}

fn set_target(
    context: &ID3D11DeviceContext,
    register: u32,
    view: Option<ID3D11UnorderedAccessView>,
) {
    // SAFETY: as for `set_view`. The call reads one view through the pointer.
    unsafe { context.CSSetUnorderedAccessViews(register, 1, Some(&view), None) };
}

/// Draws a triangle strip. `SV_VertexID` counts from zero in a draw without indices, but WGSL's `vertex_index` starts
/// at the first vertex.
fn draw_vertices(gpu: &EffectContext<'_>, start: u32, count: u32) -> Result<()> {
    if start == 0 {
        // SAFETY: the vertex shaders take no vertex buffers.
        unsafe { gpu.context.Draw(count, 0) };
        return Ok(());
    }
    let indices: Vec<u32> = (start..start + count).collect();
    let description = D3D11_BUFFER_DESC {
        ByteWidth: size_of_val(&*indices) as u32,
        Usage: D3D11_USAGE_IMMUTABLE,
        BindFlags: D3D11_BIND_INDEX_BUFFER.0 as u32,
        ..Default::default()
    };
    let contents = D3D11_SUBRESOURCE_DATA {
        pSysMem: indices.as_ptr().cast(),
        ..Default::default()
    };
    let mut buffer: Option<ID3D11Buffer> = None;
    // SAFETY: Direct3D copies `ByteWidth` bytes of `indices` before `CreateBuffer` returns, and the draw reads
    // exactly those.
    unsafe {
        gpu.device
            .CreateBuffer(&description, Some(&contents), Some(&mut buffer))?;
        gpu.context
            .IASetIndexBuffer(buffer.as_ref(), DXGI_FORMAT_R32_UINT, 0);
        gpu.context.DrawIndexed(count, 0, 0);
        gpu.context.IASetIndexBuffer(None, DXGI_FORMAT_R32_UINT, 0);
    }
    Ok(())
}

fn copy_area(
    context: &ID3D11DeviceContext,
    frame: &EffectFrame<'_>,
    snapshot: &Texture,
    area: Bounds<ScaledPixels>,
) {
    let Some([x, y, width, height]) = effect_scissor(area, None, frame.size[0], frame.size[1])
    else {
        return;
    };
    let source = D3D11_BOX {
        left: x,
        top: y,
        front: 0,
        right: x + width,
        bottom: y + height,
        back: 1,
    };
    // SAFETY: the box lies within both textures, which have the same size and format.
    unsafe {
        context.CopySubresourceRegion(
            &snapshot.texture,
            0,
            x,
            y,
            0,
            frame.texture,
            0,
            Some(&source),
        );
    }
}

impl Buffer {
    fn new(device: &ID3D11Device, is_uniform: bool, capacity: usize) -> Result<Self> {
        let (bind_flags, misc_flags) = if is_uniform {
            (D3D11_BIND_CONSTANT_BUFFER, 0)
        } else {
            (
                D3D11_BIND_SHADER_RESOURCE,
                D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32,
            )
        };
        let description = D3D11_BUFFER_DESC {
            ByteWidth: capacity as u32,
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: bind_flags.0 as u32,
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            MiscFlags: misc_flags,
            StructureByteStride: 0,
        };
        let mut buffer = None;
        // SAFETY: the description and the output slot outlive the call.
        unsafe { device.CreateBuffer(&description, None, Some(&mut buffer))? };
        let buffer: ID3D11Buffer = buffer.context("creating an effect buffer")?;
        let mut view = None;
        if !is_uniform {
            // Naga reads storage buffers as a `ByteAddressBuffer`.
            let description = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D11_SRV_DIMENSION_BUFFEREX,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    BufferEx: D3D11_BUFFEREX_SRV {
                        FirstElement: 0,
                        NumElements: (capacity / 4) as u32,
                        Flags: D3D11_BUFFEREX_SRV_FLAG_RAW.0 as u32,
                    },
                },
            };
            // SAFETY: the raw view covers the buffer, which allows raw views.
            unsafe {
                device.CreateShaderResourceView(&buffer, Some(&description), Some(&mut view))?
            };
        }
        Ok(Self { buffer, view })
    }
}

impl Texture {
    /// A texture that steps can write, unless its format is only for reading.
    fn writable(device: &ID3D11Device, description: &EffectTexture) -> Result<Self> {
        Self::new(
            device,
            description.size,
            description.mip_levels,
            texture_format(description.format),
            D3D11_USAGE_DEFAULT,
            description.format != EffectFormat::R8Unorm,
            None,
        )
    }

    fn with_pixels(
        device: &ID3D11Device,
        description: &EffectTexture,
        pixels: &[u8],
    ) -> Result<Self> {
        let [width, height] = description.size;
        let row = width as usize * description.format.bytes_per_texel() as usize;
        anyhow::ensure!(
            pixels.len() == row * height as usize,
            "an effect image has {} bytes, but its size is {width}x{height}",
            pixels.len()
        );
        Self::new(
            device,
            description.size,
            1,
            texture_format(description.format),
            D3D11_USAGE_IMMUTABLE,
            false,
            Some(&D3D11_SUBRESOURCE_DATA {
                pSysMem: pixels.as_ptr().cast(),
                SysMemPitch: row as u32,
                SysMemSlicePitch: 0,
            }),
        )
    }

    fn new(
        device: &ID3D11Device,
        size: [u32; 2],
        mip_levels: u32,
        format: DXGI_FORMAT,
        usage: D3D11_USAGE,
        is_writable: bool,
        contents: Option<&D3D11_SUBRESOURCE_DATA>,
    ) -> Result<Self> {
        let mut bind_flags = D3D11_BIND_SHADER_RESOURCE.0;
        if is_writable {
            bind_flags |= D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_UNORDERED_ACCESS.0;
        }
        let description = D3D11_TEXTURE2D_DESC {
            Width: size[0],
            Height: size[1],
            MipLevels: mip_levels,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: usage,
            BindFlags: bind_flags as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture = None;
        // SAFETY: the description outlives the call. `contents`, if any, holds the only mip level.
        unsafe {
            device.CreateTexture2D(
                &description,
                contents.map(std::ptr::from_ref),
                Some(&mut texture),
            )?
        };
        let texture: ID3D11Texture2D = texture.context("creating an effect texture")?;
        let read = |mip, count| -> Result<ID3D11ShaderResourceView> {
            let description = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_SRV {
                        MostDetailedMip: mip,
                        MipLevels: count,
                    },
                },
            };
            let mut view = None;
            // SAFETY: the view covers existing mip levels of the texture.
            unsafe {
                device.CreateShaderResourceView(&texture, Some(&description), Some(&mut view))?
            };
            view.context("creating an effect texture view")
        };
        let write = |mip| -> Result<(ID3D11RenderTargetView, ID3D11UnorderedAccessView)> {
            let target = D3D11_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D11_RTV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_RENDER_TARGET_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_RTV { MipSlice: mip },
                },
            };
            let storage = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_UAV { MipSlice: mip },
                },
            };
            let (mut target_view, mut storage_view) = (None, None);
            // SAFETY: both views cover an existing mip level, and the texture has the bind flags for them.
            unsafe {
                device.CreateRenderTargetView(&texture, Some(&target), Some(&mut target_view))?;
                device.CreateUnorderedAccessView(
                    &texture,
                    Some(&storage),
                    Some(&mut storage_view),
                )?;
            }
            Ok((
                target_view.context("creating an effect render target")?,
                storage_view.context("creating an effect storage view")?,
            ))
        };
        let view = read(0, mip_levels)?;
        let levels = (0..mip_levels)
            .map(|mip| {
                Ok(Level {
                    view: read(mip, 1)?,
                    target: is_writable.then(|| write(mip)).transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            texture,
            size,
            view,
            levels,
        })
    }
}

fn source_over_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut description = D3D11_BLEND_DESC::default();
    description.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        SrcBlend: D3D11_BLEND_ONE,
        DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D11_BLEND_OP_ADD,
        SrcBlendAlpha: D3D11_BLEND_ONE,
        DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D11_BLEND_OP_ADD,
        RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
    };
    let mut state = None;
    // SAFETY: the description and the output slot outlive the call.
    unsafe { device.CreateBlendState(&description, Some(&mut state))? };
    state.context("creating an effect blend state")
}

fn texture_format(format: EffectFormat) -> DXGI_FORMAT {
    match format {
        EffectFormat::Rgba8Unorm => DXGI_FORMAT_R8G8B8A8_UNORM,
        EffectFormat::Rgba16Float => DXGI_FORMAT_R16G16B16A16_FLOAT,
        EffectFormat::R32Float => DXGI_FORMAT_R32_FLOAT,
        EffectFormat::R8Unorm => DXGI_FORMAT_R8_UNORM,
    }
}

fn mip_size(size: [u32; 2], mip: u32) -> [u32; 2] {
    size.map(|side| (side >> mip).max(1))
}

fn validate_texture(device: &ID3D11Device, texture: &EffectTexture) -> Result<()> {
    let [width, height] = texture.size;
    let sides = 1..=max_texture_dimension(device);
    anyhow::ensure!(
        sides.contains(&width) && sides.contains(&height),
        "invalid effect texture size {width}x{height}"
    );
    let max_mips = u32::BITS - width.max(height).leading_zeros();
    anyhow::ensure!(
        (1..=max_mips).contains(&texture.mip_levels),
        "a {width}x{height} texture can't have {} mip levels",
        texture.mip_levels
    );
    Ok(())
}

/// Rejects what Direct3D would silently ignore, such as a missing mip level.
fn validate(
    device: &ID3D11Device,
    textures: &[EffectTexture],
    image: Option<EffectFormat>,
    steps: &[EffectStep],
) -> Result<()> {
    for texture in textures {
        validate_texture(device, texture)?;
    }
    let level = |index: usize, mip: u32| {
        let texture = textures.get(index).context("no such effect texture")?;
        anyhow::ensure!(mip < texture.mip_levels, "no such mip level");
        anyhow::Ok(texture.format)
    };
    for step in steps {
        for binding in step.bindings() {
            let (values, limit) = match binding {
                EffectBinding::Texture(index) => {
                    level(*index, 0)?;
                    continue;
                }
                EffectBinding::TextureMip(index, mip) => {
                    level(*index, *mip)?;
                    continue;
                }
                EffectBinding::Uniform(values) => (values, MAX_UNIFORM_BYTES),
                EffectBinding::Storage(values) => (values, MAX_STORAGE_BYTES),
                EffectBinding::Frame
                | EffectBinding::Image(_)
                | EffectBinding::LinearSampler
                | EffectBinding::Target => continue,
            };
            anyhow::ensure!(!values.is_empty(), "an empty buffer can't be bound");
            anyhow::ensure!(
                size_of_val(&**values) <= limit,
                "an effect buffer is too large"
            );
        }
        let format = match step.target() {
            EffectTarget::Texture { index, mip } => Some(level(index, mip)?),
            EffectTarget::Image => {
                Some(image.context("only an effect image's steps can write an image")?)
            }
            EffectTarget::Frame => None,
        };
        anyhow::ensure!(
            format != Some(EffectFormat::R8Unorm),
            "an R8Unorm texture can't be written by a step"
        );
        match step {
            EffectStep::Compute {
                target, workgroups, ..
            } => {
                anyhow::ensure!(
                    *target != EffectTarget::Frame,
                    "a compute step can't write the frame"
                );
                let counts = 1..=D3D11_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                anyhow::ensure!(
                    workgroups.iter().all(|count| counts.contains(count)),
                    "invalid workgroup counts {workgroups:?}"
                );
            }
            EffectStep::Draw {
                target,
                area,
                vertices,
                ..
            } => {
                anyhow::ensure!(
                    *target != EffectTarget::Frame || area.is_some(),
                    "a draw to the frame needs an area"
                );
                anyhow::ensure!(!vertices.is_empty(), "a draw needs vertices");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{D3D11Renderer, FontRenderingParams, directx_devices::DirectXDevices};
    use gpui::{
        BackdropEffect, BgraImage, ContentMask, DevicePixels, PaintCustom, PaintedPath,
        PathBuilder, Quad, Scene, WindowBackgroundAppearance, point, px, size, test_effects,
    };

    const SIZE: [u32; 2] = [64, 64];
    const RED: [u8; 4] = [255, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    const CYAN: [u8; 4] = [0, 255, 255, 255];

    /// The entry points use the same binding numbers for different resources.
    const SHARED_BINDINGS: EffectShader = EffectShader {
        label: "test_shared_bindings",
        source: "
            @group(0) @binding(0) var<storage, read> colors: array<vec4<f32>, 300>;
            @group(0) @binding(1) var filled: texture_storage_2d<rgba16float, write>;

            @compute @workgroup_size(8, 8)
            fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
                textureStore(filled, id.xy, colors[299]);
            }

            @group(0) @binding(0) var source: texture_2d<f32>;
            @group(0) @binding(1) var linear: sampler;
            @group(0) @binding(2) var<uniform> tint: vec4<f32>;

            struct Varying {
                @builtin(position) position: vec4<f32>,
                @location(0) unused: vec4<f32>,
                @location(1) uv: vec2<f32>,
            }

            @vertex
            fn vertex(@builtin(vertex_index) index: u32) -> Varying {
                let corner = vec2<f32>(f32((index - 4u) & 1u), f32((index - 4u) >> 1u));
                let position = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
                return Varying(position, vec4<f32>(0.5), corner);
            }

            @fragment
            fn fragment(@location(1) uv: vec2<f32>) -> @location(0) vec4<f32> {
                return textureSampleLevel(source, linear, uv, 1.0) * tint;
            }
        ",
        half_source: None,
    };

    fn renderer() -> Result<D3D11Renderer> {
        let mut renderer = D3D11Renderer::new_offscreen(
            &DirectXDevices::new()?,
            FontRenderingParams {
                gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
                grayscale_enhanced_contrast: 1.0,
                subpixel_enhanced_contrast: 0.5,
                is_bgr: false,
            },
        )?;
        renderer.try_resize(size(DevicePixels(64), DevicePixels(64)))?;
        Ok(renderer)
    }

    fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(x.into(), y.into()),
            size: size(width.into(), height.into()),
        }
    }

    fn quad(bounds: Bounds<ScaledPixels>, color: gpui::Hsla) -> Quad {
        Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            ..Default::default()
        }
    }

    fn red_scene() -> Scene {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(bounds(0., 0., 64., 64.), gpui::red()));
        scene
    }

    fn paint(scene: &mut Scene, effect: BackdropEffect) {
        let clip = ContentMask {
            bounds: bounds(0., 0., 64., 64.),
        };
        scene.insert_primitive(PaintCustom::backdrop_effect(Rc::new(effect), clip));
    }

    fn read(renderer: &D3D11Renderer) -> Result<BgraImage> {
        renderer.read_render_target(WindowBackgroundAppearance::Opaque)
    }

    fn draw(renderer: &mut D3D11Renderer, scene: &mut Scene) -> Result<BgraImage> {
        scene.finish();
        renderer.render(scene, [0., 0., 0., 1.])?;
        read(renderer)
    }

    #[track_caller]
    fn assert_pixel(image: &BgraImage, x: usize, y: usize, expected: [u8; 4]) {
        let start = (y * 64 + x) * 4;
        let pixel = &image.as_bytes()[start..start + 4];
        let actual = [pixel[2], pixel[1], pixel[0], pixel[3]];
        assert!(
            actual.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
            "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
        );
    }

    fn shared_bindings_effect() -> BackdropEffect {
        let mut colors = vec![0.; 1200];
        colors[1196..].copy_from_slice(&[0., 0.5, 0., 0.5]);
        BackdropEffect {
            bounds: bounds(0., 0., 32., 64.),
            textures: vec![EffectTexture {
                size: [16, 16],
                format: EffectFormat::Rgba16Float,
                mip_levels: 2,
            }],
            steps: vec![
                EffectStep::Compute {
                    shader: SHARED_BINDINGS,
                    entry: "fill",
                    bindings: vec![EffectBinding::Storage(colors.into()), EffectBinding::Target],
                    target: EffectTarget::Texture { index: 0, mip: 1 },
                    workgroups: [1, 1],
                },
                EffectStep::Draw {
                    shader: SHARED_BINDINGS,
                    vertex: "vertex",
                    fragment: "fragment",
                    bindings: vec![
                        EffectBinding::Texture(0),
                        EffectBinding::LinearSampler,
                        EffectBinding::Uniform(Rc::from([1.; 4])),
                    ],
                    target: EffectTarget::Frame,
                    blend: EffectBlend::SourceOver,
                    vertices: 4..8,
                    area: Some(bounds(0., 0., 32., 64.)),
                },
            ],
        }
    }

    #[test]
    fn entry_points_may_reuse_binding_numbers() -> Result<()> {
        let mut scene = red_scene();
        paint(&mut scene, shared_bindings_effect());
        let image = draw(&mut renderer()?, &mut scene)?;
        assert_pixel(&image, 16, 32, [128, 128, 0, 255]);
        assert_pixel(&image, 48, 32, RED);
        Ok(())
    }

    #[test]
    fn samplers_get_registers_of_their_own() -> Result<()> {
        let module = Module::parse(SHARED_BINDINGS.source)?;
        let slots = module.slots(ShaderStage::Fragment, "fragment")?;
        let (source, _) = module.translate(ShaderStage::Fragment, "fragment", None, &slots)?;
        assert!(source.contains(": register(s0);"), "{source}");
        assert!(!source.contains("naga"), "{source}");
        Ok(())
    }

    #[test]
    fn the_scene_goes_on_after_an_effect() -> Result<()> {
        let mut scene = red_scene();
        paint(
            &mut scene,
            test_effects::inversion([0., 0., 64., 64.], SIZE),
        );
        let mut triangle = PathBuilder::fill();
        triangle.move_to(point(px(0.), px(0.)));
        triangle.line_to(point(px(30.), px(0.)));
        triangle.line_to(point(px(0.), px(30.)));
        triangle.close();
        scene.insert_primitive(PaintedPath::new(
            triangle.build()?,
            1.0,
            ContentMask {
                bounds: Bounds {
                    origin: point(px(0.), px(0.)),
                    size: size(px(64.), px(64.)),
                },
            },
            gpui::blue().into(),
        ));
        scene.insert_primitive(quad(bounds(40., 40., 8., 8.), gpui::rgb(0x00ff00).into()));
        paint(
            &mut scene,
            test_effects::inversion([44., 40., 4., 8.], SIZE),
        );

        let image = draw(&mut renderer()?, &mut scene)?;
        assert_pixel(&image, 5, 5, BLUE);
        assert_pixel(&image, 60, 5, CYAN);
        assert_pixel(&image, 41, 44, GREEN);
        assert_pixel(&image, 46, 44, [255, 0, 255, 255]);
        Ok(())
    }

    #[test]
    fn a_damaged_frame_with_an_effect_is_drawn_in_full() -> Result<()> {
        let mut scene = red_scene();
        paint(
            &mut scene,
            test_effects::inversion([0., 0., 64., 64.], SIZE),
        );
        let mut renderer = renderer()?;
        let full = draw(&mut renderer, &mut scene)?;
        let mut plain = red_scene();
        plain.finish();
        for scene in [&plain, &plain, &scene, &scene] {
            renderer.render_changes(scene, [0., 0., 0., 1.], 1)?;
        }
        assert_eq!(read(&renderer)?, full);
        renderer.render_changes(&plain, [0., 0., 0., 1.], 1)?;
        assert_pixel(&read(&renderer)?, 32, 32, RED);
        Ok(())
    }

    #[test]
    fn an_invalid_effect_is_left_out() -> Result<()> {
        const LENGTH: EffectShader = EffectShader {
            label: "test_length",
            source: "
                @group(0) @binding(0) var<storage, read> values: array<f32>;
                @group(0) @binding(1) var target_texture: texture_storage_2d<rgba8unorm, write>;
                @compute @workgroup_size(8, 8)
                fn main() {
                    let length = f32(arrayLength(&values));
                    textureStore(target_texture, vec2<u32>(0u), vec4<f32>(length));
                }
            ",
            half_source: None,
        };
        let compute = |shader, entry, bindings, mip, workgroups| EffectStep::Compute {
            shader,
            entry,
            bindings,
            target: EffectTarget::Texture { index: 0, mip },
            workgroups,
        };
        let storage = || EffectBinding::Storage(Rc::from([0.]));
        let steps = [
            compute(
                LENGTH,
                "main",
                vec![storage(), EffectBinding::Target],
                0,
                [1, 1],
            ),
            compute(SHARED_BINDINGS, "missing", vec![], 0, [1, 1]),
            compute(SHARED_BINDINGS, "fill", vec![storage()], 0, [1, 1]),
            compute(
                SHARED_BINDINGS,
                "fill",
                vec![EffectBinding::Frame, EffectBinding::Target],
                0,
                [1, 1],
            ),
            compute(
                SHARED_BINDINGS,
                "fill",
                vec![storage(), EffectBinding::Target],
                1,
                [1, 1],
            ),
            compute(
                SHARED_BINDINGS,
                "fill",
                vec![storage(), EffectBinding::Target],
                0,
                [0, 1],
            ),
        ];
        let mut renderer = renderer()?;
        let mut effects = DirectXEffects::default();
        let textures = [EffectTexture {
            size: [8, 8],
            format: EffectFormat::Rgba16Float,
            mip_levels: 1,
        }];
        let devices = DirectXDevices::new()?;
        for (index, step) in steps.into_iter().enumerate() {
            with_gpu(&devices, |gpu| {
                let prepared = effects.prepare(gpu, &textures, None, slice::from_ref(&step));
                assert!(prepared.is_err(), "step {index} was accepted");
                Ok(())
            })?;
            let mut scene = red_scene();
            paint(
                &mut scene,
                BackdropEffect {
                    bounds: bounds(0., 0., 64., 64.),
                    textures: textures.to_vec(),
                    steps: vec![step],
                },
            );
            assert_pixel(&draw(&mut renderer, &mut scene)?, 32, 32, RED);
        }
        Ok(())
    }

    fn with_gpu<T>(
        devices: &DirectXDevices,
        run: impl FnOnce(&EffectContext<'_>) -> Result<T>,
    ) -> Result<T> {
        let (mut rasterizer, mut sampler) = (None, None);
        let rasterizer_description = D3D11_RASTERIZER_DESC {
            FillMode: D3D11_FILL_SOLID,
            CullMode: D3D11_CULL_NONE,
            ScissorEnable: true.into(),
            ..Default::default()
        };
        let sampler_description = D3D11_SAMPLER_DESC {
            Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
            ComparisonFunc: D3D11_COMPARISON_ALWAYS,
            MaxLOD: D3D11_FLOAT32_MAX,
            ..Default::default()
        };
        // SAFETY: the descriptions and output slots outlive the calls.
        unsafe {
            devices
                .device
                .CreateRasterizerState(&rasterizer_description, Some(&mut rasterizer))?;
            devices
                .device
                .CreateSamplerState(&sampler_description, Some(&mut sampler))?;
        }
        run(&EffectContext {
            device: &devices.device,
            context: &devices.device_context,
            rasterizer: rasterizer.as_ref().context("no rasterizer")?,
            sampler: sampler.as_ref().context("no sampler")?,
        })
    }

    #[test]
    fn temporaries_are_reused_and_then_released() -> Result<()> {
        let devices = DirectXDevices::new()?;
        let frame = Texture::new(
            &devices.device,
            SIZE,
            1,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            D3D11_USAGE_DEFAULT,
            true,
            None,
        )?;
        let (view, _) = frame.levels[0].target.as_ref().context("no target")?;
        let placed = PlacedEffect {
            effect: Rc::new(test_effects::channel_rotation([0., 0., 64., 64.], SIZE)),
            clip: ContentMask {
                bounds: bounds(0., 0., 64., 64.),
            },
        };
        let mut effects = DirectXEffects::default();
        with_gpu(&devices, |gpu| {
            for _ in 0..3 {
                effects.begin_frame();
                for _ in 0..2 {
                    let frame = EffectFrame {
                        texture: &frame.texture,
                        view,
                        size: SIZE,
                    };
                    effects.run(gpu, &frame, &placed)?;
                }
                // The intermediate texture and the snapshot, and the draw's uniform buffer.
                assert_eq!((effects.pool.len(), effects.buffers.len()), (2, 1));
            }
            Ok(())
        })?;
        for _ in 0..=IDLE_FRAMES {
            effects.begin_frame();
        }
        assert!(effects.pool.is_empty() && effects.buffers.is_empty());
        Ok(())
    }

    #[test]
    fn images_live_as_long_as_their_owner() -> Result<()> {
        let image = test_effects::green_image();
        let devices = DirectXDevices::new()?;
        let mut effects = DirectXEffects::default();
        with_gpu(&devices, |gpu| effects.prepare_image(gpu, &image))?;
        effects.begin_frame();
        assert_eq!(effects.images.len(), 1);
        drop(image);
        effects.begin_frame();
        assert!(effects.images.is_empty());
        Ok(())
    }

    #[test]
    fn shaders_that_start_at_the_same_address_are_told_apart() -> Result<()> {
        const BOTH: &str = "@compute @workgroup_size(1) fn first() {}\
                            @compute @workgroup_size(1) fn second() {}";
        let step = |source| EffectStep::Compute {
            shader: EffectShader {
                label: "test_prefix",
                source,
                half_source: None,
            },
            entry: "second",
            bindings: Vec::new(),
            target: EffectTarget::Texture { index: 0, mip: 0 },
            workgroups: [1, 1],
        };
        let first_only = &BOTH[..BOTH.find("}").context("no function")? + 1];
        let devices = DirectXDevices::new()?;
        let mut effects = DirectXEffects::default();
        with_gpu(&devices, |gpu| {
            let textures = [EffectTexture {
                size: [1, 1],
                format: EffectFormat::Rgba8Unorm,
                mip_levels: 1,
            }];
            assert!(
                effects
                    .prepare(gpu, &textures, None, &[step(first_only)])
                    .is_err()
            );
            effects.prepare(gpu, &textures, None, &[step(BOTH)])?;
            Ok(())
        })
    }
}
