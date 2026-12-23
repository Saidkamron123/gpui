gpui: Add `Window::paint_backdrop_effect`, which runs WGSL compute and draw
steps over what was painted below it. The Metal, wgpu and Direct3D 11 renderers
draw it. Direct3D 11 needs a GPU with feature level 11.0 or later.
`Window::supports_backdrop_effects` says whether a window draws it.
`PlatformWindow` and `PlatformHeadlessRenderer` implementations have to add
`supports_backdrop_effects`.
