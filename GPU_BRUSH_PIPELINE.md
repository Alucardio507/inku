# GPU brush pipeline

The brush rasterizer now has a WGPU compute path for large brushes (64 px and above).
The compute device is initialised asynchronously during canvas startup, so adapter
enumeration does not block the GTK event thread. Small brushes retain the low-overhead CPU
path instead of paying a GPU submission/readback cost for only a few thousand pixels.

## Per-segment pipeline

1. The input sampler generates the same distance-spaced brush dabs as the existing dab engine.
2. A pointer-movement segment is packed into a compact GPU dab buffer. The sparse 16-bit stroke
   alpha accumulator is uploaded for the touched canvas rectangle.
3. A cached `R8Unorm` brush-mask texture supplies the supersampled mask for unturned non-circular
   brushes. Rotated/oversized footprints and circular brushes are evaluated in WGSL.
4. One compute dispatch evaluates the segment's dabs per pixel, applying the existing flow lookup
   curve and 16-bit accumulator quantisation. Normal and Eraser compositing, including direct
   opacity and the existing ordered-dither packing, run in that same dispatch.
5. The changed rectangle is read back once per pointer event and committed through `Doc::write_row`.
   This preserves selection clipping, transactional undo, layer storage, and the current renderer's
   partial tile-texture updates.

Dabs are batched before dispatch to avoid a GPU/CPU synchronization for every dab. Very small
brushes, oversized working regions, long segments that exceed the bounded batch budget, unavailable
devices, and failed GPU operations use the existing CPU kernels. Blend/smudge remains on its
specialised CPU engine. Artistic blend modes currently use GPU coverage/flow but retain their
existing CPU compositing functions.

## Current boundary and next step

This is a hybrid GPU brush engine, not yet a fully GPU-resident document renderer. The CPU tiled
document remains authoritative because its snapshots, selection logic, layer model, and undo
patches are deeply integrated with CPU pixels. The touched region is therefore read back after
each input segment. The next architectural step for eliminating that transfer is to make layer
and stroke-accumulator tiles GPU textures, composite the visible layer stack on the GPU, and read
pixels back only at save/export or undo checkpoints. That requires a separate document/history
migration rather than bypassing the existing transactional model in this brush-engine change.

On Linux, the Nix development shell includes the Vulkan loader and GLVND runtime libraries for
the WGPU Vulkan/GLES backends. A host GPU driver is still required for hardware acceleration.
