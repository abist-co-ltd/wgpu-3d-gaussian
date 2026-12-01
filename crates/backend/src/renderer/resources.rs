use crate::renderer::backward_types::{
    GpuCov3dGradient, GpuGaussianGradient, GpuPixelGradient, GpuPositionGradient,
    GpuRotationGradient, GpuScaleGradient,
};
use anyhow::{Context, Result, ensure};
use engine::gpu::{GpuBuffer, GpuContext, GpuTexture};
use glam::UVec2;

use super::types::{
    DispatchIndirectArgs, DuplicateParams, MAX_RADIX_WORKGROUPS, PairCountParams, PairKey,
    PrefixCounts, PrefixLevelParams, PreprocessOutput, RADIX_BINS, RADIX_PASSES, RadixPassIndex,
    RadixSortParams, SceneUniform, TileRange, TileRangeParams, TotalPairs, WORKGROUP_SIZE,
    ceil_div, tile_grid,
};

/// Limits for visible Gaussians and generated Gaussian/tile pairs.
///
/// Population and pair capacities are independent; overflow feedback can grow the latter.
#[derive(Debug, Clone, Copy)]
pub struct TileRendererCapacity {
    pub max_visible: u32,
    pub max_pairs: u32,
}

impl TileRendererCapacity {
    pub fn new(max_visible: u32, max_pairs: u32) -> Result<Self> {
        const MAX_THREE_LEVEL_SCAN_ELEMENTS: u32 = WORKGROUP_SIZE * WORKGROUP_SIZE * WORKGROUP_SIZE;

        ensure!(max_visible > 0, "max_visible must be greater than zero");
        ensure!(max_pairs > 0, "max_pairs must be greater than zero");
        ensure!(
            max_visible <= MAX_THREE_LEVEL_SCAN_ELEMENTS,
            "three-level prefix scan supports at most {MAX_THREE_LEVEL_SCAN_ELEMENTS} visible elements"
        );

        Ok(Self {
            max_visible,
            max_pairs,
        })
    }

    pub fn practical_default(gaussian_count: u32) -> Result<Self> {
        let max_visible = gaussian_count.max(1);

        let initial_pair_capacity = max_visible
            .checked_mul(32)
            .context("initial pair capacity overflow")?;

        Self::new(max_visible, initial_pair_capacity)
    }
}

fn next_pair_capacity(current: u32, required: u32) -> u32 {
    if required <= current {
        return current;
    }

    current.saturating_mul(2).max(required)
}

/// Renderer-owned allocations staged until the whole population update succeeds.
/// Pair-capacity buffers are intentionally unaffected.
pub(crate) struct PreparedRendererPopulation {
    gaussians: GpuBuffer,
    sh_dc: GpuBuffer,
    preprocess_outputs: GpuBuffer,
    tiles_touched: GpuBuffer,
    offsets0: GpuBuffer,
    block_sums0: GpuBuffer,
    offsets1: GpuBuffer,
    block_sums1: GpuBuffer,
    offsets2: GpuBuffer,
    block_sums2: GpuBuffer,
    position_gradients: GpuBuffer,
    gaussian_gradients: GpuBuffer,
    zero_gaussian_gradients: GpuBuffer,
    cov3d_gradients: GpuBuffer,
    scale_gradients: GpuBuffer,
    rotation_gradients: GpuBuffer,
    capacity: TileRendererCapacity,
}

pub struct TileResources {
    pub scene: GpuBuffer,
    pub gaussians: GpuBuffer,
    pub sh_dc: GpuBuffer,

    pub preprocess_outputs: GpuBuffer,
    pub tiles_touched: GpuBuffer,
    pub visible_count: GpuBuffer,
    pub zero: GpuBuffer,

    pub prefix_dispatch_args: GpuBuffer,
    pub prefix_counts: GpuBuffer,
    pub prefix_level_params: [GpuBuffer; 3],
    pub offsets0: GpuBuffer,
    pub block_sums0: GpuBuffer,
    pub offsets1: GpuBuffer,
    pub block_sums1: GpuBuffer,
    pub offsets2: GpuBuffer,
    pub block_sums2: GpuBuffer,

    pub pair_count_params: GpuBuffer,
    pub duplicate_params: GpuBuffer,
    pub total_pairs: GpuBuffer,
    pub pair_keys_a: GpuBuffer,
    pub pair_keys_b: GpuBuffer,
    pub pair_values_a: GpuBuffer,
    pub pair_values_b: GpuBuffer,

    pub radix_params: GpuBuffer,
    pub radix_pass_indices: [GpuBuffer; RADIX_PASSES],
    pub radix_dispatch_args: GpuBuffer,
    pub tile_range_dispatch_args: GpuBuffer,
    pub radix_histograms: GpuBuffer,

    pub tile_range_params: GpuBuffer,
    pub tile_ranges: GpuBuffer,
    pub output: GpuTexture,

    pub capacity: TileRendererCapacity,
    pub size: UVec2,
    pub tiles: UVec2,

    pub position_gradients: GpuBuffer,

    pub gaussian_gradients: GpuBuffer,
    pub zero_gaussian_gradients: GpuBuffer,

    pub cov3d_gradients: GpuBuffer,

    pub scale_gradients: GpuBuffer,

    pub rotation_gradients: GpuBuffer,

    pub training_rendered_pixels: GpuBuffer,

    pub pixel_gradients: GpuBuffer,
}

impl TileResources {
    /// Allocates population-sized renderer resources without modifying live bindings.
    pub(crate) fn prepare_population<T: bytemuck::Pod>(
        gpu: &GpuContext,
        gaussians: &[T],
        sh_dc: &[[f32; 4]],
        pair_capacity: u32,
    ) -> Result<PreparedRendererPopulation> {
        let gaussian_count = gaussians.len();
        let max_visible = u32::try_from(gaussian_count)?;
        let capacity = TileRendererCapacity::new(max_visible, pair_capacity)?;
        let n0 = capacity.max_visible;
        let n1 = ceil_div(n0, WORKGROUP_SIZE).max(1);
        let n2 = ceil_div(n1, WORKGROUP_SIZE).max(1);
        let n3 = ceil_div(n2, WORKGROUP_SIZE).max(1);

        let gaussians = gpu
            .buffer("3dgs gaussians")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(gaussians)?;

        let sh_dc = gpu
            .buffer("3dgs SH DC")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(sh_dc)?;

        // Forward scratch depends on max_visible and must follow the new population size.
        let preprocess_outputs = gpu
            .buffer("preprocess outputs")
            .storage_read_write_empty::<PreprocessOutput>(n0 as usize)?;

        let tiles_touched = gpu
            .buffer("tiles touched")
            .storage_read_write_empty::<u32>(n0 as usize)?;

        /*
         * Prefix scan scratch buffers
         */
        let offsets0 = gpu
            .buffer("prefix offsets level 0")
            .storage_read_write_empty::<u32>(n0 as usize)?;

        let block_sums0 = gpu
            .buffer("prefix block sums level 0")
            .storage_read_write_empty::<u32>(n1 as usize)?;

        let offsets1 = gpu
            .buffer("prefix offsets level 1")
            .storage_read_write_empty::<u32>(n1 as usize)?;

        let block_sums1 = gpu
            .buffer("prefix block sums level 1")
            .storage_read_write_empty::<u32>(n2 as usize)?;

        let offsets2 = gpu
            .buffer("prefix offsets level 2")
            .storage_read_write_empty::<u32>(n2 as usize)?;

        let block_sums2 = gpu
            .buffer("prefix block sums level 2")
            .storage_read_write_empty::<u32>(n3 as usize)?;

        /*
         * Backward scratch buffers
         */
        let position_gradients = gpu
            .buffer("3dgs position gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuPositionGradient>(gaussian_count)?;

        let gaussian_gradients = gpu
            .buffer("3dgs Gaussian gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuGaussianGradient>(gaussian_count)?;

        let zero_gaussian_gradients = gpu
            .buffer("3dgs zero Gaussian gradients")
            .usage(wgpu::BufferUsages::COPY_SRC)
            .initialized(&vec![GpuGaussianGradient::default(); gaussian_count])?;

        let cov3d_gradients = gpu
            .buffer("3dgs cov3d gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuCov3dGradient>(gaussian_count)?;

        let scale_gradients = gpu
            .buffer("3dgs scale gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuScaleGradient>(gaussian_count)?;

        let rotation_gradients = gpu
            .buffer("3dgs rotation gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuRotationGradient>(gaussian_count)?;

        Ok(PreparedRendererPopulation {
            gaussians,
            sh_dc,
            preprocess_outputs,
            tiles_touched,
            offsets0,
            block_sums0,
            offsets1,
            block_sums1,
            offsets2,
            block_sums2,
            position_gradients,
            gaussian_gradients,
            zero_gaussian_gradients,
            cov3d_gradients,
            scale_gradients,
            rotation_gradients,
            capacity,
        })
    }

    /// Publishes the renderer buffers only after all renderer and training allocations succeed.
    pub(crate) fn commit_population(&mut self, prepared: PreparedRendererPopulation) {
        self.gaussians = prepared.gaussians;
        self.sh_dc = prepared.sh_dc;
        self.preprocess_outputs = prepared.preprocess_outputs;
        self.tiles_touched = prepared.tiles_touched;
        self.offsets0 = prepared.offsets0;
        self.block_sums0 = prepared.block_sums0;
        self.offsets1 = prepared.offsets1;
        self.block_sums1 = prepared.block_sums1;
        self.offsets2 = prepared.offsets2;
        self.block_sums2 = prepared.block_sums2;
        self.position_gradients = prepared.position_gradients;
        self.gaussian_gradients = prepared.gaussian_gradients;
        self.zero_gaussian_gradients = prepared.zero_gaussian_gradients;
        self.cov3d_gradients = prepared.cov3d_gradients;
        self.scale_gradients = prepared.scale_gradients;
        self.rotation_gradients = prepared.rotation_gradients;
        self.capacity = prepared.capacity;
    }

    pub fn new<T: bytemuck::Pod>(
        gpu: &GpuContext,
        gaussians: &[T],
        sh_dc: &[[f32; 4]],
        scene: SceneUniform,
        size: UVec2,
        capacity: TileRendererCapacity,
    ) -> Result<Self> {
        ensure!(!gaussians.is_empty(), "Gaussian input must not be empty");
        ensure!(
            gaussians.len() <= capacity.max_visible as usize,
            "gaussian count exceeds max_visible capacity"
        );
        ensure!(
            sh_dc.len() == gaussians.len(),
            "SH DC count must match Gaussian count"
        );

        let gaussian_count = gaussians.len();
        let gaussians = gpu
            .buffer("3dgs gaussians")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(gaussians)?;
        let sh_dc = gpu
            .buffer("3dgs SH DC")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(sh_dc)?;
        Self::from_shared(gpu, gaussians, sh_dc, gaussian_count, scene, size, capacity)
    }

    pub(crate) fn from_shared(
        gpu: &GpuContext,
        gaussians: GpuBuffer,
        sh_dc: GpuBuffer,
        gaussian_count: usize,
        scene: SceneUniform,
        size: UVec2,
        capacity: TileRendererCapacity,
    ) -> Result<Self> {
        let size = UVec2::new(size.x.max(1), size.y.max(1));
        let tiles = tile_grid(size);
        let tile_count = tiles
            .x
            .checked_mul(tiles.y)
            .context("tile count overflow")?;

        let n0 = capacity.max_visible;
        let n1 = ceil_div(n0, WORKGROUP_SIZE).max(1);
        let n2 = ceil_div(n1, WORKGROUP_SIZE).max(1);
        let n3 = ceil_div(n2, WORKGROUP_SIZE).max(1);

        let scene = gpu.buffer("3dgs scene").uniform(&scene)?;
        let preprocess_outputs = gpu
            .buffer("preprocess outputs")
            .storage_read_write_empty::<PreprocessOutput>(n0 as usize)?;
        let tiles_touched = gpu
            .buffer("tiles touched")
            .storage_read_write_empty::<u32>(n0 as usize)?;
        let visible_count = gpu
            .buffer("visible count")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<u32>(1)?;
        let zero = gpu
            .buffer("zero")
            .usage(wgpu::BufferUsages::COPY_SRC)
            .initialized_value(&0_u32)?;

        let prefix_dispatch_args = gpu
            .buffer("prefix dispatch args")
            .add_usage(wgpu::BufferUsages::INDIRECT)
            .storage_read_write_empty::<DispatchIndirectArgs>(5)?;
        let prefix_counts = gpu
            .buffer("prefix counts")
            .storage_read_write_empty::<PrefixCounts>(1)?;
        let prefix_level_params = [
            gpu.buffer("prefix level 0")
                .uniform(&PrefixLevelParams { level: 0 })?,
            gpu.buffer("prefix level 1")
                .uniform(&PrefixLevelParams { level: 1 })?,
            gpu.buffer("prefix level 2")
                .uniform(&PrefixLevelParams { level: 2 })?,
        ];

        let offsets0 = gpu
            .buffer("prefix offsets level 0")
            .storage_read_write_empty::<u32>(n0 as usize)?;
        let block_sums0 = gpu
            .buffer("prefix block sums level 0")
            .storage_read_write_empty::<u32>(n1 as usize)?;
        let offsets1 = gpu
            .buffer("prefix offsets level 1")
            .storage_read_write_empty::<u32>(n1 as usize)?;
        let block_sums1 = gpu
            .buffer("prefix block sums level 1")
            .storage_read_write_empty::<u32>(n2 as usize)?;
        let offsets2 = gpu
            .buffer("prefix offsets level 2")
            .storage_read_write_empty::<u32>(n2 as usize)?;
        let block_sums2 = gpu
            .buffer("prefix block sums level 2")
            .storage_read_write_empty::<u32>(n3 as usize)?;

        let pair_count_params = gpu.buffer("pair capacity").uniform(&PairCountParams {
            max_pairs: capacity.max_pairs,
        })?;
        let duplicate_params = gpu.buffer("duplicate params").uniform(&DuplicateParams {
            tiles_width: tiles.x,
            tiles_height: tiles.y,
            max_pairs: capacity.max_pairs,
            _pad: 0,
        })?;
        let total_pairs = gpu
            .buffer("total pairs")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<TotalPairs>(1)?;
        let pair_keys_a = gpu
            .buffer("pair keys A")
            .storage_read_write_empty::<PairKey>(capacity.max_pairs as usize)?;
        let pair_keys_b = gpu
            .buffer("pair keys B")
            .storage_read_write_empty::<PairKey>(capacity.max_pairs as usize)?;
        let pair_values_a = gpu
            .buffer("pair values A")
            .storage_read_write_empty::<u32>(capacity.max_pairs as usize)?;
        let pair_values_b = gpu
            .buffer("pair values B")
            .storage_read_write_empty::<u32>(capacity.max_pairs as usize)?;

        let radix_params = gpu
            .buffer("radix params")
            .storage_read_write_empty::<RadixSortParams>(RADIX_PASSES)?;
        let radix_pass_indices = [
            gpu.buffer("radix pass 0")
                .uniform(&RadixPassIndex { value: 0 })?,
            gpu.buffer("radix pass 1")
                .uniform(&RadixPassIndex { value: 1 })?,
            gpu.buffer("radix pass 2")
                .uniform(&RadixPassIndex { value: 2 })?,
            gpu.buffer("radix pass 3")
                .uniform(&RadixPassIndex { value: 3 })?,
            gpu.buffer("radix pass 4")
                .uniform(&RadixPassIndex { value: 4 })?,
            gpu.buffer("radix pass 5")
                .uniform(&RadixPassIndex { value: 5 })?,
            gpu.buffer("radix pass 6")
                .uniform(&RadixPassIndex { value: 6 })?,
            gpu.buffer("radix pass 7")
                .uniform(&RadixPassIndex { value: 7 })?,
        ];
        let radix_dispatch_args = gpu
            .buffer("radix dispatch args")
            .add_usage(wgpu::BufferUsages::INDIRECT)
            .storage_read_write_empty::<DispatchIndirectArgs>(1)?;
        let tile_range_dispatch_args = gpu
            .buffer("tile range dispatch args")
            .add_usage(wgpu::BufferUsages::INDIRECT)
            .storage_read_write_empty::<DispatchIndirectArgs>(1)?;
        let radix_histograms = gpu
            .buffer("radix histograms")
            .storage_read_write_empty::<u32>(RADIX_BINS * MAX_RADIX_WORKGROUPS)?;

        let tile_range_params = gpu
            .buffer("tile range params")
            .uniform(&TileRangeParams { tile_count })?;
        let tile_ranges = gpu
            .buffer("tile ranges")
            .storage_read_write_empty::<TileRange>(tile_count as usize)?;
        let output = gpu
            .texture("tile renderer output")
            .add_usage(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC)
            .storage_2d(size, wgpu::TextureFormat::Rgba8Unorm)?;

        let position_gradients = gpu
            .buffer("3dgs position gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuPositionGradient>(gaussian_count)?;

        let gaussian_gradients = gpu
            .buffer("3dgs Gaussian gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuGaussianGradient>(gaussian_count)?;

        let zero_gaussian_gradients = gpu
            .buffer("3dgs zero Gaussian gradients")
            .usage(wgpu::BufferUsages::COPY_SRC)
            .initialized(&vec![GpuGaussianGradient::default(); gaussian_count])?;

        let cov3d_gradients = gpu
            .buffer("3dgs cov3d gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuCov3dGradient>(gaussian_count)?;

        let scale_gradients = gpu
            .buffer("3dgs scale gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuScaleGradient>(gaussian_count)?;

        let rotation_gradients = gpu
            .buffer("3dgs rotation gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuRotationGradient>(gaussian_count)?;

        let pixel_count = size
            .x
            .checked_mul(size.y)
            .context("training pixel count overflow")? as usize;

        let training_rendered_pixels = gpu
            .buffer("3dgs training rendered pixels")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<[f32; 4]>(pixel_count)?;

        let pixel_gradients = gpu
            .buffer("3dgs pixel gradients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuPixelGradient>(pixel_count)?;

        Ok(Self {
            scene,
            gaussians,
            sh_dc,

            preprocess_outputs,
            tiles_touched,
            visible_count,
            zero,
            prefix_dispatch_args,
            prefix_counts,
            prefix_level_params,
            offsets0,
            block_sums0,
            offsets1,
            block_sums1,
            offsets2,
            block_sums2,
            pair_count_params,
            duplicate_params,
            total_pairs,
            pair_keys_a,
            pair_keys_b,
            pair_values_a,
            pair_values_b,
            radix_params,
            radix_pass_indices,
            radix_dispatch_args,
            tile_range_dispatch_args,
            radix_histograms,
            tile_range_params,
            tile_ranges,
            output,
            capacity,
            size,
            tiles,

            position_gradients,

            gaussian_gradients,
            zero_gaussian_gradients,
            cov3d_gradients,
            scale_gradients,
            rotation_gradients,

            training_rendered_pixels,
            pixel_gradients,
        })
    }

    pub fn update_scene(&self, scene: &SceneUniform) -> Result<()> {
        self.scene.write_value(scene)
    }

    pub fn resize(&mut self, gpu: &GpuContext, size: UVec2) -> Result<()> {
        let size = UVec2::new(size.x.max(1), size.y.max(1));
        let tiles = tile_grid(size);
        let tile_count = tiles
            .x
            .checked_mul(tiles.y)
            .context("tile count overflow")?;

        self.duplicate_params = gpu.buffer("duplicate params").uniform(&DuplicateParams {
            tiles_width: tiles.x,
            tiles_height: tiles.y,
            max_pairs: self.capacity.max_pairs,
            _pad: 0,
        })?;
        self.tile_range_params = gpu
            .buffer("tile range params")
            .uniform(&TileRangeParams { tile_count })?;
        self.tile_ranges = gpu
            .buffer("tile ranges")
            .storage_read_write_empty::<TileRange>(tile_count as usize)?;
        self.output = gpu
            .texture("tile renderer output")
            .add_usage(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC)
            .storage_2d(size, wgpu::TextureFormat::Rgba8Unorm)?;

        self.size = size;
        self.tiles = tiles;

        Ok(())
    }

    pub fn grow_pair_capacity(&mut self, gpu: &GpuContext, required_pairs: u32) -> Result<bool> {
        let current = self.capacity.max_pairs;

        let new_capacity = next_pair_capacity(current, required_pairs);

        if new_capacity == current {
            return Ok(false);
        }

        /*
         * Pair buffers are transient frame-local scratch buffers.
         * Their contents do not need to survive a capacity growth.
         */
        let pair_keys_a = gpu
            .buffer("pair keys A")
            .storage_read_write_empty::<PairKey>(new_capacity as usize)?;

        let pair_keys_b = gpu
            .buffer("pair keys B")
            .storage_read_write_empty::<PairKey>(new_capacity as usize)?;

        let pair_values_a = gpu
            .buffer("pair values A")
            .storage_read_write_empty::<u32>(new_capacity as usize)?;

        let pair_values_b = gpu
            .buffer("pair values B")
            .storage_read_write_empty::<u32>(new_capacity as usize)?;

        /*
         * These uniforms contain max_pairs, so they must
         * be recreated together with the pair buffers.
         */
        let pair_count_params = gpu.buffer("pair capacity").uniform(&PairCountParams {
            max_pairs: new_capacity,
        })?;

        let duplicate_params = gpu.buffer("duplicate params").uniform(&DuplicateParams {
            tiles_width: self.tiles.x,
            tiles_height: self.tiles.y,
            max_pairs: new_capacity,
            _pad: 0,
        })?;

        /*
         * Commit only after every allocation succeeded.
         */
        self.pair_keys_a = pair_keys_a;
        self.pair_keys_b = pair_keys_b;
        self.pair_values_a = pair_values_a;
        self.pair_values_b = pair_values_b;

        self.pair_count_params = pair_count_params;
        self.duplicate_params = duplicate_params;

        self.capacity.max_pairs = new_capacity;

        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_capacity_does_not_shrink() {
        assert_eq!(next_pair_capacity(100, 80), 100,);

        assert_eq!(next_pair_capacity(100, 100), 100,);
    }

    #[test]
    fn pair_capacity_doubles_when_required_exceeds_capacity() {
        assert_eq!(next_pair_capacity(100, 101), 200,);

        assert_eq!(next_pair_capacity(100, 150), 200,);
    }

    #[test]
    fn pair_capacity_grows_directly_to_large_requirement() {
        assert_eq!(next_pair_capacity(100, 350), 350,);
    }

    #[test]
    fn pair_capacity_growth_does_not_overflow_u32() {
        assert_eq!(next_pair_capacity(u32::MAX / 2 + 1, u32::MAX,), u32::MAX,);
    }
}
