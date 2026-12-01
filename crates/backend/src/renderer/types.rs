//! Host layouts shared with WGSL. Field order and padding are part of the GPU ABI.

use bytemuck::{Pod, Zeroable};

pub const TILE_SIZE: u32 = 16;
pub const WORKGROUP_SIZE: u32 = 256;
pub const RADIX_PASSES: usize = 8;
pub const RADIX_BINS: usize = 256;
pub const MAX_RADIX_WORKGROUPS: usize = 256;

/// Column-major camera matrices and image metadata consumed by every render pass.
///
/// `time` is retained for input compatibility; static 3D shaders do not use it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SceneUniform {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_pos: [f32; 3],
    pub gaussian_count: u32,
    pub screen_size: [u32; 2],
    pub near_far: [f32; 2],
    pub tan_fov: [f32; 2],
    pub time: f32,
    pub _pad0: u32,
}

/// Projected Gaussian data compacted by visibility, with its original population index.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PreprocessOutput {
    pub conic_opacity: [f32; 4],
    pub color_radius: [f32; 4],
    pub tile_rect: [u32; 4],
    pub uv_depth: [f32; 3],
    pub gaussian_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DispatchIndirectArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PrefixCounts {
    pub n0: u32,
    pub n1: u32,
    pub n2: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PrefixLevelParams {
    pub level: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PairCountParams {
    pub max_pairs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DuplicateParams {
    pub tiles_width: u32,
    pub tiles_height: u32,
    pub max_pairs: u32,
    pub _pad: u32,
}

/// GPU-generated pair counts used for dispatch and asynchronous overflow feedback.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TotalPairs {
    pub raw_total_pairs: u32,
    pub sort_pair_count: u32,
    pub visible_count: u32,
    pub overflow: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PairKey {
    pub tile_id: u32,
    pub depth_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RadixSortParams {
    pub num_elements: u32,
    pub shift: u32,
    pub num_workgroups: u32,
    pub num_blocks_per_workgroup: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RadixPassIndex {
    pub value: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TileRangeParams {
    pub tile_count: u32,
}

/// Half-open range of sorted pairs belonging to one screen tile.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TileRange {
    pub start: u32,
    pub end: u32,
}

pub const fn ceil_div(value: u32, divisor: u32) -> u32 {
    value / divisor + !value.is_multiple_of(divisor) as u32
}

pub fn tile_grid(size: glam::UVec2) -> glam::UVec2 {
    glam::UVec2::new(
        ceil_div(size.x.max(1), TILE_SIZE),
        ceil_div(size.y.max(1), TILE_SIZE),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_uniform_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<SceneUniform>(), 176);
        assert_eq!(std::mem::offset_of!(SceneUniform, view), 0);
        assert_eq!(std::mem::offset_of!(SceneUniform, proj), 64);
        assert_eq!(std::mem::offset_of!(SceneUniform, view_pos), 128);
        assert_eq!(std::mem::offset_of!(SceneUniform, gaussian_count), 140);
        assert_eq!(std::mem::offset_of!(SceneUniform, screen_size), 144);
        assert_eq!(std::mem::offset_of!(SceneUniform, near_far), 152);
        assert_eq!(std::mem::offset_of!(SceneUniform, tan_fov), 160);
        assert_eq!(std::mem::offset_of!(SceneUniform, time), 168);
        assert_eq!(std::mem::offset_of!(SceneUniform, _pad0), 172);
    }

    #[test]
    fn preprocess_output_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<PreprocessOutput>(), 64);
        assert_eq!(std::mem::offset_of!(PreprocessOutput, conic_opacity), 0);
        assert_eq!(std::mem::offset_of!(PreprocessOutput, color_radius), 16);
        assert_eq!(std::mem::offset_of!(PreprocessOutput, tile_rect), 32);
        assert_eq!(std::mem::offset_of!(PreprocessOutput, uv_depth), 48);
        assert_eq!(std::mem::offset_of!(PreprocessOutput, gaussian_id), 60);
    }

    #[test]
    fn dispatch_indirect_args_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<DispatchIndirectArgs>(), 16);
        assert_eq!(std::mem::offset_of!(DispatchIndirectArgs, x), 0);
        assert_eq!(std::mem::offset_of!(DispatchIndirectArgs, y), 4);
        assert_eq!(std::mem::offset_of!(DispatchIndirectArgs, z), 8);
        assert_eq!(std::mem::offset_of!(DispatchIndirectArgs, _pad), 12);
    }

    #[test]
    fn prefix_counts_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<PrefixCounts>(), 16);
        assert_eq!(std::mem::offset_of!(PrefixCounts, n0), 0);
        assert_eq!(std::mem::offset_of!(PrefixCounts, n1), 4);
        assert_eq!(std::mem::offset_of!(PrefixCounts, n2), 8);
        assert_eq!(std::mem::offset_of!(PrefixCounts, _pad), 12);
    }

    #[test]
    fn prefix_level_params_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<PrefixLevelParams>(), 4);
        assert_eq!(std::mem::offset_of!(PrefixLevelParams, level), 0);
    }

    #[test]
    fn pair_count_params_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<PairCountParams>(), 4);
        assert_eq!(std::mem::offset_of!(PairCountParams, max_pairs), 0);
    }

    #[test]
    fn duplicate_params_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<DuplicateParams>(), 16);
        assert_eq!(std::mem::offset_of!(DuplicateParams, tiles_width), 0);
        assert_eq!(std::mem::offset_of!(DuplicateParams, tiles_height), 4);
        assert_eq!(std::mem::offset_of!(DuplicateParams, max_pairs), 8);
        assert_eq!(std::mem::offset_of!(DuplicateParams, _pad), 12);
    }

    #[test]
    fn total_pairs_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<TotalPairs>(), 16);
        assert_eq!(std::mem::offset_of!(TotalPairs, raw_total_pairs), 0);
        assert_eq!(std::mem::offset_of!(TotalPairs, sort_pair_count), 4);
        assert_eq!(std::mem::offset_of!(TotalPairs, visible_count), 8);
        assert_eq!(std::mem::offset_of!(TotalPairs, overflow), 12);
    }

    #[test]
    fn pair_key_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<PairKey>(), 8);
        assert_eq!(std::mem::offset_of!(PairKey, tile_id), 0);
        assert_eq!(std::mem::offset_of!(PairKey, depth_bits), 4);
    }

    #[test]
    fn radix_sort_params_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<RadixSortParams>(), 16);
        assert_eq!(std::mem::offset_of!(RadixSortParams, num_elements), 0);
        assert_eq!(std::mem::offset_of!(RadixSortParams, shift), 4);
        assert_eq!(std::mem::offset_of!(RadixSortParams, num_workgroups), 8);
        assert_eq!(
            std::mem::offset_of!(RadixSortParams, num_blocks_per_workgroup),
            12
        );
    }

    #[test]
    fn radix_pass_index_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<RadixPassIndex>(), 4);
        assert_eq!(std::mem::offset_of!(RadixPassIndex, value), 0);
    }

    #[test]
    fn tile_range_params_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<TileRangeParams>(), 4);
        assert_eq!(std::mem::offset_of!(TileRangeParams, tile_count), 0);
    }

    #[test]
    fn tile_range_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<TileRange>(), 8);
        assert_eq!(std::mem::offset_of!(TileRange, start), 0);
        assert_eq!(std::mem::offset_of!(TileRange, end), 4);
    }
}
