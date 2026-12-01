use crate::training::GpuDensificationStats;
use anyhow::{Context, Result, ensure};
use bytemuck::Zeroable;
use glam::{Quat, Vec3};
use rand::Rng;
use splat::model::Gaussian3d;

/// Spatial mutation thresholds, schedule, and opacity-reset limit.
///
/// The size threshold is `percent_dense * scene_extent` in world-space scale.
#[derive(Clone, Copy, Debug)]
pub struct TrainingDensificationConfig {
    pub schedule: DensificationSchedule,

    pub gradient_threshold: f32,
    pub percent_dense: f32,
    pub scene_extent: f32,
    pub min_opacity: f32,

    pub split_count: usize,

    pub opacity_reset_max: f32,
}

impl TrainingDensificationConfig {
    /// Validates finite thresholds, positive scene extent, at least two split children, and reset alpha.
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.gradient_threshold.is_finite() && self.gradient_threshold >= 0.0,
            "gradient threshold must be finite and non-negative",
        );

        ensure!(
            self.percent_dense.is_finite() && self.percent_dense >= 0.0,
            "percent dense must be finite and non-negative",
        );

        ensure!(
            self.scene_extent.is_finite() && self.scene_extent > 0.0,
            "scene extent must be finite and positive",
        );

        ensure!(
            self.min_opacity.is_finite() && (0.0..=1.0).contains(&self.min_opacity),
            "minimum opacity must be finite and in [0, 1]",
        );

        ensure!(
            self.split_count >= 2,
            "split requires at least two children",
        );

        ensure!(
            self.opacity_reset_max.is_finite()
                && self.opacity_reset_max > 0.0
                && self.opacity_reset_max < 1.0,
            "opacity reset maximum must be finite and in (0, 1)",
        );

        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DensificationActions {
    pub densify_and_prune: bool,
    pub reset_opacity: bool,
}

/// One-based action schedule with an exclusive end and a strict densification start bound.
///
/// A zero interval disables its action; opacity reset shares the exclusive end bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DensificationSchedule {
    pub densify_from_step: u32,
    pub densify_until_step: u32,
    pub densification_interval: u32,
    pub opacity_reset_interval: u32,
}

impl Default for DensificationSchedule {
    fn default() -> Self {
        Self {
            densify_from_step: 500,
            densify_until_step: 15_000,
            densification_interval: 100,
            opacity_reset_interval: 3_000,
        }
    }
}

impl DensificationSchedule {
    /// Returns actions due after the given number of completed iterations.
    pub fn actions(&self, step: u32) -> DensificationActions {
        // The upper bound is exclusive, including opacity resets.
        if step >= self.densify_until_step {
            return DensificationActions::default();
        }

        let densify_and_prune = step > self.densify_from_step
            && self.densification_interval > 0
            && step.is_multiple_of(self.densification_interval);

        let reset_opacity =
            self.opacity_reset_interval > 0 && step.is_multiple_of(self.opacity_reset_interval);

        DensificationActions {
            densify_and_prune,
            reset_opacity,
        }
    }
}

/// Mutation plan and population counts for one combined densification event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DensifyAndPruneResult {
    pub plan: DensificationPlan,
    pub previous_count: usize,
    pub clone_count: usize,
    pub split_parent_count: usize,
    pub split_child_count: usize,
    pub pruned_count: usize,
    pub new_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DensificationPlan {
    pub clone_ids: Vec<usize>,
    pub split_ids: Vec<usize>,
    pub prune_ids: Vec<usize>,
}

/// Split parent IDs and counts after replacing parents with sampled children.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitResult {
    pub candidate_ids: Vec<usize>,
    pub previous_count: usize,
    pub split_parent_count: usize,
    pub child_count: usize,
    pub new_count: usize,
}

#[derive(Debug)]
pub struct SplitGaussianParameters {
    pub gaussians: Vec<Gaussian3d>,
    pub sh_dc: Vec<[f32; 4]>,
}

/// Removed Gaussian IDs and survivor count after pruning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PruneResult {
    pub candidate_ids: Vec<usize>,
    pub previous_count: usize,
    pub pruned_count: usize,
    pub new_count: usize,
}

/// Clone candidate IDs and population sizes after a clone operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CloneResult {
    pub candidate_ids: Vec<usize>,
    pub previous_count: usize,
    pub cloned_count: usize,
    pub new_count: usize,
}

/// Owned CPU snapshot of parameters, all optimizer moments, and densification observations.
///
/// Every per-Gaussian vector must have the same length and use the same index ordering.
#[derive(Debug)]
pub struct TrainingState {
    pub gaussians: Vec<Gaussian3d>,
    pub sh_dc: Vec<[f32; 4]>,

    pub color_adam_first_moment: Vec<[f32; 4]>,
    pub color_adam_second_moment: Vec<[f32; 4]>,

    pub opacity_adam_first_moment: Vec<f32>,
    pub opacity_adam_second_moment: Vec<f32>,

    pub position_adam_first_moment: Vec<[f32; 4]>,
    pub position_adam_second_moment: Vec<[f32; 4]>,

    pub scale_adam_first_moment: Vec<[f32; 4]>,
    pub scale_adam_second_moment: Vec<[f32; 4]>,

    pub rotation_adam_first_moment: Vec<[f32; 4]>,
    pub rotation_adam_second_moment: Vec<[f32; 4]>,

    pub densification_stats: Vec<GpuDensificationStats>,
}

impl TrainingState {
    /// Borrows the snapshot arrays without copying parameters or optimizer history.
    pub fn as_ref(&self) -> TrainingStateRef<'_> {
        TrainingStateRef {
            gaussians: &self.gaussians,
            sh_dc: &self.sh_dc,

            color_adam_first_moment: &self.color_adam_first_moment,
            color_adam_second_moment: &self.color_adam_second_moment,

            opacity_adam_first_moment: &self.opacity_adam_first_moment,
            opacity_adam_second_moment: &self.opacity_adam_second_moment,

            position_adam_first_moment: &self.position_adam_first_moment,
            position_adam_second_moment: &self.position_adam_second_moment,

            scale_adam_first_moment: &self.scale_adam_first_moment,
            scale_adam_second_moment: &self.scale_adam_second_moment,

            rotation_adam_first_moment: &self.rotation_adam_first_moment,
            rotation_adam_second_moment: &self.rotation_adam_second_moment,
        }
    }
}

pub struct TrainingStateRef<'a> {
    pub gaussians: &'a [Gaussian3d],
    pub sh_dc: &'a [[f32; 4]],

    pub color_adam_first_moment: &'a [[f32; 4]],
    pub color_adam_second_moment: &'a [[f32; 4]],

    pub opacity_adam_first_moment: &'a [f32],
    pub opacity_adam_second_moment: &'a [f32],

    pub position_adam_first_moment: &'a [[f32; 4]],
    pub position_adam_second_moment: &'a [[f32; 4]],

    pub scale_adam_first_moment: &'a [[f32; 4]],
    pub scale_adam_second_moment: &'a [[f32; 4]],

    pub rotation_adam_first_moment: &'a [[f32; 4]],
    pub rotation_adam_second_moment: &'a [[f32; 4]],
}

#[derive(Debug)]
pub struct GaussianCloneResult {
    pub gaussians: Vec<Gaussian3d>,
    pub sh_dc: Vec<[f32; 4]>,
}

fn validate_training_state(state: &TrainingStateRef<'_>) -> Result<()> {
    let gaussian_count = state.gaussians.len();

    let lengths = [
        ("sh_dc", state.sh_dc.len()),
        (
            "color_adam_first_moment",
            state.color_adam_first_moment.len(),
        ),
        (
            "color_adam_second_moment",
            state.color_adam_second_moment.len(),
        ),
        (
            "opacity_adam_first_moment",
            state.opacity_adam_first_moment.len(),
        ),
        (
            "opacity_adam_second_moment",
            state.opacity_adam_second_moment.len(),
        ),
        (
            "position_adam_first_moment",
            state.position_adam_first_moment.len(),
        ),
        (
            "position_adam_second_moment",
            state.position_adam_second_moment.len(),
        ),
        (
            "scale_adam_first_moment",
            state.scale_adam_first_moment.len(),
        ),
        (
            "scale_adam_second_moment",
            state.scale_adam_second_moment.len(),
        ),
        (
            "rotation_adam_first_moment",
            state.rotation_adam_first_moment.len(),
        ),
        (
            "rotation_adam_second_moment",
            state.rotation_adam_second_moment.len(),
        ),
    ];

    for (name, len) in lengths {
        ensure!(
            len == gaussian_count,
            "{name} count {len} does not match \
             Gaussian count {gaussian_count}",
        );
    }

    Ok(())
}

/// Appends clones in candidate order, retaining original moments and zeroing clone moments.
///
/// Resets observations for the resulting population and rejects invalid or duplicate candidate IDs.
pub fn build_cloned_training_state(
    state: TrainingStateRef<'_>,
    candidate_ids: &[usize],
) -> Result<TrainingState> {
    validate_training_state(&state)?;

    let cloned_parameters = clone_gaussian_parameters(state.gaussians, state.sh_dc, candidate_ids)?;

    let clone_count = candidate_ids.len();

    let gaussian_count = cloned_parameters.gaussians.len();

    Ok(TrainingState {
        gaussians: cloned_parameters.gaussians,

        sh_dc: cloned_parameters.sh_dc,

        color_adam_first_moment: extend_adam_state_with_zeros(
            state.color_adam_first_moment,
            clone_count,
        )?,

        color_adam_second_moment: extend_adam_state_with_zeros(
            state.color_adam_second_moment,
            clone_count,
        )?,

        opacity_adam_first_moment: extend_adam_state_with_zeros(
            state.opacity_adam_first_moment,
            clone_count,
        )?,

        opacity_adam_second_moment: extend_adam_state_with_zeros(
            state.opacity_adam_second_moment,
            clone_count,
        )?,

        position_adam_first_moment: extend_adam_state_with_zeros(
            state.position_adam_first_moment,
            clone_count,
        )?,

        position_adam_second_moment: extend_adam_state_with_zeros(
            state.position_adam_second_moment,
            clone_count,
        )?,

        scale_adam_first_moment: extend_adam_state_with_zeros(
            state.scale_adam_first_moment,
            clone_count,
        )?,

        scale_adam_second_moment: extend_adam_state_with_zeros(
            state.scale_adam_second_moment,
            clone_count,
        )?,

        rotation_adam_first_moment: extend_adam_state_with_zeros(
            state.rotation_adam_first_moment,
            clone_count,
        )?,

        rotation_adam_second_moment: extend_adam_state_with_zeros(
            state.rotation_adam_second_moment,
            clone_count,
        )?,

        densification_stats: reset_densification_stats(gaussian_count),
    })
}

pub fn reset_densification_stats(gaussian_count: usize) -> Vec<GpuDensificationStats> {
    vec![GpuDensificationStats::default(); gaussian_count]
}

pub fn clone_gaussian_parameters(
    gaussians: &[Gaussian3d],
    sh_dc: &[[f32; 4]],
    candidate_ids: &[usize],
) -> Result<GaussianCloneResult> {
    ensure!(
        gaussians.len() == sh_dc.len(),
        "Gaussian count and SH DC count must match: \
         gaussians={}, sh_dc={}",
        gaussians.len(),
        sh_dc.len(),
    );

    let new_count = gaussians
        .len()
        .checked_add(candidate_ids.len())
        .context("Gaussian count overflow after cloning")?;

    let mut cloned_gaussians = Vec::with_capacity(new_count);

    let mut cloned_sh_dc = Vec::with_capacity(new_count);

    cloned_gaussians.extend_from_slice(gaussians);
    cloned_sh_dc.extend_from_slice(sh_dc);

    for &gaussian_id in candidate_ids {
        ensure!(
            gaussian_id < gaussians.len(),
            "clone candidate Gaussian ID is out of range: \
             id={}, gaussian_count={}",
            gaussian_id,
            gaussians.len(),
        );

        cloned_gaussians.push(gaussians[gaussian_id]);

        cloned_sh_dc.push(sh_dc[gaussian_id]);
    }

    Ok(GaussianCloneResult {
        gaussians: cloned_gaussians,
        sh_dc: cloned_sh_dc,
    })
}

pub fn extend_adam_state_with_zeros<T>(state: &[T], clone_count: usize) -> Result<Vec<T>>
where
    T: Copy + Zeroable,
{
    let new_count = state
        .len()
        .checked_add(clone_count)
        .context("Adam state count overflow after cloning")?;

    let mut extended = Vec::with_capacity(new_count);

    extended.extend_from_slice(state);

    // New clones start with zero moments instead of inheriting the parent's optimization history.
    extended.resize(new_count, T::zeroed());

    Ok(extended)
}

/// Selects observed, high-gradient Gaussians at or below the spatial size threshold.
pub fn select_clone_candidates(
    gaussians: &[Gaussian3d],
    stats: &[GpuDensificationStats],
    gradient_threshold: f32,
    percent_dense: f32,
    scene_extent: f32,
) -> Result<Vec<usize>> {
    ensure!(
        gaussians.len() == stats.len(),
        "Gaussian count and densification stats count must match: \
         gaussians={}, stats={}",
        gaussians.len(),
        stats.len(),
    );

    let candidates = gaussians
        .iter()
        .zip(stats)
        .enumerate()
        .filter_map(|(gaussian_id, (gaussian, stats))| {
            is_clone_candidate(
                gaussian,
                *stats,
                gradient_threshold,
                percent_dense,
                scene_extent,
            )
            .then_some(gaussian_id)
        })
        .collect();

    Ok(candidates)
}

pub fn average_densification_gradient(stats: GpuDensificationStats) -> f32 {
    if stats.sample_count == 0 {
        return 0.0;
    }

    stats.gradient_sum / stats.sample_count as f32
}

pub fn is_clone_candidate(
    gaussian: &Gaussian3d,
    stats: GpuDensificationStats,
    gradient_threshold: f32,
    percent_dense: f32,
    scene_extent: f32,
) -> bool {
    average_densification_gradient(stats) >= gradient_threshold
        && max_activated_scale(gaussian) <= percent_dense * scene_extent
}

/// Selects Gaussians whose sigmoid opacity is strictly below `min_opacity`.
pub fn select_prune_candidates(gaussians: &[Gaussian3d], min_opacity: f32) -> Result<Vec<usize>> {
    ensure!(min_opacity.is_finite(), "minimum opacity must be finite",);

    ensure!(
        (0.0..=1.0).contains(&min_opacity),
        "minimum opacity must be between 0 and 1",
    );

    let mut candidate_ids = Vec::new();

    for (gaussian_id, gaussian) in gaussians.iter().enumerate() {
        ensure!(
            gaussian.opacity.is_finite(),
            "Gaussian {gaussian_id} has \
             non-finite opacity logit",
        );

        if is_prune_candidate(gaussian, min_opacity) {
            candidate_ids.push(gaussian_id);
        }
    }

    Ok(candidate_ids)
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn logit(probability: f32) -> f32 {
    (probability / (1.0 - probability)).ln()
}

pub fn is_prune_candidate(gaussian: &Gaussian3d, min_opacity: f32) -> bool {
    sigmoid(gaussian.opacity) < min_opacity
}

fn build_prune_mask(gaussian_count: usize, candidate_ids: &[usize]) -> Result<Vec<bool>> {
    let mut prune_mask = vec![false; gaussian_count];

    for &gaussian_id in candidate_ids {
        ensure!(
            gaussian_id < gaussian_count,
            "prune candidate Gaussian ID {} \
             is out of range for {} Gaussians",
            gaussian_id,
            gaussian_count,
        );

        ensure!(
            !prune_mask[gaussian_id],
            "duplicate prune candidate \
             Gaussian ID {gaussian_id}",
        );

        prune_mask[gaussian_id] = true;
    }

    Ok(prune_mask)
}

/// Keeps survivors in original order with their moments, then resets observations.
///
/// Rejects invalid candidate IDs and total pruning.
pub fn build_pruned_training_state(
    state: TrainingStateRef<'_>,
    candidate_ids: &[usize],
) -> Result<TrainingState> {
    validate_training_state(&state)?;

    let gaussian_count = state.gaussians.len();

    let prune_mask = build_prune_mask(gaussian_count, candidate_ids)?;

    let survivor_count = prune_mask.iter().filter(|&&prune| !prune).count();

    // The renderer requires a nonempty population; reject total pruning before mutation.
    ensure!(survivor_count > 0, "pruning would remove all Gaussians",);

    Ok(TrainingState {
        gaussians: retain_survivors(state.gaussians, &prune_mask),

        sh_dc: retain_survivors(state.sh_dc, &prune_mask),

        color_adam_first_moment: retain_survivors(state.color_adam_first_moment, &prune_mask),

        color_adam_second_moment: retain_survivors(state.color_adam_second_moment, &prune_mask),

        opacity_adam_first_moment: retain_survivors(state.opacity_adam_first_moment, &prune_mask),

        opacity_adam_second_moment: retain_survivors(state.opacity_adam_second_moment, &prune_mask),

        position_adam_first_moment: retain_survivors(state.position_adam_first_moment, &prune_mask),

        position_adam_second_moment: retain_survivors(
            state.position_adam_second_moment,
            &prune_mask,
        ),

        scale_adam_first_moment: retain_survivors(state.scale_adam_first_moment, &prune_mask),

        scale_adam_second_moment: retain_survivors(state.scale_adam_second_moment, &prune_mask),

        rotation_adam_first_moment: retain_survivors(state.rotation_adam_first_moment, &prune_mask),

        rotation_adam_second_moment: retain_survivors(
            state.rotation_adam_second_moment,
            &prune_mask,
        ),

        // A population change starts a new observation cycle for survivors as well as children.
        densification_stats: reset_densification_stats(survivor_count),
    })
}

fn retain_survivors<T: Copy>(values: &[T], prune_mask: &[bool]) -> Vec<T> {
    values
        .iter()
        .zip(prune_mask)
        .filter_map(|(&value, &prune)| (!prune).then_some(value))
        .collect()
}

pub fn is_split_candidate(
    gaussian: &Gaussian3d,
    stats: GpuDensificationStats,
    gradient_threshold: f32,
    percent_dense: f32,
    scene_extent: f32,
) -> bool {
    let average_gradient = average_densification_gradient(stats);

    let max_scale = max_activated_scale(gaussian);

    let dense_scale_threshold = percent_dense * scene_extent;

    average_gradient >= gradient_threshold && max_scale > dense_scale_threshold
}

fn max_activated_scale(gaussian: &Gaussian3d) -> f32 {
    gaussian
        .scale
        .iter()
        .map(|&log_scale| log_scale.exp())
        .fold(0.0_f32, f32::max)
}

/// Selects observed, high-gradient Gaussians above the spatial size threshold.
pub fn select_split_candidates(
    gaussians: &[Gaussian3d],
    stats: &[GpuDensificationStats],
    gradient_threshold: f32,
    percent_dense: f32,
    scene_extent: f32,
) -> Result<Vec<usize>> {
    ensure!(
        gaussians.len() == stats.len(),
        "densification stats count {} does not match Gaussian count {}",
        stats.len(),
        gaussians.len(),
    );

    ensure!(
        gradient_threshold.is_finite() && gradient_threshold >= 0.0,
        "gradient threshold must be finite and non-negative",
    );

    ensure!(
        percent_dense.is_finite() && percent_dense >= 0.0,
        "percent dense must be finite and non-negative",
    );

    ensure!(
        scene_extent.is_finite() && scene_extent > 0.0,
        "scene extent must be finite and positive",
    );

    Ok(gaussians
        .iter()
        .zip(stats.iter().copied())
        .enumerate()
        .filter_map(|(gaussian_id, (gaussian, stats))| {
            is_split_candidate(
                gaussian,
                stats,
                gradient_threshold,
                percent_dense,
                scene_extent,
            )
            .then_some(gaussian_id)
        })
        .collect())
}

pub fn split_gaussian_parameters_with_samples(
    parent: &Gaussian3d,
    parent_sh_dc: [f32; 4],
    standard_normal_samples: &[[f32; 3]],
) -> Result<SplitGaussianParameters> {
    let split_count = standard_normal_samples.len();

    ensure!(split_count >= 2, "split requires at least two children",);

    let split_count_f32 = split_count as f32;

    // For N children, scale_child = scale_parent / (0.8 * N).
    // Stored log-scales therefore subtract log(0.8 * N).
    let scale_reduction = (0.8 * split_count_f32).ln();

    let child_scale = [
        parent.scale[0] - scale_reduction,
        parent.scale[1] - scale_reduction,
        parent.scale[2] - scale_reduction,
    ];

    let activated_scale = Vec3::new(
        parent.scale[0].exp(),
        parent.scale[1].exp(),
        parent.scale[2].exp(),
    );

    let rotation = normalized_rotation(parent.rotation);

    let parent_position = Vec3::from_array(parent.position);

    let mut gaussians = Vec::with_capacity(split_count);

    let mut sh_dc = Vec::with_capacity(split_count);

    for sample in standard_normal_samples {
        /*
         * sample ~ N(0, I)
         *
         * local offset:
         * sample * parent activated scale
         */
        let sample = Vec3::from_array(*sample);

        let local_offset = sample * activated_scale;

        let world_offset = rotation * local_offset;

        let child_position = parent_position + world_offset;

        let mut child = *parent;

        child.position = child_position.to_array();

        child.scale = child_scale;

        // Geometry and higher SH terms are copied from the parent; trained SH DC lives in a separate buffer.
        gaussians.push(child);
        sh_dc.push(parent_sh_dc);
    }

    Ok(SplitGaussianParameters { gaussians, sh_dc })
}

fn normalized_rotation(rotation: [f32; 4]) -> Quat {
    let norm_squared = rotation.iter().map(|value| value * value).sum::<f32>();

    if norm_squared < 1e-12 {
        return Quat::IDENTITY;
    }

    Quat::from_xyzw(rotation[1], rotation[2], rotation[3], rotation[0]).normalize()
}

/// Samples children in the parent's rotated scale frame and shrinks their scale by `0.8 * N`.
///
/// Retains raw rotation, opacity, and SH values; consumes RNG samples in child order.
pub fn split_gaussian_parameters<R: Rng + ?Sized>(
    parent: &Gaussian3d,
    parent_sh_dc: [f32; 4],
    split_count: usize,
    rng: &mut R,
) -> Result<SplitGaussianParameters> {
    ensure!(split_count >= 2, "split requires at least two children",);

    let mut samples = Vec::with_capacity(split_count);

    for _ in 0..split_count {
        samples.push([
            standard_normal(rng),
            standard_normal(rng),
            standard_normal(rng),
        ]);
    }

    split_gaussian_parameters_with_samples(parent, parent_sh_dc, &samples)
}

fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    loop {
        let u1: f32 = rng.random();
        let u2: f32 = rng.random();

        // Exclude zero so the Box-Muller transform never evaluates ln(0).
        if u1 <= 0.0 {
            continue;
        }

        return (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
    }
}

/// Removes split parents and appends children in candidate order.
///
/// Survivors retain moments; children start at zero and all observations reset.
pub fn build_split_training_state<R: Rng + ?Sized>(
    state: TrainingStateRef<'_>,
    candidate_ids: &[usize],
    split_count: usize,
    rng: &mut R,
) -> Result<TrainingState> {
    validate_training_state(&state)?;

    ensure!(
        !candidate_ids.is_empty(),
        "split requires at least one candidate",
    );

    ensure!(split_count >= 2, "split requires at least two children",);

    let gaussian_count = state.gaussians.len();

    let split_mask = build_split_mask(gaussian_count, candidate_ids)?;

    let split_parent_count = candidate_ids.len();

    let child_count = split_parent_count
        .checked_mul(split_count)
        .context("split child count overflow")?;

    let survivor_count = gaussian_count
        .checked_sub(split_parent_count)
        .context("split survivor count underflow")?;

    let new_count = survivor_count
        .checked_add(child_count)
        .context("Gaussian count overflow after split")?;

    let mut gaussians = retain_survivors(state.gaussians, &split_mask);

    let mut sh_dc = retain_survivors(state.sh_dc, &split_mask);

    gaussians.reserve(child_count);
    sh_dc.reserve(child_count);

    // Keep candidate order and per-parent child order stable to preserve seeded sampling behavior.
    for &parent_id in candidate_ids {
        let children = split_gaussian_parameters(
            &state.gaussians[parent_id],
            state.sh_dc[parent_id],
            split_count,
            rng,
        )?;

        gaussians.extend(children.gaussians);

        sh_dc.extend(children.sh_dc);
    }

    ensure!(
        gaussians.len() == new_count,
        "split produced {} Gaussians, \
         expected {}",
        gaussians.len(),
        new_count,
    );

    ensure!(
        sh_dc.len() == new_count,
        "split produced {} SH DC values, \
         expected {}",
        sh_dc.len(),
        new_count,
    );

    Ok(TrainingState {
        gaussians,
        sh_dc,

        color_adam_first_moment: retain_survivors_and_extend_with_zeros(
            state.color_adam_first_moment,
            &split_mask,
            child_count,
        )?,

        color_adam_second_moment: retain_survivors_and_extend_with_zeros(
            state.color_adam_second_moment,
            &split_mask,
            child_count,
        )?,

        opacity_adam_first_moment: retain_survivors_and_extend_with_zeros(
            state.opacity_adam_first_moment,
            &split_mask,
            child_count,
        )?,

        opacity_adam_second_moment: retain_survivors_and_extend_with_zeros(
            state.opacity_adam_second_moment,
            &split_mask,
            child_count,
        )?,

        position_adam_first_moment: retain_survivors_and_extend_with_zeros(
            state.position_adam_first_moment,
            &split_mask,
            child_count,
        )?,

        position_adam_second_moment: retain_survivors_and_extend_with_zeros(
            state.position_adam_second_moment,
            &split_mask,
            child_count,
        )?,

        scale_adam_first_moment: retain_survivors_and_extend_with_zeros(
            state.scale_adam_first_moment,
            &split_mask,
            child_count,
        )?,

        scale_adam_second_moment: retain_survivors_and_extend_with_zeros(
            state.scale_adam_second_moment,
            &split_mask,
            child_count,
        )?,

        rotation_adam_first_moment: retain_survivors_and_extend_with_zeros(
            state.rotation_adam_first_moment,
            &split_mask,
            child_count,
        )?,

        rotation_adam_second_moment: retain_survivors_and_extend_with_zeros(
            state.rotation_adam_second_moment,
            &split_mask,
            child_count,
        )?,

        densification_stats: reset_densification_stats(new_count),
    })
}

fn build_split_mask(gaussian_count: usize, candidate_ids: &[usize]) -> Result<Vec<bool>> {
    let mut split_mask = vec![false; gaussian_count];

    for &gaussian_id in candidate_ids {
        ensure!(
            gaussian_id < gaussian_count,
            "split candidate Gaussian ID {} \
             is out of range for {} Gaussians",
            gaussian_id,
            gaussian_count,
        );

        ensure!(
            !split_mask[gaussian_id],
            "duplicate split candidate \
             Gaussian ID {gaussian_id}",
        );

        split_mask[gaussian_id] = true;
    }

    Ok(split_mask)
}

fn retain_survivors_and_extend_with_zeros<T>(
    values: &[T],
    split_mask: &[bool],
    child_count: usize,
) -> Result<Vec<T>>
where
    T: Copy + bytemuck::Zeroable,
{
    let survivors = retain_survivors(values, split_mask);

    extend_adam_state_with_zeros(&survivors, child_count)
}

/// Clamps sigmoid opacity, clearing opacity moments for every Gaussian.
///
/// Preserves all other state and returns the number of clamped opacities.
pub fn reset_opacity_training_state(state: &mut TrainingState, max_opacity: f32) -> Result<usize> {
    ensure!(
        max_opacity.is_finite() && max_opacity > 0.0 && max_opacity < 1.0,
        "max opacity must be finite and in (0, 1)",
    );

    validate_training_state(&state.as_ref())?;

    let reset_logit = logit(max_opacity);

    let mut reset_count = 0;

    for gaussian in &mut state.gaussians {
        ensure!(
            gaussian.opacity.is_finite(),
            "Gaussian opacity logit must be finite",
        );

        let opacity = sigmoid(gaussian.opacity);

        // Clamp min(sigmoid(raw), max_opacity), leaving logits below the limit untouched.
        if opacity > max_opacity {
            gaussian.opacity = reset_logit;

            reset_count += 1;
        }
    }

    // Reset opacity moments for every Gaussian, including those whose opacity was not clamped.
    state.opacity_adam_first_moment.fill(0.0);

    state.opacity_adam_second_moment.fill(0.0);

    Ok(reset_count)
}

/// Selects clone, split, and prune sets using one consistent population snapshot.
///
/// Pruning takes precedence over both clone and split selection.
pub fn build_densification_plan(
    gaussians: &[Gaussian3d],
    stats: &[GpuDensificationStats],
    gradient_threshold: f32,
    percent_dense: f32,
    scene_extent: f32,
    min_opacity: f32,
) -> Result<DensificationPlan> {
    // All decisions must use one snapshot so candidate IDs refer to the same population.
    let clone_ids = select_clone_candidates(
        gaussians,
        stats,
        gradient_threshold,
        percent_dense,
        scene_extent,
    )?;

    let split_ids = select_split_candidates(
        gaussians,
        stats,
        gradient_threshold,
        percent_dense,
        scene_extent,
    )?;

    let prune_ids = select_prune_candidates(gaussians, min_opacity)?;

    // Pruning takes precedence: removed Gaussians must not also generate clones or split children.
    let mut prune_mask = vec![false; gaussians.len()];

    for &gaussian_id in &prune_ids {
        prune_mask[gaussian_id] = true;
    }

    let clone_ids = clone_ids
        .into_iter()
        .filter(|&gaussian_id| !prune_mask[gaussian_id])
        .collect();

    let split_ids = split_ids
        .into_iter()
        .filter(|&gaussian_id| !prune_mask[gaussian_id])
        .collect();

    Ok(DensificationPlan {
        clone_ids,
        split_ids,
        prune_ids,
    })
}

/// Applies a combined plan while preserving survivor order and optimizer history.
///
/// New Gaussians start with zero moments; split sampling follows candidate order.
pub fn build_densified_training_state<R: Rng + ?Sized>(
    state: TrainingStateRef<'_>,
    plan: &DensificationPlan,
    split_count: usize,
    rng: &mut R,
) -> Result<TrainingState> {
    validate_training_state(&state)?;

    ensure!(split_count >= 2, "split requires at least two children",);

    ensure!(
        !plan.clone_ids.is_empty() || !plan.split_ids.is_empty() || !plan.prune_ids.is_empty(),
        "densification plan contains no mutations",
    );

    let gaussian_count = state.gaussians.len();

    validate_densification_plan(gaussian_count, plan)?;

    // Split parents and pruned Gaussians are removed; clone parents survive.
    let mut remove_mask = vec![false; gaussian_count];

    for &id in &plan.split_ids {
        remove_mask[id] = true;
    }

    for &id in &plan.prune_ids {
        remove_mask[id] = true;
    }

    let removed_count = plan
        .split_ids
        .len()
        .checked_add(plan.prune_ids.len())
        .context("removed Gaussian count overflow")?;

    let survivor_count = gaussian_count
        .checked_sub(removed_count)
        .context("survivor count underflow")?;

    let clone_count = plan.clone_ids.len();

    let split_child_count = plan
        .split_ids
        .len()
        .checked_mul(split_count)
        .context("split child count overflow")?;

    let generated_count = clone_count
        .checked_add(split_child_count)
        .context("generated Gaussian count overflow")?;

    let new_count = survivor_count
        .checked_add(generated_count)
        .context("Gaussian count overflow after densification")?;

    ensure!(
        new_count > 0,
        "densification cannot produce an empty population",
    );

    let mut gaussians = retain_survivors(state.gaussians, &remove_mask);

    let mut sh_dc = retain_survivors(state.sh_dc, &remove_mask);

    let mut color_adam_first_moment = retain_survivors(state.color_adam_first_moment, &remove_mask);

    let mut color_adam_second_moment =
        retain_survivors(state.color_adam_second_moment, &remove_mask);

    let mut opacity_adam_first_moment =
        retain_survivors(state.opacity_adam_first_moment, &remove_mask);

    let mut opacity_adam_second_moment =
        retain_survivors(state.opacity_adam_second_moment, &remove_mask);

    let mut position_adam_first_moment =
        retain_survivors(state.position_adam_first_moment, &remove_mask);

    let mut position_adam_second_moment =
        retain_survivors(state.position_adam_second_moment, &remove_mask);

    let mut scale_adam_first_moment = retain_survivors(state.scale_adam_first_moment, &remove_mask);

    let mut scale_adam_second_moment =
        retain_survivors(state.scale_adam_second_moment, &remove_mask);

    let mut rotation_adam_first_moment =
        retain_survivors(state.rotation_adam_first_moment, &remove_mask);

    let mut rotation_adam_second_moment =
        retain_survivors(state.rotation_adam_second_moment, &remove_mask);

    gaussians.reserve(generated_count);
    sh_dc.reserve(generated_count);

    for &parent_id in &plan.clone_ids {
        gaussians.push(state.gaussians[parent_id]);

        sh_dc.push(state.sh_dc[parent_id]);
    }

    for &parent_id in &plan.split_ids {
        let children = split_gaussian_parameters(
            &state.gaussians[parent_id],
            state.sh_dc[parent_id],
            split_count,
            rng,
        )?;

        gaussians.extend(children.gaussians);

        sh_dc.extend(children.sh_dc);
    }

    // Only survivors retain optimizer history; all newly generated Gaussians start with zero moments.
    color_adam_first_moment.resize(new_count, [0.0; 4]);

    color_adam_second_moment.resize(new_count, [0.0; 4]);

    opacity_adam_first_moment.resize(new_count, 0.0);

    opacity_adam_second_moment.resize(new_count, 0.0);

    position_adam_first_moment.resize(new_count, [0.0; 4]);

    position_adam_second_moment.resize(new_count, [0.0; 4]);

    scale_adam_first_moment.resize(new_count, [0.0; 4]);

    scale_adam_second_moment.resize(new_count, [0.0; 4]);

    rotation_adam_first_moment.resize(new_count, [0.0; 4]);

    rotation_adam_second_moment.resize(new_count, [0.0; 4]);

    ensure!(
        gaussians.len() == new_count,
        "densification produced {} Gaussians, expected {}",
        gaussians.len(),
        new_count,
    );

    Ok(TrainingState {
        gaussians,
        sh_dc,

        color_adam_first_moment,
        color_adam_second_moment,

        opacity_adam_first_moment,
        opacity_adam_second_moment,

        position_adam_first_moment,
        position_adam_second_moment,

        scale_adam_first_moment,
        scale_adam_second_moment,

        rotation_adam_first_moment,
        rotation_adam_second_moment,

        densification_stats: reset_densification_stats(new_count),
    })
}

fn validate_densification_plan(gaussian_count: usize, plan: &DensificationPlan) -> Result<()> {
    let mut clone_mask = vec![false; gaussian_count];

    let mut split_mask = vec![false; gaussian_count];

    let mut prune_mask = vec![false; gaussian_count];

    for &id in &plan.clone_ids {
        ensure!(
            id < gaussian_count,
            "clone candidate Gaussian ID {id} is out of range",
        );

        ensure!(
            !clone_mask[id],
            "duplicate clone candidate Gaussian ID {id}",
        );

        clone_mask[id] = true;
    }

    for &id in &plan.split_ids {
        ensure!(
            id < gaussian_count,
            "split candidate Gaussian ID {id} is out of range",
        );

        ensure!(
            !split_mask[id],
            "duplicate split candidate Gaussian ID {id}",
        );

        ensure!(
            !clone_mask[id],
            "Gaussian {id} cannot be both clone and split candidate",
        );

        split_mask[id] = true;
    }

    for &id in &plan.prune_ids {
        ensure!(
            id < gaussian_count,
            "prune candidate Gaussian ID {id} is out of range",
        );

        ensure!(
            !prune_mask[id],
            "duplicate prune candidate Gaussian ID {id}",
        );

        ensure!(
            !clone_mask[id] && !split_mask[id],
            "pruned Gaussian {id} cannot also be clone or split candidate",
        );

        prune_mask[id] = true;
    }

    Ok(())
}

#[cfg(test)]
mod tests;
