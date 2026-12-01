//! Loads a COLMAP scene, runs training, and writes image/PLY outputs.

use std::{fs, path::Path, time::Instant};

use anyhow::{Context, Result, ensure};
use glam::Vec3;
use rand::{SeedableRng, rngs::StdRng};

use backend::{
    renderer::TileRenderer,
    training::{ColorTrainer, ColorTrainingDataset, TrainingBackend, TrainingDensificationConfig},
};
use dataset::colmap::{ColmapImageScene, load_colmap_image_scene};
use engine::gpu::{GpuContext, GpuContextDescriptor};
use splat::io::ply::save_gaussians_ply;

use crate::{
    cli::{TrainArguments, parse_arguments},
    config::TrainingRunConfig,
};

pub(crate) async fn run() -> Result<()> {
    let Some(TrainArguments {
        dataset_directory,
        output_directory,
        config,
    }) = parse_arguments()?
    else {
        return Ok(());
    };

    fs::create_dir_all(&output_directory).with_context(|| {
        format!(
            "failed to create output directory: {}",
            output_directory.display(),
        )
    })?;

    let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
        required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
        ..Default::default()
    })
    .await?;

    let training_scene = load_colmap_image_scene(&dataset_directory, config.colmap_load_options())?;

    let ColmapImageScene {
        initial_gaussians,
        views,
    } = training_scene;
    let dataset =
        ColorTrainingDataset::from_image_views(views, u32::try_from(initial_gaussians.len())?)?;

    let size = dataset.target_size();

    let first_scene = *dataset
        .views()
        .first()
        .context("COLMAP dataset contains no views")?
        .scene();

    // Use 1.1 times the largest camera-center distance from their mean as the densification scene extent.
    let scene_extent = compute_scene_extent(&dataset)?;

    let initial_gaussian_count = initial_gaussians.len();

    ensure!(
        initial_gaussian_count > 0,
        "COLMAP scene contains no initial Gaussians",
    );

    let gaussian_count = u32::try_from(initial_gaussian_count)?;

    let mut capacity = TileRenderer::practical_capacity(gaussian_count)?;
    let default_pairs = capacity.max_pairs;
    let pair_override = std::env::var("GS_INITIAL_PAIR_CAPACITY")
        .map(Some)
        .or_else(|error| match error {
            std::env::VarError::NotPresent => Ok(None),
            other => Err(other),
        })
        .context("GS_INITIAL_PAIR_CAPACITY must be valid Unicode")?;
    // Apply before the initial render so the control run never uses the smaller buffers.
    capacity.max_pairs = initial_pair_capacity(default_pairs, pair_override.as_deref())?;
    if pair_override.is_some() {
        eprintln!(
            "PAIR_CAPACITY_CONTROL default={default_pairs} initial={} source=GS_INITIAL_PAIR_CAPACITY",
            capacity.max_pairs,
        );
    }

    let mut renderer = TrainingBackend::new(
        &gpu,
        TileRenderer::new_3d(
            &gpu,
            &initial_gaussians,
            first_scene,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            capacity,
        )?,
    )?;

    let before_rgba = renderer.renderer.render_to_rgba8(&gpu, first_scene).await?;

    save_rgba8(output_directory.join("before.png"), size, &before_rgba)?;

    let training_config = config.color_training;

    let densification_config = config.densification_config(scene_extent)?;

    let view_count = dataset.len();

    let mut trainer =
        ColorTrainer::from_dataset_with_cache(&gpu, dataset, training_config, config.image_cache)?;

    let mut rng = StdRng::seed_from_u64(config.seed);

    println!("training configuration:");
    println!("  steps             = {}", config.steps);
    println!("  log interval      = {}", config.log_interval);
    println!("  debug readback    = {}", !config.no_debug_readback);
    println!("  seed              = {}", config.seed);
    println!("  views             = {view_count}");
    println!("  CPU cache images  = {}", config.image_cache.cpu_images);
    println!("  GPU cache images  = {}", config.image_cache.gpu_images);
    println!("  image size        = {} x {}", size.x, size.y);
    println!("  resolution scale  = {}", config.resolution_scale);
    println!("  initial Gaussians = {initial_gaussian_count}");
    println!("  scene extent      = {scene_extent}");
    println!();

    let training_start = Instant::now();

    let TrainingStatistics {
        first_loss,
        last_loss,
        current_gaussian_count,
        total_clone_count,
        total_split_parent_count,
        total_split_child_count,
        total_pruned_count,
        total_opacity_reset_count,
    } = train_steps(
        &gpu,
        &mut renderer,
        &mut trainer,
        densification_config,
        &config,
        &mut rng,
        initial_gaussian_count,
        &training_start,
    )
    .await?;

    ensure!(
        trainer.completed_steps() == u64::from(config.steps),
        "training completed {} steps, expected {}",
        trainer.completed_steps(),
        config.steps,
    );

    let training_elapsed = training_start.elapsed();

    let after_rgba = renderer.renderer.render_to_rgba8(&gpu, first_scene).await?;

    save_rgba8(output_directory.join("after.png"), size, &after_rgba)?;

    // Export merges the separately trained SH DC buffer into Gaussian3d.sh[0..3].
    let trained_gaussians = renderer.renderer.readback_gaussians(&gpu).await?;

    ensure!(
        trained_gaussians.len() == current_gaussian_count,
        "final Gaussian count mismatch: \
         readback={}, expected={}",
        trained_gaussians.len(),
        current_gaussian_count,
    );

    let ply_path = output_directory.join("trained.ply");

    save_gaussians_ply(&ply_path, &trained_gaussians)?;

    println!();
    println!("training completed");
    println!("  steps                  = {}", trainer.completed_steps());
    println!(
        "  time                   = {:.3} s",
        training_elapsed.as_secs_f64()
    );
    if let Some(loss) = first_loss {
        println!("  first loss             = {loss}");
    } else {
        println!("  loss                   = unavailable (--no-debug-readback)");
    }
    if let Some(loss) = last_loss {
        println!("  last loss              = {loss}");
    }
    println!("  initial Gaussians      = {initial_gaussian_count}");
    println!("  final Gaussians        = {}", trained_gaussians.len());
    println!("  total clones           = {total_clone_count}");
    println!("  total split parents    = {total_split_parent_count}");
    println!("  total split children   = {total_split_child_count}");
    println!("  total pruned           = {total_pruned_count}");
    println!("  total opacity resets   = {total_opacity_reset_count}");
    println!("  output                 = {}", output_directory.display());

    Ok(())
}

/// Aggregated counters for the completed step loop; exporting remains the runner's responsibility.
struct TrainingStatistics {
    first_loss: Option<f32>,
    last_loss: Option<f32>,
    current_gaussian_count: usize,
    total_clone_count: usize,
    total_split_parent_count: usize,
    total_split_child_count: usize,
    total_pruned_count: usize,
    total_opacity_reset_count: usize,
}

async fn train_steps(
    gpu: &GpuContext,
    renderer: &mut TrainingBackend,
    trainer: &mut ColorTrainer,
    densification_config: TrainingDensificationConfig,
    config: &TrainingRunConfig,
    rng: &mut StdRng,
    initial_gaussian_count: usize,
    training_start: &Instant,
) -> Result<TrainingStatistics> {
    let mut first_loss = None;
    let mut last_loss = None;

    let mut interval_loss_sum = 0.0_f64;
    let mut interval_step_count = 0_u32;

    let mut current_gaussian_count = initial_gaussian_count;

    let mut total_clone_count = 0_usize;
    let mut total_split_parent_count = 0_usize;
    let mut total_split_child_count = 0_usize;
    let mut total_pruned_count = 0_usize;
    let mut total_opacity_reset_count = 0_usize;

    for _ in 0..config.steps {
        let result = trainer
            .step_with_densification_observing_loss(
                gpu,
                renderer,
                densification_config,
                rng,
                !config.no_debug_readback,
            )
            .await?;

        let iteration = u32::try_from(result.training.step)?
            .checked_add(1)
            .context("training iteration overflow")?;

        let loss = result.training.loss;
        if let Some(loss) = loss {
            ensure!(
                loss.is_finite(),
                "training produced non-finite loss at iteration {iteration}: {loss}",
            );
            first_loss.get_or_insert(loss);
            last_loss = Some(loss);
            interval_loss_sum += f64::from(loss);
            interval_step_count += 1;
        }

        // A scheduled densification event returns Some even when it has no candidates.
        if let Some(densification) = result.densification {
            current_gaussian_count = densification.new_count;

            total_clone_count += densification.clone_count;
            total_split_parent_count += densification.split_parent_count;
            total_split_child_count += densification.split_child_count;
            total_pruned_count += densification.pruned_count;

            println!(
                "densify step={iteration:>5}: \
                 gaussians {} -> {}, \
                 clone={}, split_parent={}, split_child={}, prune={}",
                densification.previous_count,
                densification.new_count,
                densification.clone_count,
                densification.split_parent_count,
                densification.split_child_count,
                densification.pruned_count,
            );
        }

        if let Some(reset_count) = result.opacity_reset_count {
            total_opacity_reset_count += reset_count;

            println!(
                "opacity reset step={iteration:>5}: reset={reset_count}, \
                 gaussians={current_gaussian_count}",
            );
        }

        if iteration % config.log_interval == 0 || iteration == config.steps {
            let elapsed = training_start.elapsed().as_secs_f64();
            if interval_step_count > 0 {
                let mean_loss = (interval_loss_sum / f64::from(interval_step_count)) as f32;
                ensure!(
                    mean_loss.is_finite(),
                    "training produced non-finite mean loss at iteration {iteration}",
                );
                let loss = loss.context("last training step did not observe loss")?;
                println!(
                    "step={iteration:>5}/{}, \
                     mean_loss={mean_loss:.8}, \
                     loss={loss:.8}, \
                     gaussians={current_gaussian_count}, \
                     elapsed={elapsed:.1}s",
                    config.steps,
                );
            } else {
                println!(
                    "step={iteration:>5}/{}, \
                     gaussians={current_gaussian_count}, \
                     elapsed={elapsed:.1}s, \
                     loss=disabled",
                    config.steps,
                );
            }

            interval_loss_sum = 0.0;
            interval_step_count = 0;
        }
    }

    Ok(TrainingStatistics {
        first_loss,
        last_loss,
        current_gaussian_count,
        total_clone_count,
        total_split_parent_count,
        total_split_child_count,
        total_pruned_count,
        total_opacity_reset_count,
    })
}

fn compute_scene_extent(dataset: &ColorTrainingDataset) -> Result<f32> {
    ensure!(
        !dataset.is_empty(),
        "cannot compute scene extent from an empty training dataset",
    );

    let camera_positions = dataset
        .views()
        .iter()
        .map(|view| Vec3::from_array(view.scene().view_pos))
        .collect::<Vec<_>>();

    let camera_count = camera_positions.len() as f32;

    let center = camera_positions
        .iter()
        .copied()
        .fold(Vec3::ZERO, |sum, position| sum + position)
        / camera_count;

    let max_distance = camera_positions
        .iter()
        .map(|position| position.distance(center))
        .fold(0.0_f32, f32::max);

    let scene_extent = (max_distance * 1.1).max(1e-6);

    ensure!(
        scene_extent.is_finite() && scene_extent > 0.0,
        "computed invalid scene extent: {scene_extent}",
    );

    Ok(scene_extent)
}

fn save_rgba8(path: impl AsRef<Path>, size: glam::UVec2, rgba: &[u8]) -> Result<()> {
    let path = path.as_ref();

    image::save_buffer(path, rgba, size.x, size.y, image::ColorType::Rgba8)
        .with_context(|| format!("failed to save image: {}", path.display(),))
}

/// Diagnostic control: increase the initial allocation without changing growth policy.
fn initial_pair_capacity(default: u32, value: Option<&str>) -> Result<u32> {
    let Some(value) = value else {
        return Ok(default);
    };
    let requested = value
        .parse::<u32>()
        .context("GS_INITIAL_PAIR_CAPACITY must be a positive u32 integer")?;
    ensure!(
        requested > 0 && requested >= default,
        "GS_INITIAL_PAIR_CAPACITY must be at least the default capacity ({default})"
    );
    Ok(requested)
}

#[cfg(test)]
mod pair_capacity_control_tests {
    use super::initial_pair_capacity;

    #[test]
    fn pair_capacity_control_preserves_default_or_increases_capacity() {
        assert_eq!(initial_pair_capacity(1_968_448, None).unwrap(), 1_968_448);
        assert_eq!(
            initial_pair_capacity(1_968_448, Some("1968448")).unwrap(),
            1_968_448
        );
        assert_eq!(
            initial_pair_capacity(1_968_448, Some("3936896")).unwrap(),
            3_936_896
        );
    }

    #[test]
    fn pair_capacity_control_rejects_invalid_or_smaller_values() {
        for value in ["", "0", "1968447", "-1", "4294967296", "abc"] {
            assert!(
                initial_pair_capacity(1_968_448, Some(value)).is_err(),
                "{value}"
            );
        }
    }
}
