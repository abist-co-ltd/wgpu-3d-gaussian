//! Streaming regression: compare file-backed single-slot training against resident inputs.
use super::*;
use crate::training::ImageCacheConfig;
use dataset::image_source::{ImageSource, ImageView};
use splat::camera::Camera;

#[test]
#[ignore = "requires an available native GPU adapter"]
fn streamed_targets_match_resident_training_across_wraps() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;
        let directory = tempfile::tempdir()?;
        let size = UVec2::new(16, 16);
        let mut file_views = Vec::new();
        let mut memory_views = Vec::new();
        let mut control_views = Vec::new();
        let mut expected_pixels = Vec::new();
        for index in 0..5 {
            let scene = translated_camera_scene(size, index as f32 * 0.05);
            let rgba = image::RgbaImage::from_pixel(
                size.x,
                size.y,
                image::Rgba([20 + index * 35, 160 - index * 20, 70 + index * 10, 255]),
            );
            let path = directory.path().join(format!("{index}.png"));
            rgba.save(&path)?;
            expected_pixels.push(rgba.as_raw().clone());
            control_views.push(ColorTrainingView::new(
                scene,
                TrainingImage::new(size, rgba.as_raw().clone())?,
            ));
            memory_views.push(ColorTrainingView::new(
                scene,
                TrainingImage::new(size, rgba.into_raw())?,
            ));
            file_views.push(ImageView {
                camera: Camera::new(
                    Mat4::from_cols_array_2d(&scene.view),
                    Mat4::from_cols_array_2d(&scene.proj),
                    Vec3::from_array(scene.view_pos),
                    size,
                    scene.near_far,
                    scene.tan_fov,
                ),
                image: ImageSource::file(path)?,
                time: scene.time,
            });
        }
        let config = ColorTrainingConfig::new(0.0025)
            .with_opacity_learning_rate(0.02)
            .with_position_learning_rate(0.001)
            .with_scale_learning_rate(0.005)
            .with_rotation_learning_rate(0.001);
        let mut streamed = ColorTrainer::from_dataset_with_cache(
            &gpu,
            ColorTrainingDataset::from_image_views(file_views, 1)?,
            config,
            ImageCacheConfig {
                cpu_images: 1,
                gpu_images: 1,
            },
        )?;
        let mut resident = ColorTrainer::from_dataset_with_cache(
            &gpu,
            ColorTrainingDataset::new(memory_views)?,
            config,
            ImageCacheConfig {
                cpu_images: 5,
                gpu_images: 5,
            },
        )?;
        // A second resident run measures GPU reduction variability without cache eviction.
        let mut control = ColorTrainer::from_dataset_with_cache(
            &gpu,
            ColorTrainingDataset::new(control_views)?,
            config,
            ImageCacheConfig {
                cpu_images: 5,
                gpu_images: 5,
            },
        )?;
        let scene = translated_camera_scene(size, 0.0);
        let make_backend = || {
            TrainingBackend::new(
                &gpu,
                TileRenderer::new_3d(
                    &gpu,
                    &[centered_gaussian()],
                    scene,
                    size,
                    wgpu::TextureFormat::Rgba8Unorm,
                    TileRenderer::practical_capacity(1)?,
                )?,
            )
        };
        let mut streamed_backend = make_backend()?;
        let mut resident_backend = make_backend()?;
        let mut control_backend = make_backend()?;
        for step in 0..15 {
            // Exercise asynchronous GT selection while the trainer is idle/paused.
            let preview_index = (step + 3) % 5;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                if let Some(target) = streamed.preview_target(&gpu, preview_index)? {
                    assert_target_pixels(&gpu, target, &expected_pixels[preview_index], "preview")
                        .await?;
                    break;
                }
                assert!(!streamed.prepare_next_target(&gpu)?);
                ensure!(
                    std::time::Instant::now() < deadline,
                    "preview decode timed out"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let a = streamed.step(&gpu, &mut streamed_backend).await?;
            let b = resident.step(&gpu, &mut resident_backend).await?;
            let c = control.step(&gpu, &mut control_backend).await?;
            // Check the actual GPU target independently of floating-point training results.
            assert_target_pixels(
                &gpu,
                streamed
                    .target(step % 5)
                    .context("missing streamed target")?,
                &expected_pixels[step % 5],
                "training",
            )
            .await?;
            assert_eq!(a.view_index, step % 5);
            assert_eq!(a.view_index, b.view_index);
            assert_eq!(b.view_index, c.view_index);
            ensure!(
                (b.loss - c.loss).abs() < 1e-6,
                "resident repeat loss mismatch at step {step}: {} vs {}",
                b.loss,
                c.loss
            );
            ensure!(
                (a.loss - b.loss).abs() < 1e-6,
                "loss mismatch at step {step}: {} vs {}",
                a.loss,
                b.loss
            );
            assert!(streamed.image_cache_stats().peak_slots <= 1);
            // One training slot, one display slot, and a small loss readback buffer.
            assert!(streamed.tracked_memory() < 3 * u64::from(size.x * size.y * 4));
        }
        let a = streamed_backend.renderer.readback_gaussians(&gpu).await?;
        let b = resident_backend.renderer.readback_gaussians(&gpu).await?;
        let c = control_backend.renderer.readback_gaussians(&gpu).await?;
        // Use a fixed tolerance, not one enlarged dynamically to pass the measured drift.
        let repeat = compare_gaussians("resident / resident", &b, &c);
        let streaming = compare_gaussians("streamed / resident", &a, &b);
        repeat?;
        streaming?;
        Ok(())
    })
}

// Independent f32 atomic reductions can differ in their addition order. Over multiple
// Adam updates, an absolute 1e-6 bound is too strict on some adapters. This regression
// uses a small fixed absolute+relative budget; pixel identity remains an exact check.
const PARAMETER_ATOL: f32 = 1e-5;
const PARAMETER_RTOL: f32 = 1e-5;

fn parameter_close(a: f32, b: f32) -> bool {
    a.is_finite()
        && b.is_finite()
        && (a - b).abs() <= PARAMETER_ATOL + PARAMETER_RTOL * a.abs().max(b.abs())
}

fn compare_gaussians(label: &str, a: &[Gaussian3d], b: &[Gaussian3d]) -> Result<()> {
    ensure!(a.len() == b.len(), "{label}: Gaussian count mismatch");
    let mut maximum = (0.0_f32, String::new());
    let mut first_failure = None;
    for (index, (a, b)) in a.iter().zip(b).enumerate() {
        // Padding is not a floating-point model parameter.
        ensure!(
            a._pad0 == b._pad0,
            "{label}: Gaussian {index} padding mismatch"
        );
        for (field, left, right) in [
            ("position", a.position.as_slice(), b.position.as_slice()),
            (
                "opacity",
                std::slice::from_ref(&a.opacity),
                std::slice::from_ref(&b.opacity),
            ),
            ("scale", a.scale.as_slice(), b.scale.as_slice()),
            ("rotation", a.rotation.as_slice(), b.rotation.as_slice()),
            ("sh", a.sh.as_slice(), b.sh.as_slice()),
        ] {
            for (component, (&x, &y)) in left.iter().zip(right).enumerate() {
                let location = format!("Gaussian {index} {field}[{component}]");
                let difference = (x - y).abs();
                if difference > maximum.0 {
                    maximum = (difference, location.clone());
                }
                if !parameter_close(x, y) && first_failure.is_none() {
                    first_failure = Some(format!(
                        "{label}: {location}: {x} vs {y}, abs_diff={difference:e}, tolerance={:e}",
                        PARAMETER_ATOL + PARAMETER_RTOL * x.abs().max(y.abs())
                    ));
                }
            }
        }
    }
    eprintln!(
        "{label}: max_parameter_abs_diff={:e} at {}",
        maximum.0, maximum.1
    );
    if let Some(message) = first_failure {
        anyhow::bail!("{message}");
    }
    Ok(())
}

const TARGET_READBACK_SHADER: &str = r#"
@group(0) @binding(0) var target_image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<vec4<u32>>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(target_image);
    if (id.x >= size.x || id.y >= size.y) { return; }
    // Recover original RGBA8 bytes from the unorm texture, without filtering.
    pixels[id.y * size.x + id.x] = vec4<u32>(round(textureLoad(target_image, vec2<i32>(id.xy), 0) * 255.0));
}
"#;

/// Reads through TEXTURE_BINDING so the production texture needs no extra COPY_SRC usage.
async fn assert_target_pixels(
    gpu: &GpuContext,
    target: &GpuColorTarget,
    expected: &[u8],
    label: &str,
) -> Result<()> {
    let size = target.size();
    let count = (size.x * size.y) as usize;
    ensure!(expected.len() == count * 4, "invalid expected target size");
    let output = gpu
        .buffer("cache target byte check")
        .usage(wgpu::BufferUsages::COPY_SRC)
        .storage_read_write_empty::<[u32; 4]>(count)?;
    let readback = gpu
        .buffer("cache target byte readback")
        .readback(output.size())?;
    let shader = gpu
        .device()
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cache target byte check"),
            source: wgpu::ShaderSource::Wgsl(TARGET_READBACK_SHADER.into()),
        });
    let pipeline = gpu
        .device()
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cache target byte check"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let bind = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cache target byte check"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(target.texture().view()),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.raw().as_entire_binding(),
            },
        ],
    });
    let mut encoder = gpu.create_command_encoder("cache target byte check");
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cache target byte check"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(size.x.div_ceil(8), size.y.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(output.raw(), 0, readback.raw(), 0, output.size());
    gpu.queue().submit(Some(encoder.finish()));
    let actual = readback.read::<[u32; 4]>(gpu).await?;
    ensure!(
        actual.len() == count,
        "{label}: target readback length mismatch"
    );
    for (index, (pixel, expected)) in actual.iter().zip(expected.chunks_exact(4)).enumerate() {
        for channel in 0..4 {
            ensure!(
                pixel[channel] == u32::from(expected[channel]),
                "{label}: GPU target pixel {index}, channel {channel}: {} vs {}",
                pixel[channel],
                expected[channel]
            );
        }
    }
    Ok(())
}

#[test]
fn parameter_comparison_rejects_nonfinite_and_material_changes() {
    assert!(parameter_close(0.28227565, 0.282274));
    assert!(parameter_close(0.0, 0.000001));
    assert!(!parameter_close(0.28227565, 0.283));
    assert!(!parameter_close(f32::NAN, 0.0));
    assert!(!parameter_close(f32::INFINITY, f32::INFINITY));
}

#[test]
fn target_readback_shader_validates_without_gpu() -> Result<()> {
    let module = naga::front::wgsl::parse_str(TARGET_READBACK_SHADER)?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)?;
    Ok(())
}
