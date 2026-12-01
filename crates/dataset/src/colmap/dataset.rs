use std::path::Path;

use anyhow::{Context, Result, ensure};
use glam::UVec2;
use splat::{
    io::colmap::{ColmapSparseModel, initialize_gaussians_from_colmap_points},
    model::Gaussian3d,
    training::TrainingView,
};

use crate::image_source::{ImageSource, ImageView};

use super::{ColmapSceneConfig, camera_from_colmap_at_size};

/// Initial spatial Gaussians and prepared CPU views in IMAGE_ID order.
pub struct ColmapTrainingScene {
    pub initial_gaussians: Vec<Gaussian3d>,
    pub views: Vec<TrainingView>,
}

/// Metadata-only scene; image pixels are decoded by the bounded cache.
pub struct ColmapImageScene {
    pub initial_gaussians: Vec<Gaussian3d>,
    pub views: Vec<ImageView>,
}

/// View-limit, clipping, and image resolution policy for static COLMAP input.
#[derive(Clone, Copy, Debug)]
pub struct ColmapTrainingSceneLoadOptions {
    /// None loads every view.
    pub max_views: Option<usize>,
    pub scene: ColmapSceneConfig,
    /// Positive multiplier for image dimensions (1.0 retains the original resolution).
    pub resolution_scale: f64,
}

impl Default for ColmapTrainingSceneLoadOptions {
    fn default() -> Self {
        Self {
            max_views: None,
            scene: ColmapSceneConfig::default(),
            resolution_scale: 1.0,
        }
    }
}

impl ColmapTrainingSceneLoadOptions {
    /// Checks the existing positive view-limit and clipping constraints.
    pub fn validate(self) -> Result<Self> {
        if let Some(max_views) = self.max_views {
            ensure!(max_views > 0, "max_views must be greater than zero",);
        }
        self.scene.validate()?;
        ensure!(
            self.resolution_scale.is_finite() && self.resolution_scale > 0.0,
            "resolution_scale must be finite and positive",
        );
        Ok(self)
    }
}

/// Loads sparse/0 and images, scaling target images and pixel intrinsics together.
pub fn load_colmap_image_scene(
    dataset_directory: impl AsRef<Path>,
    options: ColmapTrainingSceneLoadOptions,
) -> Result<ColmapImageScene> {
    let dataset_directory = dataset_directory.as_ref();
    let options = options.validate()?;
    let sparse_directory = dataset_directory.join("sparse").join("0");
    let images_directory = dataset_directory.join("images");

    ensure!(
        images_directory.is_dir(),
        "COLMAP images directory does not exist: {}",
        images_directory.display(),
    );

    let model = ColmapSparseModel::read(&sparse_directory)?;
    let initial_gaussians = initialize_gaussians_from_colmap_points(&model.points)?;
    u32::try_from(initial_gaussians.len()).context("Gaussian count does not fit u32")?;
    let views = training_views_from_colmap(&model, &images_directory, options)?;

    Ok(ColmapImageScene {
        initial_gaussians,
        views,
    })
}

fn training_views_from_colmap(
    model: &ColmapSparseModel,
    images_directory: &Path,
    options: ColmapTrainingSceneLoadOptions,
) -> Result<Vec<ImageView>> {
    let mut images = model.images.values().collect::<Vec<_>>();
    images.sort_by_key(|image| image.id);
    if let Some(max_views) = options.max_views {
        images.truncate(max_views);
    }

    let mut views = Vec::with_capacity(images.len());
    for image in images {
        let camera = model.cameras.get(&image.camera_id).with_context(|| {
            format!(
                "COLMAP image {} references \
                         missing camera {}",
                image.id, image.camera_id,
            )
        })?;

        let image_path = images_directory.join(&image.name);
        let target = ImageSource::file(&image_path)?;
        let target_size = target.size();
        let expected_size = UVec2::new(
            u32::try_from(camera.width).context("camera width does not fit u32")?,
            u32::try_from(camera.height).context("camera height does not fit u32")?,
        );

        ensure!(
            target_size == expected_size,
            "COLMAP image {} has size {:?}, \
             but camera {} expects {:?}: {}",
            image.id,
            target_size,
            camera.id,
            expected_size,
            image_path.display(),
        );

        let output_size = scaled_image_size(target_size, options.resolution_scale)?;
        let camera = camera_from_colmap_at_size(camera, image, options.scene, output_size)
            .with_context(|| format!("failed to create camera for COLMAP image {}", image.id))?;
        views.push(ImageView {
            camera,
            image: target.with_output_size(output_size)?,
            time: 0.0,
        });
    }

    let size = views
        .first()
        .context("COLMAP dataset contains no views")?
        .image
        .size();
    for (index, view) in views.iter().enumerate() {
        ensure!(
            view.image.size() == size,
            "training view {index} has target size {:?}, but expected {:?}",
            view.image.size(),
            size
        );
    }
    Ok(views)
}

fn scaled_image_size(size: UVec2, scale: f64) -> Result<UVec2> {
    fn scaled_dimension(dimension: u32, scale: f64) -> Result<u32> {
        let output = (f64::from(dimension) * scale).round().max(1.0);
        ensure!(
            output.is_finite() && output <= f64::from(u32::MAX),
            "scaled image dimension is out of range",
        );
        Ok(output as u32)
    }
    Ok(UVec2::new(
        scaled_dimension(size.x, scale)?,
        scaled_dimension(size.y, scale)?,
    ))
}

/// Eager compatibility loader for examples and explicitly in-memory callers.
pub fn load_colmap_training_scene(
    directory: impl AsRef<Path>,
    options: ColmapTrainingSceneLoadOptions,
) -> Result<ColmapTrainingScene> {
    let scene = load_colmap_image_scene(directory, options)?;
    Ok(ColmapTrainingScene {
        initial_gaussians: scene.initial_gaussians,
        views: scene
            .views
            .into_iter()
            .map(ImageView::load)
            .collect::<Result<_>>()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};
    use splat::io::colmap::{ColmapCamera, ColmapCameraModel, ColmapImage};
    use std::collections::HashMap;

    #[test]
    fn image_scene_keeps_resized_targets_and_camera_in_sync() -> Result<()> {
        let directory = tempfile::tempdir()?;
        RgbaImage::from_pixel(8, 6, Rgba([40, 80, 120, 255]))
            .save(directory.path().join("view.png"))?;
        let model = ColmapSparseModel {
            cameras: HashMap::from([(
                1,
                ColmapCamera {
                    id: 1,
                    model: ColmapCameraModel::Pinhole,
                    width: 8,
                    height: 6,
                    parameters: vec![7.0, 7.1, 4.0, 3.0],
                },
            )]),
            images: HashMap::from([(
                1,
                ColmapImage {
                    id: 1,
                    rotation: [1.0, 0.0, 0.0, 0.0],
                    translation: [0.0, 0.0, 0.0],
                    camera_id: 1,
                    name: "view.png".into(),
                    points2d: Vec::new(),
                },
            )]),
            points: HashMap::new(),
        };
        let options = ColmapTrainingSceneLoadOptions {
            resolution_scale: 0.5,
            ..Default::default()
        };

        let views = training_views_from_colmap(&model, directory.path(), options)?;
        let view = &views[0];
        assert_eq!(view.image.size(), UVec2::new(4, 3));
        assert_eq!(view.camera.image_size(), UVec2::new(4, 3));
        let pixel = view.camera.project_world_to_pixel([0.0, 0.0, 3.0]).unwrap();
        assert!((pixel.x - 2.0).abs() < 1e-4);
        assert!((pixel.y - 1.5).abs() < 1e-4);
        assert_eq!(view.image.load()?.size(), view.camera.image_size());
        Ok(())
    }

    #[test]
    fn resolution_scale_preserves_original_size_by_default() -> Result<()> {
        let options = ColmapTrainingSceneLoadOptions::default().validate()?;
        assert_eq!(options.resolution_scale, 1.0);
        assert_eq!(
            scaled_image_size(UVec2::new(3094, 2312), options.resolution_scale)?,
            UVec2::new(3094, 2312),
        );
        assert_eq!(
            scaled_image_size(UVec2::new(3094, 2312), 0.5)?,
            UVec2::new(1547, 1156),
        );
        assert_eq!(
            scaled_image_size(UVec2::new(801, 601), 0.5)?,
            UVec2::new(401, 301),
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_resolution_scale_and_output_overflow() {
        for scale in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            let options = ColmapTrainingSceneLoadOptions {
                resolution_scale: scale,
                ..Default::default()
            };
            assert!(options.validate().is_err());
        }
        assert!(scaled_image_size(UVec2::new(u32::MAX, 100), 2.0).is_err());
    }
}
