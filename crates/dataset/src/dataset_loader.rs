//! The existing JSON camera/image manifest, independent of GPU scene layouts.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use glam::{Mat4, UVec2, Vec3};
use serde::Deserialize;
use splat::{camera::Camera, training::TrainingView};

use crate::image_source::{ImageSource, ImageView};

/// Ordered views in the existing JSON manifest format.
#[derive(Clone, Debug, Deserialize)]
pub struct ColorTrainingManifest {
    pub views: Vec<ColorTrainingManifestView>,
}

/// Precomputed camera data and a target path relative to the manifest.
#[derive(Clone, Debug, Deserialize)]
pub struct ColorTrainingManifestView {
    /// Target image path relative to the manifest file.
    pub image: PathBuf,
    /// Column-major world-to-view transform.
    pub view: [f32; 16],
    /// Column-major projection transform.
    pub proj: [f32; 16],
    /// World-space camera center.
    pub view_pos: [f32; 3],
    pub near_far: [f32; 2],
    pub tan_fov: [f32; 2],
    #[serde(default)]
    pub time: f32,
}

/// Loads validated CPU views without changing the manifest's ordering or camera values.
pub fn load_color_image_dataset(manifest_path: impl AsRef<Path>) -> Result<Vec<ImageView>> {
    let manifest_path = manifest_path.as_ref();
    let manifest_bytes = fs::read(manifest_path).with_context(|| {
        format!(
            "failed to read color training manifest: {}",
            manifest_path.display(),
        )
    })?;
    let manifest: ColorTrainingManifest =
        serde_json::from_slice(&manifest_bytes).with_context(|| {
            format!(
                "failed to parse color training manifest: {}",
                manifest_path.display(),
            )
        })?;
    ensure!(
        !manifest.views.is_empty(),
        "color training manifest requires at least one view",
    );
    let base_directory = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let views = manifest
        .views
        .into_iter()
        .enumerate()
        .map(|(view_index, view)| load_manifest_view(base_directory, view_index, view))
        .collect::<Result<Vec<_>>>()?;
    let size = views[0].image.size();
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

fn load_manifest_view(
    base_directory: &Path,
    view_index: usize,
    manifest: ColorTrainingManifestView,
) -> Result<ImageView> {
    manifest.validate(view_index)?;
    let image_path = base_directory.join(&manifest.image);
    let target = ImageSource::file(&image_path).with_context(|| {
        format!(
            "failed to load target image for training view {view_index}: {}",
            image_path.display()
        )
    })?;
    let size = target.size();
    let time = manifest.time;
    let camera = manifest.into_camera(size);
    Ok(ImageView {
        camera,
        image: target,
        time,
    })
}

impl ColorTrainingManifestView {
    fn validate(&self, view_index: usize) -> Result<()> {
        ensure_finite(view_index, "view matrix", &self.view)?;
        ensure_finite(view_index, "projection matrix", &self.proj)?;
        ensure_finite(view_index, "view position", &self.view_pos)?;
        ensure_finite(view_index, "near/far", &self.near_far)?;
        ensure_finite(view_index, "tan_fov", &self.tan_fov)?;
        ensure!(
            self.time.is_finite(),
            "training view {view_index} has a non-finite time",
        );
        ensure!(
            self.near_far[0] > 0.0,
            "training view {view_index} near plane must be positive",
        );
        ensure!(
            self.near_far[1] > self.near_far[0],
            "training view {view_index} far plane must be greater \
             than near plane: {:?}",
            self.near_far,
        );
        ensure!(
            self.tan_fov[0] > 0.0 && self.tan_fov[1] > 0.0,
            "training view {view_index} tan_fov must be positive: {:?}",
            self.tan_fov,
        );
        Ok(())
    }

    fn into_camera(self, size: UVec2) -> Camera {
        Camera::new(
            Mat4::from_cols_array(&self.view),
            Mat4::from_cols_array(&self.proj),
            Vec3::from_array(self.view_pos),
            size,
            self.near_far,
            self.tan_fov,
        )
    }
}

fn ensure_finite(view_index: usize, name: &str, values: &[f32]) -> Result<()> {
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "training view {view_index} has non-finite values \
         in {name}: {values:?}",
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};
    use serde_json::json;
    use tempfile::tempdir;

    fn identity_matrix_json() -> serde_json::Value {
        json!([
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0
        ])
    }

    #[test]
    fn loads_dataset_from_manifest() -> Result<()> {
        let directory = tempdir()?;
        let image_directory = directory.path().join("images");
        fs::create_dir_all(&image_directory)?;
        let image_path = image_directory.join("000.png");
        let image = RgbaImage::from_pixel(4, 3, Rgba([32, 64, 128, 255]));
        image.save(&image_path)?;
        let manifest_path = directory.path().join("dataset.json");
        let manifest = json!({
            "views": [{
                "image": "images/000.png", "view": identity_matrix_json(), "proj": identity_matrix_json(),
                "view_pos": [1.0, 2.0, 3.0], "near_far": [0.01, 100.0], "tan_fov": [1.0, 0.75], "time": 0.25
            }]
        });
        fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
        let views = load_color_training_dataset(&manifest_path)?;
        assert_eq!(views.len(), 1);
        let view = &views[0];
        assert_eq!(view.image().size(), UVec2::new(4, 3));
        assert_eq!(view.image().rgba8(), image.as_raw());
        assert_eq!(view.camera().image_size(), UVec2::new(4, 3));
        assert_eq!(view.camera().view(), Mat4::IDENTITY);
        assert_eq!(view.camera().projection(), Mat4::IDENTITY);
        assert_eq!(view.camera().position(), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(view.camera().near_far(), [0.01, 100.0]);
        assert_eq!(view.camera().tan_fov(), [1.0, 0.75]);
        assert_eq!(view.time(), 0.25);
        Ok(())
    }

    #[test]
    fn rejects_manifest_with_missing_image() -> Result<()> {
        let directory = tempdir()?;
        let manifest_path = directory.path().join("dataset.json");
        let manifest = json!({
            "views": [{
                "image": "missing.png", "view": identity_matrix_json(), "proj": identity_matrix_json(),
                "view_pos": [0.0, 0.0, 0.0], "near_far": [0.01, 100.0], "tan_fov": [1.0, 1.0]
            }]
        });
        fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
        let error =
            load_color_training_dataset(&manifest_path).expect_err("missing image should fail");
        assert!(
            error.to_string().contains("failed to load target image"),
            "unexpected error: {error:#}"
        );
        Ok(())
    }

    #[test]
    fn rejects_manifest_with_mixed_image_sizes() -> Result<()> {
        let directory = tempdir()?;
        let first = directory.path().join("first.png");
        let second = directory.path().join("second.png");
        RgbaImage::new(16, 16).save(&first)?;
        RgbaImage::new(8, 8).save(&second)?;
        let manifest_path = directory.path().join("dataset.json");
        let view = |image: &str| {
            json!({
                "image": image, "view": identity_matrix_json(), "proj": identity_matrix_json(),
                "view_pos": [0.0, 0.0, 0.0], "near_far": [0.01, 100.0], "tan_fov": [1.0, 1.0]
            })
        };
        let manifest = json!({"views": [view("first.png"), view("second.png")]});
        fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
        let error =
            load_color_training_dataset(&manifest_path).expect_err("mixed image sizes should fail");
        assert!(
            error
                .to_string()
                .contains("training view 1 has target size"),
            "unexpected error: {error:#}"
        );
        Ok(())
    }

    #[test]
    fn retains_legacy_time_and_precomputed_projection_policy() -> Result<()> {
        let mut view = ColorTrainingManifestView {
            image: PathBuf::from("unused.png"),
            view: Mat4::ZERO.to_cols_array(),
            proj: Mat4::IDENTITY.to_cols_array(),
            view_pos: [0.0; 3],
            near_far: [0.01, 100.0],
            tan_fov: [1.0, 1.0],
            time: 2.25,
        };
        view.validate(0)?;
        assert_eq!(view.clone().into_camera(UVec2::ONE).view(), Mat4::ZERO);
        view.time = f32::NAN;
        assert!(view.validate(0).is_err());
        Ok(())
    }
}

/// Eager compatibility path for existing callers and tests.
pub fn load_color_training_dataset(path: impl AsRef<Path>) -> Result<Vec<TrainingView>> {
    load_color_image_dataset(path)?
        .into_iter()
        .map(ImageView::load)
        .collect()
}
