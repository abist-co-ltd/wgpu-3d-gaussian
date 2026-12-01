//! Image sources and renderer scenes without GPU optimizer ownership.

use anyhow::{Context, Result, ensure};
use dataset::image_source::{ImageSource, ImageView};
use glam::UVec2;

use crate::renderer::types::SceneUniform;

use splat::training::{TrainingImage, TrainingView};

/// A renderer scene paired with a file-backed or in-memory image source.
#[derive(Debug)]
pub struct ColorTrainingView {
    scene: SceneUniform,
    target: ImageSource,
}

impl ColorTrainingView {
    /// Pairs a scene and target; dataset construction checks target dimensions.
    pub fn new(scene: SceneUniform, target: TrainingImage) -> Self {
        Self {
            scene,
            target: target.into(),
        }
    }

    /// Returns the scene associated with this target.
    pub fn scene(&self) -> &SceneUniform {
        &self.scene
    }

    /// Returns the image source without decoding file-backed pixels.
    pub fn target(&self) -> &ImageSource {
        &self.target
    }

    pub(super) fn into_parts(self) -> (SceneUniform, ImageSource) {
        (self.scene, self.target)
    }
}

/// Nonempty, equally sized views in their retained training order.
#[derive(Debug)]
pub struct ColorTrainingDataset {
    views: Vec<ColorTrainingView>,
    target_size: UVec2,
}

impl ColorTrainingDataset {
    /// Adapts metadata without decoding any target pixels.
    pub fn from_image_views(views: Vec<ImageView>, gaussian_count: u32) -> Result<Self> {
        Self::new(
            views
                .into_iter()
                .map(|view| ColorTrainingView {
                    scene: super::scene_uniform_from_camera(
                        &view.camera,
                        gaussian_count,
                        view.time,
                    ),
                    target: view.image,
                })
                .collect(),
        )
    }

    /// Adapts prepared CPU inputs without copying image pixels or recomputing cameras.
    pub fn from_training_views(views: Vec<TrainingView>, gaussian_count: u32) -> Result<Self> {
        Self::new(
            views
                .into_iter()
                .map(|view| {
                    let scene = super::scene_uniform_from_training_view(&view, gaussian_count);
                    let (_, target, _) = view.into_parts();
                    ColorTrainingView::new(scene, target)
                })
                .collect(),
        )
    }

    /// Requires at least one view and matching target dimensions.
    pub fn new(views: Vec<ColorTrainingView>) -> Result<Self> {
        let target_size = views
            .first()
            .context("color training dataset requires at least one training view")?
            .target
            .size();
        for (index, view) in views.iter().enumerate() {
            ensure!(
                view.target.size() == target_size,
                "training view {index} has target size {:?}, but expected {:?}",
                view.target.size(),
                target_size
            );
        }

        Ok(Self { views, target_size })
    }

    /// Constructs a dataset containing one scene and target.
    pub fn single(scene: SceneUniform, target: TrainingImage) -> Result<Self> {
        Self::new(vec![ColorTrainingView::new(scene, target)])
    }

    /// Returns the number of views.
    pub fn len(&self) -> usize {
        self.views.len()
    }

    /// Returns whether there are no views; constructed datasets are nonempty.
    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    /// Returns the pixel dimensions shared by every target.
    pub fn target_size(&self) -> UVec2 {
        self.target_size
    }

    /// Borrows views in training order.
    pub fn views(&self) -> &[ColorTrainingView] {
        &self.views
    }

    /// Transfers ownership of the views without changing their order.
    pub fn into_views(self) -> Vec<ColorTrainingView> {
        self.views
    }
}
