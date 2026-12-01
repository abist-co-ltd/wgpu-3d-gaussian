//! Binary COLMAP records and deterministic spatial Gaussian initialization.

mod binary;
mod camera;
mod gaussian;
mod image;
mod point3d;
mod sparse_model;

pub use camera::{ColmapCamera, ColmapCameraModel, read_cameras_binary};

pub use image::{ColmapImage, ColmapPoint2d, read_images_binary};

pub use point3d::{ColmapPoint3d, ColmapTrackElement, read_points3d_binary};

pub use sparse_model::ColmapSparseModel;

pub use gaussian::{
    ColmapGaussianInitializationConfig, initialize_gaussians_from_colmap_points,
    initialize_gaussians_from_colmap_points_with_config,
};
