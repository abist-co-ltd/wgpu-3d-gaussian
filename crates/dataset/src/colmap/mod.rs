//! Static COLMAP cameras, initial Gaussians, and target images.

mod camera;
mod dataset;

pub use camera::{
    ColmapSceneConfig, camera_from_colmap, camera_from_colmap_at_size, colmap_camera_position,
    colmap_renderer_view_matrix,
};
pub use dataset::{
    ColmapImageScene, ColmapTrainingScene, ColmapTrainingSceneLoadOptions, load_colmap_image_scene,
    load_colmap_training_scene,
};
