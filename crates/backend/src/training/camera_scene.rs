//! Packs CPU camera inputs into the unchanged 3DGS GPU layout.

use splat::{camera::Camera, training::TrainingView};

use crate::renderer::types::SceneUniform;

/// Copies precomputed camera values into the renderer layout without changing their arithmetic.
pub fn scene_uniform_from_camera(camera: &Camera, gaussian_count: u32, time: f32) -> SceneUniform {
    SceneUniform {
        view: camera.view().to_cols_array_2d(),
        proj: camera.projection().to_cols_array_2d(),
        view_pos: camera.position().to_array(),
        gaussian_count,
        screen_size: camera.image_size().to_array(),
        near_far: camera.near_far(),
        tan_fov: camera.tan_fov(),
        time,
        _pad0: 0,
    }
}

/// Packs a prepared CPU training view for the current Gaussian population.
pub fn scene_uniform_from_training_view(view: &TrainingView, gaussian_count: u32) -> SceneUniform {
    scene_uniform_from_camera(view.camera(), gaussian_count, view.time())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, UVec2, Vec3};

    #[test]
    fn preserves_precomputed_scene_bytes_and_legacy_time() {
        let original = SceneUniform {
            view: Mat4::from_translation(Vec3::new(1.0, -2.0, 3.0)).to_cols_array_2d(),
            proj: Mat4::from_scale(Vec3::new(0.7, 1.2, 0.3)).to_cols_array_2d(),
            view_pos: [3.0, -4.0, 5.0],
            gaussian_count: 42,
            screen_size: [1332, 876],
            near_far: [0.01, 1000.0],
            tan_fov: [0.6431697, 0.4231999],
            time: 2.25,
            _pad0: 0,
        };
        let camera = Camera::new(
            Mat4::from_cols_array_2d(&original.view),
            Mat4::from_cols_array_2d(&original.proj),
            Vec3::from_array(original.view_pos),
            UVec2::from_array(original.screen_size),
            original.near_far,
            original.tan_fov,
        );
        let packed = scene_uniform_from_camera(&camera, original.gaussian_count, original.time);

        assert_eq!(bytemuck::bytes_of(&packed), bytemuck::bytes_of(&original));
    }
}
