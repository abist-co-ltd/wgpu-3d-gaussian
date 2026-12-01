use glam::{Mat3, Mat4, Quat, UVec2, Vec3};

use super::types::SceneUniform;

/// Interactive orbit camera shared by the editor preview and the viewer.
///
/// Holds a template `SceneUniform` whose view transform is replaced by the
/// current orbit pose; training views and sampling remain unchanged.
pub struct OrbitCamera {
    template: SceneUniform,
    target: Vec3,
    orientation: Quat,
    distance: f32,
}

impl OrbitCamera {
    pub fn from_scene(scene: SceneUniform, distance: f32) -> Self {
        let world = Mat4::from_cols_array_2d(&scene.view).inverse();
        let orientation = Quat::from_mat3(&Mat3::from_mat4(world)).normalize();
        let distance = distance.max(scene.near_far[0] * 2.0).max(0.0001);
        Self {
            template: scene,
            target: Vec3::from_array(scene.view_pos) - orientation * Vec3::Z * distance,
            orientation,
            distance,
        }
    }

    /// Frames the origin using the bounding-box diameter of the positions.
    ///
    /// Derives the initial distance and clip planes from the diameter; the
    /// orbit target is the world origin rather than the bounding-box center.
    pub fn fit_positions(positions: impl Iterator<Item = Vec3>) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);

        for position in positions {
            min = min.min(position);
            max = max.max(position);
        }

        let center = Vec3::ZERO;
        let diameter = (max - min).length().max(0.1);
        let distance = diameter * 0.05;
        let near = (diameter * 0.001).max(0.001);
        let far = (diameter * 10.0).max(100.0);
        let fov_y = 45.0_f32.to_radians();

        let eye = center + Vec3::new(0.0, 0.0, distance);
        let view = Mat4::look_at_rh(eye, center, Vec3::NEG_Y);
        let tan_half_fov_y = (fov_y * 0.5).tan();

        let scene = SceneUniform {
            view: view.to_cols_array_2d(),
            proj: Mat4::perspective_rh(fov_y, 1.0, near, far).to_cols_array_2d(),
            view_pos: eye.to_array(),
            gaussian_count: 0,
            screen_size: [1, 1],
            near_far: [near, far],
            tan_fov: [tan_half_fov_y, tan_half_fov_y],
            time: 0.0,
            _pad0: 0,
        };

        Self::from_scene(scene, distance)
    }

    pub fn orbit(&mut self, delta: [f32; 2]) {
        // Local axes preserve the dataset camera's roll and avoid a global-up singularity.
        self.orientation = (self.orientation
            * Quat::from_rotation_y(-delta[0] * 0.005)
            * Quat::from_rotation_x(-delta[1] * 0.005))
        .normalize();
    }

    pub fn pan(&mut self, delta: [f32; 2], display_height: f32) {
        let world_per_pixel =
            2.0 * self.distance * self.template.tan_fov[1] / display_height.max(1.0);
        self.target += self.orientation * Vec3::new(-delta[0], delta[1], 0.0) * world_per_pixel;
    }

    pub fn zoom(&mut self, scroll: f32) {
        let near = self.template.near_far[0].max(0.00001);
        let max = self.template.near_far[1].max(near * 4.0);
        self.distance =
            (self.distance * (-scroll.clamp(-1000.0, 1000.0) * 0.002).exp()).clamp(near * 2.0, max);
    }

    /// Current pose with the template projection left untouched.
    pub fn scene(&self) -> SceneUniform {
        let eye = self.target + self.orientation * Vec3::Z * self.distance;
        let mut scene = self.template;
        scene.view = Mat4::from_rotation_translation(self.orientation, eye)
            .inverse()
            .to_cols_array_2d();
        scene.view_pos = eye.to_array();
        scene
    }

    /// Current pose with the projection rebuilt for the given surface size.
    ///
    /// Keeps the template's vertical field of view and clip planes while
    /// clamping each dimension to at least one pixel.
    pub fn scene_uniform(&self, size: UVec2) -> SceneUniform {
        let size = UVec2::new(size.x.max(1), size.y.max(1));
        let aspect = size.x as f32 / size.y as f32;

        let mut scene = self.scene();
        let tan_half_fov_y = scene.tan_fov[1];
        let fov_y = 2.0 * tan_half_fov_y.atan();

        scene.proj = Mat4::perspective_rh(fov_y, aspect, scene.near_far[0], scene.near_far[1])
            .to_cols_array_2d();
        scene.tan_fov = [tan_half_fov_y * aspect, tan_half_fov_y];
        scene.screen_size = [size.x, size.y];
        scene
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> SceneUniform {
        let eye = Vec3::new(3.0, 2.0, 5.0);
        SceneUniform {
            view: Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y).to_cols_array_2d(),
            proj: Mat4::perspective_rh(0.8, 1.5, 0.01, 100.0).to_cols_array_2d(),
            view_pos: eye.to_array(),
            gaussian_count: 1,
            screen_size: [600, 400],
            near_far: [0.01, 100.0],
            tan_fov: [0.63419, 0.42279],
            time: 0.0,
            _pad0: 0,
        }
    }

    #[test]
    fn selected_camera_pose_is_preserved() {
        let original = scene();
        let actual = OrbitCamera::from_scene(original, 4.0).scene();
        for (a, b) in actual
            .view
            .iter()
            .flatten()
            .zip(original.view.iter().flatten())
        {
            assert!((a - b).abs() < 1e-5);
        }
        assert_eq!(actual.proj, original.proj);
    }

    #[test]
    fn orbit_preserves_pivot_and_zoom_stays_finite() {
        let mut camera = OrbitCamera::from_scene(scene(), 4.0);
        let target = camera.target;
        camera.orbit([120.0, -60.0]);
        let eye = Vec3::from_array(camera.scene().view_pos);
        assert!((eye.distance(target) - 4.0).abs() < 1e-5);
        for scroll in [1e6, -1e6, 1e6] {
            camera.zoom(scroll);
            assert!(Mat4::from_cols_array_2d(&camera.scene().view).is_finite());
        }
    }

    #[test]
    fn fit_positions_frames_origin_with_derived_clip_planes() {
        let camera = OrbitCamera::fit_positions(
            [Vec3::new(9.0, 18.0, 27.0), Vec3::new(11.0, 22.0, 33.0)].into_iter(),
        );
        let diameter = Vec3::new(2.0, 4.0, 6.0).length();

        // The viewer intentionally orbits the origin, not the bounding-box center.
        assert_eq!(camera.target, Vec3::ZERO);
        let scene = camera.scene();
        assert!(
            (Vec3::from_array(scene.view_pos) - Vec3::new(0.0, 0.0, diameter * 0.05)).length()
                < 1e-6
        );
        assert!((scene.near_far[0] - (diameter * 0.001).max(0.001)).abs() < 1e-6);
        assert_eq!(scene.near_far[1], (diameter * 10.0).max(100.0));
    }

    #[test]
    fn scene_uniform_resizes_projection_and_clamps_size() {
        let camera = OrbitCamera::fit_positions([Vec3::splat(-1.0), Vec3::splat(1.0)].into_iter());

        let start = camera.scene_uniform(UVec2::ZERO);
        assert_eq!(start.screen_size, [1, 1]);
        assert_eq!(start.gaussian_count, 0);

        let resized = camera.scene_uniform(UVec2::new(640, 480));
        assert_eq!(resized.screen_size, [640, 480]);
        let aspect = 640.0 / 480.0;
        assert!((resized.tan_fov[0] - resized.tan_fov[1] * aspect).abs() < 1e-6);
        // The pose is unaffected by the surface size.
        assert_eq!(resized.view, start.view);
        assert!(resized.proj.iter().flatten().all(|value| value.is_finite()));
    }
}
