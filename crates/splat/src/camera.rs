//! CPU camera transforms independent of GPU scene layouts.

use anyhow::{Result, ensure};
use glam::{Mat4, UVec2, Vec2, Vec3, Vec4};

/// Builds the existing negative-Z-forward projection with WebGPU depth 0..1.
pub fn perspective_projection_matrix(
    screen_size: UVec2,
    focal_length: [f32; 2],
    principal_point: [f32; 2],
    near: f32,
    far: f32,
) -> Result<Mat4> {
    let width = screen_size.x as f32;
    let height = screen_size.y as f32;
    let [fx, fy] = focal_length;
    let [cx, cy] = principal_point;
    ensure!(
        width > 0.0 && height > 0.0,
        "projection requires a non-empty screen",
    );
    ensure!(
        fx.is_finite() && fy.is_finite() && fx > 0.0 && fy > 0.0,
        "invalid focal length: \
         fx={fx}, fy={fy}",
    );
    ensure!(
        cx.is_finite() && cy.is_finite(),
        "invalid principal point: \
         cx={cx}, cy={cy}",
    );
    ensure!(
        near > 0.0 && far > near,
        "invalid near/far planes: \
         near={near}, far={far}",
    );
    let scale_x = 2.0 * fx / width;
    let scale_y = 2.0 * fy / height;
    let offset_x = 1.0 - 2.0 * cx / width;
    let offset_y = 2.0 * cy / height - 1.0;
    let depth_scale = far / (near - far);
    let depth_offset = near * far / (near - far);
    Ok(Mat4::from_cols(
        Vec4::new(scale_x, 0.0, 0.0, 0.0),
        Vec4::new(0.0, scale_y, 0.0, 0.0),
        Vec4::new(offset_x, offset_y, depth_scale, -1.0),
        Vec4::new(0.0, 0.0, depth_offset, 0.0),
    ))
}

/// Precomputed transforms and clipping data in the renderer's camera convention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    view: Mat4,
    projection: Mat4,
    position: Vec3,
    image_size: UVec2,
    near_far: [f32; 2],
    tan_fov: [f32; 2],
}

impl Camera {
    /// Stores supplied camera data without recomputing transforms or changing validation policy.
    pub fn new(
        view: Mat4,
        projection: Mat4,
        position: Vec3,
        image_size: UVec2,
        near_far: [f32; 2],
        tan_fov: [f32; 2],
    ) -> Self {
        Self {
            view,
            projection,
            position,
            image_size,
            near_far,
            tan_fov,
        }
    }

    /// Returns the world-to-camera transform.
    pub fn view(&self) -> Mat4 {
        self.view
    }

    /// Returns the view-to-clip transform.
    pub fn projection(&self) -> Mat4 {
        self.projection
    }

    /// Returns the world-space camera center.
    pub fn position(&self) -> Vec3 {
        self.position
    }

    /// Returns the target dimensions in pixels.
    pub fn image_size(&self) -> UVec2 {
        self.image_size
    }

    /// Returns the supplied near and far clipping distances.
    pub fn near_far(&self) -> [f32; 2] {
        self.near_far
    }

    /// Returns the supplied horizontal and vertical half-field-of-view tangents.
    pub fn tan_fov(&self) -> [f32; 2] {
        self.tan_fov
    }

    /// Projects using the existing 3DGS corner-origin pixel convention, without clipping bounds.
    pub fn project_world_to_pixel(&self, world_position: [f32; 3]) -> Option<Vec2> {
        let view = self.view;
        let projection = self.projection;
        let clip = projection * view * Vec3::from_array(world_position).extend(1.0);

        if !clip.is_finite() || clip.w <= 0.0 {
            return None;
        }

        let ndc = clip.truncate() / clip.w;

        if !ndc.is_finite() {
            return None;
        }

        let width = self.image_size.x as f32;
        let height = self.image_size.y as f32;

        Some(Vec2::new(
            (ndc.x + 1.0) * 0.5 * width,
            (1.0 - ndc.y) * 0.5 * height,
        ))
    }
}
