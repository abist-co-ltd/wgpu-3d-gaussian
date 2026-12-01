use anyhow::{Context, Result, ensure};
use glam::{Mat3, Mat4, Quat, UVec2, Vec3};
use splat::{
    camera::{Camera, perspective_projection_matrix},
    io::colmap::{ColmapCamera, ColmapImage},
};

/// Clipping distances used by the existing static COLMAP projection.
#[derive(Clone, Copy, Debug)]
pub struct ColmapSceneConfig {
    pub near: f32,
    pub far: f32,
}

impl Default for ColmapSceneConfig {
    fn default() -> Self {
        Self {
            near: 0.01,
            far: 1000.0,
        }
    }
}

impl ColmapSceneConfig {
    /// Checks finite, positive, ordered clipping distances.
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.near.is_finite() && self.near > 0.0,
            "near plane must be finite and positive: {}",
            self.near,
        );
        ensure!(
            self.far.is_finite() && self.far > self.near,
            "far plane must be finite and greater \
             than near: near={}, far={}",
            self.near,
            self.far,
        );
        Ok(self)
    }
}

/// Converts a supported COLMAP camera/image pair using the original 3DGS arithmetic.
pub fn camera_from_colmap(
    camera: &ColmapCamera,
    image: &ColmapImage,
    config: ColmapSceneConfig,
) -> Result<Camera> {
    let width = u32::try_from(camera.width).context("COLMAP camera width does not fit u32")?;
    let height = u32::try_from(camera.height).context("COLMAP camera height does not fit u32")?;
    camera_from_colmap_at_size(camera, image, config, UVec2::new(width, height))
}

/// Builds a camera whose pixel intrinsics match the actual resized image dimensions.
pub fn camera_from_colmap_at_size(
    camera: &ColmapCamera,
    image: &ColmapImage,
    config: ColmapSceneConfig,
    screen_size: UVec2,
) -> Result<Camera> {
    let config = config.validate()?;
    ensure!(
        image.camera_id == camera.id,
        "COLMAP image {} references camera {}, \
         but camera {} was supplied",
        image.id,
        image.camera_id,
        camera.id,
    );
    ensure!(
        camera.model.is_supported_for_training(),
        "COLMAP camera {} uses unsupported model {}",
        camera.id,
        camera.model.name(),
    );
    let width = u32::try_from(camera.width).context("COLMAP camera width does not fit u32")?;
    let height = u32::try_from(camera.height).context("COLMAP camera height does not fit u32")?;
    ensure!(
        width > 0 && height > 0,
        "COLMAP camera {} has invalid size {}x{}",
        camera.id,
        width,
        height,
    );
    ensure!(
        screen_size.x > 0 && screen_size.y > 0,
        "resized camera image dimensions must be nonzero",
    );
    let scale_x = f64::from(screen_size.x) / f64::from(width);
    let scale_y = f64::from(screen_size.y) / f64::from(height);
    let [fx, fy] = camera
        .focal_lengths()
        .context("COLMAP camera has no supported focal lengths")?;
    let [cx, cy] = camera
        .principal_point()
        .context("COLMAP camera has no supported principal point")?;
    let fx = finite_f64_to_f32(fx * scale_x, "camera fx")?;
    let fy = finite_f64_to_f32(fy * scale_y, "camera fy")?;
    let cx = finite_f64_to_f32(cx * scale_x, "camera cx")?;
    let cy = finite_f64_to_f32(cy * scale_y, "camera cy")?;
    ensure!(
        fx > 0.0 && fy > 0.0,
        "camera focal lengths must be positive: \
         fx={fx}, fy={fy}",
    );
    let view = colmap_renderer_view_matrix(image)?;
    let projection =
        perspective_projection_matrix(screen_size, [fx, fy], [cx, cy], config.near, config.far)?;
    let view_position = colmap_camera_position(image)?;
    let tan_fov = [
        screen_size.x as f32 / (2.0 * fx),
        screen_size.y as f32 / (2.0 * fy),
    ];
    Ok(Camera::new(
        view,
        projection,
        view_position,
        screen_size,
        [config.near, config.far],
        tan_fov,
    ))
}

/// Converts COLMAP's positive-Z-forward frame to the renderer's negative-Z-forward frame.
pub fn colmap_renderer_view_matrix(image: &ColmapImage) -> Result<Mat4> {
    let rotation = colmap_rotation_matrix(image)?;
    let translation = colmap_translation(image)?;
    let colmap_view = Mat4::from_cols(
        rotation.x_axis.extend(0.0),
        rotation.y_axis.extend(0.0),
        rotation.z_axis.extend(0.0),
        translation.extend(1.0),
    );
    let colmap_to_renderer = Mat4::from_scale(Vec3::new(1.0, -1.0, -1.0));
    Ok(colmap_to_renderer * colmap_view)
}

/// Computes the existing world-space camera center as negative transposed rotation times translation.
pub fn colmap_camera_position(image: &ColmapImage) -> Result<Vec3> {
    let rotation = colmap_rotation_matrix(image)?;
    let translation = colmap_translation(image)?;
    Ok(-(rotation.transpose() * translation))
}

fn colmap_rotation_matrix(image: &ColmapImage) -> Result<Mat3> {
    let [qw, qx, qy, qz] = image.rotation;
    let quaternion = Quat::from_xyzw(
        finite_f64_to_f32(qx, "quaternion x")?,
        finite_f64_to_f32(qy, "quaternion y")?,
        finite_f64_to_f32(qz, "quaternion z")?,
        finite_f64_to_f32(qw, "quaternion w")?,
    );
    let length_squared = quaternion.length_squared();
    ensure!(
        length_squared.is_finite() && length_squared > 1e-12,
        "COLMAP image {} has invalid \
         quaternion: {:?}",
        image.id,
        image.rotation,
    );
    Ok(Mat3::from_quat(quaternion.normalize()))
}

fn colmap_translation(image: &ColmapImage) -> Result<Vec3> {
    Ok(Vec3::new(
        finite_f64_to_f32(image.translation[0], "translation x")?,
        finite_f64_to_f32(image.translation[1], "translation y")?,
        finite_f64_to_f32(image.translation[2], "translation z")?,
    ))
}

fn finite_f64_to_f32(value: f64, name: &str) -> Result<f32> {
    ensure!(value.is_finite(), "{name} must be finite: {value}",);
    let value = value as f32;
    ensure!(
        value.is_finite(),
        "{name} cannot be represented \
         as f32",
    );
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    use splat::io::colmap::ColmapCameraModel;

    fn pinhole_camera() -> ColmapCamera {
        ColmapCamera {
            id: 1,
            model: ColmapCameraModel::Pinhole,
            width: 800,
            height: 600,
            parameters: vec![700.0, 710.0, 400.0, 300.0],
        }
    }

    fn identity_image() -> ColmapImage {
        ColmapImage {
            id: 1,
            rotation: [1.0, 0.0, 0.0, 0.0],
            translation: [0.0, 0.0, 0.0],
            camera_id: 1,
            name: "image.jpg".to_owned(),
            points2d: Vec::new(),
        }
    }

    #[test]
    fn projects_camera_center_ray_to_image_center() -> Result<()> {
        let camera = camera_from_colmap(
            &pinhole_camera(),
            &identity_image(),
            ColmapSceneConfig::default(),
        )?;
        let pixel = camera.project_world_to_pixel([0.0, 0.0, 3.0]).unwrap();
        assert!((pixel.x - 400.0).abs() <= 1e-4,);
        assert!((pixel.y - 300.0).abs() <= 1e-4,);
        Ok(())
    }

    #[test]
    fn matches_pinhole_projection() -> Result<()> {
        let camera = camera_from_colmap(
            &pinhole_camera(),
            &identity_image(),
            ColmapSceneConfig::default(),
        )?;
        let point = [0.3_f32, -0.2_f32, 2.0_f32];
        let expected = Vec2::new(
            700.0 * point[0] / point[2] + 400.0,
            710.0 * point[1] / point[2] + 300.0,
        );
        let actual = camera.project_world_to_pixel(point).unwrap();
        assert!(
            (actual.x - expected.x).abs() <= 1e-3,
            "x mismatch: \
             actual={}, expected={}",
            actual.x,
            expected.x,
        );
        assert!(
            (actual.y - expected.y).abs() <= 1e-3,
            "y mismatch: \
             actual={}, expected={}",
            actual.y,
            expected.y,
        );
        Ok(())
    }

    #[test]
    fn resized_camera_projects_to_resized_target_pixels() -> Result<()> {
        let source = camera_from_colmap(
            &pinhole_camera(),
            &identity_image(),
            ColmapSceneConfig::default(),
        )?;
        // Deliberately choose a size that rounds differently on each axis.
        let target_size = UVec2::new(401, 301);
        let resized = camera_from_colmap_at_size(
            &pinhole_camera(),
            &identity_image(),
            ColmapSceneConfig::default(),
            target_size,
        )?;
        let point = [0.3, -0.2, 2.0];
        let original_pixel = source.project_world_to_pixel(point).unwrap();
        let resized_pixel = resized.project_world_to_pixel(point).unwrap();
        let scale = Vec2::new(401.0 / 800.0, 301.0 / 600.0);
        assert_eq!(resized.image_size(), target_size);
        assert!((resized_pixel - original_pixel * scale).length() < 1e-3);
        assert!((resized.tan_fov()[0] - source.tan_fov()[0]).abs() < 1e-6);
        assert!((resized.tan_fov()[1] - source.tan_fov()[1]).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn computes_camera_position() -> Result<()> {
        let mut image = identity_image();
        image.translation = [1.0, 2.0, 3.0];
        let position = colmap_camera_position(&image)?;
        assert_eq!(position, Vec3::new(-1.0, -2.0, -3.0,),);
        Ok(())
    }
}
