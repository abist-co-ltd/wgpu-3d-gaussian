use std::{collections::HashMap, path::Path};

use anyhow::{Context, Result, ensure};

use super::{
    ColmapCamera, ColmapImage, ColmapPoint3d, read_cameras_binary, read_images_binary,
    read_points3d_binary,
};

/// Sparse camera, image, and point records keyed by their COLMAP IDs.
#[derive(Clone, Debug)]
pub struct ColmapSparseModel {
    pub cameras: HashMap<u32, ColmapCamera>,
    pub images: HashMap<u32, ColmapImage>,
    pub points: HashMap<u64, ColmapPoint3d>,
}

impl ColmapSparseModel {
    /// Loads cameras.bin, images.bin, and points3D.bin from a sparse-model directory.
    pub fn read(sparse_directory: impl AsRef<Path>) -> Result<Self> {
        let sparse_directory = sparse_directory.as_ref();

        ensure!(
            sparse_directory.is_dir(),
            "COLMAP sparse model directory does not exist: {}",
            sparse_directory.display(),
        );

        let cameras = read_cameras_binary(sparse_directory.join("cameras.bin"))?;

        let images = read_images_binary(sparse_directory.join("images.bin"))?;

        let points = read_points3d_binary(sparse_directory.join("points3D.bin"))?;

        let model = Self {
            cameras,
            images,
            points,
        };

        model.validate().with_context(|| {
            format!(
                "invalid COLMAP sparse model: {}",
                sparse_directory.display(),
            )
        })?;

        Ok(model)
    }

    /// Checks camera references and both directions of image-observation/point-track associations.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.cameras.is_empty(),
            "COLMAP sparse model has no cameras",
        );

        ensure!(!self.images.is_empty(), "COLMAP sparse model has no images",);

        for image in self.images.values() {
            ensure!(
                self.cameras.contains_key(&image.camera_id,),
                "COLMAP image {} references \
                 missing camera {}",
                image.id,
                image.camera_id,
            );

            for (point2d_index, point2d) in image.points2d.iter().enumerate() {
                if point2d.point3d_id < 0 {
                    continue;
                }

                let point3d_id = u64::try_from(point2d.point3d_id).with_context(|| {
                    format!(
                        "image {} point2D {} \
                             contains invalid point3D ID {}",
                        image.id, point2d_index, point2d.point3d_id,
                    )
                })?;

                let point = self.points.get(&point3d_id).with_context(|| {
                    format!(
                        "image {} point2D {} \
                                 references missing point3D {}",
                        image.id, point2d_index, point3d_id,
                    )
                })?;

                // Check both directions of the observation/track relation to reject inconsistent sparse models.
                ensure!(
                    point.track.iter().any(|element| {
                        element.image_id == image.id
                            && usize::try_from(element.point2d_index).ok() == Some(point2d_index)
                    }),
                    "image {} point2D {} references \
                     point3D {}, but the point track \
                     has no matching observation",
                    image.id,
                    point2d_index,
                    point3d_id,
                );
            }
        }

        for point in self.points.values() {
            for (track_index, element) in point.track.iter().enumerate() {
                let image = self.images.get(&element.image_id).with_context(|| {
                    format!(
                        "point3D {} track {} \
                                 references missing image {}",
                        point.id, track_index, element.image_id,
                    )
                })?;

                let point2d_index = usize::try_from(element.point2d_index).with_context(|| {
                    format!(
                        "point3D {} track {} \
                             point2D index does not fit usize",
                        point.id, track_index,
                    )
                })?;

                let point2d = image.points2d.get(point2d_index).with_context(|| {
                    format!(
                        "point3D {} track {} \
                                 references image {} point2D {}, \
                                 but the image has only {} points",
                        point.id,
                        track_index,
                        image.id,
                        point2d_index,
                        image.points2d.len(),
                    )
                })?;

                ensure!(
                    point2d.point3d_id >= 0,
                    "point3D {} track {} references \
                     image {} point2D {}, but that \
                     observation has no point3D",
                    point.id,
                    track_index,
                    image.id,
                    point2d_index,
                );

                let observed_point_id = u64::try_from(point2d.point3d_id)?;

                ensure!(
                    observed_point_id == point.id,
                    "point3D {} track {} references \
                     image {} point2D {}, but that \
                     observation references point3D {}",
                    point.id,
                    track_index,
                    image.id,
                    point2d_index,
                    observed_point_id,
                );
            }
        }

        Ok(())
    }

    pub fn camera_count(&self) -> usize {
        self.cameras.len()
    }

    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    pub fn observation_count(&self) -> usize {
        self.images
            .values()
            .map(ColmapImage::observation_count)
            .sum()
    }

    pub fn track_element_count(&self) -> usize {
        self.points.values().map(|point| point.track.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::io::colmap::{ColmapCameraModel, ColmapPoint2d, ColmapTrackElement};

    fn valid_model() -> ColmapSparseModel {
        let camera = ColmapCamera {
            id: 1,
            model: ColmapCameraModel::Pinhole,
            width: 800,
            height: 600,
            parameters: vec![700.0, 700.0, 400.0, 300.0],
        };

        let image = ColmapImage {
            id: 5,
            rotation: [1.0, 0.0, 0.0, 0.0],
            translation: [0.0, 0.0, 0.0],
            camera_id: 1,
            name: "image.jpg".to_string(),
            points2d: vec![ColmapPoint2d {
                xy: [10.0, 20.0],
                point3d_id: 9,
            }],
        };

        let point = ColmapPoint3d {
            id: 9,
            position: [1.0, 2.0, 3.0],
            color: [255, 128, 64],
            error: 0.5,
            track: vec![ColmapTrackElement {
                image_id: 5,
                point2d_index: 0,
            }],
        };

        ColmapSparseModel {
            cameras: HashMap::from([(camera.id, camera)]),

            images: HashMap::from([(image.id, image)]),

            points: HashMap::from([(point.id, point)]),
        }
    }

    #[test]
    fn validates_consistent_sparse_model() -> Result<()> {
        let model = valid_model();

        model.validate()?;

        assert_eq!(model.camera_count(), 1,);

        assert_eq!(model.image_count(), 1,);

        assert_eq!(model.point_count(), 1,);

        assert_eq!(model.observation_count(), 1,);

        assert_eq!(model.track_element_count(), 1,);

        Ok(())
    }

    #[test]
    fn rejects_missing_camera() {
        let mut model = valid_model();

        model.cameras.clear();

        assert!(model.validate().is_err());
    }

    #[test]
    fn rejects_missing_point() {
        let mut model = valid_model();

        model.points.clear();

        assert!(model.validate().is_err());
    }

    #[test]
    fn rejects_invalid_track_index() {
        let mut model = valid_model();

        model.points.get_mut(&9).unwrap().track[0].point2d_index = 10;

        assert!(model.validate().is_err());
    }

    #[test]
    fn rejects_mismatched_track_point() {
        let mut model = valid_model();

        model.images.get_mut(&5).unwrap().points2d[0].point3d_id = 10;

        assert!(model.validate().is_err());
    }
}
