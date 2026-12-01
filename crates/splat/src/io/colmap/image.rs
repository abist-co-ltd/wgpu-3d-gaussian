use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use anyhow::{Context, Result, ensure};

use super::binary::ColmapBinaryReader;

/// Image-space observation with an optional associated sparse 3D point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColmapPoint2d {
    pub xy: [f64; 2],

    /// A value of -1 means this observation has no associated 3D point.
    pub point3d_id: i64,
}

/// Registered COLMAP image with a world-to-camera pose and ordered observations.
#[derive(Clone, Debug, PartialEq)]
pub struct ColmapImage {
    pub id: u32,

    /// Hamilton quaternion in wxyz order.
    pub rotation: [f64; 4],

    /// Translation of the world-to-camera transform.
    pub translation: [f64; 3],

    pub camera_id: u32,

    /// Path relative to the images directory.
    pub name: String,

    pub points2d: Vec<ColmapPoint2d>,
}

impl ColmapImage {
    /// Counts observations associated with a nonnegative 3D point ID.
    pub fn observation_count(&self) -> usize {
        self.points2d
            .iter()
            .filter(|point| point.point3d_id >= 0)
            .count()
    }
}

pub fn read_images_binary(path: impl AsRef<Path>) -> Result<HashMap<u32, ColmapImage>> {
    let path = path.as_ref();

    let file = File::open(path)
        .with_context(|| format!("failed to open COLMAP images file: {}", path.display(),))?;

    read_images(BufReader::new(file))
        .with_context(|| format!("failed to read COLMAP images file: {}", path.display(),))
}

pub fn read_images<R: Read>(reader: R) -> Result<HashMap<u32, ColmapImage>> {
    let mut reader = ColmapBinaryReader::new(reader);

    let image_count =
        usize::try_from(reader.read_u64()?).context("COLMAP image count does not fit usize")?;

    let mut images = HashMap::with_capacity(image_count);

    for image_index in 0..image_count {
        let id = reader.read_u32()?;

        let rotation = reader.read_f64_array::<4>()?;

        let translation = reader.read_f64_array::<3>()?;

        let camera_id = reader.read_u32()?;

        let name = reader.read_null_terminated_string()?;

        ensure!(!name.is_empty(), "COLMAP image {id} has an empty name",);

        ensure!(
            rotation.iter().all(|value| value.is_finite()),
            "COLMAP image {id} has non-finite rotation: \
             {rotation:?}",
        );

        ensure!(
            translation.iter().all(|value| value.is_finite()),
            "COLMAP image {id} has non-finite translation: \
             {translation:?}",
        );

        let quaternion_norm_squared = rotation.iter().map(|value| value * value).sum::<f64>();

        ensure!(
            quaternion_norm_squared > 0.0,
            "COLMAP image {id} has a zero quaternion",
        );

        let point_count = usize::try_from(reader.read_u64()?).with_context(|| {
            format!(
                "2D point count of COLMAP image \
                         {id} does not fit usize"
            )
        })?;

        let mut points2d = Vec::with_capacity(point_count);

        for point_index in 0..point_count {
            let xy = reader.read_f64_array::<2>()?;

            let point3d_id = reader.read_i64()?;

            ensure!(
                xy.iter().all(|value| value.is_finite()),
                "COLMAP image {id} point {point_index} \
                 has non-finite coordinates: {xy:?}",
            );

            points2d.push(ColmapPoint2d { xy, point3d_id });
        }

        let previous = images.insert(
            id,
            ColmapImage {
                id,
                rotation,
                translation,
                camera_id,
                name,
                points2d,
            },
        );

        ensure!(previous.is_none(), "duplicate COLMAP image ID: {id}",);

        ensure!(
            images.len() <= image_index + 1,
            "internal COLMAP image count error",
        );
    }

    ensure!(
        images.len() == image_count,
        "read {} COLMAP images, expected {}",
        images.len(),
        image_count,
    );

    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::Cursor;

    fn push_f64_values(bytes: &mut Vec<u8>, values: &[f64]) {
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }

    fn push_test_image(
        bytes: &mut Vec<u8>,
        id: u32,
        camera_id: u32,
        name: &str,
        points: &[([f64; 2], i64)],
    ) {
        bytes.extend_from_slice(&id.to_le_bytes());

        push_f64_values(bytes, &[1.0, 0.0, 0.0, 0.0]);

        push_f64_values(bytes, &[1.0, 2.0, 3.0]);

        bytes.extend_from_slice(&camera_id.to_le_bytes());

        bytes.extend_from_slice(name.as_bytes());

        bytes.push(0);

        bytes.extend_from_slice(&(points.len() as u64).to_le_bytes());

        for (xy, point3d_id) in points {
            push_f64_values(bytes, xy);

            bytes.extend_from_slice(&point3d_id.to_le_bytes());
        }
    }

    #[test]
    fn reads_colmap_image() -> Result<()> {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&1_u64.to_le_bytes());

        push_test_image(
            &mut bytes,
            7,
            1,
            "images/frame0001.jpg",
            &[([100.0, 200.0], 42), ([300.0, 400.0], -1)],
        );

        let images = read_images(Cursor::new(bytes))?;

        assert_eq!(images.len(), 1);

        let image = images.get(&7).unwrap();

        assert_eq!(image.rotation, [1.0, 0.0, 0.0, 0.0],);

        assert_eq!(image.translation, [1.0, 2.0, 3.0],);

        assert_eq!(image.camera_id, 1);

        assert_eq!(image.name, "images/frame0001.jpg",);

        assert_eq!(
            image.points2d,
            vec![
                ColmapPoint2d {
                    xy: [100.0, 200.0],
                    point3d_id: 42,
                },
                ColmapPoint2d {
                    xy: [300.0, 400.0],
                    point3d_id: -1,
                },
            ],
        );

        assert_eq!(image.observation_count(), 1,);

        Ok(())
    }

    #[test]
    fn reads_multiple_images() -> Result<()> {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&2_u64.to_le_bytes());

        push_test_image(&mut bytes, 3, 1, "0003.jpg", &[]);

        push_test_image(&mut bytes, 9, 1, "0009.jpg", &[]);

        let images = read_images(Cursor::new(bytes))?;

        assert_eq!(images.len(), 2);
        assert!(images.contains_key(&3));
        assert!(images.contains_key(&9));

        Ok(())
    }

    #[test]
    fn rejects_duplicate_image_ids() {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&2_u64.to_le_bytes());

        push_test_image(&mut bytes, 1, 1, "first.jpg", &[]);

        push_test_image(&mut bytes, 1, 1, "second.jpg", &[]);

        assert!(read_images(Cursor::new(bytes)).is_err());
    }

    #[test]
    fn rejects_zero_quaternion() {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&1_u64.to_le_bytes());

        bytes.extend_from_slice(&1_u32.to_le_bytes());

        push_f64_values(&mut bytes, &[0.0, 0.0, 0.0, 0.0]);

        push_f64_values(&mut bytes, &[0.0, 0.0, 0.0]);

        bytes.extend_from_slice(&1_u32.to_le_bytes());

        bytes.extend_from_slice(b"image.jpg\0");

        bytes.extend_from_slice(&0_u64.to_le_bytes());

        assert!(read_images(Cursor::new(bytes)).is_err());
    }
}
