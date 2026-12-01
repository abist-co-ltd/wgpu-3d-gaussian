use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use anyhow::{Context, Result, ensure};

use super::binary::ColmapBinaryReader;

/// Index of an observation in a registered COLMAP image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColmapTrackElement {
    pub image_id: u32,
    pub point2d_index: u32,
}

/// Sparse world-space point with RGB color, reprojection error, and observation tracks.
#[derive(Clone, Debug, PartialEq)]
pub struct ColmapPoint3d {
    pub id: u64,
    pub position: [f64; 3],
    pub color: [u8; 3],

    /// Reprojection error in pixels.
    pub error: f64,

    pub track: Vec<ColmapTrackElement>,
}

impl ColmapPoint3d {
    pub fn track_length(&self) -> usize {
        self.track.len()
    }
}

pub fn read_points3d_binary(path: impl AsRef<Path>) -> Result<HashMap<u64, ColmapPoint3d>> {
    let path = path.as_ref();

    let file = File::open(path)
        .with_context(|| format!("failed to open COLMAP points3D file: {}", path.display(),))?;

    read_points3d(BufReader::new(file))
        .with_context(|| format!("failed to read COLMAP points3D file: {}", path.display(),))
}

pub fn read_points3d<R: Read>(reader: R) -> Result<HashMap<u64, ColmapPoint3d>> {
    let mut reader = ColmapBinaryReader::new(reader);

    let point_count =
        usize::try_from(reader.read_u64()?).context("COLMAP 3D point count does not fit usize")?;

    let mut points = HashMap::with_capacity(point_count);

    for point_index in 0..point_count {
        let id = reader.read_u64()?;

        let position = reader.read_f64_array::<3>()?;

        let color = [reader.read_u8()?, reader.read_u8()?, reader.read_u8()?];

        let error = reader.read_f64()?;

        ensure!(
            position.iter().all(|value| value.is_finite()),
            "COLMAP point {id} has non-finite \
             position: {position:?}",
        );

        ensure!(
            error.is_finite(),
            "COLMAP point {id} has non-finite \
             reprojection error: {error}",
        );

        ensure!(
            error >= 0.0,
            "COLMAP point {id} has negative \
             reprojection error: {error}",
        );

        let track_length = usize::try_from(reader.read_u64()?).with_context(|| {
            format!(
                "track length of COLMAP point \
                         {id} does not fit usize"
            )
        })?;

        let mut track = Vec::with_capacity(track_length);

        for track_index in 0..track_length {
            let image_id = reader.read_u32()?;

            let point2d_index = reader.read_u32()?;

            ensure!(
                image_id != u32::MAX,
                "COLMAP point {id} track \
                 {track_index} has invalid image ID",
            );

            ensure!(
                point2d_index != u32::MAX,
                "COLMAP point {id} track \
                 {track_index} has invalid \
                 point2D index",
            );

            track.push(ColmapTrackElement {
                image_id,
                point2d_index,
            });
        }

        let previous = points.insert(
            id,
            ColmapPoint3d {
                id,
                position,
                color,
                error,
                track,
            },
        );

        ensure!(previous.is_none(), "duplicate COLMAP point3D ID: {id}",);

        ensure!(
            points.len() <= point_index + 1,
            "internal COLMAP point count error",
        );
    }

    ensure!(
        points.len() == point_count,
        "read {} COLMAP points, expected {}",
        points.len(),
        point_count,
    );

    Ok(points)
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

    fn push_test_point(
        bytes: &mut Vec<u8>,
        id: u64,
        position: [f64; 3],
        color: [u8; 3],
        error: f64,
        track: &[(u32, u32)],
    ) {
        bytes.extend_from_slice(&id.to_le_bytes());

        push_f64_values(bytes, &position);

        bytes.extend_from_slice(&color);

        bytes.extend_from_slice(&error.to_le_bytes());

        bytes.extend_from_slice(&(track.len() as u64).to_le_bytes());

        for (image_id, point2d_index) in track {
            bytes.extend_from_slice(&image_id.to_le_bytes());

            bytes.extend_from_slice(&point2d_index.to_le_bytes());
        }
    }

    #[test]
    fn reads_colmap_point3d() -> Result<()> {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&1_u64.to_le_bytes());

        push_test_point(
            &mut bytes,
            42,
            [1.0, 2.0, 3.0],
            [10, 20, 30],
            0.75,
            &[(1, 100), (7, 200)],
        );

        let points = read_points3d(Cursor::new(bytes))?;

        assert_eq!(points.len(), 1);

        let point = points.get(&42).unwrap();

        assert_eq!(point.position, [1.0, 2.0, 3.0],);

        assert_eq!(point.color, [10, 20, 30],);

        assert_eq!(point.error, 0.75,);

        assert_eq!(
            point.track,
            vec![
                ColmapTrackElement {
                    image_id: 1,
                    point2d_index: 100,
                },
                ColmapTrackElement {
                    image_id: 7,
                    point2d_index: 200,
                },
            ],
        );

        assert_eq!(point.track_length(), 2,);

        Ok(())
    }

    #[test]
    fn reads_multiple_colmap_points() -> Result<()> {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&2_u64.to_le_bytes());

        push_test_point(&mut bytes, 3, [0.0, 1.0, 2.0], [255, 0, 0], 1.0, &[]);

        push_test_point(&mut bytes, 9, [3.0, 4.0, 5.0], [0, 255, 0], 2.0, &[(2, 8)]);

        let points = read_points3d(Cursor::new(bytes))?;

        assert_eq!(points.len(), 2);
        assert!(points.contains_key(&3));
        assert!(points.contains_key(&9));

        Ok(())
    }

    #[test]
    fn rejects_duplicate_point_ids() {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&2_u64.to_le_bytes());

        for _ in 0..2 {
            push_test_point(&mut bytes, 1, [0.0, 0.0, 0.0], [255, 255, 255], 0.0, &[]);
        }

        assert!(read_points3d(Cursor::new(bytes),).is_err());
    }

    #[test]
    fn rejects_non_finite_position() {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&1_u64.to_le_bytes());

        push_test_point(
            &mut bytes,
            1,
            [f64::NAN, 0.0, 0.0],
            [255, 255, 255],
            0.0,
            &[],
        );

        assert!(read_points3d(Cursor::new(bytes),).is_err());
    }

    #[test]
    fn rejects_negative_reprojection_error() {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&1_u64.to_le_bytes());

        push_test_point(&mut bytes, 1, [0.0, 0.0, 0.0], [255, 255, 255], -1.0, &[]);

        assert!(read_points3d(Cursor::new(bytes),).is_err());
    }
}
