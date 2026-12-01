use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use anyhow::{Context, Result, ensure};

use super::binary::ColmapBinaryReader;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColmapCameraModel {
    SimplePinhole,
    Pinhole,
    SimpleRadial,
    Radial,
    OpenCv,
    OpenCvFisheye,
    FullOpenCv,
    Fov,
    SimpleRadialFisheye,
    RadialFisheye,
    ThinPrismFisheye,
    RadTanThinPrismFisheye,
    SimpleDivision,
    Division,
    SimpleFisheye,
    Fisheye,
    Eucm,
    Equirectangular,
}

impl ColmapCameraModel {
    pub fn from_id(model_id: i32) -> Option<Self> {
        match model_id {
            0 => Some(Self::SimplePinhole),
            1 => Some(Self::Pinhole),
            2 => Some(Self::SimpleRadial),
            3 => Some(Self::Radial),
            4 => Some(Self::OpenCv),
            5 => Some(Self::OpenCvFisheye),
            6 => Some(Self::FullOpenCv),
            7 => Some(Self::Fov),
            8 => Some(Self::SimpleRadialFisheye),
            9 => Some(Self::RadialFisheye),
            10 => Some(Self::ThinPrismFisheye),
            11 => Some(Self::RadTanThinPrismFisheye),
            12 => Some(Self::SimpleDivision),
            13 => Some(Self::Division),
            14 => Some(Self::SimpleFisheye),
            15 => Some(Self::Fisheye),
            16 => Some(Self::Eucm),
            17 => Some(Self::Equirectangular),
            _ => None,
        }
    }

    pub const fn id(self) -> i32 {
        match self {
            Self::SimplePinhole => 0,
            Self::Pinhole => 1,
            Self::SimpleRadial => 2,
            Self::Radial => 3,
            Self::OpenCv => 4,
            Self::OpenCvFisheye => 5,
            Self::FullOpenCv => 6,
            Self::Fov => 7,
            Self::SimpleRadialFisheye => 8,
            Self::RadialFisheye => 9,
            Self::ThinPrismFisheye => 10,
            Self::RadTanThinPrismFisheye => 11,
            Self::SimpleDivision => 12,
            Self::Division => 13,
            Self::SimpleFisheye => 14,
            Self::Fisheye => 15,
            Self::Eucm => 16,
            Self::Equirectangular => 17,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::SimplePinhole => "SIMPLE_PINHOLE",

            Self::Pinhole => "PINHOLE",

            Self::SimpleRadial => "SIMPLE_RADIAL",

            Self::Radial => "RADIAL",

            Self::OpenCv => "OPENCV",

            Self::OpenCvFisheye => "OPENCV_FISHEYE",

            Self::FullOpenCv => "FULL_OPENCV",

            Self::Fov => "FOV",

            Self::SimpleRadialFisheye => "SIMPLE_RADIAL_FISHEYE",

            Self::RadialFisheye => "RADIAL_FISHEYE",

            Self::ThinPrismFisheye => "THIN_PRISM_FISHEYE",

            Self::RadTanThinPrismFisheye => "RAD_TAN_THIN_PRISM_FISHEYE",

            Self::SimpleDivision => "SIMPLE_DIVISION",

            Self::Division => "DIVISION",

            Self::SimpleFisheye => "SIMPLE_FISHEYE",

            Self::Fisheye => "FISHEYE",

            Self::Eucm => "EUCM",

            Self::Equirectangular => "EQUIRECTANGULAR",
        }
    }

    pub const fn parameter_count(self) -> usize {
        match self {
            Self::SimplePinhole => 3,
            Self::Pinhole => 4,
            Self::SimpleRadial => 4,
            Self::Radial => 5,
            Self::OpenCv => 8,
            Self::OpenCvFisheye => 8,
            Self::FullOpenCv => 12,
            Self::Fov => 5,
            Self::SimpleRadialFisheye => 4,
            Self::RadialFisheye => 5,
            Self::ThinPrismFisheye => 12,
            Self::RadTanThinPrismFisheye => 16,
            Self::SimpleDivision => 4,
            Self::Division => 5,
            Self::SimpleFisheye => 3,
            Self::Fisheye => 4,
            Self::Eucm => 6,
            Self::Equirectangular => 2,
        }
    }

    pub const fn is_supported_for_training(self) -> bool {
        matches!(self, Self::SimplePinhole | Self::Pinhole)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ColmapCamera {
    pub id: u32,
    pub model: ColmapCameraModel,
    pub width: u64,
    pub height: u64,
    pub parameters: Vec<f64>,
}

impl ColmapCamera {
    pub fn focal_lengths(&self) -> Option<[f64; 2]> {
        match self.model {
            ColmapCameraModel::SimplePinhole => Some([self.parameters[0], self.parameters[0]]),

            ColmapCameraModel::Pinhole => Some([self.parameters[0], self.parameters[1]]),

            _ => None,
        }
    }

    pub fn principal_point(&self) -> Option<[f64; 2]> {
        match self.model {
            ColmapCameraModel::SimplePinhole => Some([self.parameters[1], self.parameters[2]]),

            ColmapCameraModel::Pinhole => Some([self.parameters[2], self.parameters[3]]),

            _ => None,
        }
    }
}

pub fn read_cameras_binary(path: impl AsRef<Path>) -> Result<HashMap<u32, ColmapCamera>> {
    let path = path.as_ref();

    let file = File::open(path)
        .with_context(|| format!("failed to open COLMAP cameras file: {}", path.display(),))?;

    read_cameras(BufReader::new(file))
        .with_context(|| format!("failed to read COLMAP cameras file: {}", path.display(),))
}

pub fn read_cameras<R: Read>(reader: R) -> Result<HashMap<u32, ColmapCamera>> {
    let mut reader = ColmapBinaryReader::new(reader);

    let camera_count_u64 = reader.read_u64()?;

    let camera_count =
        usize::try_from(camera_count_u64).context("COLMAP camera count does not fit usize")?;

    let mut cameras = HashMap::with_capacity(camera_count);

    for camera_index in 0..camera_count {
        let id = reader.read_u32()?;

        let model_id = reader.read_i32()?;

        let width = reader.read_u64()?;

        let height = reader.read_u64()?;

        let model = ColmapCameraModel::from_id(model_id).with_context(|| {
            format!(
                "camera {camera_index} \
                     uses unknown COLMAP model ID \
                     {model_id}",
            )
        })?;

        ensure!(
            width > 0 && height > 0,
            "camera {id} has invalid image size \
             {width}x{height}",
        );

        let parameter_count = model.parameter_count();

        let mut parameters = Vec::with_capacity(parameter_count);

        for _ in 0..parameter_count {
            parameters.push(reader.read_f64()?);
        }

        ensure!(
            parameters.iter().all(|value| value.is_finite()),
            "camera {id} contains non-finite parameters: \
             {parameters:?}",
        );

        let previous = cameras.insert(
            id,
            ColmapCamera {
                id,
                model,
                width,
                height,
                parameters,
            },
        );

        ensure!(previous.is_none(), "duplicate COLMAP camera ID: {id}",);
    }

    ensure!(
        cameras.len() == camera_count,
        "read {} COLMAP cameras, expected {}",
        cameras.len(),
        camera_count,
    );

    Ok(cameras)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::Cursor;

    fn push_camera_header(bytes: &mut Vec<u8>, id: u32, model_id: i32, width: u64, height: u64) {
        bytes.extend_from_slice(&id.to_le_bytes());

        bytes.extend_from_slice(&model_id.to_le_bytes());

        bytes.extend_from_slice(&width.to_le_bytes());

        bytes.extend_from_slice(&height.to_le_bytes());
    }

    fn push_parameters(bytes: &mut Vec<u8>, parameters: &[f64]) {
        for parameter in parameters {
            bytes.extend_from_slice(&parameter.to_le_bytes());
        }
    }

    #[test]
    fn reads_simple_pinhole_camera() -> Result<()> {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&1_u64.to_le_bytes());

        push_camera_header(
            &mut bytes,
            7,
            ColmapCameraModel::SimplePinhole.id(),
            1920,
            1080,
        );

        push_parameters(&mut bytes, &[1200.0, 960.0, 540.0]);

        let cameras = read_cameras(Cursor::new(bytes))?;

        assert_eq!(cameras.len(), 1,);

        let camera = cameras.get(&7).unwrap();

        assert_eq!(camera.model, ColmapCameraModel::SimplePinhole,);

        assert_eq!(camera.width, 1920,);

        assert_eq!(camera.height, 1080,);

        assert_eq!(camera.parameters, vec![1200.0, 960.0, 540.0,],);

        assert_eq!(camera.focal_lengths(), Some([1200.0, 1200.0,]),);

        assert_eq!(camera.principal_point(), Some([960.0, 540.0,]),);

        Ok(())
    }

    #[test]
    fn reads_pinhole_camera() -> Result<()> {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&1_u64.to_le_bytes());

        push_camera_header(&mut bytes, 3, ColmapCameraModel::Pinhole.id(), 800, 600);

        push_parameters(&mut bytes, &[700.0, 710.0, 400.0, 300.0]);

        let cameras = read_cameras(Cursor::new(bytes))?;

        let camera = cameras.get(&3).unwrap();

        assert_eq!(camera.focal_lengths(), Some([700.0, 710.0,]),);

        assert_eq!(camera.principal_point(), Some([400.0, 300.0,]),);

        Ok(())
    }

    #[test]
    fn rejects_unknown_camera_model() {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&1_u64.to_le_bytes());

        push_camera_header(&mut bytes, 1, 999, 800, 600);

        assert!(read_cameras(Cursor::new(bytes),).is_err());
    }

    #[test]
    fn rejects_duplicate_camera_ids() {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&2_u64.to_le_bytes());

        for _ in 0..2 {
            push_camera_header(
                &mut bytes,
                1,
                ColmapCameraModel::SimplePinhole.id(),
                800,
                600,
            );

            push_parameters(&mut bytes, &[700.0, 400.0, 300.0]);
        }

        assert!(read_cameras(Cursor::new(bytes),).is_err());
    }
}
