use anyhow::{Context, Result, bail, ensure};

use crate::model::{Gaussian3d, SH_COUNT};

const REQUIRED_3DGS_FIELDS: &[&str] = &[
    "x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
    "f_dc_0", "f_dc_1", "f_dc_2",
];

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

const SH_DC_COUNT: usize = 3;
const SH_REST_COUNT: usize = SH_COUNT - SH_DC_COUNT;

pub const PLY_FLOATS_PER_GAUSSIAN: usize = 3  // position
    + 3 // normal
    + SH_COUNT
    + 1 // opacity
    + 3 // scale
    + 4; // rotation

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLittleEndian,
    BinaryBigEndian,
}

#[derive(Debug)]
struct PlyHeader {
    format: PlyFormat,
    header_end: usize,
    vertex_layout: VertexLayout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyScalarType {
    Char,
    UChar,
    Short,
    UShort,
    Int,
    UInt,
    Float,
    Double,
}

impl PlyScalarType {
    fn size(self) -> usize {
        match self {
            Self::Char | Self::UChar => 1,
            Self::Short | Self::UShort => 2,
            Self::Int | Self::UInt | Self::Float => 4,
            Self::Double => 8,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PropRead {
    offset: usize,
    ty: PlyScalarType,
}

#[derive(Debug)]
struct VertexLayout {
    count: usize,
    stride: usize,
    props: Vec<VertexProp>,
}

impl VertexLayout {
    fn find(&self, name: &str) -> Option<PropRead> {
        self.props
            .iter()
            .find(|property| property.name == name)
            .map(|property| PropRead {
                offset: property.offset,
                ty: property.ty,
            })
    }

    fn required(&self, name: &str) -> Result<PropRead> {
        self.find(name)
            .with_context(|| format!("missing required PLY vertex property '{name}'"))
    }

    fn has(&self, name: &str) -> bool {
        self.find(name).is_some()
    }
}

#[derive(Debug)]
struct VertexProp {
    name: String,
    ty: PlyScalarType,
    offset: usize,
}

#[derive(Debug)]
struct Gaussian3dLayout {
    vertex_count: usize,
    vertex_stride: usize,

    x: PropRead,
    y: PropRead,
    z: PropRead,

    opacity: PropRead,

    scale_0: PropRead,
    scale_1: PropRead,
    scale_2: PropRead,

    rot_0: PropRead,
    rot_1: PropRead,
    rot_2: PropRead,
    rot_3: PropRead,

    f_dc: [PropRead; 3],
    f_rest: [Option<PropRead>; 45],
}

impl Gaussian3dLayout {
    fn from_vertex_layout(layout: &VertexLayout) -> Result<Self> {
        let f_dc = [
            layout.required("f_dc_0")?,
            layout.required("f_dc_1")?,
            layout.required("f_dc_2")?,
        ];

        let mut f_rest = [None; 45];

        for (index, slot) in f_rest.iter_mut().enumerate() {
            let name = format!("f_rest_{index}");
            *slot = layout.find(&name);
        }

        Ok(Self {
            vertex_count: layout.count,
            vertex_stride: layout.stride,

            x: layout.required("x")?,
            y: layout.required("y")?,
            z: layout.required("z")?,

            opacity: layout.required("opacity")?,

            scale_0: layout.required("scale_0")?,
            scale_1: layout.required("scale_1")?,
            scale_2: layout.required("scale_2")?,

            rot_0: layout.required("rot_0")?,
            rot_1: layout.required("rot_1")?,
            rot_2: layout.required("rot_2")?,
            rot_3: layout.required("rot_3")?,

            f_dc,
            f_rest,
        })
    }
}

/// Parses Gaussian PLY data into the runtime log-scale/logit representation.
pub fn parse_gaussian_ply_bytes(data: &[u8]) -> Result<Vec<Gaussian3d>> {
    let header = parse_ply_header(data)?;

    ensure_supported_ply_format(&header)?;
    ensure_3dgs_payload(&header.vertex_layout)?;

    parse_3dgs_binary_le(data, &header)
}

fn ensure_supported_ply_format(header: &PlyHeader) -> Result<()> {
    match header.format {
        PlyFormat::BinaryLittleEndian => Ok(()),
        PlyFormat::Ascii => {
            bail!("ASCII PLY is not supported by this loader");
        }
        PlyFormat::BinaryBigEndian => {
            bail!("binary_big_endian PLY is not supported by this loader");
        }
    }
}

fn ensure_3dgs_payload(layout: &VertexLayout) -> Result<()> {
    let missing_fields: Vec<_> = REQUIRED_3DGS_FIELDS
        .iter()
        .copied()
        .filter(|name| !layout.has(name))
        .collect();

    ensure!(
        missing_fields.is_empty(),
        "PLY does not contain required 3DGS properties: {}",
        missing_fields.join(", ")
    );

    Ok(())
}

fn parse_3dgs_binary_le(data: &[u8], header: &PlyHeader) -> Result<Vec<Gaussian3d>> {
    let layout = Gaussian3dLayout::from_vertex_layout(&header.vertex_layout)?;
    let body_offset = header.header_end;

    let expected_body_size = layout
        .vertex_count
        .checked_mul(layout.vertex_stride)
        .context("PLY vertex body size overflow")?;

    let expected_total_size = body_offset
        .checked_add(expected_body_size)
        .context("PLY total size overflow")?;

    ensure!(
        data.len() >= expected_total_size,
        "PLY body is too short: expected at least {}, got {}",
        expected_total_size,
        data.len()
    );

    let mut gaussians = Vec::with_capacity(layout.vertex_count);

    for index in 0..layout.vertex_count {
        let base = body_offset + index * layout.vertex_stride;

        let read =
            |property: PropRead| read_scalar_as_f32(data, base + property.offset, property.ty);

        let read_optional = |property: Option<PropRead>| property.map(read).unwrap_or(0.0);

        let mut sh = [0.0; SH_COUNT];

        sh[0] = read(layout.f_dc[0]);
        sh[1] = read(layout.f_dc[1]);
        sh[2] = read(layout.f_dc[2]);

        for index in 0..45 {
            sh[3 + index] = read_optional(layout.f_rest[index]);
        }

        gaussians.push(Gaussian3d {
            position: [read(layout.x), read(layout.y), read(layout.z)],
            opacity: read(layout.opacity),

            scale: [
                read(layout.scale_0),
                read(layout.scale_1),
                read(layout.scale_2),
            ],
            _pad0: 0,

            rotation: [
                read(layout.rot_0),
                read(layout.rot_1),
                read(layout.rot_2),
                read(layout.rot_3),
            ],

            sh,
        });
    }

    Ok(gaussians)
}

fn parse_ply_header(data: &[u8]) -> Result<PlyHeader> {
    let header_end = find_header_end(data).context("PLY header does not contain end_header")?;

    let header_bytes = &data[..header_end];
    let header_text = std::str::from_utf8(header_bytes).context("PLY header is not valid UTF-8")?;

    let mut format: Option<PlyFormat> = None;

    let mut in_vertex = false;
    let mut vertex_count: Option<usize> = None;
    let mut vertex_props = Vec::new();
    let mut vertex_stride = 0usize;

    for raw_line in header_text.lines() {
        let line = raw_line.trim();

        if line.is_empty() || line.starts_with("comment ") || line.starts_with("obj_info ") {
            continue;
        }

        if line == "ply" {
            continue;
        }

        if line.starts_with("format ") {
            format = Some(parse_ply_format(line)?);
            continue;
        }

        if line.starts_with("element ") {
            let mut tokens = line.split_whitespace();

            let _element_keyword = tokens.next();
            let element_name = tokens.next();
            let element_count = tokens.next();

            if element_name == Some("vertex") {
                let count = element_count
                    .context("vertex element does not have count")?
                    .parse::<usize>()
                    .context("failed to parse vertex count")?;

                in_vertex = true;
                vertex_count = Some(count);
                vertex_props.clear();
                vertex_stride = 0;
            } else {
                in_vertex = false;
            }

            continue;
        }

        if in_vertex && line.starts_with("property ") {
            let tokens: Vec<_> = line.split_whitespace().collect();

            ensure!(
                tokens.len() < 2 || tokens[1] != "list",
                "list property in vertex is not supported"
            );

            ensure!(
                tokens.len() == 3,
                "unsupported vertex property line: {line}"
            );

            let ty = parse_scalar_type(tokens[1])
                .with_context(|| format!("unsupported PLY scalar type: {}", tokens[1]))?;

            let name = tokens[2].to_string();
            let offset = vertex_stride;

            vertex_props.push(VertexProp { name, ty, offset });
            vertex_stride += ty.size();
        }
    }

    let format = format.context("PLY header does not contain format line")?;

    let vertex_layout = VertexLayout {
        count: vertex_count.context("PLY does not contain vertex element")?,
        stride: vertex_stride,
        props: vertex_props,
    };

    Ok(PlyHeader {
        format,
        header_end,
        vertex_layout,
    })
}

fn parse_ply_format(line: &str) -> Result<PlyFormat> {
    let mut tokens = line.split_whitespace();

    let keyword = tokens.next();
    let format = tokens.next();
    let version = tokens.next();

    ensure!(keyword == Some("format"), "invalid PLY format line: {line}");

    ensure!(
        version == Some("1.0"),
        "unsupported PLY format version in line: {line}"
    );

    match format {
        Some("ascii") => Ok(PlyFormat::Ascii),
        Some("binary_little_endian") => Ok(PlyFormat::BinaryLittleEndian),
        Some("binary_big_endian") => Ok(PlyFormat::BinaryBigEndian),
        _ => bail!("unsupported PLY format line: {line}"),
    }
}

fn find_header_end(data: &[u8]) -> Option<usize> {
    const LF: &[u8] = b"end_header\n";
    const CRLF: &[u8] = b"end_header\r\n";

    if let Some(position) = find_bytes(data, CRLF) {
        return Some(position + CRLF.len());
    }

    if let Some(position) = find_bytes(data, LF) {
        return Some(position + LF.len());
    }

    None
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn parse_scalar_type(value: &str) -> Result<PlyScalarType> {
    match value {
        "char" | "int8" => Ok(PlyScalarType::Char),
        "uchar" | "uint8" => Ok(PlyScalarType::UChar),
        "short" | "int16" => Ok(PlyScalarType::Short),
        "ushort" | "uint16" => Ok(PlyScalarType::UShort),
        "int" | "int32" => Ok(PlyScalarType::Int),
        "uint" | "uint32" => Ok(PlyScalarType::UInt),
        "float" | "float32" => Ok(PlyScalarType::Float),
        "double" | "float64" => Ok(PlyScalarType::Double),
        _ => bail!("unknown scalar type: {value}"),
    }
}

fn read_scalar_as_f32(data: &[u8], offset: usize, ty: PlyScalarType) -> f32 {
    match ty {
        PlyScalarType::Char => i8::from_le_bytes([data[offset]]) as f32,
        PlyScalarType::UChar => data[offset] as f32,

        PlyScalarType::Short => i16::from_le_bytes([data[offset], data[offset + 1]]) as f32,

        PlyScalarType::UShort => u16::from_le_bytes([data[offset], data[offset + 1]]) as f32,

        PlyScalarType::Int => i32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as f32,

        PlyScalarType::UInt => u32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as f32,

        PlyScalarType::Float => f32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]),

        PlyScalarType::Double => f64::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]) as f32,
    }
}

/// Writes Gaussian parameters in the supported 3DGS PLY schema.
///
/// Exported SH DC must already be merged into each Gaussian when saving trained data.
pub fn save_gaussians_ply(path: impl AsRef<Path>, gaussians: &[Gaussian3d]) -> std::io::Result<()> {
    let file = File::create(path)?;

    let mut writer = BufWriter::new(file);

    write_gaussians_ply(&mut writer, gaussians)?;

    writer.flush()
}

pub fn write_gaussians_ply<W: Write>(
    writer: &mut W,
    gaussians: &[Gaussian3d],
) -> std::io::Result<()> {
    write_header(writer, gaussians.len())?;

    for gaussian in gaussians {
        write_gaussian(writer, gaussian)?;
    }

    Ok(())
}

fn write_header<W: Write>(writer: &mut W, gaussian_count: usize) -> std::io::Result<()> {
    writeln!(writer, "ply")?;

    writeln!(writer, "format binary_little_endian 1.0")?;

    writeln!(writer, "element vertex {gaussian_count}")?;

    for name in ["x", "y", "z"] {
        writeln!(writer, "property float {name}")?;
    }

    for name in ["nx", "ny", "nz"] {
        writeln!(writer, "property float {name}")?;
    }

    for index in 0..SH_DC_COUNT {
        writeln!(writer, "property float f_dc_{index}")?;
    }

    for index in 0..SH_REST_COUNT {
        writeln!(writer, "property float f_rest_{index}")?;
    }

    writeln!(writer, "property float opacity")?;

    for index in 0..3 {
        writeln!(writer, "property float scale_{index}")?;
    }

    for index in 0..4 {
        writeln!(writer, "property float rot_{index}")?;
    }

    writeln!(writer, "end_header")
}

fn write_gaussian<W: Write>(writer: &mut W, gaussian: &Gaussian3d) -> std::io::Result<()> {
    write_f32_slice(writer, &gaussian.position)?;

    // 3DGS PLY includes normal fields for compatibility, although Gaussians do not use them.

    write_f32_slice(writer, &[0.0, 0.0, 0.0])?;

    write_f32_slice(writer, &gaussian.sh[..SH_DC_COUNT])?;

    write_f32_slice(writer, &gaussian.sh[SH_DC_COUNT..])?;

    write_f32(writer, gaussian.opacity)?;

    write_f32_slice(writer, &gaussian.scale)?;

    write_f32_slice(writer, &gaussian.rotation)?;

    Ok(())
}

fn write_f32_slice<W: Write>(writer: &mut W, values: &[f32]) -> std::io::Result<()> {
    for value in values {
        write_f32(writer, *value)?;
    }

    Ok(())
}

fn write_f32<W: Write>(writer: &mut W, value: f32) -> std::io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::SH_COUNT;

    fn test_gaussian() -> Gaussian3d {
        let mut sh = [0.0; SH_COUNT];

        for (index, value) in sh.iter_mut().enumerate() {
            *value = index as f32 + 10.0;
        }

        Gaussian3d {
            position: [1.0, 2.0, 3.0],

            opacity: 4.0,

            scale: [5.0, 6.0, 7.0],

            _pad0: 0,

            rotation: [8.0, 9.0, 10.0, 11.0],

            sh,
        }
    }

    #[test]
    fn writes_standard_3dgs_binary_ply() -> std::io::Result<()> {
        let gaussian = test_gaussian();

        let mut bytes = Vec::new();

        write_gaussians_ply(&mut bytes, &[gaussian])?;

        let header_end_marker = b"end_header\n";

        let header_end = bytes
            .windows(header_end_marker.len())
            .position(|window| window == header_end_marker)
            .expect("PLY header has no end_header")
            + header_end_marker.len();

        let header = std::str::from_utf8(&bytes[..header_end]).unwrap();

        assert!(header.contains("format binary_little_endian 1.0"));

        assert!(header.contains("element vertex 1"));

        assert!(header.contains("property float f_dc_0"));

        assert!(header.contains("property float f_rest_44"));

        assert!(header.contains("property float opacity"));

        assert!(header.contains("property float rot_3"));

        let payload = &bytes[header_end..];

        assert_eq!(payload.len(), PLY_FLOATS_PER_GAUSSIAN * size_of::<f32>(),);

        let values = payload
            .chunks_exact(size_of::<f32>())
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();

        let mut expected = Vec::new();

        expected.extend_from_slice(&gaussian.position);

        expected.extend_from_slice(&[0.0, 0.0, 0.0]);

        expected.extend_from_slice(&gaussian.sh);

        expected.push(gaussian.opacity);

        expected.extend_from_slice(&gaussian.scale);

        expected.extend_from_slice(&gaussian.rotation);

        assert_eq!(values, expected,);

        Ok(())
    }
}
