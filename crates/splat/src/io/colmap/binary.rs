use std::io::{self, Read};

pub struct ColmapBinaryReader<R> {
    reader: R,
}

impl<R: Read> ColmapBinaryReader<R> {
    pub fn new(reader: R) -> Self {
        Self { reader }
    }

    pub fn read_u8(&mut self) -> io::Result<u8> {
        let mut bytes = [0_u8; 1];
        self.reader.read_exact(&mut bytes)?;

        Ok(bytes[0])
    }

    pub fn read_u32(&mut self) -> io::Result<u32> {
        let mut bytes = [0_u8; 4];
        self.reader.read_exact(&mut bytes)?;

        Ok(u32::from_le_bytes(bytes))
    }

    pub fn read_i32(&mut self) -> io::Result<i32> {
        let mut bytes = [0_u8; 4];
        self.reader.read_exact(&mut bytes)?;

        Ok(i32::from_le_bytes(bytes))
    }

    pub fn read_u64(&mut self) -> io::Result<u64> {
        let mut bytes = [0_u8; 8];
        self.reader.read_exact(&mut bytes)?;

        Ok(u64::from_le_bytes(bytes))
    }

    pub fn read_i64(&mut self) -> io::Result<i64> {
        let mut bytes = [0_u8; 8];
        self.reader.read_exact(&mut bytes)?;

        Ok(i64::from_le_bytes(bytes))
    }

    pub fn read_f64(&mut self) -> io::Result<f64> {
        let mut bytes = [0_u8; 8];
        self.reader.read_exact(&mut bytes)?;

        Ok(f64::from_le_bytes(bytes))
    }

    pub fn read_f64_array<const N: usize>(&mut self) -> io::Result<[f64; N]> {
        let mut values = [0.0; N];

        for value in &mut values {
            *value = self.read_f64()?;
        }

        Ok(values)
    }

    pub fn read_null_terminated_string(&mut self) -> io::Result<String> {
        let mut bytes = Vec::new();

        loop {
            let byte = self.read_u8()?;

            if byte == 0 {
                break;
            }

            bytes.push(byte);
        }

        String::from_utf8(bytes).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::Cursor;

    #[test]
    fn reads_little_endian_values() -> io::Result<()> {
        let mut bytes = Vec::new();

        bytes.extend_from_slice(&42_u32.to_le_bytes());

        bytes.extend_from_slice(&(-7_i32).to_le_bytes());

        bytes.extend_from_slice(&123_u64.to_le_bytes());

        bytes.extend_from_slice(&1.25_f64.to_le_bytes());

        let mut reader = ColmapBinaryReader::new(Cursor::new(bytes));

        assert_eq!(reader.read_u32()?, 42,);

        assert_eq!(reader.read_i32()?, -7,);

        assert_eq!(reader.read_u64()?, 123,);

        assert_eq!(reader.read_f64()?, 1.25,);

        Ok(())
    }

    #[test]
    fn reads_null_terminated_string() -> io::Result<()> {
        let bytes = b"image0001.jpg\0tail";

        let mut reader = ColmapBinaryReader::new(Cursor::new(bytes));

        assert_eq!(reader.read_null_terminated_string()?, "image0001.jpg",);

        Ok(())
    }

    #[test]
    fn rejects_non_utf8_string() {
        let bytes = [0xff, 0x00];

        let mut reader = ColmapBinaryReader::new(Cursor::new(bytes));

        assert!(reader.read_null_terminated_string().is_err());
    }
}
