//! Explicit metadata for tightly packed or row-padded 8-bit image buffers.
//!
//! Document tiles remain their existing premultiplied `u32` storage. This type is the boundary
//! representation used when image codecs hand interleaved bytes to the application, so callers
//! cannot silently confuse stride, channel order, alpha representation or colour-space intent.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelLayout {
    Gray8,
    GrayAlpha8,
    Rgb8,
    Rgba8,
}

impl PixelLayout {
    pub const fn channels(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::GrayAlpha8 => 2,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// The layout has no alpha channel, or all pixels are known opaque.
    Opaque,
    /// Colour channels are independent of alpha.
    Straight,
    /// Colour channels have already been multiplied by alpha.
    Premultiplied,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSpace {
    /// The codec/API did not provide a reliable colour-space guarantee.
    Unspecified,
    /// Standard sRGB transfer function and primaries.
    Srgb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageType {
    U8,
}

/// Owned 8-bit pixel data with an explicit row stride and interpretation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PixelBuffer {
    width: u32,
    height: u32,
    stride: usize,
    layout: PixelLayout,
    alpha: AlphaMode,
    color_space: ColorSpace,
    storage: StorageType,
    data: Vec<u8>,
}

impl PixelBuffer {
    /// Construct a buffer after validating row layout, alpha semantics and total allocation size.
    pub fn from_u8(
        width: u32,
        height: u32,
        stride: usize,
        layout: PixelLayout,
        alpha: AlphaMode,
        color_space: ColorSpace,
        data: Vec<u8>,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("pixel buffer dimensions must be non-zero".into());
        }
        let active_row = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(layout.channels()))
            .ok_or_else(|| "pixel buffer row size overflows address space".to_string())?;
        if stride < active_row {
            return Err(format!("pixel buffer stride {stride} is smaller than row size {active_row}"));
        }
        let expected = stride
            .checked_mul(height as usize)
            .ok_or_else(|| "pixel buffer allocation size overflows address space".to_string())?;
        if data.len() != expected {
            return Err(format!("pixel buffer has {} bytes; expected {expected}", data.len()));
        }
        let has_alpha = matches!(layout, PixelLayout::GrayAlpha8 | PixelLayout::Rgba8);
        if has_alpha == (alpha == AlphaMode::Opaque) {
            return Err("pixel buffer alpha mode does not match its channel layout".into());
        }
        Ok(Self { width, height, stride, layout, alpha, color_space, storage: StorageType::U8, data })
    }

    pub const fn width(&self) -> u32 { self.width }
    pub const fn height(&self) -> u32 { self.height }
    pub const fn stride(&self) -> usize { self.stride }
    pub const fn layout(&self) -> PixelLayout { self.layout }
    pub const fn alpha_mode(&self) -> AlphaMode { self.alpha }
    pub const fn color_space(&self) -> ColorSpace { self.color_space }
    pub const fn storage_type(&self) -> StorageType { self.storage }
    pub fn data(&self) -> &[u8] { &self.data }
    pub fn data_mut(&mut self) -> &mut [u8] { &mut self.data }

    /// Full row including padding bytes.
    pub fn row(&self, y: u32) -> Option<&[u8]> {
        if y >= self.height { return None; }
        let start = y as usize * self.stride;
        Some(&self.data[start..start + self.stride])
    }

    /// Active pixel bytes of a row, excluding any trailing stride padding.
    pub fn pixel_row(&self, y: u32) -> Option<&[u8]> {
        let row = self.row(y)?;
        Some(&row[..self.width as usize * self.layout.channels()])
    }

    /// Checked number of bytes needed for the same dimensions/layout at `stride`.
    pub fn required_bytes(height: u32, stride: usize) -> Option<usize> {
        stride.checked_mul(usize::try_from(height).ok()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_padded_rows_and_exposes_active_pixels_separately() {
        let buffer = PixelBuffer::from_u8(
            2, 2, 12, PixelLayout::Rgba8, AlphaMode::Straight, ColorSpace::Srgb,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 93,
                 9, 10, 11, 12, 13, 14, 15, 16, 80, 81, 82, 83],
        ).unwrap();
        assert_eq!(buffer.stride(), 12);
        assert_eq!(buffer.pixel_row(1).unwrap(), &[9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(buffer.row(1).unwrap().len(), 12);
        assert_eq!(buffer.storage_type(), StorageType::U8);
    }

    #[test]
    fn rejects_invalid_stride_length_and_alpha_metadata() {
        assert!(PixelBuffer::from_u8(2, 1, 7, PixelLayout::Rgba8, AlphaMode::Straight, ColorSpace::Unspecified, vec![0; 7]).is_err());
        assert!(PixelBuffer::from_u8(2, 2, 8, PixelLayout::Rgba8, AlphaMode::Straight, ColorSpace::Unspecified, vec![0; 15]).is_err());
        assert!(PixelBuffer::from_u8(2, 1, 8, PixelLayout::Rgba8, AlphaMode::Opaque, ColorSpace::Unspecified, vec![0; 8]).is_err());
        assert!(PixelBuffer::from_u8(2, 1, 6, PixelLayout::Rgb8, AlphaMode::Straight, ColorSpace::Unspecified, vec![0; 6]).is_err());
    }

    #[test]
    fn size_arithmetic_is_checked() {
        assert_eq!(PixelBuffer::required_bytes(3, 12), Some(36));
        assert_eq!(PixelBuffer::required_bytes(u32::MAX, usize::MAX), None);
    }
}
