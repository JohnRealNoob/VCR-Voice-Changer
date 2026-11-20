use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};

const FILE_LIMIT: u64 = 1 << 30;
const NEIGHBORS: usize = 8;
type Distance = fn(&[f32], &[f32]) -> f32;

pub struct Index {
    dimensions: usize,
    centroids: Vec<f32>,
    lists: Vec<Vec<f32>>,
    probes: usize,
    distance: Distance,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Metric {
    L2,
    InnerProduct,
}

impl Index {
    pub fn open(path: &Path, dimensions: usize) -> Result<Self> {
        Self::parse(&read_index(path)?, dimensions, path)
            .with_context(|| format!("Reading {}", path.display()))
    }

    pub fn sidecar(path: &Path) -> Result<Option<(String, u64)>> {
        let mut file = File::open(path)?;
        let mut header = [0; 8];
        file.read_exact(&mut header)?;
        let format = &header[..4];
        if !matches!(format, b"IwFl" | b"IwPQ" | b"IwSq") {
            return Ok(None);
        }
        let dimensions = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
        ensure!(
            (1..=768).contains(&dimensions),
            "Invalid RVC FAISS dimensions"
        );
        let bytes = read_index(path)?;
        let mut reader = Reader(&bytes[4..]);
        let (_, metric) = reader.header(dimensions)?;
        match reader.ivf(format, dimensions, metric, false)?.storage {
            Lists::Inline { .. } => Ok(None),
            Lists::Sidecar { file, length, .. } => Ok(Some((
                crate::api::filename(file)?.to_owned(),
                length as u64,
            ))),
        }
    }

    fn parse(bytes: &[u8], dimensions: usize, path: &Path) -> Result<Self> {
        let mut reader = Reader(bytes);
        let format = reader.take(4)?;
        let (count, metric) = reader.header(dimensions)?;
        ensure!(count > 0, "FAISS index is empty. Select the added index.");
        ensure!(
            dimensions > 0 && count <= (FILE_LIMIT as usize / 4) / dimensions,
            "Reconstructed FAISS vectors exceed 1 GiB"
        );
        let index = match format {
            b"IxF2" | b"IxFI" | b"IxFl" => {
                ensure!(
                    format == b"IxFl" || (format == b"IxF2") == (metric == Metric::L2),
                    "FAISS flat index metric does not match its type"
                );
                let values = reader.flat_vectors(count, dimensions)?;
                Self {
                    dimensions,
                    centroids: Vec::new(),
                    lists: vec![values],
                    probes: 1,
                    distance: metric.distance_function(),
                }
            }
            b"IxPq" | b"IxSQ" => {
                let codec = if format == b"IxPq" {
                    reader.product_quantizer(dimensions)?
                } else {
                    reader.scalar_quantizer(dimensions)?
                };
                let stride = codec.stride(dimensions);
                let length = count
                    .checked_mul(stride)
                    .context("FAISS codes are too large")?;
                ensure!(reader.size()? == length, "Invalid FAISS code count");
                let values = codec.decode(reader.take(length)?, dimensions, &[])?;
                if format == b"IxPq" {
                    ensure!(
                        reader.u32()? == 0 && !reader.flag()?,
                        "Unsupported FAISS product quantizer search mode"
                    );
                    reader.u32()?; // Polysemous threshold is unused in standard PQ search.
                }
                Self {
                    dimensions,
                    centroids: Vec::new(),
                    lists: vec![values],
                    probes: 1,
                    distance: metric.distance_function(),
                }
            }
            b"IwFl" | b"IwPQ" | b"IwSq" => {
                let Ivf {
                    centroids,
                    probes,
                    codec,
                    residual,
                    storage,
                } = reader.ivf(format, dimensions, metric, true)?;
                let centers = if residual { centroids.as_slice() } else { &[] };
                let vectors = storage.decode(path, count, dimensions, &codec, centers)?;
                Self {
                    dimensions,
                    centroids,
                    lists: vectors,
                    probes,
                    distance: metric.distance_function(),
                }
            }
            _ => {
                bail!("Unsupported FAISS index type. Use Flat, IVF-Flat, PQ, IVF-PQ, SQ or IVF-SQ.")
            }
        };
        ensure!(reader.0.is_empty(), "Unexpected trailing FAISS index data");
        Ok(index)
    }

    pub fn blend(&self, query: &[f32], target: &mut [f32], ratio: f32) {
        let mut closest_lists = Vec::with_capacity(self.probes);
        if self.centroids.is_empty() {
            closest_lists.push((0.0, 0));
        } else {
            for (number, center) in self.centroids.chunks_exact(self.dimensions).enumerate() {
                retain_nearest(
                    &mut closest_lists,
                    (self.distance)(query, center),
                    number,
                    self.probes,
                );
            }
        }
        let mut closest = Vec::with_capacity(NEIGHBORS);
        for (_, list) in closest_lists {
            for vector in self.lists[list].chunks_exact(self.dimensions) {
                retain_nearest(
                    &mut closest,
                    (self.distance)(query, vector),
                    vector,
                    NEIGHBORS,
                );
            }
        }
        let Some(minimum) = closest
            .iter()
            .map(|(value, _)| value.abs())
            .reduce(f32::min)
        else {
            return;
        };
        let mut weights = [0.0; NEIGHBORS];
        for (weight, &(distance, _)) in weights.iter_mut().zip(&closest) {
            *weight = if minimum == 0.0 {
                if distance == 0.0 { 1.0 } else { 0.0 }
            } else {
                (minimum / distance).powi(2)
            };
        }
        let total: f32 = weights.iter().sum();
        target.iter_mut().for_each(|value| *value *= 1.0 - ratio);
        for ((_, vector), weight) in closest.into_iter().zip(weights) {
            let weight = weight * ratio / total;
            for (output, example) in target.iter_mut().zip(vector) {
                *output += example * weight;
            }
        }
    }
}

fn read_index(path: &Path) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    ensure!(
        file.metadata()?.len() <= FILE_LIMIT,
        "FAISS index exceeds 1 GiB"
    );
    let mut bytes = Vec::new();
    file.take(FILE_LIMIT + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= FILE_LIMIT,
        "FAISS index exceeds 1 GiB"
    );
    Ok(bytes)
}

enum Codec {
    Flat,
    Product {
        groups: usize,
        bits: usize,
        centroids: Vec<f32>,
    },
    Scalar {
        bits: usize,
        mode: ScalarMode,
    },
}

enum ScalarMode {
    Trained { range: Vec<f32> },
    F16,
    Bf16,
    Unsigned,
    Signed,
}

impl Codec {
    fn stride(&self, dimensions: usize) -> usize {
        match self {
            Self::Flat => dimensions * 4,
            Self::Product { groups, bits, .. } => (groups * bits).div_ceil(8),
            Self::Scalar { bits, .. } => (dimensions * bits).div_ceil(8),
        }
    }

    fn decode(&self, codes: &[u8], dimensions: usize, center: &[f32]) -> Result<Vec<f32>> {
        let stride = self.stride(dimensions);
        ensure!(
            codes.len().is_multiple_of(stride),
            "Corrupt FAISS code list"
        );
        let mut vectors = Vec::new();
        vectors.try_reserve_exact(codes.len() / stride * dimensions)?;
        for code in codes.chunks_exact(stride) {
            match self {
                Self::Flat => vectors.extend(
                    code.chunks_exact(4)
                        .map(|component| f32::from_le_bytes(component.try_into().unwrap())),
                ),
                Self::Product {
                    groups,
                    bits,
                    centroids,
                } => {
                    let width = dimensions / groups;
                    for group in 0..*groups {
                        let entry = packed(code, group, *bits);
                        let start = ((group << bits) + entry) * width;
                        vectors.extend_from_slice(&centroids[start..start + width]);
                    }
                }
                Self::Scalar { bits, mode } => {
                    for component in 0..dimensions {
                        let value = packed(code, component, *bits);
                        vectors.push(match mode {
                            ScalarMode::Trained { range } => {
                                let width = range.len() / 2;
                                let i = if width == 1 { 0 } else { component };
                                let fraction = (value as f32 + 0.5) / ((1 << bits) - 1) as f32;
                                range[i] + fraction * range[width + i]
                            }
                            ScalarMode::F16 => half::f16::from_bits(value as u16).to_f32(),
                            ScalarMode::Bf16 => half::bf16::from_bits(value as u16).to_f32(),
                            ScalarMode::Unsigned => value as f32,
                            ScalarMode::Signed => value as f32 - 128.0,
                        });
                    }
                }
            }
            let start = vectors.len() - dimensions;
            for (value, center) in vectors[start..].iter_mut().zip(center) {
                *value += center;
            }
        }
        Ok(vectors)
    }
}

fn packed(code: &[u8], component: usize, bits: usize) -> usize {
    let start = component * bits;
    let shift = start % 8;
    let bytes = (shift + bits).div_ceil(8);
    code[start / 8..][..bytes]
        .iter()
        .rev()
        .fold(0_usize, |word, byte| (word << 8) | usize::from(*byte))
        >> shift
        & ((1 << bits) - 1)
}

struct Ivf<'a> {
    centroids: Vec<f32>,
    probes: usize,
    codec: Codec,
    residual: bool,
    storage: Lists<'a>,
}

enum Lists<'a> {
    Inline {
        sizes: Vec<usize>,
        reader: &'a [u8],
    },
    Sidecar {
        file: &'a str,
        length: usize,
        lists: Vec<DiskList>,
    },
}

struct DiskList {
    size: usize,
    capacity: usize,
    offset: usize,
}

impl Lists<'_> {
    fn decode(
        self,
        path: &Path,
        count: usize,
        dimensions: usize,
        codec: &Codec,
        centers: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let stride = codec.stride(dimensions);
        let center = |list: usize| {
            if centers.is_empty() {
                centers
            } else {
                &centers[list * dimensions..][..dimensions]
            }
        };
        match self {
            Self::Inline { sizes, reader } => {
                check_count(count, sizes.iter().copied())?;
                let mut reader = Reader(reader);
                let vectors = sizes
                    .into_iter()
                    .enumerate()
                    .map(|(i, size)| {
                        let codes = reader.take(size * stride)?;
                        reader.take(size * 8)?; // FAISS IDs follow the codes in each list.
                        codec.decode(codes, dimensions, center(i))
                    })
                    .collect::<Result<Vec<_>>>()?;
                ensure!(reader.0.is_empty(), "Unexpected trailing FAISS index data");
                Ok(vectors)
            }
            Self::Sidecar {
                file,
                length,
                lists,
            } => {
                check_count(count, lists.iter().map(|list| list.size))?;
                let sidecar = sidecar_path(path, file)?;
                let mut file = File::open(&sidecar)
                    .with_context(|| format!("Opening FAISS sidecar {}", sidecar.display()))?;
                let meta = file.metadata()?;
                ensure!(
                    meta.is_file() && meta.len() == length as u64,
                    "Incorrect FAISS sidecar length"
                );
                let mut codes = Vec::new();
                lists
                    .into_iter()
                    .enumerate()
                    .map(|(i, list)| {
                        if list.size == 0 {
                            return Ok(Vec::new());
                        }
                        let reserved = list
                            .capacity
                            .checked_mul(stride + 8)
                            .context("FAISS sidecar list is too large")?;
                        ensure!(
                            list.size <= list.capacity
                                && list.offset <= length
                                && reserved <= length - list.offset,
                            "Invalid FAISS sidecar list offset or capacity"
                        );
                        file.seek(SeekFrom::Start(list.offset as u64))?;
                        codes.resize(list.size * stride, 0);
                        file.read_exact(&mut codes)?;
                        codec.decode(&codes, dimensions, center(i))
                    })
                    .collect()
            }
        }
    }
}

fn check_count(expected: usize, sizes: impl Iterator<Item = usize>) -> Result<()> {
    let mut remaining = expected;
    for size in sizes {
        remaining = remaining
            .checked_sub(size)
            .context("FAISS lists exceed declared vector count")?;
    }
    ensure!(
        remaining == 0,
        "FAISS vector count does not match list sizes"
    );
    Ok(())
}

fn sidecar_path(index: &Path, stored: &str) -> Result<PathBuf> {
    // FAISS stores the original absolute path. Use its basename so the pair is portable.
    let path = index.with_file_name(crate::api::filename(stored)?);
    ensure!(
        path != index && !crate::slots::is_redirect(&path)?,
        "Invalid FAISS sidecar file"
    );
    Ok(path)
}

impl Metric {
    fn distance_function(self) -> Distance {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx") {
            return match self {
                Self::L2 => |a, b| {
                    // This function is returned only after checking AVX support.
                    unsafe { avx_distance::<true>(a, b) }
                },
                Self::InnerProduct => |a, b| {
                    // This function is returned only after checking AVX support.
                    unsafe { avx_distance::<false>(a, b) }
                },
            };
        }
        match self {
            Self::L2 => |a, b| Self::L2.distance(a, b),
            Self::InnerProduct => |a, b| Self::InnerProduct.distance(a, b),
        }
    }

    fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Self::L2 => a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum(),
            Self::InnerProduct => -a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>(),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn avx_distance<const L2: bool>(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };

    debug_assert_eq!(a.len(), b.len());
    let (a, a_tail) = a.as_chunks::<8>();
    let (b, b_tail) = b.as_chunks::<8>();
    let mut sum = _mm256_setzero_ps();
    for (left, right) in a.iter().zip(b) {
        // Both arrays hold exactly eight elements. Unaligned loads accept any array alignment.
        let (left, right) = unsafe {
            (
                _mm256_loadu_ps(left.as_ptr()),
                _mm256_loadu_ps(right.as_ptr()),
            )
        };
        let product = if L2 {
            let delta = _mm256_sub_ps(left, right);
            _mm256_mul_ps(delta, delta)
        } else {
            _mm256_mul_ps(left, right)
        };
        sum = _mm256_add_ps(sum, product);
    }
    let mut lanes = [0.0; 8];
    // The destination has exactly eight writable elements.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
    let sum = lanes.into_iter().sum::<f32>();
    if L2 {
        sum + Metric::L2.distance(a_tail, b_tail)
    } else {
        -sum + Metric::InnerProduct.distance(a_tail, b_tail)
    }
}

fn retain_nearest<T>(results: &mut Vec<(f32, T)>, distance: f32, entry: T, limit: usize) {
    if !distance.is_finite() {
        return;
    }
    let index = results.partition_point(|(other, _)| *other <= distance);
    if index < limit {
        if results.len() == limit {
            results.pop();
        }
        results.insert(index, (distance, entry));
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let (value, remaining) = self
            .0
            .split_at_checked(length)
            .context("Truncated FAISS index")?;
        self.0 = remaining;
        Ok(value)
    }

    fn size(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            .context("FAISS size is too large")
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn flag(&mut self) -> Result<bool> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => bail!("Invalid FAISS boolean"),
        }
    }

    fn product_quantizer(&mut self, dimensions: usize) -> Result<Codec> {
        ensure!(self.size()? == dimensions, "Invalid PQ dimensions");
        let groups = self.size()?;
        let bits = self.size()?;
        ensure!(
            groups > 0 && dimensions.is_multiple_of(groups) && (1..=16).contains(&bits),
            "Invalid FAISS product quantizer parameters"
        );
        Ok(Codec::Product {
            groups,
            bits,
            centroids: self.flat_vectors(1 << bits, dimensions)?,
        })
    }

    fn scalar_quantizer(&mut self, dimensions: usize) -> Result<Codec> {
        let kind = self.u32()?;
        self.take(8)?; // Training range statistic and its argument.
        ensure!(self.size()? == dimensions, "Invalid SQ dimensions");
        let stride = self.size()?;
        let (bits, range_len) = match kind {
            0 => (8, dimensions * 2),
            1 => (4, dimensions * 2),
            2 => (8, 2),
            3 => (4, 2),
            4 | 7 => (16, 0),
            5 | 8 => (8, 0),
            6 => (6, dimensions * 2),
            _ => bail!("Unsupported FAISS scalar quantizer type"),
        };
        ensure!(
            stride == (dimensions * bits).div_ceil(8),
            "Invalid SQ code size"
        );
        let range = self.flat_vectors(1, range_len)?;
        let mode = match kind {
            4 => ScalarMode::F16,
            5 => ScalarMode::Unsigned,
            7 => ScalarMode::Bf16,
            8 => ScalarMode::Signed,
            _ => ScalarMode::Trained { range },
        };
        Ok(Codec::Scalar { bits, mode })
    }

    fn ivf(
        &mut self,
        format: &[u8],
        dimensions: usize,
        metric: Metric,
        decode_centroids: bool,
    ) -> Result<Ivf<'a>> {
        let lists = self.size()?;
        let probes = self.size()?;
        ensure!(
            lists > 0 && probes > 0 && probes <= lists,
            "Invalid FAISS list or probe count"
        );
        ensure!(
            matches!(self.take(4)?, b"IxF2" | b"IxFI" | b"IxFl"),
            "Unsupported FAISS IVF quantizer"
        );
        ensure!(
            self.header(dimensions)? == (lists, metric),
            "Invalid FAISS centroid count"
        );
        let centroids = if decode_centroids {
            self.flat_vectors(lists, dimensions)?
        } else {
            ensure!(
                self.size()?
                    == lists
                        .checked_mul(dimensions)
                        .context("Invalid centroid size")?,
                "Invalid FAISS centroid count"
            );
            self.take(
                lists
                    .checked_mul(dimensions * 4)
                    .context("Invalid centroid size")?,
            )?;
            Vec::new()
        };
        let direct_map = self.take(1)?[0];
        ensure!(direct_map <= 2, "Invalid FAISS direct map");
        self.skip_vector(8)?;
        if direct_map == 2 {
            self.skip_vector(16)?;
        }
        let (codec, residual) = match format {
            b"IwPQ" => {
                let residual = self.flag()?;
                let stride = self.size()?;
                let codec = self.product_quantizer(dimensions)?;
                ensure!(
                    codec.stride(dimensions) == stride,
                    "Invalid IVF-PQ code size"
                );
                (codec, residual)
            }
            b"IwSq" => {
                let codec = self.scalar_quantizer(dimensions)?;
                ensure!(
                    codec.stride(dimensions) == self.size()?,
                    "Invalid IVF-SQ code size"
                );
                (codec, self.flag()?)
            }
            _ => (Codec::Flat, false),
        };
        let stride = codec.stride(dimensions);
        let storage = self.inverted_lists(lists, stride)?;
        Ok(Ivf {
            centroids,
            probes,
            codec,
            residual,
            storage,
        })
    }

    fn inverted_lists(&mut self, lists: usize, stride: usize) -> Result<Lists<'a>> {
        let format = self.take(4)?;
        ensure!(
            self.size()? == lists && self.size()? == stride,
            "Invalid FAISS list header"
        );
        match format {
            b"ilar" => {
                let layout = self.take(4)?;
                let size_count = self.size()?;
                let mut sizes = vec![0; lists];
                match layout {
                    b"full" => {
                        ensure!(size_count == lists, "Invalid FAISS list sizes");
                        for size in &mut sizes {
                            *size = self.size()?;
                        }
                    }
                    b"sprs" => {
                        ensure!(
                            size_count.is_multiple_of(2) && size_count / 2 <= lists,
                            "Invalid sparse FAISS list sizes"
                        );
                        for _ in 0..size_count / 2 {
                            let list = self.size()?;
                            let size = self.size()?;
                            ensure!(
                                list < lists && sizes[list] == 0 && size > 0,
                                "Invalid sparse FAISS list"
                            );
                            sizes[list] = size;
                        }
                    }
                    _ => bail!("Unsupported FAISS list lengths format"),
                }
                Ok(Lists::Inline {
                    sizes,
                    reader: std::mem::take(&mut self.0),
                })
            }
            b"ilod" => {
                ensure!(self.size()? == lists, "Invalid FAISS sidecar list count");
                let lists = (0..lists)
                    .map(|_| {
                        Ok(DiskList {
                            size: self.size()?,
                            capacity: self.size()?,
                            offset: self.size()?,
                        })
                    })
                    .collect::<Result<_>>()?;
                self.skip_vector(16)?; // Free slots are irrelevant to read-only use.
                let name_len = self.size()?;
                let file = std::str::from_utf8(self.take(name_len)?)?;
                let length = self.size()?;
                Ok(Lists::Sidecar {
                    file,
                    length,
                    lists,
                })
            }
            _ => bail!("Unsupported FAISS inverted list format"),
        }
    }

    fn header(&mut self, dimensions: usize) -> Result<(usize, Metric)> {
        let width = u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize;
        ensure!(
            width == dimensions,
            "FAISS index width {width} does not match the voice model ({dimensions})"
        );
        let count = self.size()?;
        self.take(16)?;
        ensure!(self.take(1)?[0] == 1, "FAISS index is untrained");
        let metric = match self.take(4)? {
            [0, 0, 0, 0] => Metric::InnerProduct,
            [1, 0, 0, 0] => Metric::L2,
            _ => bail!("FAISS index must use L2 or inner product"),
        };
        Ok((count, metric))
    }

    fn skip_vector(&mut self, stride: usize) -> Result<()> {
        let count = self
            .size()?
            .checked_mul(stride)
            .context("FAISS vector is too large")?;
        self.take(count)?;
        Ok(())
    }

    fn flat_vectors(&mut self, count: usize, dimensions: usize) -> Result<Vec<f32>> {
        let entries = count
            .checked_mul(dimensions)
            .context("FAISS vector count is too large")?;
        ensure!(
            self.size()? == entries,
            "FAISS flat vector count does not match its header"
        );
        self.floats(entries)
    }

    fn floats(&mut self, count: usize) -> Result<Vec<f32>> {
        let size = count.checked_mul(4).context("FAISS vector is too large")?;
        let values = self
            .take(size)?
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatched_distances_match_scalar_for_rvc_widths_and_remainders() {
        for width in [7, 11, 256, 768] {
            let a: Vec<_> = (0..width).map(|i| (i as f32 * 0.31).sin()).collect();
            let b: Vec<_> = (0..width)
                .map(|i| 0.4 * a[i] + (i as f32 * 0.51).cos())
                .collect();
            for metric in [Metric::L2, Metric::InnerProduct] {
                let expected = metric.distance(&a, &b);
                let actual = metric.distance_function()(&a, &b);
                assert!((actual - expected).abs() < 1e-5 * expected.abs().max(1.0));
            }
        }
    }

    #[test]
    fn decodes_pq_groups_across_byte_boundaries_with_residual() -> Result<()> {
        let codec = Codec::Product {
            groups: 3,
            bits: 5,
            centroids: (0..192).map(|value| value as f32).collect(),
        };
        let values = codec.decode(&[0xf1, 0x2a], 6, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0])?;
        assert_eq!(values, [34.0, 36.0, 112.0, 114.0, 152.0, 154.0]);
        Ok(())
    }

    #[test]
    fn sidecar_uses_index_directory_and_checks_list_bounds() -> Result<()> {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir(&dir)?;
        let result = (|| {
            let index = dir.join("example.index");
            let sidecar = dir.join("example.ivfdata");
            let mut bytes = vec![0; 7];
            bytes.extend([1.25_f32, -3.0].into_iter().flat_map(f32::to_le_bytes));
            bytes.resize(39, 0);
            std::fs::write(sidecar, &bytes)?;

            let storage = |capacity| Lists::Sidecar {
                file: r"Z:\\original\\example.ivfdata",
                length: bytes.len(),
                lists: vec![DiskList {
                    size: 1,
                    capacity,
                    offset: 7,
                }],
            };
            let parsed = storage(2).decode(&index, 1, 2, &Codec::Flat, &[])?;
            assert_eq!(parsed, [vec![1.25, -3.0]]);
            assert!(storage(3).decode(&index, 1, 2, &Codec::Flat, &[]).is_err());
            Ok(())
        })();
        std::fs::remove_file(dir.join("example.ivfdata")).ok();
        std::fs::remove_dir(dir).ok();
        result
    }
}
