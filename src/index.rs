use std::{fs::File, io::Read, path::Path};

use anyhow::{Context, Result, bail, ensure};

const FILE_LIMIT: u64 = 1 << 30;
const NEIGHBORS: usize = 8;

pub struct Index {
    dimensions: usize,
    centroids: Vec<f32>,
    lists: Vec<Vec<f32>>,
    probes: usize,
    metric: Metric,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Metric {
    L2,
    InnerProduct,
}

impl Index {
    pub fn open(path: &Path, dimensions: usize) -> Result<Self> {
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
        Self::parse(&bytes, dimensions).with_context(|| format!("Reading {}", path.display()))
    }

    fn parse(bytes: &[u8], dimensions: usize) -> Result<Self> {
        let mut reader = Reader(bytes);
        let format = reader.take(4)?;
        let (count, metric) = reader.header(dimensions)?;
        ensure!(count > 0, "FAISS index is empty. Select the added index.");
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
                    metric,
                }
            }
            b"IwFl" => {
                let lists = reader.size()?;
                let probes = reader.size()?;
                ensure!(
                    lists > 0 && probes > 0 && probes <= lists,
                    "Invalid FAISS list or probe count"
                );
                ensure!(
                    matches!(reader.take(4)?, b"IxF2" | b"IxFI" | b"IxFl"),
                    "Unsupported FAISS IVF quantizer"
                );
                ensure!(
                    reader.header(dimensions)? == (lists, metric),
                    "Invalid FAISS centroid count"
                );
                let centroids = reader.flat_vectors(lists, dimensions)?;
                let direct_map = reader.take(1)?[0];
                ensure!(direct_map <= 2, "Invalid FAISS direct map");
                reader.skip_vector(8)?;
                if direct_map == 2 {
                    reader.skip_vector(16)?;
                }
                ensure!(
                    reader.take(4)? == b"ilar",
                    "Unsupported FAISS inverted list format"
                );
                ensure!(
                    reader.size()? == lists && reader.size()? == dimensions * 4,
                    "Invalid FAISS list header"
                );
                let format = reader.take(4)?;
                let size_count = reader.size()?;
                let mut sizes = Vec::with_capacity(lists);
                match format {
                    b"full" => {
                        ensure!(size_count == lists, "Invalid FAISS list sizes");
                        for _ in 0..lists {
                            sizes.push(reader.size()?);
                        }
                    }
                    b"sprs" => {
                        ensure!(
                            size_count.is_multiple_of(2) && size_count / 2 <= lists,
                            "Invalid sparse FAISS list sizes"
                        );
                        sizes.resize(lists, 0);
                        for _ in 0..size_count / 2 {
                            let list = reader.size()?;
                            let size = reader.size()?;
                            ensure!(
                                list < lists && sizes[list] == 0 && size > 0,
                                "Invalid sparse FAISS list"
                            );
                            sizes[list] = size;
                        }
                    }
                    _ => bail!("Unsupported FAISS list lengths format"),
                }
                let mut entries = 0_usize;
                let mut vectors = Vec::with_capacity(lists);
                for size in sizes {
                    ensure!(
                        size <= count - entries,
                        "FAISS lists exceed declared vector count"
                    );
                    entries += size;
                    vectors.push(
                        reader.floats(
                            size.checked_mul(dimensions)
                                .context("FAISS list is too large")?,
                        )?,
                    );
                    // The vectors are stored in the same order as their labels.
                    reader.take(size.checked_mul(8).context("FAISS list is too large")?)?;
                }
                ensure!(
                    entries == count,
                    "FAISS vector count does not match list sizes"
                );
                Self {
                    dimensions,
                    centroids,
                    lists: vectors,
                    probes,
                    metric,
                }
            }
            _ => bail!("Unsupported FAISS index type. Use a flat or IVF-Flat index."),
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
                    self.metric.distance(query, center),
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
                    self.metric.distance(query, vector),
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

impl Metric {
    fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Self::L2 => a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum(),
            Self::InnerProduct => -a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>(),
        }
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
