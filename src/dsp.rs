use std::f32::consts::PI;

pub fn rms(samples: &[f32]) -> f32 {
    let energy: f32 = samples.iter().map(|sample| sample * sample).sum();
    (energy / samples.len().max(1) as f32).sqrt()
}

pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }

    let ratio = f64::from(to) / f64::from(from);
    let cutoff = ratio.min(1.0) as f32 * 0.95;
    let size = (samples.len() as f64 * ratio).round() as usize;
    let radius = (8.0 / cutoff).ceil() as isize;
    (0..size)
        .map(|frame| {
            let position = frame as f64 / ratio;
            let center = position.floor() as isize;
            let mut value = 0.0;
            let mut total = 0.0;

            for index in center - radius + 1..=center + radius {
                let distance = (position - index as f64) as f32;
                if distance.abs() >= radius as f32 {
                    continue;
                }
                let angle = PI * distance * cutoff;
                let sinc = if angle.abs() < 1e-6 {
                    1.0
                } else {
                    angle.sin() / angle
                };
                let window = 0.5 + 0.5 * (PI * distance / radius as f32).cos();
                let weight = cutoff * sinc * window;
                let bounded_index = index.clamp(0, samples.len() as isize - 1) as usize;
                value += weight * samples[bounded_index];
                total += weight;
            }
            value / total
        })
        .collect()
}

pub struct Aligner {
    previous: Vec<f32>,
    fade: Vec<f32>,
    search: usize,
}

impl Aligner {
    pub fn new(overlap: usize, search: usize) -> Self {
        let fade = (0..overlap)
            .map(|index| {
                let angle = PI * 0.5 * index as f32 / overlap.saturating_sub(1).max(1) as f32;
                angle.sin().powi(2)
            })
            .collect();
        Self {
            previous: vec![0.0; overlap],
            fade,
            search,
        }
    }

    pub fn reset(&mut self) {
        self.previous.fill(0.0);
    }

    pub fn align(&mut self, audio: &mut [f32], block: usize) -> Option<Vec<f32>> {
        let overlap = self.previous.len();
        let max_offset = audio.len().checked_sub(block.checked_add(overlap)?)?;
        if overlap == 0 {
            return Some(audio[..block].to_vec());
        }
        let mut best_offset = 0;
        let mut best_score = f32::NEG_INFINITY;
        for offset in 0..=max_offset.min(self.search) {
            let window = &audio[offset..offset + overlap];
            let mut dot = 0.0;
            let mut energy = 1e-8;
            for (&next, &previous) in window.iter().zip(&self.previous) {
                dot += next * previous;
                energy += next * next;
            }
            let score = dot / energy.sqrt();
            if score > best_score {
                best_score = score;
                best_offset = offset;
            }
        }

        let aligned = &mut audio[best_offset..];
        for ((sample, previous), fade) in aligned.iter_mut().zip(&self.previous).zip(&self.fade) {
            *sample = *sample * fade + previous * (1.0 - fade);
        }
        self.previous
            .copy_from_slice(&aligned[block..block + overlap]);
        Some(aligned[..block].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_against_the_previous_unplayed_tail() {
        let mut aligner = Aligner::new(3, 2);
        let first = aligner
            .align(&mut [0., 1., 2., 2., 1., -1., 0., 0.], 3)
            .unwrap();
        assert!(
            first
                .iter()
                .zip([0., 0.5, 2.])
                .all(|(actual, expected)| (actual - expected).abs() < 1e-6)
        );
        assert_eq!(
            aligner.align(&mut [0., 2., 1., -1., 4., 5., 6.], 3),
            Some(vec![2., 1., -1.])
        );
    }

    #[test]
    fn resamples_constant_audio_without_changing_its_level() {
        let result = resample(&[0.25; 480], 48_000, 16_000);
        assert_eq!(result.len(), 160);
        assert!(result.iter().all(|sample| (sample - 0.25).abs() < 1e-6));
    }
}
