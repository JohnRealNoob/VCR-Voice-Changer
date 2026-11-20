use std::{f32::consts::TAU, sync::Arc};

use rustfft::{Fft, FftPlanner, num_complex::Complex32};

pub const HOP: usize = 160;
pub const BANDS: usize = 128;
const WINDOW: usize = 1024;
const HIGH_HZ: f32 = 8_000.0;

#[derive(Clone, Copy)]
pub enum Style {
    Rmvpe,
    Fcpe,
}

pub struct Spectrogram {
    style: Style,
    fft: Arc<dyn Fft<f32>>,
    hann: Vec<f32>,
    bands: Vec<(usize, Vec<f32>)>,
}

impl Spectrogram {
    pub fn new(style: Style) -> Self {
        type FrequencyScale = fn(f32) -> f32;
        let (minimum, to_mel, from_mel): (f32, FrequencyScale, FrequencyScale) = match style {
            Style::Rmvpe => (
                30.0,
                |hz| 2595.0 * (1.0 + hz / 700.0).log10(),
                |mel| 700.0 * (10_f32.powf(mel / 2595.0) - 1.0),
            ),
            Style::Fcpe => (0.0, slaney_mel, slaney_hz),
        };
        let low = to_mel(minimum);
        let high = to_mel(HIGH_HZ);
        let edges: Vec<_> = (0..BANDS + 2)
            .map(|index| from_mel(low + (high - low) * index as f32 / (BANDS + 1) as f32))
            .collect();
        let spacing = HIGH_HZ * 2.0 / WINDOW as f32;
        let bands = edges
            .windows(3)
            .map(|band| {
                let (left, peak, right) = (band[0], band[1], band[2]);
                let start = (left / spacing).ceil() as usize;
                let end = ((right / spacing).floor() as usize).min(WINDOW / 2);
                let weights = (start..=end)
                    .map(|bin| {
                        let hz = bin as f32 * spacing;
                        let triangle =
                            ((hz - left) / (peak - left)).min((right - hz) / (right - peak));
                        triangle.max(0.0) * 2.0 / (right - left)
                    })
                    .collect();
                (start, weights)
            })
            .collect();
        let hann = (0..WINDOW)
            .map(|index| 0.5 - 0.5 * (TAU * index as f32 / WINDOW as f32).cos())
            .collect();
        Self {
            style,
            fft: FftPlanner::new().plan_fft_forward(WINDOW),
            hann,
            bands,
        }
    }

    pub fn compute(&self, audio: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let (count, padding, center_offset, shape, band_major) = match self.style {
            Style::Rmvpe => {
                let count = audio.len() / HOP + 1;
                (count, 0, (WINDOW / 2) as isize, vec![1, BANDS, count], true)
            }
            Style::Fcpe => {
                let count = (audio.len() / HOP).max(1);
                (count, (WINDOW - HOP) / 2, 0, vec![1, count, BANDS], false)
            }
        };
        let mut padded = Vec::new();
        let audio = if padding > 0 {
            padded.extend(
                (-(padding as isize)..(audio.len() + padding) as isize)
                    .map(|index| reflect(audio, index)),
            );
            &padded
        } else {
            audio
        };
        let mut result = vec![0.0; count * BANDS];
        let mut window = vec![Complex32::default(); WINDOW];
        let mut scratch = vec![Complex32::default(); self.fft.get_inplace_scratch_len()];
        let mut magnitudes = [0.0; WINDOW / 2 + 1];
        for frame in 0..count {
            let start = (frame * HOP) as isize - center_offset;
            if start >= 0 && start as usize + WINDOW <= audio.len() {
                let frame = &audio[start as usize..][..WINDOW];
                for ((value, scale), sample) in window.iter_mut().zip(&self.hann).zip(frame) {
                    *value = Complex32::new(sample * scale, 0.0);
                }
            } else {
                for (index, (value, scale)) in window.iter_mut().zip(&self.hann).enumerate() {
                    *value = Complex32::new(reflect(audio, start + index as isize) * scale, 0.0);
                }
            }
            self.fft.process_with_scratch(&mut window, &mut scratch);
            for (magnitude, value) in magnitudes.iter_mut().zip(&window) {
                *magnitude = value.norm();
            }
            for (band, (start, weights)) in self.bands.iter().enumerate() {
                let energy: f32 = magnitudes[*start..][..weights.len()]
                    .iter()
                    .zip(weights)
                    .map(|(amplitude, weight)| amplitude * weight)
                    .sum();
                let target = if band_major {
                    band * count + frame
                } else {
                    frame * BANDS + band
                };
                result[target] = energy.max(1e-5).ln();
            }
        }
        (shape, result)
    }
}

fn reflect(audio: &[f32], index: isize) -> f32 {
    if audio.len() <= 1 {
        return audio.first().copied().unwrap_or_default();
    }
    let endpoint = audio.len() as isize - 1;
    let reflected = index.rem_euclid(2 * endpoint);
    audio[reflected.min(2 * endpoint - reflected) as usize]
}

fn slaney_mel(hertz: f32) -> f32 {
    if hertz < 1_000.0 {
        hertz * 0.015
    } else {
        15.0 + (hertz / 1_000.0).ln() * 27.0 / 6.4_f32.ln()
    }
}

fn slaney_hz(mel: f32) -> f32 {
    if mel < 15.0 {
        mel / 0.015
    } else {
        1_000.0 * ((mel - 15.0) * 6.4_f32.ln() / 27.0).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmvpe_and_fcpe_center_frames_on_expected_samples() {
        let mut rmvpe_audio = vec![0.0; 10 * HOP];
        rmvpe_audio[5 * HOP] = 1.0;
        let (shape, rmvpe) = Spectrogram::new(Style::Rmvpe).compute(&rmvpe_audio);
        assert_eq!(shape, [1, BANDS, 11]);
        let rmvpe_energy =
            |frame: usize| -> f32 { (0..BANDS).map(|band| rmvpe[band * 11 + frame]).sum() };
        let peak = rmvpe_energy(5);
        for other in [3, 4, 6, 7] {
            assert!(peak > rmvpe_energy(other));
        }

        let mut fcpe_audio = vec![0.0; 10 * HOP];
        fcpe_audio[5 * HOP + HOP / 2] = 1.0;
        let (shape, fcpe) = Spectrogram::new(Style::Fcpe).compute(&fcpe_audio);
        assert_eq!(shape, [1, 10, BANDS]);
        let fcpe_energy =
            |frame: usize| -> f32 { fcpe[frame * BANDS..(frame + 1) * BANDS].iter().sum() };
        let peak = fcpe_energy(5);
        for other in [2, 3, 4, 6, 7, 8] {
            assert!(peak > fcpe_energy(other));
        }
    }
}
