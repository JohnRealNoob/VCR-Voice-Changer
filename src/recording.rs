use std::{
    fs::{self, File},
    io::{self, BufWriter, Seek, SeekFrom, Write},
    path::Path,
};

use anyhow::{Result, ensure};

pub struct Recorder {
    input: Wave,
    output: Wave,
    rates: (u32, u32),
}

impl Recorder {
    pub fn new(rates: (u32, u32)) -> Result<Self> {
        fs::create_dir_all("tmp")?;
        Ok(Self {
            input: Wave::new(Path::new("tmp/in.wav"), rates.0)?,
            output: Wave::new(Path::new("tmp/out.wav"), rates.1)?,
            rates,
        })
    }

    pub fn write(&mut self, rates: (u32, u32), input: &[f32], output: &[f32]) -> Result<()> {
        self.input.append_at_rate(input, rates.0, self.rates.0)?;
        self.output.append_at_rate(output, rates.1, self.rates.1)?;
        Ok(())
    }
}

struct Wave {
    file: BufWriter<File>,
    bytes: u32,
}

impl Wave {
    fn new(path: &Path, sample_rate: u32) -> Result<Self> {
        ensure!(
            !crate::slots::is_redirect(path)?,
            "Invalid recording destination"
        );
        let mut file = BufWriter::new(File::create(path)?);
        file.write_all(b"RIFF")?;
        file.write_all(&36_u32.to_le_bytes())?;
        file.write_all(b"WAVEfmt ")?;
        file.write_all(&16_u32.to_le_bytes())?;
        file.write_all(&1_u16.to_le_bytes())?; // PCM
        file.write_all(&1_u16.to_le_bytes())?; // mono
        file.write_all(&sample_rate.to_le_bytes())?;
        file.write_all(&(sample_rate * 2).to_le_bytes())?;
        file.write_all(&2_u16.to_le_bytes())?;
        file.write_all(&16_u16.to_le_bytes())?;
        file.write_all(b"data")?;
        file.write_all(&0_u32.to_le_bytes())?;
        Ok(Self { file, bytes: 0 })
    }

    fn append(&mut self, samples: &[f32]) -> Result<()> {
        let output: Vec<u8> = samples
            .iter()
            .flat_map(|sample| ((sample.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
            .collect();
        let bytes = self
            .bytes
            .checked_add(u32::try_from(output.len())?)
            .filter(|&size| size <= u32::MAX - 36);
        let Some(bytes) = bytes else {
            anyhow::bail!("Recording exceeded the WAV size limit")
        };
        self.file.write_all(&output)?;
        self.bytes = bytes;
        self.finish_header()?;
        self.file.seek(SeekFrom::End(0))?;
        Ok(())
    }

    fn append_at_rate(&mut self, samples: &[f32], source: u32, target: u32) -> Result<()> {
        if source == target {
            self.append(samples)
        } else {
            self.append(&crate::dsp::resample(samples, source, target))
        }
    }

    fn finish_header(&mut self) -> io::Result<()> {
        self.file.seek(SeekFrom::Start(4))?;
        self.file.write_all(&(36 + self.bytes).to_le_bytes())?;
        self.file.seek(SeekFrom::Start(40))?;
        self.file.write_all(&self.bytes.to_le_bytes())?;
        self.file.flush()
    }
}

impl Drop for Wave {
    fn drop(&mut self) {
        let _ = self.finish_header();
    }
}
