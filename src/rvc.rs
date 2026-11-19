use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use crate::{
    checkpoint::Checkpoint,
    onnx::{Attribute as Attr, Onnx},
};

struct Config {
    rate: i64,
    channels: i64,
    layer: i64,
    embedder: String,
    pitch: bool,
    model_type: String,
    latent: i64,
    hidden: i64,
    heads: i64,
    layers: i64,
    kernel: i64,
    speaker_channels: i64,
    residual: String,
    residual_kernels: Vec<i64>,
    residual_dilations: Vec<Vec<i64>>,
    upsample_rates: Vec<i64>,
    upsample_kernels: Vec<i64>,
}

impl Config {
    fn new(checkpoint: &Checkpoint) -> Result<Self> {
        let fields = &checkpoint.metadata;
        let config = fields
            .get("config")
            .and_then(Value::as_array)
            .context("Missing RVC config")?;
        ensure!(config.len() >= 18, "Incomplete RVC config");
        let web = config.len() != 18;
        let params = fields.get("params").and_then(Value::as_object);
        let get = |key, index| {
            if web && let Some(value) = params.and_then(|params| params.get(key)) {
                return value;
            }
            &config[index]
        };
        let integer = |name, index| {
            get(name, index)
                .as_i64()
                .with_context(|| format!("Invalid {name}"))
        };
        let list = |value: &Value| -> Result<Vec<i64>> {
            value
                .as_array()
                .context("Expected RVC config list")?
                .iter()
                .map(|item| item.as_i64().context("Invalid RVC config integer"))
                .collect()
        };
        let pitch = fields.get("f0").map_or_else(
            || checkpoint.weights.contains_key("enc_p.emb_pitch.weight"),
            |value| {
                value.as_bool() == Some(true)
                    || value.as_i64() == Some(1)
                    || matches!(value.as_str(), Some("True" | "1"))
            },
        );
        let v1 = fields
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or("v1")
            == "v1";
        let channels = if web {
            integer("encoder_dim", 17)?
        } else if v1 {
            256
        } else {
            768
        };
        let rate = config.last().context("Missing RVC sample rate")?;
        let rate = rate
            .as_i64()
            .or_else(|| match rate.as_str()? {
                "32k" => Some(32_000),
                "40k" => Some(40_000),
                "48k" => Some(48_000),
                number => number.parse().ok(),
            })
            .context("Invalid RVC sample rate")?;
        let layer = if web {
            fields
                .get("embedder_output_layer")
                .and_then(|v| v.as_i64().or_else(|| v.as_str()?.parse().ok()))
                .unwrap_or(9)
        } else if v1 {
            9
        } else {
            12
        };
        let embedder = if web {
            fields
                .get("embedder_name")
                .and_then(Value::as_str)
                .unwrap_or("hubert_base")
        } else {
            "hubert_base"
        };
        let model_type = if web {
            "pyTorchWebUI"
        } else if v1 {
            "pyTorchRVC"
        } else {
            "pyTorchRVCv2"
        };
        let config = Self {
            rate,
            channels,
            layer,
            pitch,
            embedder: embedder.strip_suffix("768").unwrap_or(embedder).into(),
            model_type: if pitch {
                model_type.into()
            } else {
                format!("{model_type}Nono")
            },
            latent: integer("inter_channels", 2)?,
            hidden: integer("hidden_channels", 3)?,
            heads: integer("n_heads", 5)?,
            layers: integer("n_layers", 6)?,
            kernel: integer("kernel_size", 7)?,
            speaker_channels: integer("gin_channels", 16)?,
            residual: get("resblock", 9)
                .as_str()
                .context("Invalid resblock")?
                .into(),
            residual_kernels: list(get("resblock_kernel_sizes", 10))?,
            residual_dilations: get("resblock_dilation_sizes", 11)
                .as_array()
                .context("Invalid residual dilations")?
                .iter()
                .map(list)
                .collect::<Result<_>>()?,
            upsample_rates: list(get("upsample_rates", 12))?,
            upsample_kernels: list(get("upsample_kernel_sizes", 14))?,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            (16_000..=96_000).contains(&self.rate),
            "Unsupported RVC sample rate"
        );
        ensure!(
            matches!(self.channels, 256 | 768),
            "Unsupported RVC feature width"
        );
        ensure!(
            (2..=1024).contains(&self.latent) && self.latent % 2 == 0,
            "Invalid RVC latent width"
        );
        ensure!(
            (1..=1024).contains(&self.hidden)
                && (1..=32).contains(&self.heads)
                && self.hidden % self.heads == 0
                && (1..=32).contains(&self.layers)
                && (1..=32).contains(&self.kernel)
                && (1..=1024).contains(&self.speaker_channels),
            "Invalid RVC text encoder"
        );
        ensure!(
            (1..=8).contains(&self.upsample_rates.len())
                && self.upsample_rates.len() == self.upsample_kernels.len()
                && self
                    .upsample_rates
                    .iter()
                    .zip(&self.upsample_kernels)
                    .all(|(&u, &k)| (1..=32).contains(&u) && (u..=128).contains(&k))
                && self
                    .upsample_rates
                    .iter()
                    .try_fold(1_i64, |p, &u| p.checked_mul(u))
                    == Some(self.rate / 100),
            "Invalid RVC upsampling"
        );
        ensure!(
            matches!(self.residual.as_str(), "1" | "2")
                && (1..=8).contains(&self.residual_kernels.len())
                && self.residual_kernels.len() == self.residual_dilations.len()
                && self
                    .residual_kernels
                    .iter()
                    .all(|&k| (1..=63).contains(&k) && k % 2 == 1)
                && self.residual_dilations.iter().all(|steps| steps.len()
                    == if self.residual == "1" { 3 } else { 2 }
                    && steps.iter().all(|d| (1..=32).contains(d))),
            "Invalid RVC residual blocks"
        );
        Ok(())
    }

    fn metadata(&self) -> Value {
        json!({
            "application": "VC_CLIENT", "version": "2.1", "modelType": self.model_type,
            "samplingRate": self.rate, "f0": self.pitch, "embChannels": self.channels,
            "embedder": self.embedder, "embOutputLayer": self.layer, "useFinalProj": self.channels == 256,
        })
    }
}

pub fn export(path: &Path) -> Result<Vec<u8>> {
    let weights = Checkpoint::open(path)?;
    let config = Config::new(&weights)?;
    let mut graph = Onnx::new(&weights);
    graph.input("feats", 1, &[1, -1, config.channels]);
    graph.input("p_len", 7, &[1]);
    if config.pitch {
        graph.input("pitch", 7, &[1, -1]);
        graph.input("pitchf", 1, &[1, -1]);
    }
    graph.input("sid", 7, &[1]);
    graph.input("skip_head", 7, &[]);
    graph.input("return_length", 7, &[]);
    graph.input("formant_length", 7, &[]);

    let embedding = graph.weight("emb_g.weight")?;
    let speakers = graph.gather(&embedding, "sid", 0);
    let speaker = graph.expand_dims(&speakers, &[2]);
    let (encoded, mask) = encode(&mut graph, &config)?;

    let zero = graph.int(0);
    let context = graph.int(24);
    let past = graph.binary("Sub", "skip_head", &context);
    let flow_start = graph.binary("Max", &past, &zero);
    let decoder_start = graph.binary("Sub", "skip_head", &flow_start);
    let decoder_end = graph.binary("Add", &decoder_start, "return_length");
    let flow_start = graph.expand_dims(&flow_start, &[0]);
    let decoder_start = graph.expand_dims(&decoder_start, &[0]);
    let decoder_end = graph.expand_dims(&decoder_end, &[0]);
    let end = graph.ints(&[i64::MAX]);

    let encoded = graph.slice(&encoded, 2, &flow_start, &end);
    let mask = graph.slice(&mask, 2, &flow_start, &end);
    let x = graph.conv(&encoded, "enc_p.proj", [0, 0], 1, 1)?;
    let x = graph.binary("Mul", &x, &mask);
    let mean = graph.narrow(&x, 1, 0, config.latent);
    let log_scale = graph.narrow(&x, 1, config.latent, 2 * config.latent);
    let scale = graph.unary("Exp", &log_scale);
    let noise = graph.unary("RandomNormalLike", &mean);
    let noise = graph.binary("Mul", &noise, &scale);
    let noise = graph.scale(&noise, 0.66666);
    let x = graph.binary("Add", &mean, &noise);
    let mut latent = graph.binary("Mul", &x, &mask);
    for layer in (0..4).rev() {
        latent = flow(&mut graph, &config, &latent, &mask, &speaker, layer)?;
    }
    let latent = graph.slice(&latent, 2, &decoder_start, &decoder_end);
    let mask = graph.slice(&mask, 2, &decoder_start, &decoder_end);
    let latent = graph.binary("Mul", &latent, &mask);
    let audio = decode(&mut graph, &config, &latent, &speaker)?;
    let audio = graph.reshape(&audio, &[-1]);
    Ok(graph.finish(&audio, config.metadata().to_string()))
}

pub fn describe(path: &Path) -> Result<Value> {
    let checkpoint = Checkpoint::open(path)?;
    let mut metadata = Config::new(&checkpoint)?.metadata();
    if let Some(speakers) = checkpoint.metadata.get("speaker_info") {
        metadata["speakers"] = speakers.clone();
    }
    Ok(metadata)
}

fn encode(graph: &mut Onnx<'_>, config: &Config) -> Result<(String, String)> {
    let shape = graph.unary("Shape", "feats");
    let zero = graph.int(0);
    let one = graph.int(1);
    let length = graph.gather(&shape, &one, 0);
    let time = graph.op("Range", &[&zero, &length, &one], vec![]);
    let time = graph.expand_dims(&time, &[0]);
    let lengths = graph.expand_dims("p_len", &[1]);
    let mask = graph.binary("Less", &time, &lengths);
    let mask = graph.expand_dims(&mask, &[1]);
    let mask = graph.cast_float(&mask);

    let mut x = graph.linear("feats", "enc_p.emb_phone")?;
    if config.pitch {
        let pitch = graph.weight("enc_p.emb_pitch.weight")?;
        let pitch = graph.gather(&pitch, "pitch", 0);
        x = graph.binary("Add", &x, &pitch);
    }
    let x = graph.scale(&x, (config.hidden as f32).sqrt());
    let x = graph.leaky_relu(&x, 0.1);
    let x = graph.transpose(&x, &[0, 2, 1]);
    let mut x = graph.binary("Mul", &x, &mask);

    for layer in 0..config.layers {
        let attn = attention(graph, config, &x, &mask, &time, &length, layer)?;
        x = graph.binary("Add", &x, &attn);
        x = norm(graph, &x, &format!("enc_p.encoder.norm_layers_1.{layer}"))?;
        let prefix = format!("enc_p.encoder.ffn_layers.{layer}");
        let pad = [(config.kernel - 1) / 2, config.kernel / 2];
        let y = graph.binary("Mul", &x, &mask);
        let y = graph.conv(&y, &format!("{prefix}.conv_1"), pad, 1, 1)?;
        let y = graph.unary("Relu", &y);
        let y = graph.binary("Mul", &y, &mask);
        let y = graph.conv(&y, &format!("{prefix}.conv_2"), pad, 1, 1)?;
        let y = graph.binary("Mul", &y, &mask);
        x = graph.binary("Add", &x, &y);
        x = norm(graph, &x, &format!("enc_p.encoder.norm_layers_2.{layer}"))?;
    }
    let x = graph.binary("Mul", &x, &mask);
    Ok((x, mask))
}

fn norm(graph: &mut Onnx<'_>, x: &str, prefix: &str) -> Result<String> {
    let scale = graph.weight(&format!("{prefix}.gamma"))?;
    let bias = graph.weight(&format!("{prefix}.beta"))?;
    let x = graph.transpose(x, &[0, 2, 1]);
    let x = graph.op(
        "LayerNormalization",
        &[&x, &scale, &bias],
        vec![Attr::int("axis", -1), Attr::float("epsilon", 1e-5)],
    );
    Ok(graph.transpose(&x, &[0, 2, 1]))
}

fn attention(
    graph: &mut Onnx<'_>,
    config: &Config,
    x: &str,
    mask: &str,
    time: &str,
    length: &str,
    layer: i64,
) -> Result<String> {
    let prefix = format!("enc_p.encoder.attn_layers.{layer}");
    let depth = config.hidden / config.heads;
    let mut project = |name| -> Result<String> {
        let x = graph.conv(x, &format!("{prefix}.conv_{name}"), [0, 0], 1, 1)?;
        let x = graph.reshape(&x, &[1, config.heads, depth, -1]);
        Ok(graph.transpose(&x, &[0, 1, 3, 2]))
    };
    let q = project("q")?;
    let k = project("k")?;
    let v = project("v")?;
    let q = graph.scale(&q, 1.0 / (depth as f32).sqrt());
    let k = graph.transpose(&k, &[0, 1, 3, 2]);
    let score = graph.binary("MatMul", &q, &k);

    // Relative attention contributes only for distances inside the learned window.
    // Gather from the small table in each direction to avoid expanding it per head and frame.
    let rel_key_name = format!("{prefix}.emb_rel_k");
    let rel_value_name = format!("{prefix}.emb_rel_v");
    let key_shape = &graph.weights.weight(&rel_key_name)?.shape;
    let value_shape = &graph.weights.weight(&rel_value_name)?.shape;
    let &[relative_heads, positions, relative_depth] = key_shape.as_slice() else {
        anyhow::bail!("Invalid relative attention shape for {prefix}");
    };
    ensure!(
        key_shape == value_shape && (relative_heads == 1 || relative_heads == config.heads),
        "Invalid relative attention heads for {prefix}"
    );
    ensure!(
        relative_depth == depth && (1..=129).contains(&positions) && positions % 2 == 1,
        "Invalid relative attention window for {prefix}"
    );
    let rel_k = graph.weight(&rel_key_name)?;
    let rel_k = graph.transpose(&rel_k, &[0, 2, 1]);
    let relative_score = graph.binary("MatMul", &q, &rel_k);
    let time = graph.reshape(time, &[-1]);
    let rows = graph.expand_dims(&time, &[1]);
    let columns = graph.expand_dims(&time, &[0]);
    let distances = graph.binary("Sub", &columns, &rows);
    let window = graph.int((positions - 1) / 2);
    let min = graph.int(0);
    let max = graph.int(positions - 1);
    let shifted = graph.binary("Add", &distances, &window);
    let shifted = graph.expand_dims(&shifted, &[0, 1]);
    let relative_score =
        relative_gather(graph, &relative_score, &shifted, &min, &max, config.heads);
    let score = graph.binary("Add", &score, &relative_score);

    let key_mask = graph.expand_dims(mask, &[2]);
    let query_mask = graph.expand_dims(mask, &[3]);
    let enabled = graph.binary("Mul", &key_mask, &query_mask);
    let zero = graph.float(0.0);
    let enabled = graph.binary("Greater", &enabled, &zero);
    let blocked = graph.float(-1e4);
    let score = graph.op("Where", &[&enabled, &score, &blocked], vec![]);
    let probability = graph.op("Softmax", &[&score], vec![Attr::int("axis", -1)]);
    let output = graph.binary("MatMul", &probability, &v);

    let limit = graph.int(positions);
    let one = graph.int(1);
    let offsets = graph.op("Range", &[&min, &limit, &one], vec![]);
    let offsets = graph.binary("Sub", &offsets, &window);
    let neighbors = graph.binary("Add", &rows, &offsets);
    let neighbors = graph.expand_dims(&neighbors, &[0, 1]);
    let last = graph.binary("Sub", length, &one);
    let relative_probability =
        relative_gather(graph, &probability, &neighbors, &min, &last, config.heads);
    let rel_v = graph.weight(&rel_value_name)?;
    let relative_output = graph.binary("MatMul", &relative_probability, &rel_v);
    let output = graph.binary("Add", &output, &relative_output);
    let output = graph.transpose(&output, &[0, 1, 3, 2]);
    let output = graph.reshape(&output, &[1, config.hidden, -1]);
    graph.conv(&output, &format!("{prefix}.conv_o"), [0, 0], 1, 1)
}

fn relative_gather(
    graph: &mut Onnx<'_>,
    x: &str,
    indices: &str,
    min: &str,
    max: &str,
    heads: i64,
) -> String {
    let indices_safe = graph.op("Clip", &[indices, min, max], vec![]);
    let is_valid = graph.binary("Equal", indices, &indices_safe);
    let shape = graph.unary("Shape", &indices_safe);
    let grid = graph.narrow(&shape, 0, 2, 4);
    let prefix = graph.ints(&[1, heads]);
    let shape = graph.concat(&[&prefix, &grid], 0);
    let indices = graph.binary("Expand", &indices_safe, &shape);
    let values = graph.op(
        "GatherElements",
        &[x, &indices],
        vec![Attr::int("axis", -1)],
    );
    let zero = graph.float(0.0);
    graph.op("Where", &[&is_valid, &values, &zero], vec![])
}

fn flow(
    graph: &mut Onnx<'_>,
    config: &Config,
    x: &str,
    mask: &str,
    speaker: &str,
    layer: usize,
) -> Result<String> {
    let prefix = format!("flow.flows.{}", layer * 2);
    let half = config.latent / 2;
    // Each inverse step starts with the channel flip paired with this coupling.
    let steps = graph.ints(&[-1]);
    let start = graph.ints(&[-1]);
    let end = graph.ints(&[i64::MIN]);
    let channel_axis = graph.ints(&[1]);
    let x = graph.op("Slice", &[x, &start, &end, &channel_axis, &steps], vec![]);
    let x0 = graph.narrow(&x, 1, 0, half);
    let x1 = graph.narrow(&x, 1, half, config.latent);
    let state = graph.conv(&x0, &format!("{prefix}.pre"), [0, 0], 1, 1)?;
    let mut state = graph.binary("Mul", &state, mask);
    let condition = graph.conv(speaker, &format!("{prefix}.enc.cond_layer"), [0, 0], 1, 1)?;
    let mut output: Option<String> = None;
    for i in 0..3 {
        let hidden = config.hidden;
        let in_layer = graph.conv(&state, &format!("{prefix}.enc.in_layers.{i}"), [2, 2], 1, 1)?;
        let g = graph.narrow(&condition, 1, i * 2 * hidden, (i + 1) * 2 * hidden);
        let combined = graph.binary("Add", &in_layer, &g);
        let tanh = graph.narrow(&combined, 1, 0, hidden);
        let tanh = graph.unary("Tanh", &tanh);
        let sigmoid = graph.narrow(&combined, 1, hidden, 2 * hidden);
        let sigmoid = graph.unary("Sigmoid", &sigmoid);
        let gated = graph.binary("Mul", &tanh, &sigmoid);
        let projected = graph.conv(
            &gated,
            &format!("{prefix}.enc.res_skip_layers.{i}"),
            [0, 0],
            1,
            1,
        )?;
        let skip = if i == 2 {
            projected
        } else {
            let residual = graph.narrow(&projected, 1, 0, hidden);
            state = graph.binary("Add", &state, &residual);
            state = graph.binary("Mul", &state, mask);
            graph.narrow(&projected, 1, hidden, 2 * hidden)
        };
        output = Some(match output {
            Some(ref output) => graph.binary("Add", output, &skip),
            None => skip,
        });
    }
    let projected = graph.binary("Mul", &output.unwrap(), mask);
    let estimated = graph.conv(&projected, &format!("{prefix}.post"), [0, 0], 1, 1)?;
    let estimated = graph.binary("Mul", &estimated, mask);
    let x1 = graph.binary("Sub", &x1, &estimated);
    let x1 = graph.binary("Mul", &x1, mask);
    Ok(graph.concat(&[&x0, &x1], 1))
}

fn decode(graph: &mut Onnx<'_>, config: &Config, latent: &str, speaker: &str) -> Result<String> {
    let source = config
        .pitch
        .then(|| harmonic_source(graph, config))
        .transpose()?;
    let x = graph.resize(latent, config.latent, "formant_length");
    let x = graph.conv(&x, "dec.conv_pre", [3, 3], 1, 1)?;
    let conditioning = graph.conv(speaker, "dec.cond", [0, 0], 1, 1)?;
    let mut x = graph.binary("Add", &x, &conditioning);
    for (i, (&rate, &kernel)) in config
        .upsample_rates
        .iter()
        .zip(&config.upsample_kernels)
        .enumerate()
    {
        x = graph.leaky_relu(&x, 0.1);
        x = graph.upsample(&x, &format!("dec.ups.{i}"), rate, (kernel - rate) / 2)?;
        if let Some(source) = &source {
            let stride: i64 = config.upsample_rates[i + 1..].iter().product();
            let noise = graph.conv(
                source,
                &format!("dec.noise_convs.{i}"),
                [stride / 2; 2],
                stride,
                1,
            )?;
            x = graph.binary("Add", &x, &noise);
        }
        let mut sum: Option<String> = None;
        for (j, (&kernel, steps)) in config
            .residual_kernels
            .iter()
            .zip(&config.residual_dilations)
            .enumerate()
        {
            let block = i * config.residual_kernels.len() + j;
            let mut branch = x.clone();
            let pair = config.residual == "1";
            let first = if pair { "convs1" } else { "convs" };
            for (k, &dilation) in steps.iter().enumerate() {
                let a = graph.leaky_relu(&branch, 0.1);
                let padding = dilation * (kernel - 1) / 2;
                let mut a = graph.conv(
                    &a,
                    &format!("dec.resblocks.{block}.{first}.{k}"),
                    [padding; 2],
                    1,
                    dilation,
                )?;
                if pair {
                    a = graph.leaky_relu(&a, 0.1);
                    a = graph.conv(
                        &a,
                        &format!("dec.resblocks.{block}.convs2.{k}"),
                        [(kernel - 1) / 2; 2],
                        1,
                        1,
                    )?;
                }
                branch = graph.binary("Add", &branch, &a);
            }
            sum = Some(match sum {
                Some(ref sum) => graph.binary("Add", sum, &branch),
                None => branch,
            });
        }
        x = graph.scale(&sum.unwrap(), 1.0 / config.residual_kernels.len() as f32);
    }
    let x = graph.leaky_relu(&x, 0.01);
    let x = graph.conv(&x, "dec.conv_post", [3, 3], 1, 1)?;
    Ok(graph.unary("Tanh", &x))
}

fn harmonic_source(graph: &mut Onnx<'_>, config: &Config) -> Result<String> {
    let stride: i64 = config.upsample_rates.iter().product();
    let skip_end = graph.binary("Add", "skip_head", "return_length");
    let skip_start = graph.expand_dims("skip_head", &[0]);
    let skip_end = graph.expand_dims(&skip_end, &[0]);
    let pitch = graph.slice("pitchf", 1, &skip_start, &skip_end);
    let pitch = graph.expand_dims(&pitch, &[1]);
    let one = graph.float(1.0);
    let zero = graph.float(0.0);
    let axis = graph.int(2);
    let phase = graph.scale(&pitch, 1.0 / config.rate as f32);
    let phase = graph.op("Mod", &[&phase, &one], vec![Attr::int("fmod", 1)]);
    let cumulative = graph.binary("CumSum", &phase, &axis);
    let cumulative = graph.scale(&cumulative, stride as f32);
    let cumulative = graph.repeat_samples(&cumulative, stride, "linear", "align_corners");
    let cumulative = graph.op("Mod", &[&cumulative, &one], vec![Attr::int("fmod", 1)]);
    let phase = graph.repeat_samples(&phase, stride, "nearest", "asymmetric");
    let next = graph.narrow(&cumulative, 2, 1, i64::MAX);
    let previous = graph.narrow(&cumulative, 2, 0, -1);
    let diff = graph.binary("Sub", &next, &previous);
    let wrapped = graph.binary("Less", &diff, &zero);
    let wrapped = graph.cast_float(&wrapped);
    let first = graph.narrow(&phase, 2, 0, 1);
    let first = graph.scale(&first, 0.0);
    let wrapped = graph.concat(&[&first, &wrapped], 2);
    let phase = graph.binary("Sub", &phase, &wrapped);
    let phase = graph.binary("CumSum", &phase, &axis);
    let phase = graph.scale(&phase, std::f32::consts::TAU);
    let sine = graph.unary("Sin", &phase);
    let sine = graph.scale(&sine, 0.1);
    let voiced = graph.binary("Greater", &pitch, &zero);
    let voiced = graph.cast_float(&voiced);
    let voiced = graph.repeat_samples(&voiced, stride, "nearest", "asymmetric");
    let voiced_std = graph.scale(&voiced, 0.003);
    let unvoiced = graph.binary("Sub", &one, &voiced);
    let unvoiced_std = graph.scale(&unvoiced, 0.1 / 3.0);
    let std = graph.binary("Add", &voiced_std, &unvoiced_std);
    let noise = graph.unary("RandomNormalLike", &sine);
    let noise = graph.binary("Mul", &noise, &std);
    let sine = graph.binary("Mul", &sine, &voiced);
    let excitation = graph.binary("Add", &sine, &noise);
    let excitation = graph.transpose(&excitation, &[0, 2, 1]);
    let excitation = graph.linear(&excitation, "dec.m_source.l_linear")?;
    let excitation = graph.unary("Tanh", &excitation);
    let excitation = graph.transpose(&excitation, &[0, 2, 1]);
    let stride = graph.int(stride);
    let samples = graph.binary("Mul", "formant_length", &stride);
    Ok(graph.resize(&excitation, 1, &samples))
}
