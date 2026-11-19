use std::path::Path;

use anyhow::{Result, ensure};

use crate::{
    checkpoint::Checkpoint,
    onnx::{Attribute as Attr, Onnx},
};

pub const BINS: usize = 360;

#[derive(Clone, Copy)]
pub enum Kind {
    CrepeTiny,
    CrepeFull,
    Rmvpe,
    Fcpe,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::CrepeTiny => "crepe_tiny",
            Self::CrepeFull => "crepe_full",
            Self::Rmvpe => "rmvpe",
            Self::Fcpe => "fcpe",
        }
    }
}

pub fn export(path: &Path) -> Result<(Kind, Vec<u8>)> {
    let weights = Checkpoint::open(path)?;
    let mut graph = Onnx::new(&weights);
    let bins = BINS as i64;
    if let Some(classifier) = weights.weights.get("classifier.weight") {
        let full = classifier.shape.as_slice() == [bins, 2048];
        ensure!(
            full || classifier.shape.as_slice() == [bins, 256],
            "Unsupported CREPE classifier"
        );
        graph.input("frames", 1, &[-1, 1024]);
        let x = crepe(&mut graph, if full { 2048 } else { 256 })?;
        let kind = if full {
            Kind::CrepeFull
        } else {
            Kind::CrepeTiny
        };
        return Ok((kind, graph.output(&x, "probabilities", &[-1, bins], None)));
    }
    graph.input("threshold", 1, &[]);
    if weights.weights.contains_key("unet.encoder.bn.weight") {
        graph.input("mel", 1, &[1, 128, -1]);
        let probabilities = rmvpe(&mut graph)?;
        let cents: Vec<_> = (0..BINS).map(|i| 1997.3794 + i as f32 * 20.0).collect();
        graph.tensor("cent_table", &[bins], &cents);
        let x = decode_pitch(&mut graph, &probabilities, true);
        Ok((Kind::Rmvpe, graph.output(&x, "pitchf", &[1, -1], None)))
    } else {
        ensure!(
            weights.weights.contains_key("cent_table"),
            "Unsupported pitch checkpoint"
        );
        graph.input("mel", 1, &[1, -1, 128]);
        ensure!(
            weights.weight("cent_table")?.shape == [bins],
            "Invalid FCPE cent table"
        );
        graph.weight("cent_table")?;
        let probabilities = fcpe(&mut graph)?;
        let x = decode_pitch(&mut graph, &probabilities, false);
        Ok((Kind::Fcpe, graph.output(&x, "pitchf", &[1, -1, 1], None)))
    }
}

fn crepe(graph: &mut Onnx<'_>, features: i64) -> Result<String> {
    let mean = graph.op("ReduceMean", &["frames"], vec![Attr::ints("axes", &[1])]);
    let x = graph.binary("Sub", "frames", &mean);
    let square = graph.binary("Mul", &x, &x);
    let variance = graph.op("ReduceMean", &[&square], vec![Attr::ints("axes", &[1])]);
    let variance = graph.scale(&variance, 1024.0 / 1023.0);
    let std = graph.unary("Sqrt", &variance);
    let floor = graph.float(1e-10);
    let scale = graph.binary("Max", &floor, &std);
    let x = graph.binary("Div", &x, &scale);
    let mut x = graph.expand_dims(&x, &[1, 3]);

    for i in 1..=6 {
        let prefix = format!("conv{i}");
        let (left, right, stride) = if i == 1 { (254, 254, 4) } else { (31, 32, 1) };
        x = graph.convolution_with(
            "Conv",
            &x,
            &prefix,
            vec![
                Attr::ints("pads", &[left, 0, right, 0]),
                Attr::ints("strides", &[stride, 1]),
            ],
        )?;
        x = graph.unary("Relu", &x);
        x = graph.batch_norm(&x, &format!("{prefix}_BN"), 0.001)?;
        x = graph.op(
            "MaxPool",
            &[&x],
            vec![
                Attr::ints("kernel_shape", &[2, 1]),
                Attr::ints("strides", &[2, 1]),
            ],
        );
    }
    let x = graph.transpose(&x, &[0, 2, 1, 3]);
    let x = graph.reshape(&x, &[-1, features]);
    let x = graph.linear(&x, "classifier")?;
    Ok(graph.unary("Sigmoid", &x))
}

fn rmvpe(graph: &mut Onnx<'_>) -> Result<String> {
    let shape = graph.unary("Shape", "mel");
    let axis = graph.int(2);
    let frames = graph.gather(&shape, &axis, 0);
    let one = graph.int(1);
    let multiple = graph.int(32);
    let padded = graph.binary("Sub", &frames, &one);
    let padded = graph.binary("Div", &padded, &multiple);
    let padded = graph.binary("Add", &padded, &one);
    let padded = graph.binary("Mul", &padded, &multiple);
    let padding = graph.binary("Sub", &padded, &frames);
    let padding = graph.expand_dims(&padding, &[0]);
    let zeros = graph.ints(&[0, 0, 0, 0, 0]);
    let padding = graph.concat(&[&zeros, &padding], 0);
    let mel = graph.op(
        "Pad",
        &["mel", &padding],
        vec![Attr::string("mode", "reflect")],
    );
    let x = graph.transpose(&mel, &[0, 2, 1]);
    let x = graph.expand_dims(&x, &[1]);
    let mut x = graph.batch_norm(&x, "unet.encoder.bn", 1e-5)?;
    let mut skips = Vec::new();
    for layer in 0..5 {
        let prefix = format!("unet.encoder.layers.{layer}.conv");
        x = residual_2d(graph, x, &prefix)?;
        skips.push(x.clone());
        x = graph.op(
            "AveragePool",
            &[&x],
            vec![
                Attr::ints("kernel_shape", &[2, 2]),
                Attr::ints("strides", &[2, 2]),
            ],
        );
    }
    for layer in 0..4 {
        x = residual_2d(graph, x, &format!("unet.intermediate.layers.{layer}.conv"))?;
    }
    for (layer, skip) in skips.iter().rev().enumerate() {
        let prefix = format!("unet.decoder.layers.{layer}");
        x = graph.convolution_with(
            "ConvTranspose",
            &x,
            &format!("{prefix}.conv1.0"),
            vec![
                Attr::ints("pads", &[1, 1, 1, 1]),
                Attr::ints("strides", &[2, 2]),
                Attr::ints("output_padding", &[1, 1]),
            ],
        )?;
        x = graph.batch_norm(&x, &format!("{prefix}.conv1.1"), 1e-5)?;
        x = graph.unary("Relu", &x);
        x = graph.concat(&[&x, skip], 1);
        x = residual_2d(graph, x, &format!("{prefix}.conv2"))?;
    }
    let x = graph.convolution_with("Conv", &x, "cnn", vec![Attr::ints("pads", &[1, 1, 1, 1])])?;
    let x = graph.transpose(&x, &[2, 0, 1, 3]);
    let x = graph.reshape(&x, &[-1, 1, 384]);
    let x = bidirectional_gru(graph, &x)?;
    let x = graph.linear(&x, "fc.1")?;
    let x = graph.unary("Sigmoid", &x);
    let start = graph.ints(&[0]);
    let frames = graph.expand_dims(&frames, &[0]);
    Ok(graph.slice(&x, 1, &start, &frames))
}

fn decode_pitch(graph: &mut Onnx<'_>, probabilities: &str, rmvpe: bool) -> String {
    let centers = graph.op("ArgMax", &[probabilities], vec![Attr::int("axis", -1)]);
    let around_peak = graph.ints(&[-4, -3, -2, -1, 0, 1, 2, 3, 4]);
    let indices = graph.binary("Add", &centers, &around_peak);
    let first = graph.int(0);
    let last = graph.int(BINS as i64 - 1);
    let safe = graph.op("Clip", &[&indices, &first, &last], vec![]);
    let cents = graph.gather("cent_table", &safe, 0);
    let weights = graph.op(
        "GatherElements",
        &[probabilities, &safe],
        vec![Attr::int("axis", -1)],
    );
    let silence = graph.float(0.0);
    let weights = if rmvpe {
        let enabled = graph.binary("Equal", &indices, &safe);
        graph.op("Where", &[&enabled, &weights, &silence], vec![])
    } else {
        weights
    };
    let weighted = graph.binary("Mul", &weights, &cents);
    let axis = graph.ints(&[-1]);
    let sum = graph.binary("ReduceSum", &weights, &axis);
    let weighted = graph.binary("ReduceSum", &weighted, &axis);
    let min = graph.float(f32::MIN_POSITIVE);
    let sum = graph.binary("Max", &sum, &min);
    let cents = graph.binary("Div", &weighted, &sum);
    let octave = graph.scale(&cents, 1.0 / 1200.0);
    let two = graph.float(2.0);
    let hz = graph.binary("Pow", &two, &octave);
    let hz = graph.scale(&hz, 10.0);
    let confidence = graph.op(
        "ReduceMax",
        &[probabilities],
        vec![Attr::ints("axes", &[-1])],
    );
    let voiced = graph.binary(
        if rmvpe { "GreaterOrEqual" } else { "Greater" },
        &confidence,
        "threshold",
    );
    let hz = graph.op("Where", &[&voiced, &hz, &silence], vec![]);
    if rmvpe {
        graph.binary("Squeeze", &hz, &axis)
    } else {
        hz
    }
}

fn residual_2d(graph: &mut Onnx<'_>, mut x: String, prefix: &str) -> Result<String> {
    for i in 0..4 {
        let prefix = format!("{prefix}.{i}");
        let residual = if graph
            .weights
            .weights
            .contains_key(&format!("{prefix}.shortcut.weight"))
        {
            graph.convolution_with("Conv", &x, &format!("{prefix}.shortcut"), vec![])?
        } else {
            x.clone()
        };
        for (conv, norm) in [(0, 1), (3, 4)] {
            x = graph.convolution_with(
                "Conv",
                &x,
                &format!("{prefix}.conv.{conv}"),
                vec![Attr::ints("pads", &[1, 1, 1, 1])],
            )?;
            x = graph.batch_norm(&x, &format!("{prefix}.conv.{norm}"), 1e-5)?;
            x = graph.unary("Relu", &x);
        }
        x = graph.binary("Add", &x, &residual);
    }
    Ok(x)
}

fn bidirectional_gru(graph: &mut Onnx<'_>, x: &str) -> Result<String> {
    const HIDDEN: i64 = 256;
    const INPUT: i64 = 384;
    let mut w = Vec::new();
    let mut r = Vec::new();
    let mut b = Vec::new();
    for direction in ["", "_reverse"] {
        for (kind, width, dims, data) in [
            ("weight_ih", INPUT, vec![3 * HIDDEN, INPUT], &mut w),
            ("weight_hh", HIDDEN, vec![3 * HIDDEN, HIDDEN], &mut r),
            ("bias_ih", 1, vec![3 * HIDDEN], &mut b),
        ] {
            let weight = graph
                .weights
                .weight(&format!("fc.0.gru.{kind}_l0{direction}"))?;
            ensure!(weight.shape == dims, "Invalid RMVPE GRU {kind}");
            reorder_gru_gates(&weight.values, (HIDDEN * width) as usize, data);
        }
        let bias = graph
            .weights
            .weight(&format!("fc.0.gru.bias_hh_l0{direction}"))?;
        ensure!(bias.shape == [3 * HIDDEN], "Invalid RMVPE GRU bias");
        reorder_gru_gates(&bias.values, HIDDEN as usize, &mut b);
    }
    graph.tensor("gru.W", &[2, 3 * HIDDEN, INPUT], &w);
    graph.tensor("gru.R", &[2, 3 * HIDDEN, HIDDEN], &r);
    graph.tensor("gru.B", &[2, 6 * HIDDEN], &b);
    let x = graph.op(
        "GRU",
        &[x, "gru.W", "gru.R", "gru.B"],
        vec![
            Attr::string("direction", "bidirectional"),
            Attr::int("hidden_size", HIDDEN),
            Attr::int("linear_before_reset", 1),
        ],
    );
    let x = graph.transpose(&x, &[2, 0, 1, 3]);
    Ok(graph.reshape(&x, &[1, -1, 2 * HIDDEN]))
}

fn reorder_gru_gates(source: &[f32], block: usize, output: &mut Vec<f32>) {
    for i in [1, 0, 2] {
        output.extend_from_slice(&source[i * block..(i + 1) * block]);
    }
}

fn fcpe(graph: &mut Onnx<'_>) -> Result<String> {
    let cfg = &graph.weights.metadata;
    let cfg = &cfg.get("config_dict").cloned().unwrap_or_default()["model"];
    let channels = graph.weights.weight("input_stack.1.weight")?.values.len() as i64;
    ensure!(
        (4..=2048).contains(&channels) && channels % 4 == 0,
        "Invalid FCPE width"
    );
    let y = graph.transpose("mel", &[0, 2, 1]);
    let y = graph.conv(&y, "input_stack.0", [1, 1], 1, 1)?;
    let y = group_norm(graph, &y, channels)?;
    let y = graph.leaky_relu(&y, 0.01);
    let y = graph.conv(&y, "input_stack.3", [1, 1], 1, 1)?;
    let mut x = graph.transpose(&y, &[0, 2, 1]);
    if graph.weights.weights.contains_key("harmonic_emb.weight") {
        let weight = graph.weight("harmonic_emb.weight")?;
        let zero = graph.int(0);
        let harmonic = graph.gather(&weight, &zero, 0);
        x = graph.binary("Add", &x, &harmonic);
    }
    let layers = cfg["n_layers"].as_i64().unwrap_or(6);
    let heads = cfg["n_heads"].as_i64().unwrap_or(8);
    ensure!(
        (1..=32).contains(&layers) && (1..=32).contains(&heads),
        "Invalid FCPE encoder size"
    );
    for i in 0..layers {
        let prefix = format!("net.encoder_layers.{i}");
        if graph
            .weights
            .weights
            .contains_key(&format!("{prefix}.attn.to_q.weight"))
        {
            let y = graph.layer_norm(&x, &format!("{prefix}.norm"))?;
            let y = fcpe_attention(
                graph,
                &y,
                &format!("{prefix}.attn"),
                heads,
                cfg["use_fa_norm"].as_bool().unwrap_or(false),
            )?;
            x = graph.binary("Add", &x, &y);
        }
        let mut module = format!("{prefix}.conformer.net");
        if !graph
            .weights
            .weights
            .contains_key(&format!("{module}.0.weight"))
        {
            module = format!("{prefix}.conformer.0.net");
        }
        let y = graph.layer_norm(&x, &format!("{module}.0"))?;
        let y = graph.transpose(&y, &[0, 2, 1]);
        let y = graph.conv(&y, &format!("{module}.2"), [0, 0], 1, 1)?;
        let left = graph.narrow(&y, 1, 0, 2 * channels);
        let right = graph.narrow(&y, 1, 2 * channels, 4 * channels);
        let right = graph.unary("Sigmoid", &right);
        let y = graph.binary("Mul", &left, &right);
        let y = graph.convolution_with(
            "Conv",
            &y,
            &format!("{module}.4.conv"),
            vec![
                Attr::ints("pads", &[15, 15]),
                Attr::int("group", 2 * channels),
            ],
        )?;
        let swish = graph.unary("Sigmoid", &y);
        let y = graph.binary("Mul", &y, &swish);
        let y = graph.conv(&y, &format!("{module}.6"), [0, 0], 1, 1)?;
        let y = graph.transpose(&y, &[0, 2, 1]);
        x = graph.binary("Add", &x, &y);
    }
    let x = graph.layer_norm(&x, "norm")?;
    let x = graph.linear(&x, "output_proj")?;
    Ok(graph.unary("Sigmoid", &x))
}

fn group_norm(graph: &mut Onnx<'_>, x: &str, channels: i64) -> Result<String> {
    let y = graph.reshape(x, &[1, 4, -1]);
    graph.tensor("gn.scale", &[4], &[1.0; 4]);
    graph.tensor("gn.mean", &[4], &[0.0; 4]);
    let y = graph.op(
        "InstanceNormalization",
        &[&y, "gn.scale", "gn.mean"],
        vec![Attr::float("epsilon", 1e-5)],
    );
    let y = graph.reshape(&y, &[1, channels, -1]);
    let weight = graph.weight("input_stack.1.weight")?;
    let bias = graph.weight("input_stack.1.bias")?;
    let weight = graph.expand_dims(&weight, &[0, 2]);
    let bias = graph.expand_dims(&bias, &[0, 2]);
    let y = graph.binary("Mul", &y, &weight);
    Ok(graph.binary("Add", &y, &bias))
}

fn fcpe_attention(
    graph: &mut Onnx<'_>,
    x: &str,
    prefix: &str,
    heads: i64,
    normalize: bool,
) -> Result<String> {
    let weights = format!("{prefix}.fast_attention.projection_matrix");
    let shape = &graph.weights.weight(&weights)?.shape;
    let &[features, depth] = shape.as_slice() else {
        anyhow::bail!("Invalid FCPE attention projection")
    };
    ensure!(
        features > 0 && depth > 0 && depth <= 512,
        "Invalid FCPE attention size"
    );
    let projection = graph.weight(&weights)?;
    let projection = graph.transpose(&projection, &[1, 0]);
    let mut project = |key: &str| -> Result<String> {
        let value = graph.linear(x, &format!("{prefix}.to_{key}"))?;
        let value = graph.reshape(&value, &[1, -1, heads, depth]);
        Ok(graph.transpose(&value, &[0, 2, 1, 3]))
    };
    let q = project("q")?;
    let k = project("k")?;
    let v = project("v")?;
    let mut apply_kernel = |x: &str, query: bool| -> String {
        let x = if normalize {
            let norm = graph.op("ReduceL2", &[x], vec![Attr::ints("axes", &[-1])]);
            let epsilon = graph.float(1e-8);
            let norm = graph.binary("Add", &norm, &epsilon);
            graph.binary("Div", x, &norm)
        } else {
            x.into()
        };
        let x = graph.scale(&x, (depth as f32).powf(-0.25));
        let projected = graph.binary("MatMul", &x, &projection);
        let square = graph.binary("Mul", &x, &x);
        let last = graph.ints(&[-1]);
        let diagonal = graph.binary("ReduceSum", &square, &last);
        let diagonal = graph.scale(&diagonal, 0.5);
        let y = graph.binary("Sub", &projected, &diagonal);
        let eps = graph.float(1e-4);
        let y = if query {
            let max = graph.op("ReduceMax", &[&projected], vec![Attr::ints("axes", &[-1])]);
            let y = graph.binary("Sub", &y, &max);
            let y = graph.unary("Exp", &y);
            graph.binary("Add", &y, &eps)
        } else {
            let y = graph.binary("Add", &y, &eps);
            graph.unary("Exp", &y)
        };
        graph.scale(&y, (features as f32).sqrt().recip())
    };
    let q = apply_kernel(&q, true);
    let k = apply_kernel(&k, false);
    let time = graph.ints(&[-2]);
    let sum = graph.binary("ReduceSum", &k, &time);
    let sum = graph.transpose(&sum, &[0, 1, 3, 2]);
    let denom = graph.binary("MatMul", &q, &sum);
    let eps = graph.float(1e-8);
    let denom = graph.binary("Add", &denom, &eps);
    let k = graph.transpose(&k, &[0, 1, 3, 2]);
    let context = graph.binary("MatMul", &k, &v);
    let y = graph.binary("MatMul", &q, &context);
    let y = graph.binary("Div", &y, &denom);
    let y = graph.transpose(&y, &[0, 2, 1, 3]);
    let y = graph.reshape(&y, &[1, -1, heads * depth]);
    graph.linear(&y, &format!("{prefix}.to_out"))
}
