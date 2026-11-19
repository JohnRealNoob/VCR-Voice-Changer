use anyhow::{Result, ensure};
use prost::Message;

use crate::checkpoint::{Checkpoint, Weight};

#[derive(Message)]
struct ModelProto {
    #[prost(int64, tag = "1")]
    ir_version: i64,
    #[prost(string, tag = "2")]
    producer_name: String,
    #[prost(message, optional, tag = "7")]
    graph: Option<GraphProto>,
    #[prost(message, repeated, tag = "8")]
    opset_import: Vec<OperatorSet>,
    #[prost(message, repeated, tag = "14")]
    metadata_props: Vec<Property>,
}

#[derive(Message)]
struct OperatorSet {
    #[prost(int64, tag = "2")]
    version: i64,
}

#[derive(Message)]
struct Property {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}

#[derive(Message)]
struct GraphProto {
    #[prost(message, repeated, tag = "1")]
    node: Vec<Node>,
    #[prost(string, tag = "2")]
    name: String,
    #[prost(message, repeated, tag = "5")]
    initializer: Vec<Tensor>,
    #[prost(message, repeated, tag = "11")]
    input: Vec<ValueInfo>,
    #[prost(message, repeated, tag = "12")]
    output: Vec<ValueInfo>,
}

#[derive(Message)]
struct Node {
    #[prost(string, repeated, tag = "1")]
    input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    output: Vec<String>,
    #[prost(string, tag = "4")]
    op_type: String,
    #[prost(message, repeated, tag = "5")]
    attribute: Vec<Attribute>,
}

#[derive(Message)]
pub struct Attribute {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(float, optional, tag = "2")]
    f: Option<f32>,
    #[prost(int64, optional, tag = "3")]
    i: Option<i64>,
    #[prost(bytes, tag = "4")]
    s: Vec<u8>,
    #[prost(int64, repeated, packed = "false", tag = "8")]
    ints: Vec<i64>,
    #[prost(int32, tag = "20")]
    kind: i32,
}

impl Attribute {
    pub fn int(name: &str, value: i64) -> Self {
        Self {
            name: name.into(),
            i: Some(value),
            kind: 2,
            ..Self::default()
        }
    }

    pub fn float(name: &str, value: f32) -> Self {
        Self {
            name: name.into(),
            f: Some(value),
            kind: 1,
            ..Self::default()
        }
    }

    pub fn string(name: &str, value: &str) -> Self {
        Self {
            name: name.into(),
            s: value.into(),
            kind: 3,
            ..Self::default()
        }
    }

    pub fn ints(name: &str, values: &[i64]) -> Self {
        Self {
            name: name.into(),
            ints: values.into(),
            kind: 7,
            ..Self::default()
        }
    }
}

#[derive(Message)]
struct Tensor {
    #[prost(int64, repeated, packed = "false", tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    data_type: i32,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(bytes, tag = "9")]
    raw_data: Vec<u8>,
}

#[derive(Message)]
struct ValueInfo {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    kind: Option<TensorType>,
}

#[derive(Message)]
struct TensorType {
    #[prost(message, optional, tag = "1")]
    tensor_type: Option<TensorShape>,
}

#[derive(Message)]
struct TensorShape {
    #[prost(int32, tag = "1")]
    elem_type: i32,
    #[prost(message, optional, tag = "2")]
    shape: Option<Shape>,
}

#[derive(Message)]
struct Shape {
    #[prost(message, repeated, tag = "1")]
    dim: Vec<Dimension>,
}

#[derive(Message)]
struct Dimension {
    #[prost(int64, optional, tag = "1")]
    size: Option<i64>,
    #[prost(string, optional, tag = "2")]
    param: Option<String>,
}

fn value_info(name: &str, data_type: i32, shape: &[i64]) -> ValueInfo {
    let dim = shape
        .iter()
        .map(|&n| {
            if n < 0 {
                Dimension {
                    size: None,
                    param: Some(if name == "audio" { "samples" } else { "frames" }.into()),
                }
            } else {
                Dimension {
                    size: Some(n),
                    param: None,
                }
            }
        })
        .collect();
    ValueInfo {
        name: name.into(),
        kind: Some(TensorType {
            tensor_type: Some(TensorShape {
                elem_type: data_type,
                shape: Some(Shape { dim }),
            }),
        }),
    }
}

pub struct Onnx<'a> {
    pub weights: &'a Checkpoint,
    graph: GraphProto,
    sequence: usize,
}

impl<'a> Onnx<'a> {
    pub fn new(weights: &'a Checkpoint) -> Self {
        Self {
            weights,
            graph: GraphProto {
                name: "RVC inference".into(),
                ..GraphProto::default()
            },
            sequence: 0,
        }
    }

    fn unique(&mut self) -> String {
        self.sequence += 1;
        format!("v{}", self.sequence)
    }

    pub fn input(&mut self, name: &str, data_type: i32, shape: &[i64]) {
        self.graph.input.push(value_info(name, data_type, shape));
    }

    pub fn finish(self, audio: &str, metadata: String) -> Vec<u8> {
        self.output(audio, "audio", &[-1], Some(metadata))
    }

    pub fn output(
        mut self,
        value: &str,
        name: &str,
        shape: &[i64],
        metadata: Option<String>,
    ) -> Vec<u8> {
        self.graph.node.push(Node {
            input: vec![value.into()],
            output: vec![name.into()],
            op_type: "Identity".into(),
            attribute: vec![],
        });
        self.graph.output.push(value_info(name, 1, shape));
        ModelProto {
            ir_version: 8,
            producer_name: "VC-RUST".into(),
            graph: Some(self.graph),
            opset_import: vec![OperatorSet { version: 17 }],
            metadata_props: metadata
                .into_iter()
                .map(|value| Property {
                    key: "metadata".into(),
                    value,
                })
                .collect(),
        }
        .encode_to_vec()
    }

    pub fn op(&mut self, kind: &str, input: &[&str], attribute: Vec<Attribute>) -> String {
        let output = self.unique();
        self.graph.node.push(Node {
            input: input.iter().map(|value| (*value).to_owned()).collect(),
            output: vec![output.clone()],
            op_type: kind.into(),
            attribute,
        });
        output
    }

    pub fn binary(&mut self, kind: &str, left: &str, right: &str) -> String {
        self.op(kind, &[left, right], vec![])
    }

    pub fn unary(&mut self, kind: &str, value: &str) -> String {
        self.op(kind, &[value], vec![])
    }

    pub fn float(&mut self, value: f32) -> String {
        let name = self.unique();
        self.tensor(&name, &[], &[value]);
        name
    }

    pub fn int(&mut self, value: i64) -> String {
        self.int_data(&[value], &[])
    }

    pub fn ints(&mut self, values: &[i64]) -> String {
        self.int_data(values, &[values.len() as i64])
    }

    fn int_data(&mut self, values: &[i64], dims: &[i64]) -> String {
        let name = self.unique();
        self.graph.initializer.push(Tensor {
            dims: dims.into(),
            data_type: 7,
            name: name.clone(),
            raw_data: values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        });
        name
    }

    pub fn tensor(&mut self, name: &str, dims: &[i64], values: &[f32]) {
        self.graph.initializer.push(Tensor {
            dims: dims.into(),
            data_type: 1,
            name: name.into(),
            raw_data: values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        });
    }

    pub fn weight(&mut self, name: &str) -> Result<String> {
        if !self
            .graph
            .initializer
            .iter()
            .any(|entry| entry.name == name)
        {
            let Weight { shape, values } = self.weights.weight(name)?;
            self.tensor(name, shape, values);
        }
        Ok(name.into())
    }

    fn normalized_weight(&mut self, prefix: &str) -> Result<String> {
        let name = format!("{prefix}.weight");
        if self.weights.weights.contains_key(&name) {
            return self.weight(&name);
        }
        if !self
            .graph
            .initializer
            .iter()
            .any(|entry| entry.name == name)
        {
            let get = |suffix: &str, original: usize| {
                let name = format!("{prefix}.weight_{suffix}");
                self.weights.weights.get(&name).map_or_else(
                    || {
                        self.weights.weight(&format!(
                            "{prefix}.parametrizations.weight.original{original}"
                        ))
                    },
                    Ok,
                )
            };
            let g = get("g", 0)?;
            let v = get("v", 1)?;
            let channels = v.shape.first().copied().unwrap_or(0) as usize;
            ensure!(
                matches!(v.shape.len(), 2 | 3)
                    && channels > 0
                    && v.values.len() >= channels
                    && g.values.len() == channels,
                "Invalid weight normalization for {prefix}"
            );
            let mut values = Vec::with_capacity(v.values.len());
            for (row, scale) in v
                .values
                .chunks_exact(v.values.len() / channels)
                .zip(&g.values)
            {
                let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                ensure!(
                    norm.is_finite() && norm > 0.0 && scale.is_finite(),
                    "Invalid normalized weights for {prefix}"
                );
                values.extend(row.iter().map(|x| x * (scale / norm)));
            }
            self.tensor(&name, &v.shape, &values);
        }
        Ok(name)
    }

    pub fn transpose(&mut self, x: &str, axes: &[i64]) -> String {
        self.op("Transpose", &[x], vec![Attribute::ints("perm", axes)])
    }

    pub fn reshape(&mut self, x: &str, shape: &[i64]) -> String {
        let shape = self.ints(shape);
        self.binary("Reshape", x, &shape)
    }

    pub fn expand_dims(&mut self, x: &str, axes: &[i64]) -> String {
        let axes = self.ints(axes);
        self.binary("Unsqueeze", x, &axes)
    }

    pub fn slice(&mut self, x: &str, axis: i64, start: &str, end: &str) -> String {
        let axes = self.ints(&[axis]);
        self.op("Slice", &[x, start, end, &axes], vec![])
    }

    pub fn narrow(&mut self, x: &str, axis: i64, start: i64, end: i64) -> String {
        let start = self.ints(&[start]);
        let end = self.ints(&[end]);
        self.slice(x, axis, &start, &end)
    }

    pub fn gather(&mut self, x: &str, indices: &str, axis: i64) -> String {
        self.op("Gather", &[x, indices], vec![Attribute::int("axis", axis)])
    }

    pub fn concat(&mut self, values: &[&str], axis: i64) -> String {
        self.op("Concat", values, vec![Attribute::int("axis", axis)])
    }

    pub fn linear(&mut self, x: &str, prefix: &str) -> Result<String> {
        let weight = self.normalized_weight(prefix)?;
        let weights = self.transpose(&weight, &[1, 0]);
        let bias = self.weight(&format!("{prefix}.bias"))?;
        let x = self.binary("MatMul", x, &weights);
        Ok(self.binary("Add", &x, &bias))
    }

    pub fn conv(
        &mut self,
        x: &str,
        prefix: &str,
        pads: [i64; 2],
        stride: i64,
        dilation: i64,
    ) -> Result<String> {
        self.convolution("Conv", x, prefix, pads, stride, dilation)
    }

    pub fn upsample(&mut self, x: &str, prefix: &str, stride: i64, pad: i64) -> Result<String> {
        self.convolution("ConvTranspose", x, prefix, [pad; 2], stride, 1)
    }

    fn convolution(
        &mut self,
        kind: &str,
        x: &str,
        prefix: &str,
        pads: [i64; 2],
        stride: i64,
        dilation: i64,
    ) -> Result<String> {
        self.convolution_with(
            kind,
            x,
            prefix,
            vec![
                Attribute::ints("pads", &pads),
                Attribute::ints("strides", &[stride]),
                Attribute::ints("dilations", &[dilation]),
            ],
        )
    }

    pub fn convolution_with(
        &mut self,
        kind: &str,
        x: &str,
        prefix: &str,
        attributes: Vec<Attribute>,
    ) -> Result<String> {
        let weight = self.normalized_weight(prefix)?;
        let mut inputs = vec![x, &weight];
        let bias = format!("{prefix}.bias");
        if self.weights.weights.contains_key(&bias) {
            self.weight(&bias)?;
            inputs.push(&bias);
        }
        Ok(self.op(kind, &inputs, attributes))
    }

    pub fn batch_norm(&mut self, x: &str, prefix: &str, epsilon: f32) -> Result<String> {
        let names =
            ["weight", "bias", "running_mean", "running_var"].map(|key| format!("{prefix}.{key}"));
        for name in &names {
            self.weight(name)?;
        }
        Ok(self.op(
            "BatchNormalization",
            &[x, &names[0], &names[1], &names[2], &names[3]],
            vec![Attribute::float("epsilon", epsilon)],
        ))
    }

    pub fn layer_norm(&mut self, x: &str, prefix: &str) -> Result<String> {
        let scale = self.weight(&format!("{prefix}.weight"))?;
        let bias = self.weight(&format!("{prefix}.bias"))?;
        Ok(self.op(
            "LayerNormalization",
            &[x, &scale, &bias],
            vec![
                Attribute::int("axis", -1),
                Attribute::float("epsilon", 1e-5),
            ],
        ))
    }

    pub fn resize(&mut self, x: &str, channels: i64, length: &str) -> String {
        let prefix = self.ints(&[1, channels]);
        let length = self.expand_dims(length, &[0]);
        let size = self.concat(&[&prefix, &length], 0);
        self.op(
            "Resize",
            &[x, "", "", &size],
            vec![
                Attribute::string("mode", "linear"),
                Attribute::string("coordinate_transformation_mode", "half_pixel"),
            ],
        )
    }

    pub fn repeat_samples(
        &mut self,
        x: &str,
        multiplier: i64,
        mode: &str,
        coordinate: &str,
    ) -> String {
        let scales = self.unique();
        self.tensor(&scales, &[3], &[1.0, 1.0, multiplier as f32]);
        self.op(
            "Resize",
            &[x, "", &scales],
            vec![
                Attribute::string("mode", mode),
                Attribute::string("coordinate_transformation_mode", coordinate),
                Attribute::string("nearest_mode", "floor"),
            ],
        )
    }

    pub fn leaky_relu(&mut self, x: &str, slope: f32) -> String {
        self.op("LeakyRelu", &[x], vec![Attribute::float("alpha", slope)])
    }

    pub fn cast_float(&mut self, x: &str) -> String {
        self.op("Cast", &[x], vec![Attribute::int("to", 1)])
    }

    pub fn scale(&mut self, x: &str, value: f32) -> String {
        let factor = self.float(value);
        self.binary("Mul", x, &factor)
    }
}
