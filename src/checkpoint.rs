use std::{
    borrow::Cow,
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use repugnant_pickle::{SequenceType, Value as Pickle, eval::PickleMemo, ops::PickleOp};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde_json::{Value, json};
use zip::{ZipArchive, ZipWriter, write::SimpleFileOptions};

// Bounds also apply to decompressed ZIP members.
const MAX_CHECKPOINT: usize = 512 << 20;
const MAX_PICKLE: usize = 4 << 20;

pub struct Weight {
    pub shape: Vec<i64>,
    pub values: Vec<f32>,
}

pub struct Checkpoint {
    pub metadata: BTreeMap<String, Value>,
    pub weights: BTreeMap<String, Weight>,
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
        ensure!(
            file.metadata()?.len() <= MAX_CHECKPOINT as u64,
            "Checkpoint is too large"
        );
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            Self::safe_tensors(file)
        } else {
            Self::pytorch(file)
        }
    }

    fn safe_tensors(file: File) -> Result<Self> {
        let mut bytes = Vec::new();
        file.take(MAX_CHECKPOINT as u64 + 1)
            .read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= MAX_CHECKPOINT, "Checkpoint is too large");
        let (_, header) = SafeTensors::read_metadata(&bytes)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let mut metadata = BTreeMap::new();
        let mut weights = BTreeMap::new();
        let mut remaining = MAX_CHECKPOINT;
        for (name, tensor) in tensors.iter() {
            if ignored_weight(name) {
                continue;
            }
            let shape = tensor.shape().iter().map(|&dim| dim as i64).collect();
            remaining = remaining
                .checked_sub(tensor.data().len() / (tensor.dtype().bitsize() / 8).max(1) * 4)
                .context("Checkpoint tensors are too large")?;
            let values = decode(tensor.dtype(), tensor.data())?;
            weights.insert(name.to_owned(), Weight { shape, values });
        }
        if let Some(fields) = header.metadata() {
            for (key, value) in fields {
                if key.contains('.')
                    && let Some(weight) = weights.get(value)
                {
                    if weights.contains_key(key) {
                        continue;
                    }
                    remaining = remaining
                        .checked_sub(weight.values.len() * 4)
                        .context("Checkpoint tensor aliases are too large")?;
                    let alias = Weight {
                        shape: weight.shape.clone(),
                        values: weight.values.clone(),
                    };
                    weights.entry(key.clone()).or_insert(alias);
                } else {
                    let parsed = match key.as_str() {
                        "config" | "params" | "speaker_info" | "f0" | "embedder_output_layer" => {
                            serde_json::from_str(value).unwrap_or_else(|_| json!(value))
                        }
                        _ => json!(value),
                    };
                    metadata.insert(key.clone(), parsed);
                }
            }
        }
        Ok(Self { metadata, weights })
    }

    fn pytorch(mut file: File) -> Result<Self> {
        let mut signature = [0; 4];
        file.read_exact(&mut signature)?;
        file.seek(SeekFrom::Start(0))?;
        if signature != *b"PK\x03\x04" {
            return Self::legacy_pytorch(file);
        }
        let mut archive = ZipArchive::new(file).context("Expected a PyTorch ZIP checkpoint")?;
        let root = archive
            .file_names()
            .find_map(|name| name.ok()?.strip_suffix("/data.pkl").map(str::to_owned))
            .context("PyTorch archive is missing data.pkl")?;
        if let Ok(mut member) = archive.by_name(&format!("{root}/byteorder")) {
            let mut order = String::new();
            member.by_ref().take(16).read_to_string(&mut order)?;
            ensure!(order == "little", "Unsupported PyTorch byte order");
        }
        let data = read_member(&mut archive, &format!("{root}/data.pkl"), MAX_PICKLE)?;
        let ops = pickle_record(&mut data.as_slice())?;
        let value = pickle_value(&ops)?;
        Self::read_checkpoint(&value, |key, expected| {
            read_member(&mut archive, &format!("{root}/data/{key}"), expected).map(Cow::Owned)
        })
    }

    fn legacy_pytorch(file: File) -> Result<Self> {
        let mut data = Vec::new();
        file.take(MAX_CHECKPOINT as u64 + 1)
            .read_to_end(&mut data)?;
        ensure!(data.len() <= MAX_CHECKPOINT, "Checkpoint is too large");
        let rest = &mut data.as_slice();
        let magic = pickle_record(rest)?;
        const MAGIC: [u8; 10] = [0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];
        ensure!(
            magic
                .iter()
                .any(|op| matches!(op, PickleOp::LONG1(bytes) if *bytes == MAGIC)),
            "Unsupported PyTorch checkpoint format"
        );
        let protocol = pickle_record(rest)?;
        ensure!(
            matches!(pickle_value(&protocol)?, Pickle::Int(1001)),
            "Unsupported legacy PyTorch format"
        );
        let system = pickle_record(rest)?;
        let system = pickle_value(&system)?;
        ensure!(
            to_json(&system).is_some_and(|info| info["little_endian"] == true),
            "Unsupported legacy PyTorch byte order"
        );
        let ops = pickle_record(rest)?;
        let value = pickle_value(&ops)?;
        let storage_order = pickle_record(rest)?;
        let Pickle::Seq(SequenceType::List, ordered) = pickle_value(&storage_order)? else {
            bail!("Invalid legacy PyTorch storage order")
        };

        let fields = dictionary(&value)?;
        let container = tensor_container(&fields);
        let tensors = if let Some(container) = container {
            dictionary(container)?
        } else {
            fields
        };
        let mut specs = BTreeMap::new();
        for (_, tensor) in tensors {
            if let Ok((key, dtype, count)) = tensor_storage(tensor) {
                specs.insert(key, (dtype.bitsize() / 8, count));
            }
        }
        let mut files = BTreeMap::new();
        for item in ordered {
            let Pickle::String(key) = item else {
                bail!("Invalid legacy PyTorch storage key")
            };
            let &(width, expected) = specs.get(key).context("Unknown legacy PyTorch storage")?;
            let (prefix, bytes) = rest
                .split_at_checked(8)
                .context("Missing legacy PyTorch storage length")?;
            let length = usize::try_from(u64::from_le_bytes(prefix.try_into().unwrap()))?;
            ensure!(length == expected, "Legacy PyTorch storage length mismatch");
            let bytes_len = length
                .checked_mul(width)
                .context("Legacy tensor size overflow")?;
            let (storage, remaining) = bytes
                .split_at_checked(bytes_len)
                .context("Truncated legacy PyTorch storage")?;
            files.insert(key, storage);
            *rest = remaining;
        }
        Self::read_checkpoint(&value, |key, _| {
            files
                .get(key)
                .copied()
                .map(Cow::Borrowed)
                .context("Legacy checkpoint tensor is missing")
        })
    }

    fn read_checkpoint<'data>(
        value: &Pickle<'_>,
        mut load: impl FnMut(&str, usize) -> Result<Cow<'data, [u8]>>,
    ) -> Result<Self> {
        let fields = dictionary(value)?;
        let mut metadata = BTreeMap::new();
        let mut weights = BTreeMap::new();
        let mut remaining = MAX_CHECKPOINT;
        let container = tensor_container(&fields);
        let tensors = if let Some(container) = container {
            dictionary(container)?
        } else {
            fields.clone()
        };
        for (name, tensor) in tensors {
            if ignored_weight(&name) {
                continue;
            }
            if container.is_none() && !matches!(tensor, Pickle::Global(_, _)) {
                continue;
            }
            let weight = read_torch_weight(tensor, &mut remaining, &mut load)
                .with_context(|| format!("Reading tensor {name}"))?;
            weights.insert(name.into_owned(), weight);
        }
        if container.is_some() {
            for (key, value) in fields {
                if !matches!(key.as_ref(), "weight" | "state_dict" | "model")
                    && let Some(value) = to_json(value)
                {
                    metadata.insert(key.into_owned(), value);
                }
            }
        }
        ensure!(!weights.is_empty(), "Checkpoint has no RVC weights");
        Ok(Self { metadata, weights })
    }

    pub fn weight(&self, name: &str) -> Result<&Weight> {
        self.weights
            .get(name)
            .with_context(|| format!("Checkpoint is missing {name}"))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let tensors = self
            .weights
            .iter()
            .map(|(name, weight)| {
                let shape: Vec<_> = weight.shape.iter().map(|&n| n as usize).collect();
                let bytes: Vec<_> = weight.values.iter().flat_map(|v| v.to_le_bytes()).collect();
                (name, (shape, bytes))
            })
            .collect::<Vec<_>>();
        let views = tensors
            .iter()
            .map(|(name, (shape, data))| {
                Ok((*name, TensorView::new(Dtype::F32, shape.clone(), data)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let metadata = self
            .metadata
            .iter()
            .filter(|(_, value)| !value.is_null())
            .map(|(key, value)| {
                (
                    key.clone(),
                    value
                        .as_str()
                        .map_or_else(|| value.to_string(), str::to_owned),
                )
            })
            .collect();
        let bytes = safetensors::tensor::serialize(views, Some(metadata))?;
        write_new(path, &bytes)
    }

    pub fn merge(inputs: &[(impl AsRef<Path>, f32)]) -> Result<Self> {
        let mut active = inputs.iter().filter(|(_, strength)| *strength != 0.0);
        let total: f32 = active.clone().map(|(_, strength)| strength).sum();
        ensure!(
            total.is_finite() && total != 0.0,
            "Merge strengths must have a finite, nonzero sum"
        );
        let (path, strength) = active.next().context("Select at least one checkpoint")?;
        let mut merged = Self::open(path.as_ref())?;
        for weight in merged.weights.values_mut() {
            for value in &mut weight.values {
                *value *= strength / total;
            }
        }
        for (path, strength) in active {
            let next = Self::open(path.as_ref())?;
            ensure!(
                merged.weights.len() == next.weights.len(),
                "Model weights are incompatible"
            );
            for (name, weight) in &mut merged.weights {
                let other = next.weight(name)?;
                ensure!(weight.shape == other.shape, "Incompatible shape for {name}");
                for (value, other) in weight.values.iter_mut().zip(&other.values) {
                    *value += other * (strength / total);
                }
            }
            merged.metadata = next.metadata;
        }
        Ok(merged)
    }

    pub fn save_pytorch(&self, path: &Path) -> Result<()> {
        let file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        if let Err(error) = self.write_pytorch(ZipWriter::new(file)) {
            let _ = fs::remove_file(path);
            return Err(error);
        }
        Ok(())
    }

    fn write_pytorch(&self, mut zip: ZipWriter<File>) -> Result<()> {
        let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        // Protocol 2 opcodes used by ordinary torch.save files. The only global
        // in the written tensor record is PyTorch's standard tensor constructor.
        let mut pickle = vec![0x80, 2, b'}', b'('];
        pickle_string(&mut pickle, "weight");
        pickle.extend_from_slice(b"}(");
        for (id, (name, weight)) in self.weights.iter().enumerate() {
            pickle_string(&mut pickle, name);
            pickle.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n(");
            pickle.push(b'(');
            pickle_string(&mut pickle, "storage");
            pickle.extend_from_slice(b"ctorch\nFloatStorage\n");
            pickle_string(&mut pickle, &id.to_string());
            pickle_string(&mut pickle, "cpu");
            pickle_int(&mut pickle, i32::try_from(weight.values.len())?);
            pickle.extend_from_slice(b"tQ");
            pickle_int(&mut pickle, 0);
            let mut strides = vec![1; weight.shape.len()];
            let mut stride = 1;
            for (dim, step) in weight.shape.iter().zip(&mut strides).rev() {
                *step = stride;
                stride *= dim;
            }
            for dims in [&weight.shape, &strides] {
                pickle.push(b'(');
                for &dim in dims {
                    pickle_int(&mut pickle, i32::try_from(dim)?);
                }
                pickle.push(b't');
            }
            pickle.extend_from_slice(b"\x89}tR");
            zip.start_file(format!("archive/data/{id}"), opts)?;
            let bytes: Vec<_> = weight.values.iter().flat_map(|v| v.to_le_bytes()).collect();
            zip.write_all(&bytes)?;
        }
        pickle.push(b'u');
        for (key, value) in &self.metadata {
            pickle_string(&mut pickle, key);
            pickle_json(&mut pickle, value)?;
        }
        pickle.extend_from_slice(b"u.");
        for (name, data) in [
            ("data.pkl", pickle.as_slice()),
            ("byteorder", b"little"),
            ("version", b"3\n"),
        ] {
            zip.start_file(format!("archive/{name}"), opts)?;
            zip.write_all(data)?;
        }
        zip.finish()?;
        Ok(())
    }
}

fn tensor_container<'p, 'data>(fields: &[Entry<'p, 'data>]) -> Option<&'p Pickle<'data>> {
    ["weight", "state_dict", "model"].iter().find_map(|key| {
        fields
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| *value)
    })
}

fn pickle_record<'data>(data: &mut &'data [u8]) -> Result<Vec<PickleOp<'data>>> {
    let start = data.len();
    let mut ops = Vec::new();
    loop {
        ensure!(
            start - data.len() < MAX_PICKLE && ops.len() < 500_000,
            "Checkpoint pickle exceeds size limits"
        );
        let (remaining, op) = repugnant_pickle::parsers::parse_op::<nom::error::Error<_>>(data)
            .map_err(|_| anyhow::anyhow!("Invalid PyTorch checkpoint pickle"))?;
        *data = remaining;
        let done = matches!(op, PickleOp::STOP);
        ops.push(op);
        if done {
            return Ok(ops);
        }
    }
}

fn pickle_value<'data>(ops: &'data [PickleOp<'data>]) -> Result<Pickle<'data>> {
    let (values, memo) = repugnant_pickle::evaluate(ops, false)?;
    resolve_pickle(
        values.last().context("Empty checkpoint")?,
        &memo,
        0,
        &mut 500_000,
    )
}

fn ignored_weight(name: &str) -> bool {
    name.starts_with("enc_q.") || name.ends_with(".num_batches_tracked")
}

fn resolve_pickle<'data>(
    value: &Pickle<'data>,
    memo: &PickleMemo<'data>,
    depth: usize,
    remaining: &mut usize,
) -> Result<Pickle<'data>> {
    ensure!(
        depth <= 64 && *remaining > 0,
        "Checkpoint pickle exceeds nesting or reference limits"
    );
    *remaining -= 1;
    let mut resolve = |value| resolve_pickle(value, memo, depth + 1, remaining);
    Ok(match value {
        Pickle::Ref(index) => resolve(memo.0.get(index).context("Invalid pickle reference")?)?,
        Pickle::Build(value, _) => resolve(value)?,
        Pickle::Global(call, args) => {
            let call = Box::new(resolve(call)?);
            let args = args.iter().map(resolve).collect::<Result<_>>()?;
            Pickle::Global(call, args)
        }
        Pickle::PersId(storage) => Pickle::PersId(Box::new(resolve(storage)?)),
        Pickle::Seq(kind, items) => Pickle::Seq(
            kind.clone(),
            items.iter().map(resolve).collect::<Result<_>>()?,
        ),
        Pickle::App(_, _) | Pickle::Object(_, _) => Pickle::None,
        _ => repugnant_pickle::value::fix_value(value.clone())?,
    })
}

fn pickle_string(pickle: &mut Vec<u8>, text: &str) {
    pickle.push(b'X');
    pickle.extend_from_slice(&(text.len() as u32).to_le_bytes());
    pickle.extend_from_slice(text.as_bytes());
}

fn pickle_int(pickle: &mut Vec<u8>, value: i32) {
    if let Ok(n) = u8::try_from(value) {
        pickle.extend_from_slice(&[b'K', n]);
    } else {
        pickle.push(b'J');
        pickle.extend_from_slice(&value.to_le_bytes());
    }
}

fn pickle_json(pickle: &mut Vec<u8>, value: &Value) -> Result<()> {
    match value {
        Value::Null => pickle.push(b'N'),
        Value::Bool(value) => pickle.push(if *value { 0x88 } else { 0x89 }),
        Value::String(text) => pickle_string(pickle, text),
        Value::Number(value) => match value.as_i64() {
            Some(value) => pickle_int(pickle, i32::try_from(value)?),
            None => {
                pickle.push(b'G');
                pickle.extend_from_slice(
                    &value
                        .as_f64()
                        .context("Invalid numeric metadata")?
                        .to_be_bytes(),
                );
            }
        },
        Value::Array(items) => {
            pickle.push(b']');
            if !items.is_empty() {
                pickle.push(b'(');
                for value in items {
                    pickle_json(pickle, value)?;
                }
                pickle.push(b'e');
            }
        }
        Value::Object(fields) => {
            pickle.push(b'}');
            if !fields.is_empty() {
                pickle.push(b'(');
                for (key, value) in fields {
                    pickle_string(pickle, key);
                    pickle_json(pickle, value)?;
                }
                pickle.push(b'u');
            }
        }
    }
    Ok(())
}

fn global(value: &Pickle<'_>, module: &str, name: &str) -> bool {
    match value {
        Pickle::Raw(op) => matches!(&**op, PickleOp::GLOBAL(m, n) if *m == module && *n == name),
        Pickle::Global(tuple, args) if args.is_empty() => {
            matches!(tuple.as_ref(), Pickle::Seq(SequenceType::Tuple, parts)
                if matches!(parts.as_slice(), [Pickle::String(n), Pickle::String(m)] if *m == module && *n == name))
        }
        _ => false,
    }
}

type Entry<'p, 'data> = (Cow<'data, str>, &'p Pickle<'data>);

fn dictionary<'p, 'data>(value: &'p Pickle<'data>) -> Result<Vec<Entry<'p, 'data>>> {
    let items = match value {
        Pickle::Build(value, _) => return dictionary(value),
        Pickle::Seq(SequenceType::Dict, items) => items.as_slice(),
        Pickle::Global(call, items) if global(call, "collections", "OrderedDict") => {
            match items.as_slice() {
                [_, Pickle::Seq(SequenceType::Tuple, items), ..] => items.as_slice(),
                [_] => &[],
                _ => bail!("Invalid checkpoint OrderedDict"),
            }
        }
        _ => bail!("Expected a checkpoint dictionary"),
    };
    fn collect<'p, 'data>(
        items: &'p [Pickle<'data>],
        output: &mut Vec<Entry<'p, 'data>>,
    ) -> Result<()> {
        for item in items {
            match item {
                Pickle::Seq(SequenceType::Tuple, pair) => match pair.as_slice() {
                    [Pickle::String(key), value] => output.push((Cow::Borrowed(key), value)),
                    [Pickle::Int(key), value] => output.push((Cow::Owned(key.to_string()), value)),
                    _ => collect(pair, output)?,
                },
                _ => bail!("Invalid checkpoint dictionary entry"),
            }
        }
        Ok(())
    }
    let mut output = Vec::new();
    collect(items, &mut output)?;
    Ok(output)
}

fn to_json(value: &Pickle<'_>) -> Option<Value> {
    Some(match value {
        Pickle::String(value) => json!(value),
        Pickle::Int(value) => json!(value),
        Pickle::Float(value) => json!(value),
        Pickle::Bool(value) => json!(value),
        Pickle::None => Value::Null,
        Pickle::Seq(SequenceType::Tuple | SequenceType::List, items) => {
            Value::Array(items.iter().map(to_json).collect::<Option<_>>()?)
        }
        _ => Value::Object(
            dictionary(value)
                .ok()?
                .into_iter()
                .filter_map(|(k, v)| Some((k.into_owned(), to_json(v)?)))
                .collect(),
        ),
    })
}

fn read_member(archive: &mut ZipArchive<File>, path: &str, limit: usize) -> Result<Vec<u8>> {
    let mut member = archive.by_name(path)?;
    let len = usize::try_from(member.size())?;
    ensure!(len <= limit, "Checkpoint member is too large");
    let mut data = Vec::with_capacity(len);
    member
        .by_ref()
        .take(len as u64 + 1)
        .read_to_end(&mut data)?;
    ensure!(data.len() == len, "Checkpoint member length mismatch");
    Ok(data)
}

fn tensor_args<'p, 'data>(value: &'p Pickle<'data>) -> Result<&'p [Pickle<'data>]> {
    let Pickle::Global(call, args) = value else {
        bail!("Expected a PyTorch tensor")
    };
    ensure!(
        ["_rebuild_tensor", "_rebuild_tensor_v2"]
            .iter()
            .any(|name| global(call, "torch._utils", name)),
        "Unsupported PyTorch tensor constructor"
    );
    let [Pickle::Seq(SequenceType::Tuple, args)] = args.as_slice() else {
        bail!("Invalid tensor arguments")
    };
    Ok(args)
}

fn tensor_storage<'data>(value: &Pickle<'data>) -> Result<(&'data str, Dtype, usize)> {
    let [Pickle::PersId(storage), ..] = tensor_args(value)? else {
        bail!("Invalid tensor storage reference")
    };
    let Pickle::Seq(_, storage) = storage.as_ref() else {
        bail!("Invalid storage ID")
    };
    let [
        Pickle::String("storage"),
        kind,
        Pickle::String(key),
        Pickle::String(_),
        Pickle::Int(storage_len),
        ..,
    ] = storage.as_slice()
    else {
        bail!("Invalid storage fields")
    };
    let dtype = [
        ("HalfStorage", Dtype::F16),
        ("BFloat16Storage", Dtype::BF16),
        ("FloatStorage", Dtype::F32),
        ("DoubleStorage", Dtype::F64),
        ("LongStorage", Dtype::I64),
        ("IntStorage", Dtype::I32),
        ("ShortStorage", Dtype::I16),
        ("ByteStorage", Dtype::U8),
        ("CharStorage", Dtype::I8),
        ("BoolStorage", Dtype::BOOL),
    ]
    .into_iter()
    .find_map(|(name, dtype)| global(kind, "torch", name).then_some(dtype))
    .context("Unsupported PyTorch storage")?;
    ensure!(
        !key.is_empty() && key.bytes().all(|b| b.is_ascii_digit()),
        "Invalid storage key"
    );
    Ok((*key, dtype, usize::try_from(*storage_len)?))
}

fn read_torch_weight<'data>(
    value: &Pickle<'_>,
    remaining: &mut usize,
    mut load: impl FnMut(&str, usize) -> Result<Cow<'data, [u8]>>,
) -> Result<Weight> {
    let (key, dtype, storage_len) = tensor_storage(value)?;
    let [
        _,
        Pickle::Int(offset),
        Pickle::Seq(_, shape),
        Pickle::Seq(_, strides),
        ..,
    ] = tensor_args(value)?
    else {
        bail!("Invalid tensor offset or shape")
    };
    let dimensions = |values: &[Pickle<'_>]| -> Result<Vec<usize>> {
        values
            .iter()
            .map(|value| {
                if let Pickle::Int(n) = value {
                    Ok(usize::try_from(*n)?)
                } else {
                    bail!("Invalid tensor dimension")
                }
            })
            .collect()
    };
    let shape = dimensions(shape)?;
    let stride = dimensions(strides)?;
    ensure!(
        shape.len() == stride.len() && shape.len() <= 8 && !shape.contains(&0),
        "Invalid tensor rank or dimension"
    );
    let offset = usize::try_from(*offset)?;
    let count = shape
        .iter()
        .try_fold(1_usize, |count, dim| count.checked_mul(*dim))
        .context("Tensor shape overflow")?;
    let bytes = count.checked_mul(4).context("Tensor size overflow")?;
    *remaining = remaining
        .checked_sub(bytes)
        .context("Checkpoint tensors are too large")?;
    let end = shape
        .iter()
        .zip(&stride)
        .try_fold(offset, |last, (dim, step)| {
            last.checked_add((dim - 1).checked_mul(*step)?)
        })
        .context("Tensor offset overflow")?;
    ensure!(end < storage_len, "Tensor exceeds its storage");
    let size = dtype.bitsize() / 8;
    let expected = storage_len
        .checked_mul(size)
        .context("Storage size overflow")?;
    ensure!(
        expected <= MAX_CHECKPOINT,
        "Checkpoint storage is too large"
    );
    let data = load(key, expected)?;
    ensure!(data.len() == expected, "Tensor storage length mismatch");
    let values = if end - offset + 1 == count
        && shape
            .iter()
            .zip(&stride)
            .rev()
            .scan(1, |expected, (dim, step)| {
                let contiguous = *step == *expected || *dim == 1;
                *expected *= dim;
                Some(contiguous)
            })
            .all(|v| v)
    {
        decode(dtype, &data[offset * size..(end + 1) * size])?
    } else {
        let decoded = decode(dtype, &data)?;
        (0..count)
            .map(|mut i| {
                let mut index = offset;
                for (dim, step) in shape.iter().zip(&stride).rev() {
                    index += (i % dim) * step;
                    i /= dim;
                }
                decoded[index]
            })
            .collect()
    };
    Ok(Weight {
        shape: shape.into_iter().map(|dim| dim as i64).collect(),
        values,
    })
}

fn decode(dtype: Dtype, data: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        Dtype::F16 => data
            .chunks_exact(2)
            .map(|v| f16::from_le_bytes(v.try_into().unwrap()).to_f32())
            .collect(),
        Dtype::BF16 => data
            .chunks_exact(2)
            .map(|v| bf16::from_le_bytes(v.try_into().unwrap()).to_f32())
            .collect(),
        Dtype::F32 => data
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect(),
        Dtype::F64 => data
            .chunks_exact(8)
            .map(|v| f64::from_le_bytes(v.try_into().unwrap()) as f32)
            .collect(),
        _ => bail!("Unsupported checkpoint weight type {dtype:?}"),
    })
}

pub fn write_new(path: &Path, data: &[u8]) -> Result<()> {
    use std::io::Write;

    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    if let Err(error) = file.write_all(data) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(error.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_and_reads_a_pytorch_checkpoint_without_replacing_files() -> Result<()> {
        let path = std::env::temp_dir().join(format!("vc-rust-{}.pth", uuid::Uuid::new_v4()));
        let original = Checkpoint {
            weights: BTreeMap::from([(
                "emb_g.weight".to_owned(),
                Weight {
                    shape: vec![1, 2],
                    values: vec![-0.25, 0.5],
                },
            )]),
            metadata: BTreeMap::from([("version".to_owned(), json!("v2"))]),
        };
        original.save_pytorch(&path)?;
        let result = Checkpoint::open(&path);
        let protected = original.save_pytorch(&path).is_err();
        fs::remove_file(path)?;
        let restored = result?;
        assert!(protected);
        assert_eq!(restored.metadata, original.metadata);
        assert_eq!(restored.weight("emb_g.weight")?.shape, [1, 2]);
        assert_eq!(restored.weight("emb_g.weight")?.values, [-0.25, 0.5]);
        Ok(())
    }
}
