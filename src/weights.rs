use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use uuid::Uuid;
use xxhash_rust::xxh3::Xxh3;

const ASSETS: &[(&str, &str, &str)] = &[
    (
        "content_vec_500.onnx",
        "https://huggingface.co/wok000/weights_gpl/resolve/c2f3e4a8884dba0995347dfe24dc0ad40acb9eb7/content-vec/contentvec-f.onnx",
        "ab288ca5b540a4a15909a40edf875d1e",
    ),
    (
        "rmvpe.onnx",
        "https://huggingface.co/deiteris/weights/resolve/5040af391eb55d6415a209bfeb3089a866491670/rmvpe_upd.onnx",
        "9c6d7712f84d487ae781b0d7435c269b",
    ),
    (
        "rmvpe.pt",
        "https://huggingface.co/wok000/weights/resolve/4a9dbeb086b66721378b4fb29c84bf94d3e076ec/rmvpe/rmvpe_20231006.pt",
        "7989809b6b54fb33653818e357bcb643",
    ),
    (
        "fcpe.onnx",
        "https://huggingface.co/deiteris/weights/resolve/6abbb0285b1fc154e112b3c002ae63e1c1733d53/fcpe.onnx",
        "6a7b11db05def00053102920d039760f",
    ),
    (
        "fcpe.pt",
        "https://github.com/CNChTu/FCPE/raw/819765c8db719c457f53aaee3238879ab98ed0cd/torchfcpe/assets/fcpe_c_v001.pt",
        "933f1b588409b3945389381a2ab98014",
    ),
    (
        "crepe_onnx_tiny.onnx",
        "https://huggingface.co/wok000/weights/resolve/7a376af24f4f21f9d9e24160ed9d858e8a33bf93/crepe/onnx/tiny.onnx",
        "b509427f6d223152e57ff2aeb1b48300",
    ),
    (
        "crepe_onnx_full.onnx",
        "https://huggingface.co/wok000/weights/resolve/7a376af24f4f21f9d9e24160ed9d858e8a33bf93/crepe/onnx/full.onnx",
        "e9bb11eb5d3557805715077b30aefebc",
    ),
    (
        "crepe_tiny.pth",
        "https://github.com/maxrmorrison/torchcrepe/raw/745670a18bf8c5f1a2f08c910c72433badde3e08/torchcrepe/assets/tiny.pth",
        "eec11d7661587b6b90da7823cf409340",
    ),
    (
        "crepe_full.pth",
        "https://github.com/maxrmorrison/torchcrepe/raw/745670a18bf8c5f1a2f08c910c72433badde3e08/torchcrepe/assets/full.pth",
        "2ab425d128692f27ad5b765f13752333",
    ),
];

const LIMIT: u64 = 512 << 20;

pub fn download_all(folder: &Path) -> Result<()> {
    fs::create_dir_all(folder)?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_global(Some(Duration::from_secs(600)))
        .build()
        .into();
    for (name, url, expected) in ASSETS {
        let path = folder.join(name);
        let expected = u128::from_str_radix(expected, 16)?;
        if path.exists() {
            let existing = digest(File::open(&path)?.take(LIMIT + 1), std::io::sink())?;
            ensure!(
                existing == expected,
                "Existing asset {} differs from the original checksum",
                path.display()
            );
            println!("Verified {name}");
            continue;
        }
        println!("Downloading {name}...");
        let temporary = folder.join(format!(".download-{}", Uuid::new_v4()));
        let result: Result<()> = (|| {
            let mut response = agent
                .get(*url)
                .call()
                .with_context(|| format!("Downloading {name}"))?;
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            let hash = digest(response.body_mut().as_reader().take(LIMIT + 1), file)?;
            ensure!(hash == expected, "Checksum mismatch for {name}");
            fs::hard_link(&temporary, &path)?;
            println!("Saved {name}");
            Ok(())
        })();
        let _ = fs::remove_file(temporary);
        result?;
    }
    Ok(())
}

fn digest(mut input: impl Read, mut output: impl Write) -> Result<u128> {
    let mut hash = Xxh3::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    let mut total = 0_u64;
    loop {
        let count = input.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        ensure!(total <= LIMIT, "Download exceeded the asset size limit");
        output.write_all(&buffer[..count])?;
        hash.update(&buffer[..count]);
    }
    ensure!(total != 0, "Empty model asset");
    output.flush()?;
    Ok(hash.digest128())
}
