// SPDX-License-Identifier: MIT
//! Command-line checkpoint utilities.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use shard_shoggoth::planner::TensorSpec;
use shard_shoggoth::reader::Checkpoint;
use shard_shoggoth::writer::write_checkpoint;
use shard_shoggoth::Result;

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }
    let options = parse_options(&args[2..]);
    match args[1].as_str() {
        "demo" => demo(&options),
        "inspect" => inspect(&options),
        "verify" => verify(&options),
        "extract" => extract(&options),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(shard_shoggoth::Error::input(format!(
            "unknown command {other:?}; run with --help"
        ))),
    }
}

fn demo(options: &HashMap<String, String>) -> Result<()> {
    let path = options
        .get("--index")
        .ok_or_else(|| shard_shoggoth::Error::input("--index PATH is required"))?;
    let max_shard_bytes = options
        .get("--max-shard-bytes")
        .map(|value| value.parse::<u64>())
        .transpose()
        .map_err(|_| shard_shoggoth::Error::input("max-shard-bytes must be an integer"))?
        .unwrap_or(2048);
    let mut embedding_data = Vec::new();
    let mut weight_data = Vec::new();
    for index in 0..64 {
        embedding_data.push(index as f32 * 0.01);
    }
    for index in 0..16 {
        weight_data.push((index as f32 - 7.5) * 0.1);
    }
    let tensors = vec![
        TensorSpec::new("embedding", vec![8, 8], embedding_data)?,
        TensorSpec::new("weight", vec![4, 4], weight_data)?,
        TensorSpec::new("bias", vec![4], vec![0.1, -0.2, 0.3, -0.4])?,
    ];
    write_checkpoint(Path::new(path.as_str()), &tensors, max_shard_bytes)?;
    let checkpoint = Checkpoint::open(Path::new(path.as_str()))?;
    checkpoint.verify()?;
    println!(
        "index={path} generation={} shards={} tensors={}",
        checkpoint.index().generation,
        checkpoint.index().shards,
        checkpoint.entries().len()
    );
    Ok(())
}

fn inspect(options: &HashMap<String, String>) -> Result<()> {
    let checkpoint = open_checkpoint(options)?;
    println!(
        "generation={} shards={} tensors={}",
        checkpoint.index().generation,
        checkpoint.index().shards,
        checkpoint.entries().len()
    );
    for entry in checkpoint.entries() {
        println!(
            "name={} shape={:?} shard={} offset={} bytes={} crc32c={:08x}",
            entry.name, entry.shape, entry.shard, entry.offset, entry.bytes, entry.crc32c
        );
    }
    Ok(())
}

fn verify(options: &HashMap<String, String>) -> Result<()> {
    let checkpoint = open_checkpoint(options)?;
    checkpoint.verify()?;
    println!("verified tensors={}", checkpoint.entries().len());
    Ok(())
}

fn extract(options: &HashMap<String, String>) -> Result<()> {
    let checkpoint = open_checkpoint(options)?;
    let name = options
        .get("--tensor")
        .ok_or_else(|| shard_shoggoth::Error::input("--tensor NAME is required"))?;
    let output = options
        .get("--out")
        .ok_or_else(|| shard_shoggoth::Error::input("--out PATH is required"))?;
    let tensor = checkpoint
        .tensor(name)?
        .ok_or_else(|| shard_shoggoth::Error::input(format!("tensor {name:?} not found")))?;
    let file = File::create(Path::new(output.as_str()))
        .map_err(|error| shard_shoggoth::Error::Io(error.to_string()))?;
    let mut writer = std::io::BufWriter::new(file);
    for value in &tensor.data {
        writer
            .write_all(&value.to_le_bytes())
            .map_err(|error| shard_shoggoth::Error::Io(error.to_string()))?;
    }
    writer
        .flush()
        .map_err(|error| shard_shoggoth::Error::Io(error.to_string()))?;
    println!(
        "tensor={name} shape={:?} values={} saved={output}",
        tensor.shape,
        tensor.data.len()
    );
    Ok(())
}

fn open_checkpoint(options: &HashMap<String, String>) -> Result<Checkpoint> {
    let value = options
        .get("--index")
        .ok_or_else(|| shard_shoggoth::Error::input("--index PATH is required"))?;
    Checkpoint::open(Path::new(value.as_str()))
}

fn parse_options(args: &[String]) -> HashMap<String, String> {
    let mut options = HashMap::new();
    let mut index = 0;
    while index < args.len() {
        if args[index].starts_with("--") && index + 1 < args.len() {
            options.insert(args[index].clone(), args[index + 1].clone());
            index += 2;
        } else {
            index += 1;
        }
    }
    options
}

fn print_usage() {
    println!(
        "\
shard-shoggoth — sharded checkpoint format

USAGE:
  shard-shoggoth <command> [options]

COMMANDS:
  demo      Write a deterministic example checkpoint
  inspect   Print the index and tensor entries
  verify    Validate every tensor CRC32C
  extract   Write one tensor as raw little-endian f32
  help      Show this message

OPTIONS:
  --index PATH           Index file, e.g. checkpoints/model.index
  --max-shard-bytes N    Target shard size for demo (default: 2048)
  --tensor NAME          Tensor to extract
  --out PATH             Output file for extract

Shard files are named <stem>.shard<generation>_<n> next to the index.
The index is renamed into place after all shards are synced."
    );
}
