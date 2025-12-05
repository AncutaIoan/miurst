// src/bin/dump_msgpack.rs
//
// Generic MessagePack inspector for debugging.
// Usage:
//    cargo run --bin dump_msgpack <file.msgpack>
//
// Decodes the MsgPack into rmpv::Value and prints a pretty JSON-formatted view.
//

use anyhow::{Context, Result};
use rmpv::Value;
use std::env;
use std::fs;

fn main() -> Result<()> {
    // Read argument
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: dump_msgpack <path_to_msgpack_file>");
        std::process::exit(1);
    }
    let path = &args[1];

    println!("Reading MessagePack file: {}\n", path);

    // Load bytes
    let data = fs::read(path)
        .with_context(|| format!("Failed to read file: {}", path))?;

    // Decode using rmpv (generic MsgPack Value)
    let value: Value = rmpv::decode::read_value(&mut &data[..])
        .with_context(|| "Failed to decode MessagePack file")?;

    // Convert to JSON for pretty display
    let json = value_to_json(&value);

    println!("{}", serde_json::to_string_pretty(&json)?);

    Ok(())
}

/// Recursively convert rmpv::Value → serde_json::Value for pretty printing.
fn value_to_json(v: &Value) -> serde_json::Value {
    use serde_json::Value as J;

    match v {
        Value::Nil => J::Null,
        Value::Boolean(b) => J::Bool(*b),
        Value::Integer(i) => {
            if let Some(n) = i.as_i64() {
                J::Number(n.into())
            } else if let Some(n) = i.as_u64() {
                J::Number(n.into())
            } else {
                J::String(format!("{}", i))
            }
        }
        Value::F32(f) => J::Number(serde_json::Number::from_f64(*f as f64).unwrap()),
        Value::F64(f) => J::Number(serde_json::Number::from_f64(*f).unwrap()),
        Value::String(s) => J::String(s.as_str().unwrap_or("").to_string()),
        Value::Binary(b) => J::Array(b.iter().map(|x| J::Number((*x).into())).collect()),
        Value::Array(arr) => J::Array(arr.iter().map(value_to_json).collect()),
        Value::Map(map) => {
            let mut obj = serde_json::Map::new();
            for (k, v2) in map {
                let key = match k {
                    Value::String(s) => s.as_str().unwrap_or("").to_string(),
                    Value::Integer(i) => format!("{}", i),
                    Value::F32(f) => format!("{}", f),
                    Value::F64(f) => format!("{}", f),
                    _ => format!("{:?}", k),
                };
                obj.insert(key, value_to_json(v2));
            }
            J::Object(obj)
        }
        Value::Ext(_, data) => {
            J::String(format!("Ext({} bytes)", data.len()))
        }
    }
}
