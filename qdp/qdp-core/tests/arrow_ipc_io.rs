//
// Licensed to the Apache Software Foundation (ASF) under one or more
// contributor license agreements.  See the NOTICE file distributed with
// this work for additional information regarding copyright ownership.
// The ASF licenses this file to You under the Apache License, Version 2.0
// (the "License"); you may not use this file except in compliance with
// the License.  You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use arrow::array::{
    Array, ArrayRef, FixedSizeListArray, FixedSizeListBuilder, Float32Array, Float32Builder,
    Float64Array, Int32Builder, ListBuilder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ipc::writer::FileWriter as ArrowFileWriter;
use qdp_core::io::read_arrow_ipc_batch;
use qdp_core::reader::{DataReader, NullHandling};
use qdp_core::readers::ArrowIPCReader;
use qdp_core::{MahoutError, Result};
use std::fs::{self, File};
use std::sync::Arc;

#[test]
fn test_read_arrow_ipc_fixed_size_list() {
    let temp_path = "/tmp/test_arrow_ipc_fixed.arrow";
    let num_samples = 10;
    let sample_size = 16;

    // Create test data
    let mut all_values = Vec::new();
    for i in 0..num_samples {
        for j in 0..sample_size {
            all_values.push((i * sample_size + j) as f64);
        }
    }

    // Write Arrow IPC with FixedSizeList format
    let values_array = Float64Array::from(all_values.clone());
    let field = Arc::new(Field::new("item", DataType::Float64, false));
    let list_array =
        FixedSizeListArray::new(field, sample_size as i32, Arc::new(values_array), None);

    let schema = Arc::new(Schema::new(vec![Field::new(
        "data",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float64, false)),
            sample_size as i32,
        ),
        false,
    )]));

    let batch =
        arrow::record_batch::RecordBatch::try_new(schema.clone(), vec![Arc::new(list_array)])
            .unwrap();

    let file = File::create(temp_path).unwrap();
    let mut writer = ArrowFileWriter::try_new(file, &schema).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();

    // Read and verify
    let (data, samples, size) = read_arrow_ipc_batch(temp_path).unwrap();

    assert_eq!(samples, num_samples);
    assert_eq!(size, sample_size);
    assert_eq!(data.len(), num_samples * sample_size);

    for (i, &val) in data.iter().enumerate() {
        assert_eq!(val, i as f64);
    }

    // Cleanup
    fs::remove_file(temp_path).unwrap();
}

#[test]
fn test_read_arrow_ipc_list() {
    let temp_path = "/tmp/test_arrow_ipc_list.arrow";
    let num_samples = 5;
    let sample_size = 8;

    // Create test data with List format
    let mut list_builder =
        arrow::array::ListBuilder::new(Float64Array::builder(num_samples * sample_size));

    for i in 0..num_samples {
        let values: Vec<f64> = (0..sample_size)
            .map(|j| (i * sample_size + j) as f64)
            .collect();
        list_builder.values().append_slice(&values);
        list_builder.append(true);
    }

    let list_array = list_builder.finish();

    let schema = Arc::new(Schema::new(vec![Field::new(
        "data",
        DataType::List(Arc::new(Field::new("item", DataType::Float64, true))),
        false,
    )]));

    let batch =
        arrow::record_batch::RecordBatch::try_new(schema.clone(), vec![Arc::new(list_array)])
            .unwrap();

    let file = File::create(temp_path).unwrap();
    let mut writer = ArrowFileWriter::try_new(file, &schema).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();

    // Read and verify
    let (data, samples, size) = read_arrow_ipc_batch(temp_path).unwrap();

    assert_eq!(samples, num_samples);
    assert_eq!(size, sample_size);
    assert_eq!(data.len(), num_samples * sample_size);

    for (i, &val) in data.iter().enumerate() {
        assert_eq!(val, i as f64);
    }

    // Cleanup
    fs::remove_file(temp_path).unwrap();
}

#[test]
fn test_arrow_ipc_inconsistent_sizes_fails() {
    let temp_path = "/tmp/test_arrow_ipc_inconsistent.arrow";

    // Create data with inconsistent sample sizes
    let mut list_builder = arrow::array::ListBuilder::new(Float64Array::builder(20));

    // First sample: 4 elements
    list_builder.values().append_slice(&[1.0, 2.0, 3.0, 4.0]);
    list_builder.append(true);

    // Second sample: 8 elements (inconsistent!)
    list_builder
        .values()
        .append_slice(&[5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    list_builder.append(true);

    let list_array = list_builder.finish();

    let schema = Arc::new(Schema::new(vec![Field::new(
        "data",
        DataType::List(Arc::new(Field::new("item", DataType::Float64, true))),
        false,
    )]));

    let batch =
        arrow::record_batch::RecordBatch::try_new(schema.clone(), vec![Arc::new(list_array)])
            .unwrap();

    let file = File::create(temp_path).unwrap();
    let mut writer = ArrowFileWriter::try_new(file, &schema).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();

    // Should fail due to inconsistent sizes
    let result = read_arrow_ipc_batch(temp_path);
    assert!(result.is_err());

    // Cleanup
    fs::remove_file(temp_path).unwrap();
}

#[test]
fn test_arrow_ipc_empty_file_fails() {
    let result = read_arrow_ipc_batch("/tmp/nonexistent_arrow_file_12345.arrow");
    assert!(result.is_err());
}

#[test]
fn test_arrow_ipc_large_batch() {
    let temp_path = "/tmp/test_arrow_ipc_large.arrow";
    let num_samples = 100;
    let sample_size = 64;

    // Create large dataset
    let mut all_values = Vec::with_capacity(num_samples * sample_size);
    for i in 0..num_samples {
        for j in 0..sample_size {
            all_values.push((i * sample_size + j) as f64 / (num_samples * sample_size) as f64);
        }
    }

    // Write as FixedSizeList
    let values_array = Float64Array::from(all_values.clone());
    let field = Arc::new(Field::new("item", DataType::Float64, false));
    let list_array =
        FixedSizeListArray::new(field, sample_size as i32, Arc::new(values_array), None);

    let schema = Arc::new(Schema::new(vec![Field::new(
        "data",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float64, false)),
            sample_size as i32,
        ),
        false,
    )]));

    let batch =
        arrow::record_batch::RecordBatch::try_new(schema.clone(), vec![Arc::new(list_array)])
            .unwrap();

    let file = File::create(temp_path).unwrap();
    let mut writer = ArrowFileWriter::try_new(file, &schema).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();

    // Read and verify
    let (data, samples, size) = read_arrow_ipc_batch(temp_path).unwrap();

    assert_eq!(samples, num_samples);
    assert_eq!(size, sample_size);
    assert_eq!(data.len(), all_values.len());

    for i in 0..data.len() {
        assert!((data[i] - all_values[i]).abs() < 1e-10);
    }

    // Cleanup
    fs::remove_file(temp_path).unwrap();
}

/// Writes `array` as the only column of an Arrow IPC file, reads it back and removes the file.
fn round_trip(
    name: &str,
    array: ArrayRef,
    null_handling: NullHandling,
) -> Result<(Vec<f64>, usize, usize)> {
    let path = std::env::temp_dir().join(format!(
        "mahout_arrow_ipc_{}_{}.arrow",
        name,
        std::process::id()
    ));
    let schema = Arc::new(Schema::new(vec![Field::new(
        "data",
        array.data_type().clone(),
        true,
    )]));
    let batch = arrow::record_batch::RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
    let mut writer = ArrowFileWriter::try_new(File::create(&path).unwrap(), &schema).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();

    let result = ArrowIPCReader::new(&path, null_handling)
        .unwrap()
        .read_batch();
    fs::remove_file(&path).unwrap();
    result
}

#[test]
fn test_arrow_ipc_float32_fixed_size_list() {
    // 0.1 is not exact in binary, so this also checks that the f32 value is widened unchanged.
    let values = Float32Array::from(vec![0.1_f32, -2.5, f32::MAX, 4.0]);
    let field = Arc::new(Field::new("item", DataType::Float32, false));
    let array = Arc::new(FixedSizeListArray::new(field, 2, Arc::new(values), None));

    let (data, samples, size) = round_trip("f32_fixed", array, NullHandling::Reject).unwrap();

    assert_eq!(data, vec![0.1_f32 as f64, -2.5, f32::MAX as f64, 4.0]);
    assert_eq!((samples, size), (2, 2));
}

#[test]
fn test_arrow_ipc_float32_list() {
    let mut builder = ListBuilder::new(Float32Builder::new());
    for row in [[0.1_f32, -2.5], [f32::MAX, 4.0]] {
        builder.values().append_slice(&row);
        builder.append(true);
    }

    let array = Arc::new(builder.finish());
    let (data, samples, size) = round_trip("f32_list", array, NullHandling::Reject).unwrap();

    assert_eq!(data, vec![0.1_f32 as f64, -2.5, f32::MAX as f64, 4.0]);
    assert_eq!((samples, size), (2, 2));
}

#[test]
fn test_arrow_ipc_float32_null_values() {
    // [[1, null], [3, 4]]
    let mut fixed = FixedSizeListBuilder::new(Float32Builder::new(), 2);
    let mut list = ListBuilder::new(Float32Builder::new());
    for row in [[Some(1.0_f32), None], [Some(3.0), Some(4.0)]] {
        for value in row {
            fixed.values().append_option(value);
            list.values().append_option(value);
        }
        fixed.append(true);
        list.append(true);
    }
    let arrays: [(&str, ArrayRef); 2] = [
        ("f32_fixed_nulls", Arc::new(fixed.finish())),
        ("f32_list_nulls", Arc::new(list.finish())),
    ];

    for (name, array) in arrays {
        let (data, samples, size) =
            round_trip(name, array.clone(), NullHandling::FillZero).unwrap();
        assert_eq!(data, vec![1.0, 0.0, 3.0, 4.0], "{name}");
        assert_eq!((samples, size), (2, 2), "{name}");

        let err = round_trip(name, array, NullHandling::Reject).unwrap_err();
        assert!(err.to_string().contains("Null value"), "{name}: {err}");
    }
}

#[test]
fn test_arrow_ipc_float32_list_null_rows() {
    // [null, [1, 2], null, [3, null]]
    let mut builder = ListBuilder::new(Float32Builder::new());
    builder.append(false);
    builder.values().append_slice(&[1.0, 2.0]);
    builder.append(true);
    builder.append(false);
    builder.values().append_value(3.0);
    builder.values().append_null();
    builder.append(true);
    let array: ArrayRef = Arc::new(builder.finish());

    let (data, samples, size) =
        round_trip("f32_null_rows", array.clone(), NullHandling::FillZero).unwrap();
    assert_eq!(data, vec![0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 0.0]);
    assert_eq!((samples, size), (4, 2));

    let err = round_trip("f32_null_rows", array, NullHandling::Reject).unwrap_err();
    assert!(err.to_string().contains("Null outer row"), "{err}");
}

#[test]
fn test_arrow_ipc_unsupported_value_type_names_the_type() {
    let mut fixed = FixedSizeListBuilder::new(Int32Builder::new(), 2);
    let mut list = ListBuilder::new(Int32Builder::new());
    let mut list_null_row = ListBuilder::new(Int32Builder::new());
    fixed.values().append_slice(&[1, 2]);
    fixed.append(true);
    list.values().append_slice(&[1, 2]);
    list.append(true);
    list_null_row.values().append_slice(&[1, 2]);
    list_null_row.append(true);
    list_null_row.append(false);
    let arrays: [(&str, ArrayRef); 3] = [
        ("i32_fixed", Arc::new(fixed.finish())),
        ("i32_list", Arc::new(list.finish())),
        ("i32_list_null_row", Arc::new(list_null_row.finish())),
    ];

    for (name, array) in arrays {
        let err = round_trip(name, array, NullHandling::FillZero).unwrap_err();
        assert!(matches!(err, MahoutError::InvalidInput(_)), "{name}: {err}");
        assert!(err.to_string().contains("got Int32"), "{name}: {err}");
    }
}
