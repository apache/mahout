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

//! Parquet format reader implementation.

use std::fs::File;
use std::marker::PhantomData;
use std::path::Path;

use arrow::array::{Array, ArrayRef, FixedSizeListArray, ListArray, PrimitiveArray};
use arrow::compute;
use arrow::datatypes::{ArrowPrimitiveType, DataType};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::metadata::ParquetMetaData;

use crate::error::{MahoutError, Result};
use crate::reader::{
    ArrowPrimitive, DataReader, FloatElem, NullHandling, StreamingDataReader,
    handle_primitive_nulls,
};
use crate::readers::{all_null_list_error, zero_width_list_error};

// ---------------------------------------------------------------------------
// Module-level helpers
// ---------------------------------------------------------------------------

/// Reject metadata whose footer `num_rows` disagrees with the row-group sum.
///
/// This only catches an inconsistent footer. Both counts come from the same
/// untrusted footer, so the returned value is a sizing hint, not a bound on how
/// many rows the file will decode; `crate::encoding::ensure_within_capacity`
/// enforces that bound.
fn reconcile_row_count(footer_rows: i64, row_group_rows: i64) -> Result<usize> {
    if footer_rows < 0 || row_group_rows < 0 {
        return Err(MahoutError::InvalidInput(format!(
            "Parquet metadata declares a negative row count (footer {}, row groups {}); \
             refusing to process malformed file",
            footer_rows, row_group_rows
        )));
    }
    if footer_rows != row_group_rows {
        return Err(MahoutError::InvalidInput(format!(
            "Parquet footer num_rows ({}) does not match the sum of row-group row counts \
             ({}); refusing to process potentially malformed file",
            footer_rows, row_group_rows
        )));
    }
    Ok(footer_rows as usize)
}

/// Check each count individually: `{+4, -3}` sums to 1 and would match a footer of 1.
fn sum_row_group_rows(counts: impl IntoIterator<Item = i64>) -> Result<i64> {
    counts.into_iter().try_fold(0i64, |acc, rows| {
        if rows < 0 {
            return Err(MahoutError::InvalidInput(format!(
                "Parquet row group declares a negative row count ({}); refusing to process \
                 malformed file",
                rows
            )));
        }
        acc.checked_add(rows).ok_or_else(|| {
            MahoutError::InvalidInput(
                "Parquet row-group row counts overflow i64; refusing malformed file".to_string(),
            )
        })
    })
}

fn validated_total_rows(metadata: &ParquetMetaData) -> Result<usize> {
    let footer_rows = metadata.file_metadata().num_rows();
    let row_group_rows = sum_row_group_rows(metadata.row_groups().iter().map(|rg| rg.num_rows()))?;
    reconcile_row_count(footer_rows, row_group_rows)
}

fn is_supported_float(dt: &DataType) -> bool {
    matches!(dt, DataType::Float32 | DataType::Float64)
}

fn validate_float_list_schema(field: &arrow::datatypes::Field) -> Result<()> {
    match field.data_type() {
        DataType::List(child_field) => {
            if !is_supported_float(child_field.data_type()) {
                return Err(MahoutError::InvalidInput(format!(
                    "Expected List<Float32> or List<Float64> column, got List<{:?}>",
                    child_field.data_type()
                )));
            }
        }
        DataType::FixedSizeList(child_field, _) => {
            if !is_supported_float(child_field.data_type()) {
                return Err(MahoutError::InvalidInput(format!(
                    "Expected FixedSizeList<Float32> or FixedSizeList<Float64> column, \
                     got FixedSizeList<{:?}>",
                    child_field.data_type()
                )));
            }
        }
        _ => {
            return Err(MahoutError::InvalidInput(format!(
                "Expected List<Float32/Float64> or FixedSizeList<Float32/Float64> column, \
                 got {:?}",
                field.data_type()
            )));
        }
    }
    Ok(())
}

fn validate_float_list_or_scalar_schema(field: &arrow::datatypes::Field) -> Result<()> {
    match field.data_type() {
        DataType::Float32 | DataType::Float64 => Ok(()),
        _ => validate_float_list_schema(field),
    }
}

/// Returns the element DataType from a List, FixedSizeList, or scalar float field.
fn element_dtype(field: &arrow::datatypes::Field) -> Option<DataType> {
    match field.data_type() {
        DataType::List(child) | DataType::FixedSizeList(child, _) => {
            Some(child.data_type().clone())
        }
        dt if is_supported_float(dt) => Some(dt.clone()),
        _ => None,
    }
}

/// Extracts the offset-adjusted flat values slice from a `ListArray`.
///
/// `ListArray::values()` returns the full backing child array; for a sliced
/// `ListArray` the first valid element starts at `offsets[0]`, not index 0.
/// Omitting this adjustment would read stale data outside the array's range.
fn list_flat_values(arr: &ListArray) -> ArrayRef {
    let offsets = arr.offsets();
    let start = offsets[0] as usize;
    let end = offsets[arr.len()] as usize;
    arr.values().slice(start, end - start)
}

/// Extracts the offset-adjusted flat values slice from a `FixedSizeListArray`.
///
/// `FixedSizeListArray::values()` returns the full backing child array; for a sliced
/// array the valid range starts at `offset * value_size`, not at index 0.
fn fixed_size_list_flat_values(arr: &FixedSizeListArray) -> ArrayRef {
    let size = arr.value_length() as usize;
    let start = arr.offset() * size;
    let end = (arr.offset() + arr.len()) * size;
    arr.values().slice(start, end - start)
}

/// Cast `array` to `P::DATA_TYPE` if needed, then append all values to `output`.
///
/// Same dtype → zero-copy extend from the Arrow buffer.
/// Cross dtype (f64→f32) → `arrow::compute::cast` once, then extend.
///   - f64→f32: values outside f32 range become ±Inf; NaN preserved.
fn extend_floats<P: ArrowPrimitiveType>(
    output: &mut Vec<P::Native>,
    array: &dyn Array,
    null_handling: NullHandling,
) -> Result<()>
where
    P::Native: Default,
{
    let target_dt = P::DATA_TYPE;
    let casted;
    let effective: &dyn Array = if array.data_type() == &target_dt {
        array
    } else if is_supported_float(array.data_type()) {
        casted = compute::cast(array, &target_dt).map_err(|e| {
            MahoutError::InvalidInput(format!(
                "Arrow cast {:?}→{:?}: {e}",
                array.data_type(),
                target_dt
            ))
        })?;
        &*casted
    } else {
        return Err(MahoutError::InvalidInput(format!(
            "Expected Float32 or Float64 values, got {:?}",
            array.data_type()
        )));
    };

    let arr = effective
        .as_any()
        .downcast_ref::<PrimitiveArray<P>>()
        .ok_or_else(|| MahoutError::InvalidInput(format!("{:?} downcast failed", target_dt)))?;
    handle_primitive_nulls::<P>(output, arr, null_handling)
}

fn collect_floats<P: ArrowPrimitiveType>(
    array: &dyn Array,
    null_handling: NullHandling,
) -> Result<Vec<P::Native>>
where
    P::Native: Default,
{
    let mut out = Vec::new();
    extend_floats::<P>(&mut out, array, null_handling)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// ParquetReader<T>
// ---------------------------------------------------------------------------

/// Reader for Parquet files containing `List<Float32/Float64>` or
/// `FixedSizeList<Float32/Float64>` columns.
///
/// Generic over `T` (`f32` or `f64`):
/// - same dtype as the file → zero-copy path via `extend_from_slice`
/// - different dtype → `arrow::compute::cast` (f64→f32: overflow → ±Inf; NaN preserved)
pub struct ParquetReader<T: FloatElem = f64> {
    reader: Option<parquet::arrow::arrow_reader::ParquetRecordBatchReader>,
    sample_size: Option<usize>,
    total_rows: usize,
    null_handling: NullHandling,
    _phantom: PhantomData<T>,
}

impl<T: FloatElem> ParquetReader<T> {
    /// Create a new Parquet reader.
    ///
    /// # Arguments
    /// * `path` - Path to the Parquet file
    /// * `batch_size` - Optional batch size for reading (defaults to entire file)
    /// * `null_handling` - Policy for null values (defaults to `FillZero`)
    pub fn new<P: AsRef<Path>>(
        path: P,
        batch_size: Option<usize>,
        null_handling: NullHandling,
    ) -> Result<Self> {
        let path = path.as_ref();

        match path.try_exists() {
            Ok(false) => {
                return Err(MahoutError::Io(format!(
                    "Parquet file not found: {}",
                    path.display()
                )));
            }
            Err(e) => {
                return Err(MahoutError::IoWithSource {
                    message: format!(
                        "Failed to check if Parquet file exists at {}: {}",
                        path.display(),
                        e
                    ),
                    source: e,
                });
            }
            Ok(true) => {}
        }

        let file = File::open(path).map_err(|e| MahoutError::IoWithSource {
            message: format!("Failed to open Parquet file: {}", e),
            source: e,
        })?;

        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| MahoutError::Io(format!("Failed to create Parquet reader: {}", e)))?;

        let schema = builder.schema();
        if schema.fields().len() != 1 {
            return Err(MahoutError::InvalidInput(format!(
                "Expected exactly one column, got {}",
                schema.fields().len()
            )));
        }

        validate_float_list_schema(&schema.fields()[0])?;

        // Warn on f64→f32 narrowing cast: overflow becomes ±Inf with no error.
        if let Some(file_dt) = element_dtype(&schema.fields()[0]) {
            let target_dt = <<T as ArrowPrimitive>::ArrowType as ArrowPrimitiveType>::DATA_TYPE;
            if file_dt == DataType::Float64 && target_dt == DataType::Float32 {
                log::warn!(
                    "Parquet column is Float64 but reading as f32: values outside f32 range \
                     become ±Inf. Use ParquetReader::<f64> to preserve precision."
                );
            }
        }

        let total_rows = validated_total_rows(builder.metadata())?;

        let reader = if let Some(batch_size) = batch_size {
            builder.with_batch_size(batch_size).build()
        } else {
            builder.build()
        }
        .map_err(|e| MahoutError::Io(format!("Failed to build Parquet reader: {}", e)))?;

        Ok(Self {
            reader: Some(reader),
            sample_size: None,
            total_rows,
            null_handling,
            _phantom: PhantomData,
        })
    }
}

impl<T: FloatElem> DataReader<T> for ParquetReader<T> {
    fn read_batch(&mut self) -> Result<(Vec<T>, usize, usize)> {
        let reader = self
            .reader
            .take()
            .ok_or_else(|| MahoutError::InvalidInput("Reader already consumed".to_string()))?;

        let mut all_data: Vec<T> = Vec::new();
        let mut num_samples = 0;
        let mut sample_size: Option<usize> = None;
        let mut deferred_null_rows = 0;

        for batch_result in reader {
            let batch = batch_result
                .map_err(|e| MahoutError::Io(format!("Failed to read Parquet batch: {}", e)))?;

            if batch.num_columns() == 0 {
                return Err(MahoutError::Io("Parquet file has no columns".to_string()));
            }

            let column = batch.column(0);

            match column.data_type() {
                DataType::List(_) => {
                    let list_array =
                        column.as_any().downcast_ref::<ListArray>().ok_or_else(|| {
                            MahoutError::Io("Failed to downcast to ListArray".to_string())
                        })?;

                    // Validate non-null rows have a consistent sample size.
                    // Null outer rows return value_length 0, so they must be skipped here.
                    for i in 0..list_array.len() {
                        if list_array.is_null(i) {
                            continue;
                        }
                        let row_len = list_array.value_length(i) as usize;
                        if let Some(expected) = sample_size {
                            if row_len != expected {
                                return Err(MahoutError::InvalidInput(format!(
                                    "Inconsistent sample sizes: expected {}, got {}",
                                    expected, row_len
                                )));
                            }
                        } else {
                            if row_len == 0 {
                                return Err(zero_width_list_error());
                            }
                            sample_size = Some(row_len);
                            // Both factors come from the file; neither the multiply nor
                            // the allocation may panic.
                            let total_len =
                                row_len.checked_mul(self.total_rows).ok_or_else(|| {
                                    MahoutError::InvalidInput(format!(
                                        "List capacity overflow: {} * {} would overflow usize",
                                        row_len, self.total_rows
                                    ))
                                })?;
                            all_data.try_reserve(total_len).map_err(|e| {
                                MahoutError::MemoryAllocation(format!(
                                    "Failed to reserve {} elements for a List column of {} \
                                     declared rows: {}",
                                    total_len, self.total_rows, e
                                ))
                            })?;
                            // Flush the deferred leading null rows ahead of this batch.
                            let deferred_len =
                                row_len.checked_mul(deferred_null_rows).ok_or_else(|| {
                                    MahoutError::InvalidInput(format!(
                                        "Deferred null row overflow: {} * {} would overflow usize",
                                        row_len, deferred_null_rows
                                    ))
                                })?;
                            all_data.extend(std::iter::repeat_n(T::default(), deferred_len));
                            num_samples += deferred_null_rows;
                            deferred_null_rows = 0;
                        }
                    }

                    if list_array.null_count() == 0 {
                        // Fast path: no null outer rows; use flat buffer.
                        let flat = list_flat_values(list_array);
                        extend_floats::<<T as ArrowPrimitive>::ArrowType>(
                            &mut all_data,
                            &*flat,
                            self.null_handling,
                        )?;
                        num_samples += list_array.len();
                    } else {
                        // Null outer rows present; handle per NullHandling policy.
                        for i in 0..list_array.len() {
                            if list_array.is_null(i) {
                                match self.null_handling {
                                    NullHandling::Reject => {
                                        return Err(MahoutError::InvalidInput(
                                            "Null outer row in List column. Use \
                                             NullHandling::FillZero to replace with zeros, \
                                             or clean the data at the source."
                                                .to_string(),
                                        ));
                                    }
                                    NullHandling::FillZero => match sample_size {
                                        Some(ss) => {
                                            all_data.extend(std::iter::repeat_n(T::default(), ss));
                                            num_samples += 1;
                                        }
                                        None => deferred_null_rows += 1,
                                    },
                                }
                            } else {
                                let row = list_array.value(i);
                                extend_floats::<<T as ArrowPrimitive>::ArrowType>(
                                    &mut all_data,
                                    &*row,
                                    self.null_handling,
                                )?;
                                num_samples += 1;
                            }
                        }
                    }
                }
                DataType::FixedSizeList(_, size) => {
                    let list_array = column
                        .as_any()
                        .downcast_ref::<FixedSizeListArray>()
                        .ok_or_else(|| {
                            MahoutError::Io("Failed to downcast to FixedSizeListArray".to_string())
                        })?;

                    let current_size = *size as usize;

                    if sample_size.is_none() {
                        sample_size = Some(current_size);
                        let batch_len =
                            current_size.checked_mul(batch.num_rows()).ok_or_else(|| {
                                MahoutError::InvalidInput(format!(
                                    "FixedSizeList capacity overflow: {} * {} would overflow usize",
                                    current_size,
                                    batch.num_rows()
                                ))
                            })?;
                        all_data.reserve(batch_len);
                    }

                    let flat = fixed_size_list_flat_values(list_array);
                    extend_floats::<<T as ArrowPrimitive>::ArrowType>(
                        &mut all_data,
                        &*flat,
                        self.null_handling,
                    )?;
                    num_samples += list_array.len();
                }
                _ => {
                    return Err(MahoutError::InvalidInput(format!(
                        "Expected List<Float32/Float64> or FixedSizeList<Float32/Float64>, \
                         got {:?}",
                        column.data_type()
                    )));
                }
            }
        }

        if deferred_null_rows > 0 {
            return Err(all_null_list_error());
        }

        let sample_size = sample_size
            .ok_or_else(|| MahoutError::Io("Parquet file contains no data".to_string()))?;

        self.sample_size = Some(sample_size);

        Ok((all_data, num_samples, sample_size))
    }

    fn get_sample_size(&self) -> Option<usize> {
        self.sample_size
    }

    fn get_num_samples(&self) -> Option<usize> {
        Some(self.total_rows)
    }
}

// ---------------------------------------------------------------------------
// ParquetStreamingReader<T>
// ---------------------------------------------------------------------------

/// Streaming Parquet reader for `List<Float32/Float64>` and
/// `FixedSizeList<Float32/Float64>` columns.
///
/// Reads Parquet files in chunks without loading the entire file into memory.
/// Supports efficient streaming for large files via the Producer-Consumer pattern.
pub struct ParquetStreamingReader<T: FloatElem = f64> {
    reader: parquet::arrow::arrow_reader::ParquetRecordBatchReader,
    sample_size: Option<usize>,
    leftover_data: Vec<T>,
    leftover_cursor: usize,
    /// Leading all-null `List` rows read before any non-null row fixed the sample size.
    deferred_null_rows: usize,
    pub total_rows: usize,
    null_handling: NullHandling,
    _phantom: PhantomData<T>,
}

impl<T: FloatElem> ParquetStreamingReader<T> {
    /// Create a new streaming Parquet reader.
    ///
    /// # Arguments
    /// * `path` - Path to the Parquet file
    /// * `batch_size` - Optional batch size (defaults to 2048)
    /// * `null_handling` - Policy for null values (defaults to `FillZero`)
    pub fn new<P: AsRef<Path>>(
        path: P,
        batch_size: Option<usize>,
        null_handling: NullHandling,
    ) -> Result<Self> {
        let path = path.as_ref();

        match path.try_exists() {
            Ok(false) => {
                return Err(MahoutError::Io(format!(
                    "Parquet file not found: {}",
                    path.display()
                )));
            }
            Err(e) => {
                return Err(MahoutError::IoWithSource {
                    message: format!(
                        "Failed to check if Parquet file exists at {}: {}",
                        path.display(),
                        e
                    ),
                    source: e,
                });
            }
            Ok(true) => {}
        }

        let file = File::open(path).map_err(|e| MahoutError::IoWithSource {
            message: format!("Failed to open Parquet file: {}", e),
            source: e,
        })?;

        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| MahoutError::Io(format!("Failed to create Parquet reader: {}", e)))?;

        let schema = builder.schema();
        if schema.fields().len() != 1 {
            return Err(MahoutError::InvalidInput(format!(
                "Expected exactly one column, got {}",
                schema.fields().len()
            )));
        }

        validate_float_list_or_scalar_schema(&schema.fields()[0])?;

        // Warn on f64→f32 narrowing cast: overflow becomes ±Inf with no error.
        if let Some(file_dt) = element_dtype(&schema.fields()[0]) {
            let target_dt = <<T as ArrowPrimitive>::ArrowType as ArrowPrimitiveType>::DATA_TYPE;
            if file_dt == DataType::Float64 && target_dt == DataType::Float32 {
                log::warn!(
                    "ParquetStreamingReader: Float64 column cast to f32 — values outside \
                     f32 range become ±Inf. Use ParquetStreamingReader::<f64> to preserve \
                     precision."
                );
            }
        }

        let total_rows = validated_total_rows(builder.metadata())?;

        let batch_size = batch_size.unwrap_or(2048);
        let reader = builder
            .with_batch_size(batch_size)
            .build()
            .map_err(|e| MahoutError::Io(format!("Failed to build Parquet reader: {}", e)))?;

        Ok(Self {
            reader,
            sample_size: None,
            leftover_data: Vec::new(),
            leftover_cursor: 0,
            deferred_null_rows: 0,
            total_rows,
            null_handling,
            _phantom: PhantomData,
        })
    }

    /// Get the sample size (number of elements per sample).
    pub fn get_sample_size(&self) -> Option<usize> {
        self.sample_size
    }

    /// Write as many deferred leading null rows into `buffer` as fit, as whole
    /// zero samples, and return the element count. Runs before `drain_leftover`:
    /// deferred rows precede everything `leftover_data` can hold.
    fn drain_deferred(&mut self, buffer: &mut [T], written: usize, limit: usize) -> usize {
        let Some(sample_size) = self.sample_size else {
            return 0;
        };
        // Only the `List` arm defers rows, and it rejects a zero-width row first.
        debug_assert!(
            sample_size > 0,
            "deferred null rows with a zero-width sample"
        );
        if self.deferred_null_rows == 0 || written >= limit {
            return 0;
        }
        let Some(room) = (limit - written).checked_div(sample_size) else {
            return 0;
        };
        let rows = room.min(self.deferred_null_rows);
        let len = rows * sample_size;
        buffer[written..written + len].fill(T::default());
        self.deferred_null_rows -= rows;
        len
    }

    /// Copy as much of `leftover_data` into `buffer` as fits and return the
    /// element count. Refuses to run while deferred rows are outstanding.
    fn drain_leftover(&mut self, buffer: &mut [T], written: usize, limit: usize) -> usize {
        if self.sample_size.is_none() || self.deferred_null_rows > 0 || written >= limit {
            return 0;
        }
        let available = self.leftover_data.len() - self.leftover_cursor;
        if available == 0 {
            return 0;
        }
        let to_copy = available.min(limit - written);
        buffer[written..written + to_copy].copy_from_slice(
            &self.leftover_data[self.leftover_cursor..self.leftover_cursor + to_copy],
        );
        self.leftover_cursor += to_copy;
        if self.leftover_cursor == self.leftover_data.len() {
            self.leftover_data.clear();
            self.leftover_cursor = 0;
        }
        to_copy
    }
}

impl<T: FloatElem> DataReader<T> for ParquetStreamingReader<T> {
    fn read_batch(&mut self) -> Result<(Vec<T>, usize, usize)> {
        let mut all_data = Vec::new();
        let mut num_samples = 0;

        // Hoist buffer out of the loop to avoid re-allocating 1M elements per iteration.
        let mut buffer = vec![T::default(); 1024 * 1024];
        loop {
            let written = self.fill_buffer(&mut buffer)?;
            if written == 0 {
                match self.sample_size {
                    // One sample is larger than the buffer: grow it and try again.
                    Some(sample_size) if self.has_pending_sample() => {
                        buffer.resize(sample_size, T::default());
                        continue;
                    }
                    _ => break,
                }
            }
            all_data.extend_from_slice(&buffer[..written]);
            num_samples += written / self.sample_size.unwrap_or(1).max(1);
        }

        let sample_size = self
            .sample_size
            .ok_or_else(|| MahoutError::Io("No data read from Parquet file".to_string()))?;

        Ok((all_data, num_samples, sample_size))
    }

    fn get_sample_size(&self) -> Option<usize> {
        self.sample_size
    }

    fn get_num_samples(&self) -> Option<usize> {
        Some(self.total_rows)
    }
}

impl<T: FloatElem> ParquetStreamingReader<T> {
    /// Whether a decoded sample of known size is waiting to be written.
    fn has_pending_sample(&self) -> bool {
        self.sample_size.is_some()
            && (self.deferred_null_rows > 0 || self.leftover_cursor < self.leftover_data.len())
    }

    /// Write as many whole samples into `buffer` as fit and return the element
    /// count. Returns 0 at the end of the file, and also when `buffer` is smaller
    /// than one sample; `has_pending_sample` is true only in the second case.
    fn fill_buffer(&mut self, buffer: &mut [T]) -> Result<usize> {
        let mut written = 0;
        let buf_cap = buffer.len();
        let calc_limit = |ss: usize| -> usize {
            buf_cap
                .checked_div(ss)
                .map(|chunks| chunks * ss)
                .unwrap_or(buf_cap)
        };
        let mut limit = self.sample_size.map_or(buf_cap, calc_limit);

        written += self.drain_deferred(buffer, written, limit);
        written += self.drain_leftover(buffer, written, limit);

        // A zero limit means no sample fits. Still decode one batch, so that a waiting
        // sample can be told apart from the end of the file.
        while written < limit || (limit == 0 && !self.has_pending_sample()) {
            match self.reader.next() {
                Some(Ok(batch)) => {
                    if batch.num_columns() == 0 {
                        continue;
                    }
                    let column = batch.column(0);

                    let (current_sample_size, batch_values) = match column.data_type() {
                        DataType::List(_) => {
                            let list_array =
                                column.as_any().downcast_ref::<ListArray>().ok_or_else(|| {
                                    MahoutError::Io("Failed to downcast to ListArray".to_string())
                                })?;

                            if list_array.is_empty() {
                                continue;
                            }

                            // Find sample_size from the first non-null row.
                            // Null outer rows return value_length 0 and must be skipped.
                            let first_non_null =
                                (0..list_array.len()).find(|&i| !list_array.is_null(i));
                            let current_sample_size = match first_non_null {
                                Some(i) => list_array.value_length(i) as usize,
                                None => match self.sample_size {
                                    // All rows null but sample_size known from an earlier batch.
                                    Some(ss) => ss,
                                    // All rows null and sample_size unknown.
                                    None => {
                                        if self.null_handling == NullHandling::Reject {
                                            return Err(MahoutError::InvalidInput(
                                                "Null outer row in List column. Use \
                                                 NullHandling::FillZero to replace with \
                                                 zeros, or clean the data at the source."
                                                    .to_string(),
                                            ));
                                        }
                                        self.deferred_null_rows += list_array.len();
                                        continue;
                                    }
                                },
                            };

                            if current_sample_size == 0 {
                                return Err(zero_width_list_error());
                            }

                            // Validate all non-null rows in this batch.
                            for i in 0..list_array.len() {
                                if list_array.is_null(i) {
                                    continue;
                                }
                                let row_len = list_array.value_length(i) as usize;
                                if row_len != current_sample_size {
                                    return Err(MahoutError::InvalidInput(format!(
                                        "Inconsistent sample sizes: expected {}, got {}",
                                        current_sample_size, row_len
                                    )));
                                }
                            }

                            let batch_values = if list_array.null_count() == 0 {
                                // Fast path: no null outer rows; use flat buffer.
                                let flat = list_flat_values(list_array);
                                collect_floats::<<T as ArrowPrimitive>::ArrowType>(
                                    &*flat,
                                    self.null_handling,
                                )?
                            } else {
                                // Null outer rows present; handle per NullHandling policy.
                                let mut vals = Vec::new();
                                for i in 0..list_array.len() {
                                    if list_array.is_null(i) {
                                        match self.null_handling {
                                            NullHandling::Reject => {
                                                return Err(MahoutError::InvalidInput(
                                                    "Null outer row in List column. Use \
                                                     NullHandling::FillZero to replace with \
                                                     zeros, or clean the data at the source."
                                                        .to_string(),
                                                ));
                                            }
                                            NullHandling::FillZero => {
                                                vals.extend(std::iter::repeat_n(
                                                    T::default(),
                                                    current_sample_size,
                                                ));
                                            }
                                        }
                                    } else {
                                        let row = list_array.value(i);
                                        extend_floats::<<T as ArrowPrimitive>::ArrowType>(
                                            &mut vals,
                                            &*row,
                                            self.null_handling,
                                        )?;
                                    }
                                }
                                vals
                            };

                            (current_sample_size, batch_values)
                        }
                        DataType::FixedSizeList(_, size) => {
                            let list_array = column
                                .as_any()
                                .downcast_ref::<FixedSizeListArray>()
                                .ok_or_else(|| {
                                MahoutError::Io(
                                    "Failed to downcast to FixedSizeListArray".to_string(),
                                )
                            })?;

                            if list_array.is_empty() {
                                continue;
                            }

                            let current_sample_size = *size as usize;
                            let flat = fixed_size_list_flat_values(list_array);
                            let batch_values = collect_floats::<<T as ArrowPrimitive>::ArrowType>(
                                &*flat,
                                self.null_handling,
                            )?;

                            (current_sample_size, batch_values)
                        }
                        DataType::Float32 | DataType::Float64 => {
                            // Scalar float for basis encoding (one index per sample)
                            if column.is_empty() {
                                continue;
                            }
                            let current_sample_size = 1;
                            let batch_values = collect_floats::<<T as ArrowPrimitive>::ArrowType>(
                                &**column,
                                self.null_handling,
                            )?;
                            (current_sample_size, batch_values)
                        }
                        _ => {
                            return Err(MahoutError::InvalidInput(format!(
                                "Expected Float32/Float64, List<Float32/Float64>, or \
                                 FixedSizeList<Float32/Float64>, got {:?}",
                                column.data_type()
                            )));
                        }
                    };

                    match self.sample_size {
                        Some(expected_size) if current_sample_size != expected_size => {
                            return Err(MahoutError::InvalidInput(format!(
                                "Inconsistent sample sizes: expected {}, got {}",
                                expected_size, current_sample_size
                            )));
                        }
                        None => {
                            self.sample_size = Some(current_sample_size);
                            limit = calc_limit(current_sample_size);
                        }
                        _ => {}
                    }

                    if self.deferred_null_rows > 0 {
                        self.leftover_data.clear();
                        self.leftover_data.extend_from_slice(&batch_values);
                        self.leftover_cursor = 0;
                        written += self.drain_deferred(buffer, written, limit);
                        written += self.drain_leftover(buffer, written, limit);
                        continue;
                    }

                    let available = batch_values.len();
                    let space_left = limit - written;

                    if available <= space_left {
                        buffer[written..written + available].copy_from_slice(&batch_values);
                        written += available;
                    } else {
                        if space_left > 0 {
                            buffer[written..written + space_left]
                                .copy_from_slice(&batch_values[0..space_left]);
                            written += space_left;
                        }
                        self.leftover_data.clear();
                        self.leftover_data
                            .extend_from_slice(&batch_values[space_left..]);
                        self.leftover_cursor = 0;
                        break;
                    }
                }
                Some(Err(e)) => return Err(MahoutError::Io(format!("Parquet read error: {}", e))),
                None => {
                    if self.deferred_null_rows > 0 {
                        return Err(all_null_list_error());
                    }
                    break;
                }
            }
        }

        Ok(written)
    }
}

impl<T: FloatElem> StreamingDataReader<T> for ParquetStreamingReader<T> {
    fn read_chunk(&mut self, buffer: &mut [T]) -> Result<usize> {
        let written = self.fill_buffer(buffer)?;
        match self.sample_size {
            Some(sample_size) if written == 0 && self.has_pending_sample() => {
                Err(MahoutError::InvalidInput(format!(
                    "Buffer of {} elements is too small for one sample of {} elements",
                    buffer.len(),
                    sample_size
                )))
            }
            _ => Ok(written),
        }
    }

    fn total_rows(&self) -> usize {
        self.total_rows
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        ArrayRef, FixedSizeListBuilder, Float64Array, Float64Builder, Int32Array, ListBuilder,
        RecordBatch,
    };
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;
    use std::fs;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_FILE_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempTestFile {
        path: std::path::PathBuf,
    }

    impl TempTestFile {
        fn new() -> Self {
            let count = TEST_FILE_COUNTER.fetch_add(1, Ordering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "mahout_test_parquet_{}_{}.parquet",
                std::process::id(),
                count
            ));
            Self { path }
        }

        fn path(&self) -> &std::path::Path {
            &self.path
        }
    }

    impl Drop for TempTestFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    fn write_test_parquet(schema: Arc<Schema>, arrays: Vec<ArrayRef>) -> TempTestFile {
        let file = TempTestFile::new();
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let os_file = fs::File::create(file.path()).unwrap();
        let mut writer = ArrowWriter::try_new(os_file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        file
    }

    fn write_test_parquet_with_row_group_size(
        schema: Arc<Schema>,
        arrays: Vec<ArrayRef>,
        max_row_group_size: usize,
    ) -> TempTestFile {
        let file = TempTestFile::new();
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let os_file = fs::File::create(file.path()).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_size(max_row_group_size)
            .build();
        let mut writer = ArrowWriter::try_new(os_file, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        file
    }

    #[test]
    fn test_reconcile_row_count_accepts_match() {
        assert_eq!(reconcile_row_count(4, 4).unwrap(), 4);
        assert_eq!(reconcile_row_count(0, 0).unwrap(), 0);
    }

    #[test]
    fn test_reconcile_row_count_rejects_footer_too_small() {
        let err = reconcile_row_count(1, 4).unwrap_err().to_string();
        assert!(err.contains("does not match"), "unexpected error: {}", err);
    }

    #[test]
    fn test_reconcile_row_count_rejects_footer_too_large() {
        let err = reconcile_row_count(8, 4).unwrap_err().to_string();
        assert!(err.contains("does not match"), "unexpected error: {}", err);
    }

    #[test]
    fn test_reconcile_row_count_rejects_negative() {
        let err = reconcile_row_count(-1, 4).unwrap_err().to_string();
        assert!(err.contains("negative"), "unexpected error: {}", err);
    }

    #[test]
    fn test_sum_row_group_rows_accepts_and_sums() {
        assert_eq!(sum_row_group_rows([1i64, 2, 3]).unwrap(), 6);
        assert_eq!(sum_row_group_rows(Vec::<i64>::new()).unwrap(), 0);
    }

    #[test]
    fn test_sum_row_group_rows_rejects_negative_group() {
        let err = sum_row_group_rows([4i64, -3]).unwrap_err().to_string();
        assert!(err.contains("negative"), "unexpected error: {}", err);
    }

    #[test]
    fn test_sum_row_group_rows_rejects_overflow() {
        let err = sum_row_group_rows([i64::MAX, 1]).unwrap_err().to_string();
        assert!(err.contains("overflow"), "unexpected error: {}", err);
    }

    #[test]
    fn test_validated_total_rows_sums_multiple_row_groups() {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        for _ in 0..3 {
            builder.values().append_slice(&[1.0, 2.0]);
            builder.append(true);
        }
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet_with_row_group_size(schema, vec![array], 1);

        let md_builder =
            ParquetRecordBatchReaderBuilder::try_new(fs::File::open(file.path()).unwrap()).unwrap();
        assert!(
            md_builder.metadata().num_row_groups() > 1,
            "expected multiple row groups, got {}",
            md_builder.metadata().num_row_groups()
        );

        let reader =
            ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        assert_eq!(reader.total_rows(), 3);

        let batch_reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        assert_eq!(batch_reader.get_num_samples(), Some(3));
    }

    #[test]
    fn test_parquet_reader_missing_file() {
        let path = std::env::temp_dir().join(format!("missing_{}.parquet", std::process::id()));
        let result = ParquetReader::<f64>::new(&path, None, NullHandling::FillZero);
        assert!(matches!(result, Err(MahoutError::Io(_))));
    }

    #[test]
    fn test_parquet_reader_bad_schema() {
        let schema = Arc::new(Schema::new(vec![Field::new("bad", DataType::Int32, false)]));
        let array = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let file = write_test_parquet(schema, vec![array]);

        let result = ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero);
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        // The error must mention the actual dtype, not just a generic "Expected" substring.
        assert!(
            err_msg.contains("Int32"),
            "error message should contain the column dtype, got: {err_msg}"
        );
    }

    #[test]
    fn test_parquet_reader_too_many_columns() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("col1", DataType::Int32, false),
            Field::new("col2", DataType::Int32, false),
        ]));
        let arr1 = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let arr2 = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let file = write_test_parquet(schema, vec![arr1, arr2]);

        let result = ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero);
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("Expected exactly one column"));
    }

    #[test]
    fn test_parquet_reader_bad_list_type() {
        let item_field = Arc::new(Field::new("item", DataType::Int32, true));
        let list_field = Field::new("list_col", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = arrow::array::ListBuilder::new(arrow::array::Int32Builder::new());
        builder.values().append_value(1);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet(schema, vec![array]);

        let result = ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero);
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("Expected List<Float32> or List<Float64>"));
    }

    #[test]
    fn test_parquet_reader_list_f64() {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        builder.values().append_slice(&[1.0, 2.0]);
        builder.append(true);
        builder.values().append_slice(&[3.0, 4.0]);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet(schema, vec![array]);

        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let (data, num_samples, sample_size) = reader.read_batch().unwrap();
        assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(num_samples, 2);
        assert_eq!(sample_size, 2);
        assert_eq!(reader.get_sample_size(), Some(2));
        assert_eq!(reader.get_num_samples(), Some(2));
    }

    #[test]
    fn test_parquet_reader_fixed_size_list_f64() {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::FixedSizeList(item_field.clone(), 2), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = FixedSizeListBuilder::new(Float64Builder::new(), 2);
        builder.values().append_slice(&[5.0, 6.0]);
        builder.append(true);
        builder.values().append_slice(&[7.0, 8.0]);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet(schema, vec![array]);

        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let (data, num_samples, sample_size) = reader.read_batch().unwrap();
        assert_eq!(data, vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(num_samples, 2);
        assert_eq!(sample_size, 2);
    }

    #[test]
    fn test_parquet_reader_inconsistent_sample_sizes() {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        builder.values().append_slice(&[1.0, 2.0]);
        builder.append(true);
        builder.values().append_slice(&[3.0, 4.0, 5.0]); // Inconsistent!
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet(schema, vec![array]);

        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let result = reader.read_batch();
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("Inconsistent sample sizes: expected 2, got 3"));
    }

    #[test]
    fn test_parquet_streaming_reader_scalar_f64() {
        use arrow::array::Float64Builder;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "data",
            DataType::Float64,
            false,
        )]));
        let mut builder = Float64Builder::new();
        builder.append_slice(&[10.0, 20.0, 30.0]);
        let array = Arc::new(builder.finish()) as ArrayRef;
        let file = write_test_parquet(schema, vec![array]);

        let mut streaming_reader =
            ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        assert_eq!(streaming_reader.total_rows(), 3);
        let mut buffer = vec![0.0; 2];
        let written1 = streaming_reader.read_chunk(&mut buffer).unwrap();
        assert_eq!(written1, 2);
        assert_eq!(buffer, vec![10.0, 20.0]);

        let mut buffer2 = vec![0.0; 2];
        let written2 = streaming_reader.read_chunk(&mut buffer2).unwrap();
        assert_eq!(written2, 1);
        assert_eq!(buffer2[..1], vec![30.0]);

        let written3 = streaming_reader.read_chunk(&mut buffer2).unwrap();
        assert_eq!(written3, 0);
    }

    #[test]
    fn test_parquet_streaming_reader_list_f64_chunked() {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        builder.values().append_slice(&[1.0, 2.0]);
        builder.append(true);
        builder.values().append_slice(&[3.0, 4.0]);
        builder.append(true);
        builder.values().append_slice(&[5.0, 6.0]);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet(schema, vec![array]);

        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), Some(1), NullHandling::FillZero)
                .unwrap();
        let (data, num_samples, sample_size) = reader.read_batch().unwrap();
        assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(num_samples, 3);
        assert_eq!(sample_size, 2);
    }

    #[test]
    fn test_parquet_reader_empty_data() {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        let array = Arc::new(builder.finish()) as ArrayRef;
        let file = write_test_parquet(schema, vec![array]);

        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let result = reader.read_batch();
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("no data") || err_msg.contains("no columns"));
    }

    #[test]
    fn test_parquet_streaming_reader_empty_data() {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        let array = Arc::new(builder.finish()) as ArrayRef;
        let file = write_test_parquet(schema, vec![array]);

        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let result = reader.read_batch();
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("no data") || err_msg.contains("No data"));
    }

    // --- NullHandling tests ---

    fn write_list_parquet_with_null_outer_middle() -> TempTestFile {
        // [[1.0, 2.0], null, [3.0, 4.0]]
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        builder.values().append_slice(&[1.0, 2.0]);
        builder.append(true);
        builder.append(false); // null outer row
        builder.values().append_slice(&[3.0, 4.0]);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        write_test_parquet(schema, vec![array])
    }

    fn write_list_parquet_with_null_outer_first() -> TempTestFile {
        // [null, [1.0, 2.0], [3.0, 4.0]] — null row at position 0 seeds sample_size
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        builder.append(false); // null outer row at position 0
        builder.values().append_slice(&[1.0, 2.0]);
        builder.append(true);
        builder.values().append_slice(&[3.0, 4.0]);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        write_test_parquet(schema, vec![array])
    }

    fn write_list_parquet_with_nulls() -> TempTestFile {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        builder.values().append_value(1.0);
        builder.values().append_null();
        builder.append(true);
        builder.values().append_value(3.0);
        builder.values().append_value(4.0);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        write_test_parquet(schema, vec![array])
    }

    fn write_fixed_size_list_parquet_with_nulls() -> TempTestFile {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::FixedSizeList(item_field.clone(), 2), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = FixedSizeListBuilder::new(Float64Builder::new(), 2);
        builder.values().append_value(1.0);
        builder.values().append_null();
        builder.append(true);
        builder.values().append_value(3.0);
        builder.values().append_value(4.0);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        write_test_parquet(schema, vec![array])
    }

    #[test]
    fn test_parquet_reader_list_f64_null_fill_zero() {
        let file = write_list_parquet_with_nulls();
        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let (data, num_samples, sample_size) = reader.read_batch().unwrap();
        assert_eq!(data, vec![1.0, 0.0, 3.0, 4.0]);
        assert_eq!(num_samples, 2);
        assert_eq!(sample_size, 2);
    }

    #[test]
    fn test_parquet_reader_list_f64_null_reject() {
        let file = write_list_parquet_with_nulls();
        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::Reject).unwrap();
        let result = reader.read_batch();
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("Null value"));
    }

    #[test]
    fn test_parquet_reader_fixed_size_list_null_fill_zero() {
        let file = write_fixed_size_list_parquet_with_nulls();
        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let (data, num_samples, sample_size) = reader.read_batch().unwrap();
        assert_eq!(data, vec![1.0, 0.0, 3.0, 4.0]);
        assert_eq!(num_samples, 2);
        assert_eq!(sample_size, 2);
    }

    #[test]
    fn test_parquet_reader_fixed_size_list_null_reject() {
        let file = write_fixed_size_list_parquet_with_nulls();
        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::Reject).unwrap();
        let result = reader.read_batch();
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("Null value"));
    }

    // --- ParquetStreamingReader error-path tests ---

    #[test]
    fn test_parquet_streaming_reader_missing_file() {
        let file = TempTestFile::new();
        let path = file.path().to_path_buf();
        drop(file);
        let result = ParquetStreamingReader::<f64>::new(&path, None, NullHandling::FillZero);
        assert!(matches!(result, Err(MahoutError::Io(_))));
    }

    #[test]
    fn test_parquet_streaming_reader_bad_schema() {
        let schema = Arc::new(Schema::new(vec![Field::new("bad", DataType::Int32, false)]));
        let array = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let file = write_test_parquet(schema, vec![array]);

        let result = ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero);
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("Expected"));
    }

    #[test]
    fn test_parquet_streaming_reader_too_many_columns() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("col1", DataType::Int32, false),
            Field::new("col2", DataType::Int32, false),
        ]));
        let arr1 = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let arr2 = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let file = write_test_parquet(schema, vec![arr1, arr2]);

        let result = ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero);
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("Expected exactly one column"));
    }

    #[test]
    fn test_parquet_streaming_reader_bad_list_type() {
        let item_field = Arc::new(Field::new("item", DataType::Int32, true));
        let list_field = Field::new("list_col", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = arrow::array::ListBuilder::new(arrow::array::Int32Builder::new());
        builder.values().append_value(1);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet(schema, vec![array]);

        let result = ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero);
        assert!(result.is_err());
        let err_msg = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!(),
        };
        assert!(err_msg.contains("Expected List<Float32> or List<Float64>"));
    }

    // --- Null outer row tests ---

    #[test]
    fn test_parquet_reader_null_outer_row_middle_fill_zero() {
        // [[1,2], null, [3,4]] with FillZero → [1,2, 0,0, 3,4]
        let file = write_list_parquet_with_null_outer_middle();
        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let (data, num_samples, sample_size) = reader.read_batch().unwrap();
        assert_eq!(data, vec![1.0, 2.0, 0.0, 0.0, 3.0, 4.0]);
        assert_eq!(num_samples, 3);
        assert_eq!(sample_size, 2);
    }

    #[test]
    fn test_parquet_reader_null_outer_row_middle_reject() {
        // [[1,2], null, [3,4]] with Reject → error
        let file = write_list_parquet_with_null_outer_middle();
        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::Reject).unwrap();
        let result = reader.read_batch();
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Null outer row"));
    }

    #[test]
    fn test_parquet_reader_null_outer_row_first_fill_zero() {
        // [null, [1,2], [3,4]] — null at row 0 must not corrupt sample_size
        let file = write_list_parquet_with_null_outer_first();
        let mut reader =
            ParquetReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let (data, num_samples, sample_size) = reader.read_batch().unwrap();
        assert_eq!(data, vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(num_samples, 3);
        assert_eq!(sample_size, 2);
    }

    #[test]
    fn test_parquet_streaming_reader_null_outer_row_middle_fill_zero() {
        // [[1,2], null, [3,4]] with FillZero → [1,2, 0,0, 3,4]
        let file = write_list_parquet_with_null_outer_middle();
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let mut buffer = vec![0.0_f64; 16];
        let written = reader.read_chunk(&mut buffer).unwrap();
        assert_eq!(&buffer[..written], &[1.0, 2.0, 0.0, 0.0, 3.0, 4.0]);
    }

    #[test]
    fn test_parquet_streaming_reader_null_outer_row_middle_reject() {
        // [[1,2], null, [3,4]] with Reject → error
        let file = write_list_parquet_with_null_outer_middle();
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::Reject).unwrap();
        let mut buffer = vec![0.0_f64; 16];
        let result = reader.read_chunk(&mut buffer);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Null outer row"));
    }

    #[test]
    fn test_parquet_streaming_reader_null_outer_row_first_fill_zero() {
        // [null, [1,2], [3,4]] — null at row 0 must not seed sample_size to 0
        let file = write_list_parquet_with_null_outer_first();
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let mut buffer = vec![0.0_f64; 16];
        let written = reader.read_chunk(&mut buffer).unwrap();
        assert_eq!(&buffer[..written], &[0.0, 0.0, 1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_parquet_reader_cross_batch_all_null_first_fill_zero() {
        // [null, null, [1,2], [3,4]] read with batch_size=2:
        //   batch 1 = [null, null]   — sample_size unknown; rows are deferred
        //   batch 2 = [[1,2], [3,4]] — sample_size established; deferred rows zero-filled
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        builder.append(false); // null row 0
        builder.append(false); // null row 1
        builder.values().append_slice(&[1.0, 2.0]);
        builder.append(true);
        builder.values().append_slice(&[3.0, 4.0]);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet(schema, vec![array]);
        // batch_size=2 splits into two batches: [null,null] then [[1,2],[3,4]].
        let mut reader =
            ParquetReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero).unwrap();
        let (data, num_samples, sample_size) = reader.read_batch().unwrap();
        assert_eq!(data, vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(num_samples, 4);
        assert_eq!(sample_size, 2);
    }

    #[test]
    fn test_parquet_streaming_reader_cross_batch_all_null_first_reject() {
        // [null, null, [1,2], [3,4]] with batch_size=2, Reject:
        //   batch 1 = [null, null] — sample_size unknown; must error, not silently skip
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        builder.append(false);
        builder.append(false);
        builder.values().append_slice(&[1.0, 2.0]);
        builder.append(true);
        builder.values().append_slice(&[3.0, 4.0]);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet(schema, vec![array]);
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), Some(2), NullHandling::Reject).unwrap();
        let mut buffer = vec![0.0_f64; 16];
        let result = reader.read_chunk(&mut buffer);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Null outer row"));
    }

    #[test]
    fn test_parquet_streaming_reader_cross_batch_all_null_first_fill_zero() {
        // [null, null, [1,2], [3,4]] with batch_size=2, FillZero:
        //   batch 1 = [null, null]   — sample_size unknown; rows are deferred
        //   batch 2 = [[1,2], [3,4]] — sample_size established; deferred rows zero-filled
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        builder.append(false);
        builder.append(false);
        builder.values().append_slice(&[1.0, 2.0]);
        builder.append(true);
        builder.values().append_slice(&[3.0, 4.0]);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;

        let file = write_test_parquet(schema, vec![array]);
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero)
                .unwrap();
        let mut buffer = vec![0.0_f64; 16];
        let written = reader.read_chunk(&mut buffer).unwrap();
        assert_eq!(
            &buffer[..written],
            &[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]
        );
    }

    fn write_nullable_list_parquet(rows: &[Option<&[f64]>]) -> TempTestFile {
        let item_field = Arc::new(Field::new("item", DataType::Float64, true));
        let list_field = Field::new("data", DataType::List(item_field.clone()), true);
        let schema = Arc::new(Schema::new(vec![list_field]));

        let mut builder = ListBuilder::new(Float64Builder::new());
        for row in rows {
            match row {
                Some(values) => {
                    builder.values().append_slice(values);
                    builder.append(true);
                }
                None => builder.append(false),
            }
        }
        let array = Arc::new(builder.finish()) as ArrayRef;
        write_test_parquet(schema, vec![array])
    }

    #[test]
    fn test_parquet_streaming_reader_leading_null_rows_match_declared_count() {
        // [null, null, null, [1,2], [3,4]] with batch_size=2 and a 4-element buffer:
        //   batch 1 = [null, null]  — fully null, sample_size unknown
        //   batch 2 = [null, [1,2]] — sample_size established
        //   batch 3 = [[3,4]]
        // The small buffer forces the deferred zeros through the leftover path.
        let file =
            write_nullable_list_parquet(&[None, None, None, Some(&[1.0, 2.0]), Some(&[3.0, 4.0])]);
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero)
                .unwrap();
        let declared = reader.total_rows();

        let mut buffer = vec![0.0_f64; 4];
        let mut data = Vec::new();
        loop {
            let written = reader.read_chunk(&mut buffer).unwrap();
            if written == 0 {
                break;
            }
            data.extend_from_slice(&buffer[..written]);
        }

        assert_eq!(data, vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(data.len() / reader.get_sample_size().unwrap(), declared);
    }

    #[test]
    fn test_parquet_streaming_reader_deferred_rows_stay_within_one_batch() {
        // 10 leading null rows across five all-null batches before [1,2] fixes the
        // size; `leftover_data` must never hold more than one batch (4 elements).
        let mut rows: Vec<Option<&[f64]>> = vec![None; 10];
        rows.push(Some(&[1.0, 2.0]));
        rows.push(Some(&[3.0, 4.0]));
        let file = write_nullable_list_parquet(&rows);
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero)
                .unwrap();
        let declared = reader.total_rows();

        let mut buffer = vec![0.0_f64; 4];
        let mut data = Vec::new();
        loop {
            let written = reader.read_chunk(&mut buffer).unwrap();
            if written == 0 {
                break;
            }
            assert!(written <= 4, "a chunk must not exceed the buffer");
            assert!(
                reader.leftover_data.len() <= 4,
                "leftover held {} elements; the deferred run was materialised at once",
                reader.leftover_data.len()
            );
            data.extend_from_slice(&buffer[..written]);
        }

        let mut expected = vec![0.0_f64; 20];
        expected.extend_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(data, expected);
        assert_eq!(data.len() / reader.get_sample_size().unwrap(), declared);
        assert_eq!(declared, 12);
    }

    #[test]
    fn test_parquet_readers_reject_zero_width_list_rows() {
        // The leading nulls send the streaming reader through the deferral path.
        let file = write_nullable_list_parquet(&[None, None, Some(&[]), Some(&[])]);

        let mut streaming =
            ParquetStreamingReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero)
                .unwrap();
        let mut buffer = vec![0.0_f64; 16];
        let err = streaming.read_chunk(&mut buffer).unwrap_err().to_string();
        assert!(err.contains("length 0"), "unexpected error: {err}");

        let mut batch =
            ParquetReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero).unwrap();
        let err = batch.read_batch().unwrap_err().to_string();
        assert!(err.contains("length 0"), "unexpected error: {err}");
    }

    #[test]
    fn test_parquet_streaming_reader_rejects_zero_width_without_deferral() {
        // The width is fixed in the first batch, so the rejection happens there.
        let file = write_nullable_list_parquet(&[None, Some(&[]), Some(&[])]);
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero)
                .unwrap();
        let mut buffer = vec![0.0_f64; 16];
        let err = reader.read_chunk(&mut buffer).unwrap_err().to_string();
        assert!(err.contains("length 0"), "unexpected error: {err}");
    }

    #[test]
    fn test_parquet_reader_all_null_list_fill_zero_errors() {
        let file = write_nullable_list_parquet(&[None, None, None]);
        let mut reader =
            ParquetReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero).unwrap();
        let err = reader.read_batch().unwrap_err().to_string();
        assert!(err.contains("every row is null"), "unexpected error: {err}");
    }

    #[test]
    fn test_parquet_streaming_reader_all_null_list_fill_zero_errors() {
        let file = write_nullable_list_parquet(&[None, None, None]);
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero)
                .unwrap();
        let mut buffer = vec![0.0_f64; 16];
        let err = reader.read_chunk(&mut buffer).unwrap_err().to_string();
        assert!(err.contains("every row is null"), "unexpected error: {err}");
    }

    fn write_f64_parquet(array: ArrayRef) -> TempTestFile {
        let field = Field::new("data", array.data_type().clone(), true);
        write_test_parquet(Arc::new(Schema::new(vec![field])), vec![array])
    }

    fn fixed_size_list(values: &[f64], width: i32) -> ArrayRef {
        let mut builder = FixedSizeListBuilder::new(Float64Builder::new(), width);
        for row in values.chunks(width as usize) {
            builder.values().append_slice(row);
            builder.append(true);
        }
        Arc::new(builder.finish())
    }

    fn assert_buffer_too_small(result: Result<usize>) {
        let err = result.unwrap_err();
        assert!(
            matches!(&err, MahoutError::InvalidInput(msg) if msg.contains("too small")),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_parquet_streaming_reader_read_batch_sample_larger_than_buffer() {
        // One 21-qubit sample: twice the initial 2^20-element buffer of read_batch.
        const WIDTH: usize = 1 << 21;
        let mut values = vec![1.0_f64; WIDTH];
        values[WIDTH - 1] = 2.0;
        let file = write_f64_parquet(fixed_size_list(&values, WIDTH as i32));

        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();
        let (data, num_samples, sample_size) = reader.read_batch().unwrap();
        assert_eq!((num_samples, sample_size), (1, WIDTH));
        assert!(data == values, "read_batch changed the values");
    }

    fn check_small_buffer_keeps_samples<T: FloatElem + From<f32> + PartialEq + std::fmt::Debug>() {
        let rows: [&[f64]; 3] = [&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &[7.0, 8.0, 9.0]];
        let list = write_nullable_list_parquet(&rows.map(Some));
        let fixed = write_f64_parquet(fixed_size_list(&rows.concat(), 3));
        let expected: Vec<T> = (1..=9u8).map(|v| T::from(f32::from(v))).collect();

        for file in [&list, &fixed] {
            // batch_size=1: the last two samples are still in the file, not in
            // `leftover_data`, when the small buffer is passed.
            for batch_size in [1, 2, 3] {
                let mut reader = ParquetStreamingReader::<T>::new(
                    file.path(),
                    Some(batch_size),
                    NullHandling::FillZero,
                )
                .unwrap();
                let mut buffer = vec![T::default(); 3];
                let mut data = Vec::new();
                for _ in 0..3 {
                    // An error consumes nothing, so it repeats and a retry can succeed.
                    assert_buffer_too_small(reader.read_chunk(&mut buffer[..2]));
                    assert_buffer_too_small(reader.read_chunk(&mut []));
                    assert_eq!(reader.read_chunk(&mut buffer).unwrap(), 3);
                    data.extend_from_slice(&buffer);
                }
                assert_eq!(data, expected);
                // At the end of the file every buffer size gives 0.
                assert_eq!(reader.read_chunk(&mut buffer[..2]).unwrap(), 0);
                assert_eq!(reader.read_chunk(&mut buffer).unwrap(), 0);
            }
        }
    }

    #[test]
    fn test_parquet_streaming_reader_small_buffer_errors_f64() {
        check_small_buffer_keeps_samples::<f64>();
    }

    #[test]
    fn test_parquet_streaming_reader_small_buffer_errors_f32() {
        check_small_buffer_keeps_samples::<f32>();
    }

    #[test]
    fn test_parquet_streaming_reader_small_buffer_with_leading_null_rows() {
        // The null rows are deferred until [1,2] in the second batch fixes the width.
        let file = write_nullable_list_parquet(&[None, None, None, Some(&[1.0, 2.0])]);
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), Some(2), NullHandling::FillZero)
                .unwrap();

        assert_buffer_too_small(reader.read_chunk(&mut [0.0]));
        let mut buffer = [9.0_f64; 8];
        assert_eq!(reader.read_chunk(&mut buffer).unwrap(), 8);
        assert_eq!(buffer, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
        assert_eq!(reader.read_chunk(&mut buffer[..1]).unwrap(), 0);
    }

    #[test]
    fn test_parquet_streaming_reader_scalar_needs_one_element_buffer() {
        let file = write_f64_parquet(Arc::new(Float64Array::from(vec![1.0, 2.0])));
        let mut reader =
            ParquetStreamingReader::<f64>::new(file.path(), None, NullHandling::FillZero).unwrap();

        assert_buffer_too_small(reader.read_chunk(&mut []));
        let mut buffer = [0.0_f64; 1];
        for expected in [1.0, 2.0] {
            assert_eq!(reader.read_chunk(&mut buffer).unwrap(), 1);
            assert_eq!(buffer, [expected]);
        }
        assert_eq!(reader.read_chunk(&mut []).unwrap(), 0);
    }
}
